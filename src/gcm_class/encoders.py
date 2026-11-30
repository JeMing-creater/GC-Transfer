"""Extract 7x7 frozen feature grids with no cohort-level fitting."""

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from .data import VIEWS, Patient, read_slabs
from .model import CHANNELS

BRANCHES = ("masked", "dino")
RAW_CHANNELS = {"masked": 256, "dino": 768}
VIEW_PATHS = {"masked": ("t2_fs",), "dino": ("adc", "t2_fs")}
PROJECTION_SEEDS = {"masked": 9921, "dino": 1549}


class ResNetLayer3(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.layers = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool,
                                    network.layer1, network.layer2, network.layer3)

    def forward(self, images):
        return self.layers(images)


class DinoPatches(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, images):
        patches = self.network.forward_features(images)["x_norm_patchtokens"]
        return patches.transpose(1, 2).reshape(len(images), 768, 14, 14)


class SmokeEncoder(nn.Module):
    """Weight-free encoder for verifying the software pipeline on synthetic data."""

    def __init__(self, channels, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.register_buffer("projection", torch.randn(channels, 3, generator=generator))

    def forward(self, images):
        return torch.einsum("bchw,dc->bdhw", F.adaptive_avg_pool2d(images, (7, 7)), self.projection)


def load_encoders(device, *, smoke=False, dino_repo=None, dino_weights=None, resnet_weights=None):
    if smoke:
        networks = {branch: SmokeEncoder(RAW_CHANNELS[branch], PROJECTION_SEEDS[branch])
                    for branch in BRANCHES}
    else:
        if not dino_repo or not dino_weights:
            raise ValueError("provide --dino-repo and --dino-weights for the research encoders")
        repo = Path(dino_repo).resolve()
        backbone_file = repo / "dinov3" / "hub" / "backbones.py"
        if not backbone_file.is_file():
            raise ValueError("--dino-repo must point to a local official DINOv3 checkout")
        if not Path(dino_weights).is_file():
            raise FileNotFoundError(dino_weights)
        cnn = resnet18(weights=None if resnet_weights else ResNet18_Weights.IMAGENET1K_V1)
        if resnet_weights:
            cnn.load_state_dict(torch.load(resnet_weights, map_location="cpu", weights_only=True))
        # Import the backbone directly to avoid optional detector and segmentor dependencies.
        sys.path.insert(0, str(repo))
        try:
            backbone = import_module("dinov3.hub.backbones")
            if Path(backbone.__file__).resolve() != backbone_file:
                raise ValueError("DINOv3 was imported from a different checkout")
            vit = backbone.dinov3_vitb16(weights=str(Path(dino_weights).resolve()))
        finally:
            sys.path.pop(0)
        networks = {"masked": ResNetLayer3(cnn), "dino": DinoPatches(vit)}
    return {branch: network.to(device).eval().requires_grad_(False)
            for branch, network in networks.items()}


@dataclass
class Features:
    raw: torch.Tensor
    projected: torch.Tensor

    def __post_init__(self):
        stats = [chunk.float().flatten(2, 3) for chunk in self.projected.split(24)]
        self.means = torch.cat([chunk.mean(dim=2) for chunk in stats])
        self.squares = torch.cat([chunk.square().mean(dim=2) for chunk in stats])

    def normalize(self, indices, device, branch):
        mean = self.means[indices].mean(dim=0)
        variance = self.squares[indices].mean(dim=0) - mean.square()
        floor = 1.e-5 if branch == "masked" else 1.e-8
        return mean.to(device), variance.clamp_min(floor).sqrt().to(device)

    def batch(self, indices, norm):
        mean, scale = norm
        raw = self.raw[indices].to(mean.device, dtype=torch.float32)
        projected = self.projected[indices].to(mean.device, dtype=torch.float32)
        return raw, (projected - mean[None, :, None, None]) / scale[None, :, None, None], scale


@torch.no_grad()
def extract_features(patients: list[Patient], networks, device, *, chunk_size=32, progress=None):
    """Read each scan once and store compact CPU tensors for all training folds."""
    def allocate(branch, channels):
        return torch.empty((len(patients), len(VIEW_PATHS[branch]), VIEWS, 49, channels),
                           dtype=torch.float16)

    raw = {branch: allocate(branch, RAW_CHANNELS[branch]) for branch in BRANCHES}
    projected = {branch: allocate(branch, CHANNELS) for branch in BRANCHES}
    projections = {}
    for branch, seed in PROJECTION_SEEDS.items():
        generator = torch.Generator().manual_seed(seed)
        projections[branch] = torch.linalg.qr(
            torch.randn(RAW_CHANNELS[branch], CHANNELS, generator=generator), mode="reduced"
        ).Q.to(device)
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    for index, patient in enumerate(patients):
        images = {name: read_slabs(getattr(patient, name)).to(device) for name in ("adc", "t2_fs")}
        for branch in BRANCHES:
            scans = torch.cat([images[name] for name in VIEW_PATHS[branch]])
            if branch == "dino":
                scans = scans.half().float()
            pieces = []
            for chunk in scans.split(chunk_size):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    maps = networks[branch]((chunk - mean) / std)
                    if branch == "masked" and maps.shape[-2:] == (14, 14):
                        grid = F.avg_pool2d(maps, 2)
                    else:
                        grid = F.adaptive_avg_pool2d(maps.float(), (7, 7))
                pieces.append(grid.permute(0, 2, 3, 1))
            grid = torch.cat(pieces).reshape(len(VIEW_PATHS[branch]), VIEWS, 49, RAW_CHANNELS[branch])
            stored = grid.to(torch.float16)
            source = stored if branch == "dino" else grid
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                compact = source.float() @ projections[branch]
            if not torch.isfinite(stored).all() or not torch.isfinite(compact).all():
                raise ValueError(f"nonfinite features in patient row {index + 1}, branch {branch}")
            raw[branch][index].copy_(stored)
            projected[branch][index].copy_(compact)
        if progress is not None and ((index + 1) % 32 == 0 or index + 1 == len(patients)):
            progress(f"Encoded {index + 1}/{len(patients)} patients")
    return {branch: Features(raw[branch], projected[branch]) for branch in BRANCHES}
