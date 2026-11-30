"""Read a fixed patient split and build native axial 2.5D instances."""

import csv
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

SPLITS = ("train", "val", "test")
VIEWS, IMAGE_SIZE = 15, 224


@dataclass(frozen=True)
class Patient:
    patient_id: str
    label: int
    t2_fs: Path
    adc: Path


def load_manifest(path: Path) -> dict[str, list[Patient]]:
    """Parse metadata only. Image volumes are opened by read_slabs."""
    path = Path(path).resolve()
    splits = {role: [] for role in SPLITS}
    ids, scans = set(), set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"patient_id", "split", "label", "t2_fs", "adc"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"manifest requires {', '.join(sorted(required))}")
        for line, row in enumerate(reader, 2):
            if any(not (row.get(column) or "").strip() for column in required):
                raise ValueError(f"manifest line {line}: missing required value")
            pid, role, label = (row[key].strip() for key in ("patient_id", "split", "label"))
            if pid in ids:
                raise ValueError(f"manifest line {line}: duplicate patient")
            if role not in splits or label not in ("0", "1"):
                raise ValueError(f"manifest line {line}: expected split train/val/test and label 0/1")
            t2_fs, adc = ((path.parent / row[key].strip()).resolve() for key in ("t2_fs", "adc"))
            if t2_fs == adc or {t2_fs, adc} & scans:
                raise ValueError(f"manifest line {line}: repeated scan path")
            if not all(str(scan).endswith((".nii", ".nii.gz")) for scan in (t2_fs, adc)):
                raise ValueError(f"manifest line {line}: expected .nii or .nii.gz paths")
            ids.add(pid)
            scans.update((t2_fs, adc))
            splits[role].append(Patient(pid, int(label), t2_fs, adc))
    for role, patients in splits.items():
        if {patient.label for patient in patients} != {0, 1}:
            raise ValueError(f"manifest {role} split must contain both labels")
        patients.sort(key=lambda patient: patient.patient_id)
    return splits


def read_slabs(path: Path) -> torch.Tensor:
    """Return [15, 3, 224, 224] axial slabs ordered inferior to superior."""
    image = nib.as_closest_canonical(nib.load(path))
    volume = image.get_fdata(dtype=np.float32)
    if volume.ndim != 3 or min(volume.shape) == 0:
        raise ValueError(f"expected nonempty 3D NIfTI: {path}")
    coarse = volume[::4, ::4, ::3]
    values = coarse[np.isfinite(coarse) & (coarse > 0)]
    if not len(values):
        raise ValueError(f"no positive finite foreground in {path}")
    low, high = np.percentile(values, (2, 98))
    projection = np.nanmedian(coarse, axis=2)
    mask = ndimage.binary_closing(projection > max(low + .055 * (high - low), 0), iterations=2)
    components, count = ndimage.label(mask)
    if count:
        sizes = np.bincount(components.ravel())[1:]
        x, y = np.where(components == sizes.argmax() + 1)
        if len(x) > .1 * mask.size:
            volume = volume[max(0, x.min()*4-12):x.max()*4+16,
                            max(0, y.min()*4-12):y.max()*4+16]
    centers = np.rint(np.linspace(.05, .95, VIEWS) * (volume.shape[2] - 1)).astype(int)
    indices = np.clip(centers[:, None] + np.array([-1, 0, 1]), 0, volume.shape[2] - 1)
    slabs = volume[:, :, indices].transpose(2, 3, 1, 0)
    slabs = np.clip((np.nan_to_num(slabs) - low) / max(high - low, 1.e-6), 0, 1)
    return F.interpolate(torch.from_numpy(slabs), (IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                         align_corners=False, antialias=True)
