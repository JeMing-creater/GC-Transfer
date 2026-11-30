"""Command line entry point for data generation, development and held-out evaluation."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np
import torch

from .data import load_manifest
from .encoders import extract_features, load_encoders
from .training import TrainingConfig, develop, plan_folds, score_test
from .validation import WEIGHTS, metrics


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoder_options(args):
    default_weights = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    resnet = args.resnet_weights or default_weights
    options = {
        "smoke": args.smoke,
        "dino_repo": args.dino_repo,
        "dino_weights": args.dino_weights,
        "resnet_weights": resnet if resnet.is_file() else args.resnet_weights,
    }
    return options


def encoder_receipt(options):
    if options["smoke"]:
        return {"kind": "synthetic_smoke"}
    repo = Path(options["dino_repo"])
    # Bind the executable DINO checkout as well as the weights.
    source = {str(path.relative_to(repo)): digest(path)
              for path in sorted((repo / "dinov3").rglob("*.py"))}
    return {
        "kind": "resnet18_dinov3_vitb16",
        "resnet18_sha256": digest(options["resnet_weights"]),
        "dinov3_weights_sha256": digest(options["dino_weights"]),
        "dinov3_source_sha256": hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest(),
    }


def write_json(path, content):
    payload = json.dumps(content, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(payload, encoding="utf-8")
        path.hardlink_to(temporary)
    finally:
        temporary.unlink()


def counts(patients):
    return {"patients": len(patients), "positive": sum(patient.label for patient in patients)}


def extract(patients, args, networks, device):
    return extract_features(patients, networks, device, chunk_size=args.encode_batch,
                            progress=lambda message: print(message, flush=True))


def prepare_encoders(args, device, expected=None):
    options = encoder_options(args)
    if not args.smoke and options["resnet_weights"] is None and expected is None:
        # Warm the standard torchvision cache so the downloaded checkpoint can be hashed.
        from torchvision.models import ResNet18_Weights

        ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
        options = encoder_options(args)
    receipt = encoder_receipt(options)
    if expected is not None and receipt != expected:
        raise ValueError("encoder source or weights differ from the trained run")
    return load_encoders(device, **options), receipt


def train(args, device):
    splits = load_manifest(args.manifest)
    train_set, val_set = splits["train"], splits["val"]
    train_labels = np.array([p.label for p in train_set])
    val_labels = np.array([p.label for p in val_set])
    config = TrainingConfig(args.folds, args.epochs, args.pretrain_epochs, args.batch_size, args.quick)
    plan_folds(train_labels, config)
    if args.run_dir.exists():
        raise FileExistsError(f"choose a new run directory: {args.run_dir}")
    manifest_sha = digest(args.manifest)
    networks, receipt = prepare_encoders(args, device)
    features = extract(train_set + val_set, args, networks, device)
    del networks
    state, report = develop(features, train_labels, val_labels, config, device,
                            progress=lambda message: print(message, flush=True))
    state.update({"format_version": 1, "manifest_sha256": manifest_sha, "encoders": receipt,
                  "fusion_weights": WEIGHTS, "config": asdict(config)})
    args.run_dir.mkdir(parents=True)
    write_json(args.run_dir / "development.json",
               {**report, "manifest_sha256": manifest_sha, "encoders": receipt,
                "config": asdict(config), "fusion_weights": WEIGHTS,
                "train": counts(train_set), "val": counts(val_set)})
    temporary = args.run_dir / "checkpoint.partial"
    torch.save(state, temporary)
    temporary.replace(args.run_dir / "checkpoint.pt")
    print(json.dumps(report["validation"], indent=2))


def evaluate(args, device):
    checkpoint = args.run_dir / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1 or state.get("fusion_weights") != WEIGHTS:
        raise ValueError("unsupported checkpoint format")
    if state["manifest_sha256"] != digest(args.manifest):
        raise ValueError("manifest differs from the trained run")
    test_set = load_manifest(args.manifest)["test"]
    path = args.run_dir / "test.json"
    if path.exists():
        raise FileExistsError(f"evaluation already saved: {path}")
    networks, _ = prepare_encoders(args, device, state["encoders"])
    features = extract(test_set, args, networks, device)
    del networks
    scores, _ = score_test(features, state, device, state["config"]["batch_size"])
    labels = np.array([patient.label for patient in test_set])
    report = {"test": metrics(labels, scores, state["threshold"]), **counts(test_set),
              "threshold": state["threshold"], "manifest_sha256": state["manifest_sha256"],
              "checkpoint_sha256": digest(checkpoint)}
    write_json(path, report)
    print(json.dumps(report, indent=2))


def make_demo(directory):
    directory.mkdir(parents=True, exist_ok=False)
    scans = directory / "scans"
    scans.mkdir()
    grid = np.indices((40, 36, 21), dtype=np.float32)
    body = (((grid[0] - 20) / 17) ** 2 + ((grid[1] - 18) / 15) ** 2) < 1
    affine = np.diag([1., 1., 4., 1.])
    rng = np.random.default_rng(1549)
    with (directory / "patients.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("patient_id", "split", "label", "t2_fs", "adc"))
        for role, count in (("train", 24), ("val", 6), ("test", 6)):
            for idx in range(count):
                patient = f"demo_{role}_{idx:03d}"
                label = idx % 2
                row = [patient, role, label]
                for modality, change in (("t2_fs", 15), ("adc", 5)):
                    volume = body * (40 + rng.normal(0, 3, size=body.shape))
                    if label:
                        volume[15:25, 13:23, 8:14] += change
                    path = scans / f"{patient}_{modality}.nii.gz"
                    nib.save(nib.Nifti1Image(volume.astype(np.float32), affine), path)
                    row.append(str(path.relative_to(directory)))
                writer.writerow(row)
    print(directory / "patients.csv")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("make-demo", help="create a synthetic NIfTI cohort")
    demo.add_argument("--output", type=Path, required=True)
    for name in ("train", "evaluate"):
        command = commands.add_parser(name)
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--run-dir", type=Path, required=True)
        command.add_argument("--device", default="auto")
        command.add_argument("--threads", type=positive_int, default=4)
        command.add_argument("--encode-batch", type=positive_int, default=32)
        command.add_argument("--dino-repo", type=Path)
        command.add_argument("--dino-weights", type=Path)
        command.add_argument("--resnet-weights", type=Path)
        command.add_argument("--smoke", action="store_true", help="weight-free synthetic test encoder")
    training = commands.choices["train"]
    training.add_argument("--quick", action="store_true", help="use one seed per branch")
    training.add_argument("--folds", type=positive_int, default=5)
    training.add_argument("--epochs", type=positive_int, default=16)
    training.add_argument("--pretrain-epochs", type=positive_int, default=24)
    training.add_argument("--batch-size", type=positive_int, default=40)
    args = parser.parse_args(argv)
    if args.command == "make-demo":
        make_demo(args.output)
        return
    if args.command == "train" and args.folds < 2:
        parser.error("--folds must be at least 2")
    if not args.smoke and (not args.dino_repo or not args.dino_weights):
        parser.error("provide --dino-repo and --dino-weights, or use --smoke on synthetic data")
    torch.set_num_threads(args.threads)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type not in {"cuda", "cpu"}:
        parser.error("supported devices are cpu and cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    {"train": train, "evaluate": evaluate}[args.command](args, device)


if __name__ == "__main__":
    main()
