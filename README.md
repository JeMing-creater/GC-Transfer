# GCM Class

Patient-level peritoneal metastasis classification from axial T2-FS and ADC MRI.
The model uses a T2-FS branch with masked axial context and a supplemental
DINOv3 ViT-B/16 branch with T2-FS and ADC.

| Module | Implementation |
| --- | --- |
| Axial context | Frozen ImageNet ResNet18 layer 3 feeds a two-layer depthwise axial context network. During pretraining the network reconstructs five masked instances out of fifteen, using fit patients only. |
| Spatial and axial RankMIL | Gated spatial attention summarizes each 7×7 grid. Gated axial attention selects the top eight out of fifteen instances and preserves their original attention weights. The DINOv3 branch pools each sequence independently and averages the modality contributions at patient level. |
| Patient score fusion | Each branch logit is mapped to a percentile against its training out-of-fold reference. The fused score is 90% masked T2-FS and 10% DINOv3 dual-modality. |

## Installation and synthetic example

Python 3.11 and a compatible PyTorch/TorchVision pair are required. Install the
appropriate PyTorch build for CUDA or CPU, then run the following in this directory.

```bash
python -m pip install -e '.[test]'
gcm-class make-demo --output demo
gcm-class train --manifest demo/patients.csv --run-dir runs/demo \
  --device cpu --smoke --quick --folds 2 --epochs 1 --pretrain-epochs 1
gcm-class evaluate --manifest demo/patients.csv --run-dir runs/demo --device cpu --smoke
python -m pytest -q
```

The smoke example uses generated volumes and a small deterministic encoder.
Its metrics verify the pipeline only.

## Run on your cohort

Supply one patient per CSV row with `patient_id,split,label,t2_fs,adc`.
Use the same patient identifier across exams when assembling the cohort and select
one exam per patient before writing the CSV. Splits are `train`, `val` and `test`,
with both classes in each. Labels are 1 for positive and 0 for negative. Scan
paths can be absolute or relative to the CSV. The example CSV shows the schema,
and development requires enough patients in both classes to support five outer
folds and the stratified inner validation splits.

Supply 3D NIfTI from an axial acquisition in clinically consistent orientation.
The reader canonicalizes orientation, applies per-scan foreground cropping and
positive intensity clipping at the 2nd and 98th percentiles, and samples
15 centers from 5% to 95% of native axial coverage. Every instance uses three
neighboring slices and is resized in plane to 224×224. The branches use
independent scan geometries and aggregate to patient scores.

Provide a local checkout of
[Meta DINOv3](https://github.com/facebookresearch/dinov3)
and its ViT-B/16 LVD-1689M weights. DINOv3 source and weights are governed by its
upstream terms. The code uses torchvision ResNet18 ImageNet-1K V1 weights and
accepts a local copy with `--resnet-weights`. The default downloads the standard
torchvision weights if absent. Use CUDA for the full research run. Feature banks
reside in host RAM and model batches are transferred to the selected device.

```bash
gcm-class train --manifest data/patients.csv --run-dir runs/research \
  --device cuda --dino-repo /path/to/dinov3 \
  --dino-weights /path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth

gcm-class evaluate --manifest data/patients.csv --run-dir runs/research \
  --device cuda --dino-repo /path/to/dinov3 \
  --dino-weights /path/to/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
```

## Validation and outputs

- `development.json` records each outer fold's metrics and the held-out
  validation metrics. Each outer fold is within the training split. A
  stratified subset of its fitting pool selects the best checkpoint by AUROC.
  Normalization and masked reconstruction use the fitting subset only.
- `checkpoint.pt` stores the selected heads, training normalization and
  out-of-fold reference scores. The default repeats T2-FS OOF estimation for
  six seeds and uses one DINOv3 OOF seed. The final fits use six T2-FS and three
  DINOv3 seeds, with checkpoint selection on the provided validation split.
  The threshold maximizes validation recall at a false positive rate of at
  most 0.20. The run records the manifest hash and encoder identities.
- `test.json` records AUROC, accuracy, macro F1, specificity, recall and a
  confusion matrix at the frozen threshold. Test images are first opened by
  the evaluation command. The evaluation checks the manifest and encoders
  against the saved run.

The source tree contains the research pipeline and a synthetic data generator.
Patient scans, clinical labels, split membership and trained weights are
provided separately by each data owner. The historical cohort used a
retrospectively adjusted evaluation split. Running this implementation on
that cohort requires its authorized data and locked manifest, and exact
numerical agreement has not been established for the refactored code.

See [release notes](docs/release.md) for the publication boundary.
