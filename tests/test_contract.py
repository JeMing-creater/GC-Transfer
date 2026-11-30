import csv

import nibabel as nib
import numpy as np
import pytest
import torch

from gcm_class.data import load_manifest, read_slabs
from gcm_class.model import AxialContext, RankMIL
from gcm_class.validation import fuse, metrics, validation_threshold


def test_native_axial_sampling(tmp_path):
    volume = np.ones((24, 20, 21), dtype=np.float32) * (1 + np.arange(21, dtype=np.float32))
    path = tmp_path / "scan.nii.gz"
    nib.save(nib.Nifti1Image(volume, np.eye(4)), path)
    slabs = read_slabs(path)
    assert slabs.shape == (15, 3, 224, 224)
    assert slabs.min() >= 0 and slabs.max() <= 1
    assert slabs[7, 0].mean() < slabs[7, 1].mean() < slabs[7, 2].mean()


def test_patient_overlap_is_rejected(tmp_path):
    manifest = tmp_path / "cases.csv"
    with manifest.open("w", newline="") as stream:
        csv.writer(stream).writerows([
            ("patient_id", "split", "label", "t2_fs", "adc"),
            ("p01", "train", 1, "a.nii.gz", "b.nii.gz"),
            ("p01", "test", 1, "c.nii.gz", "d.nii.gz"),
        ])
    with pytest.raises(ValueError, match="duplicate patient"):
        load_manifest(manifest)


def test_fusion_uses_fixed_reference_and_threshold():
    refs = {"masked": np.array([0.0, 1, 2, 3]), "dino": np.array([0.0, 1, 2, 3])}
    first = fuse({"masked": np.array([1.0]), "dino": np.array([2.0])}, refs)
    extra = fuse({"masked": np.array([1.0, 99]), "dino": np.array([2.0, -99])}, refs)
    assert first[0] == extra[0] == pytest.approx(.525)
    labels, scores = np.array([0, 0, 1, 1]), np.array([.3, .6, .7, .2])
    cutoff = validation_threshold(labels, scores)
    result = metrics(labels, scores, cutoff)
    assert result["specificity"] == 1 and result["recall"] == .5
    assert result["confusion_matrix"] == [[2, 0], [1, 1]]


def test_masked_values_do_not_enter_context():
    context = AxialContext().eval()
    x = torch.randn(2, 15, 64)
    mask = torch.zeros((2, 15), dtype=torch.bool)
    mask[:, 3:8] = True
    altered = x.clone()
    altered[mask] += 10000
    torch.testing.assert_close(context(x, mask), context(altered, mask))


@pytest.mark.parametrize(("modalities", "channels", "axial"), [(1, 256, True), (2, 768, False)])
def test_rankmil_branch_backpropagates(modalities, channels, axial):
    head = RankMIL(channels, modalities, axial=axial)
    raw = torch.randn(2, modalities, 15, 49, channels)
    projected = torch.randn(2, modalities, 15, 49, 64)
    logits = head(raw, projected, torch.ones(modalities, 64))
    assert logits.shape == (2,)
    logits.sum().backward()
    assert torch.isfinite(head.adapter.weight.grad).all()
