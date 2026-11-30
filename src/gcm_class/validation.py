"""Fixed train-OOF rank fusion and validation threshold selection."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve

WEIGHTS = {"masked": .9, "dino": .1}


def percentile(scores, reference):
    return np.searchsorted(np.sort(reference), scores, side="right") / len(reference)


def fuse(scores, references):
    return sum(weight * percentile(scores[key], references[key]) for key, weight in WEIGHTS.items())


def validation_threshold(labels, scores):
    fpr, tpr, levels = roc_curve(labels, scores, drop_intermediate=False)
    allowed = np.flatnonzero(fpr <= .2 + 1.e-12)
    threshold = levels[allowed[np.argmax(tpr[allowed])]]
    return float(threshold if np.isfinite(threshold) else np.nextafter(float(np.max(scores)), np.inf))


def metrics(labels, scores, threshold):
    predicted = scores >= threshold
    cm = confusion_matrix(labels, predicted, labels=(0, 1))
    tn, fp, fn, tp = cm.ravel()
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", labels=(0, 1))),
        "specificity": float(tn / (tn + fp)),
        "recall": float(tp / (tp + fn)),
        "confusion_matrix": cm.tolist(),
    }
