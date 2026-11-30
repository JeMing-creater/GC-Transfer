"""Train both branches with nested patient splits and freeze the evaluation state."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn
from torch.nn import functional as F

from .encoders import BRANCHES, RAW_CHANNELS, VIEW_PATHS
from .model import CHANNELS, RankMIL, ranking_loss
from .validation import fuse, metrics, validation_threshold

MASKED_SEEDS = (1549, 491, 1807, 2341, 3407, 4913)
DINO_SEEDS = (1549, 491, 1807)


@dataclass(frozen=True)
class TrainingConfig:
    folds: int = 5
    epochs: int = 16
    pretrain_epochs: int = 24
    batch_size: int = 40
    quick: bool = False


def plan_folds(labels, config):
    train = np.arange(len(labels))
    seeds_by_branch = {"masked": MASKED_SEEDS, "dino": DINO_SEEDS}
    if config.quick:
        seeds_by_branch = {branch: seeds[:1] for branch, seeds in seeds_by_branch.items()}
    if np.bincount(labels, minlength=2).min() < config.folds:
        raise ValueError("train requires at least one patient per class per outer fold")

    # DINO uses OOF scores from the first seed and full fits from all seeds.
    reference_seeds = (*seeds_by_branch["masked"],)
    plans = {}
    for seed in reference_seeds:
        plans[seed] = []
        splitter = StratifiedKFold(config.folds, shuffle=True, random_state=seed)
        for fold, (pool, held) in enumerate(splitter.split(train, labels)):
            try:
                build, tune = train_test_split(pool, test_size=.18, stratify=labels[pool],
                                               random_state=911 + fold)
            except ValueError as error:
                raise ValueError("train split too small for stratified inner validation") from error
            if len(set(labels[build])) != 2 or len(set(labels[tune])) != 2:
                raise ValueError("each inner train and validation split must contain both classes")
            plans[seed].append((build, tune, held))
    return seeds_by_branch, plans


def batches(indices, size):
    return np.array_split(indices, max(1, math.ceil(len(indices) / size)))


def new_head(branch):
    return RankMIL(RAW_CHANNELS[branch], len(VIEW_PATHS[branch]), axial=branch == "masked")


def pretrain_context(head, features, build, norm, seed, config):
    device = norm[0].device
    decoder = nn.Linear(CHANNELS, CHANNELS, device=device)
    optimizer = torch.optim.AdamW([*head.context.parameters(), *decoder.parameters()],
                                  lr=.003, weight_decay=.015)
    with torch.no_grad():
        tokens = torch.cat([features.batch(ix, norm)[1][:, 0].mean(dim=2)
                            for ix in batches(build, config.batch_size)])
    generator = torch.Generator(device=device).manual_seed(seed + 730)
    for _ in range(config.pretrain_epochs):
        order = torch.randperm(len(tokens), generator=generator, device=device)
        for indices in order.split(config.batch_size):
            batch = tokens[indices]
            selected = torch.rand(batch.shape[:2], generator=generator, device=device).topk(5).indices
            mask = torch.zeros(batch.shape[:2], dtype=torch.bool, device=device).scatter_(1, selected, True)
            loss = F.smooth_l1_loss(decoder(head.context(batch, mask)[mask]), batch[mask])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()


@torch.no_grad()
def predict(head, features, indices, norm, batch_size):
    head.eval()
    logits = np.concatenate([head(*features.batch(ix, norm)).cpu().numpy()
                             for ix in batches(indices, batch_size)])
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite prediction scores")
    return logits


def fit_head(branch, features, labels, build, tune, seed, config, device):
    torch.manual_seed(seed)
    norm = features.normalize(build, device, branch)
    head = new_head(branch).to(device)
    if head.context is not None:
        pretrain_context(head, features, build, norm, seed, config)
        context = head.context.state_dict()
        torch.manual_seed(seed)
        head = new_head(branch).to(device)
        head.context.load_state_dict(context)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.015)
    rng = np.random.default_rng(seed)
    truth = torch.as_tensor(labels, device=device, dtype=torch.float32)
    positives = int(labels[build].sum())
    positive_weight = torch.tensor((len(build) - positives) / positives, device=device)
    best_auc, checkpoint = -np.inf, None
    for epoch in range(1, config.epochs + 1):
        head.train()
        for indices in batches(rng.permutation(build), config.batch_size):
            loss = ranking_loss(head(*features.batch(indices, norm)), truth[indices], positive_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scores = predict(head, features, tune, norm, config.batch_size)
        auc = roc_auc_score(labels[tune], scores)
        if auc > best_auc:
            best_auc = auc
            checkpoint = {
                "state": {name: value.detach().cpu().clone() for name, value in head.state_dict().items()},
                "norm": [value.cpu() for value in norm],
                "epoch": epoch,
                "seed": seed,
                "val_auc": float(auc),
            }
    head.load_state_dict(checkpoint["state"])
    return head, norm, checkpoint


def develop(features, train_labels, val_labels, config, device, *, progress=print):
    seeds, plans = plan_folds(train_labels, config)
    train = np.arange(len(train_labels))
    val = np.arange(len(train_labels), len(train_labels) + len(val_labels))
    labels = np.r_[train_labels, val_labels]
    checkpoints, references, validation_scores, fold_metrics = {}, {}, {}, {}
    for branch in BRANCHES:
        bank = features.pop(branch)
        oof_by_seed, fold_metrics[branch] = [], {}
        for seed in (seeds[branch] if branch == "masked" else seeds[branch][:1]):
            oof = np.full(len(train), np.nan)
            fold_metrics[branch][str(seed)] = []
            for fold, (build, tune, held) in enumerate(plans[seed], 1):
                head, norm, checkpoint = fit_head(branch, bank, labels, build, tune, seed, config, device)
                inner_scores = predict(head, bank, tune, norm, config.batch_size)
                oof[held] = predict(head, bank, held, norm, config.batch_size)
                threshold = validation_threshold(labels[tune], inner_scores)
                record = metrics(labels[held], oof[held], threshold)
                fold_metrics[branch][str(seed)].append(
                    {"fold": fold, "selected_epoch": checkpoint["epoch"], **record}
                )
            if not np.isfinite(oof).all():
                raise RuntimeError("incomplete out-of-fold scores")
            oof_by_seed.append(oof)
            progress(f"{branch} seed {seed}: {config.folds} OOF folds complete")
        references[branch] = np.mean(oof_by_seed, axis=0)
        checkpoints[branch], predictions = [], []
        for seed in seeds[branch]:
            head, norm, checkpoint = fit_head(branch, bank, labels, train, val, seed, config, device)
            predictions.append(predict(head, bank, val, norm, config.batch_size))
            checkpoints[branch].append(checkpoint)
        validation_scores[branch] = np.mean(predictions, axis=0)
        del bank
    scores = fuse(validation_scores, references)
    threshold = validation_threshold(val_labels, scores)
    run_state = {
        "heads": checkpoints,
        "references": {key: torch.from_numpy(value) for key, value in references.items()},
        "threshold": threshold,
    }
    report = {
        "validation": metrics(val_labels, scores, threshold),
        "validation_branch_auc": {key: float(roc_auc_score(val_labels, value))
                                  for key, value in validation_scores.items()},
        "cv_folds": fold_metrics,
        "threshold": threshold,
    }
    return run_state, report


def score_test(features, run_state, device, batch_size):
    scores = {}
    for branch in BRANCHES:
        bank = features.pop(branch)
        head = new_head(branch).to(device)
        entries = []
        for checkpoint in run_state["heads"][branch]:
            head.load_state_dict(checkpoint["state"])
            norm = tuple(value.to(device) for value in checkpoint["norm"])
            entries.append(predict(head, bank, np.arange(len(bank.raw)), norm, batch_size))
        scores[branch] = np.mean(entries, axis=0)
        del bank
    references = {key: value.numpy() for key, value in run_state["references"].items()}
    return fuse(scores, references), scores
