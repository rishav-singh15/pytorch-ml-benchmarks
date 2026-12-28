"""Frozen features: extract them once, then compare images by them."""

from __future__ import annotations

from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import results
from .data import CLASSES, FoodData, ImageSet, View
from .env import Context
from .metrics import score


@torch.inference_mode()
def extract(
    backbone: nn.Module, split: ImageSet, transform, device: torch.device, batch_size: int = 32
) -> ImageSet:
    """Run every photo through the backbone once, using the backbone's own preprocessing.

    The result is an ImageSet whose `images` are feature vectors, so the ordinary training loop
    can fit a linear layer on it.
    """
    backbone = backbone.to(device).eval()
    chunks = []
    for start in range(0, len(split), batch_size):
        photos = [split.pil(i) for i in range(start, min(start + batch_size, len(split)))]
        batch = torch.stack([transform(photo) for photo in photos])
        chunks.append(backbone(batch.to(device)).float().cpu())
    return replace(split, images=torch.cat(chunks), labels=split.labels.cpu())


@torch.inference_mode()
def extract_views(
    encoder: nn.Module, split: ImageSet, view: View, batch_size: int = 64
) -> ImageSet:
    """Features of the in-memory images, for encoders trained in this repository."""
    encoder.eval()
    chunks = [encoder(view(batch)).float() for batch in split.images.split(batch_size)]
    return replace(split, images=torch.cat(chunks))


def extract_all(backbone: nn.Module, data: FoodData, transform, device) -> FoodData:
    splits = {
        name: extract(backbone, getattr(data, name), transform, device)
        for name in ("train", "val", "test")
    }
    return FoodData(**splits)


def knn_scores(
    train_x: torch.Tensor, train_y: torch.Tensor, x: torch.Tensor, k: int
) -> torch.Tensor:
    """Per-class votes of the k nearest training images, weighted by cosine similarity."""
    similarity = F.normalize(x.float(), dim=1) @ F.normalize(train_x.float(), dim=1).T
    weight, nearest = similarity.topk(min(k, len(train_x)), dim=1)
    votes = torch.zeros(len(x), len(CLASSES), device=x.device)
    return votes.scatter_add_(1, train_y[nearest], weight)


def knn_accuracy(train: ImageSet, other: ImageSet, k: int) -> float:
    votes = knn_scores(train.images, train.labels, other.images, k)
    return (votes.argmax(1) == other.labels).float().mean().item()


def fit_knn(features: FoodData, candidates: list[int]) -> tuple[int, dict, dict]:
    """Choose k on the validation split, then score the test split once.

    Returns k, the validation scores and the test scores. On a tie the larger k wins, since it
    depends less on any single neighbor.
    """
    k = max(candidates, key=lambda c: (knn_accuracy(features.train, features.val, c), c))
    train = features.train
    scored = [
        score(knn_scores(train.images, train.labels, split.images, k), split.labels)
        for split in (features.val, features.test)
    ]
    for item in scored:
        del item["loss"]  # votes are not log-probabilities, so a cross-entropy means nothing
    return k, *scored


def run_knn(ctx: Context, config: dict, features: FoodData, params: int) -> dict:
    """Fit k-NN on frozen features and save the result file. There is nothing to seed."""
    k, validation, test = fit_knn(features, config["candidates"])
    run = {
        "experiment": config["experiment"],
        "seed": 0,
        "epochs_completed": 0,
        "optimizer_steps": 0,
        "k": k,
        "train_images": len(features.train),
        "val_accuracy": validation["accuracy"],
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "confusion_matrix": test["confusion_matrix"],
        "params": params,
        "train_seconds": 0.0,
        "device": results.device_name(ctx.device),
        "torch_version": torch.__version__,
        "config": config,
    }
    results.write_run(ctx, run)
    print(f"{config['experiment']}: k = {k}, test accuracy {test['accuracy']:.1%}")
    return run
