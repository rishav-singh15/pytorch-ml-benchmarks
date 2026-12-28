"""Knowledge distillation: train a small network on a large one's predictions."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CenterView, FoodData, RandomView, shuffled_batches
from .engine import evaluate, load_weights
from .env import Context
from .models import Classifier, dinov3_frozen, effnet_frozen
from .results import summarize

# Candidate teachers, and the notebook that trains each one.
TEACHERS = {"effnet_frozen": "05_corrected_baselines", "dinov3_linear": "08_dinov3"}


def distillation_kl(
    student: torch.Tensor, teacher: torch.Tensor, temperature: float, reduction: str = "batchmean"
) -> torch.Tensor:
    """T² * KL(teacher || student) between predictions softened by the temperature T.

    `kl_div` takes log-probabilities for the student and probabilities for the teacher. Softening
    shrinks the gradients by about 1/T², and the factor T² undoes that.
    """
    log_p = F.log_softmax(student.float() / temperature, dim=1)
    q = F.softmax(teacher.float() / temperature, dim=1)
    return F.kl_div(log_p, q, reduction=reduction) * temperature**2


def student_loss(
    student: torch.Tensor,
    teacher: torch.Tensor | None,
    labels: torch.Tensor,
    alpha: float,
    temperature: float,
) -> torch.Tensor:
    """alpha * T² * KL + (1 - alpha) * cross-entropy, averaged over images.

    The first len(labels) rows are labelled. Any further rows are unlabelled and only have the
    teacher's prediction to learn from.
    """
    hard = F.cross_entropy(student[: len(labels)], labels, reduction="sum")
    if teacher is None:
        return hard / len(labels)
    soft = distillation_kl(student, teacher, temperature, reduction="sum")
    return (alpha * soft + (1 - alpha) * hard) / len(student)


class DistillationTask:
    """Student batches for `engine.fit`.

    An "epoch" here is a fixed number of steps, so every student gets the same number of updates
    whether or not it also sees the unlabelled pool.
    """

    def __init__(self, data: FoodData, config: dict, teacher: nn.Module | None):
        self.data = data
        self.config = config
        self.teacher = teacher.eval().requires_grad_(False) if teacher is not None else None
        self.view = RandomView(config["image_size"], config["crop_scale"], config["color_jitter"])
        self.eval_view = CenterView(config["image_size"])
        self.batches_per_epoch = config["steps_per_epoch"]
        if (config["alpha"] > 0) != (teacher is not None):
            raise ValueError("alpha > 0 needs a teacher, and a teacher needs alpha > 0")

    def batches(self, generator: torch.Generator) -> Iterator:
        train, pool = self.data.train, self.data.pool
        device = train.images.device
        labelled = _endless(len(train), self.config["batch_size"], generator)
        extra = self.config["unlabelled_batch"]
        unlabelled = _endless(len(pool), extra, generator) if extra else None
        for _ in range(self.batches_per_epoch):
            index = next(labelled)
            views = self.view(train.images[index])
            if unlabelled is not None:
                photos = pool[next(unlabelled)].to(device, non_blocking=True)
                views = torch.cat([views, self.view(photos)])
            yield views, train.labels[index]

    def loss(self, model: nn.Module, batch) -> torch.Tensor:
        views, labels = batch
        teacher = None
        if self.teacher is not None:
            # The very same tensor goes to both networks: the teacher has to describe the crop the
            # student sees. Each network applies its own normalization and input size.
            with torch.no_grad():
                teacher = self.teacher(views)
        return student_loss(
            model(views), teacher, labels, self.config["alpha"], self.config["temperature"]
        )

    def validate(self, model: nn.Module) -> dict:
        return evaluate(model, self.data.val, self.eval_view)


def _endless(n: int, batch_size: int, generator: torch.Generator) -> Iterator[torch.Tensor]:
    while True:
        yield from shuffled_batches(n, batch_size, generator)


def best_seed(runs: list[dict]) -> int:
    """The seed with the best validation accuracy; validation loss breaks ties."""
    return max(runs, key=lambda run: (run["val_accuracy"], -run["val_loss"]))["seed"]


def best_experiment(runs: dict[str, list[dict]], candidates: list[str]) -> str:
    """The candidate with the best mean validation accuracy. The test split plays no part."""

    def rank(name: str) -> tuple[float, float]:
        accuracy, loss = (
            summarize(runs[name], key)["mean"] for key in ("val_accuracy", "val_loss")
        )
        return accuracy, -loss

    finished = [name for name in candidates if runs.get(name)]
    if not finished:
        raise LookupError(f"none of {', '.join(candidates)} has finished runs")
    return max(finished, key=rank)


def choose_teacher(runs: dict[str, list[dict]]) -> tuple[str, int]:
    name = best_experiment(runs, list(TEACHERS))
    return name, best_seed(runs[name])


def load_teacher(ctx: Context, name: str, seed: int) -> Classifier:
    path = ctx.require(ctx.weights_path(name, seed), TEACHERS[name])
    if name == "effnet_frozen":
        return load_weights(effnet_frozen(pretrained=False), path)
    # For DINOv3 only the linear head is stored. The backbone comes from timm every time, so its
    # weights are never copied into this project's files.
    model = dinov3_frozen(pretrained=not ctx.offline)
    model.net.classifier[1].load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
