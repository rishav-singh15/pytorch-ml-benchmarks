"""SimCLR: learn features from unlabelled photos by matching two views of the same image."""

from __future__ import annotations

import copy
import time
from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CenterView, FoodData, to_float
from .engine import make_optimizer
from .features import extract_views, knn_accuracy
from .models import AdvancedFoodCNN, Classifier, FrozenBackbone


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """The normalized temperature-scaled cross-entropy loss.

    Row i of z1 and row i of z2 come from the same image. For each of the 2N views, the other view
    of its image is the correct answer among the 2N - 1 remaining views.
    """
    # Half precision tops out at 65,504, and the exponentials of similarity / temperature get
    # there easily, so this part always runs in float32.
    with torch.autocast(z1.device.type, enabled=False):
        z = F.normalize(torch.cat([z1, z2]).float(), dim=1)
        similarity = z @ z.T / temperature
        # A view is always most similar to itself. Without this mask that would be the answer.
        itself = torch.eye(len(z), dtype=torch.bool, device=z.device)
        similarity = similarity.masked_fill(itself, float("-inf"))
        partner = torch.arange(len(z), device=z.device).roll(len(z1))
        return F.cross_entropy(similarity, partner)


class SimCLR(nn.Module):
    """The scratch ResNet with a projection head in place of its classifier."""

    def __init__(self, projection_dim: int = 128):
        super().__init__()
        backbone = AdvancedFoodCNN()
        dim = backbone.feature_dim
        backbone.classifier = nn.Flatten()
        self.encoder = Classifier(backbone)
        self.projector = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Linear(dim, projection_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(x))


class ContrastiveView:
    """SimCLR's augmentations on the GPU.

    Kornia draws separate random numbers for each image. torchvision's transforms, given a whole
    batch, apply one crop and one color shift to all of it, and the task becomes trivial.
    """

    def __init__(self, size: int, crop_scale, jitter_strength: float, blur_probability: float):
        import kornia.augmentation as K

        s = jitter_strength
        kernel = max(3, size // 10 // 2 * 2 + 1)  # about a tenth of the image, and odd
        self.pipeline = K.AugmentationSequential(
            K.RandomResizedCrop((size, size), scale=tuple(crop_scale), cropping_mode="resample"),
            K.RandomHorizontalFlip(p=0.5),
            K.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s, p=0.8),
            K.RandomGrayscale(p=0.2),
            K.RandomGaussianBlur((kernel, kernel), (0.1, 2.0), p=blur_probability),
            data_keys=["input"],
            same_on_batch=False,
        )

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.pipeline(to_float(batch)).clamp(0, 1)


class ContrastiveTask:
    """Pretraining batches for `engine.fit`, with a k-NN probe in place of a validation loss."""

    def __init__(self, data: FoodData, config: dict, device: torch.device):
        self.pool = data.pool
        self.labelled = data.to(device)
        self.config = config
        self.device = device
        self.view = ContrastiveView(
            config["image_size"],
            config["crop_scale"],
            config["jitter_strength"],
            config["blur_probability"],
        )
        self.batches_per_epoch = len(self.pool) // config["batch_size"]

    def batches(self, generator: torch.Generator) -> Iterator[torch.Tensor]:
        # The number of negatives depends on the batch size, so an incomplete batch is dropped.
        order = torch.randperm(len(self.pool), generator=generator)
        for i in range(self.batches_per_epoch):
            index = order[i * self.config["batch_size"] :][: self.config["batch_size"]]
            images = self.pool[index].to(self.device, non_blocking=True)
            yield torch.cat([self.view(images), self.view(images)])

    def loss(self, model: nn.Module, batch: torch.Tensor) -> torch.Tensor:
        z1, z2 = model(batch).chunk(2)
        return nt_xent(z1, z2, self.config["temperature"])

    def validate(self, model: nn.Module) -> dict:
        """k-NN accuracy from the labelled train images to the validation images.

        The contrastive loss can fall without the features becoming useful, so this is the number
        to watch.
        """
        return {"knn_accuracy": probe(model.encoder, self.labelled, self.config["probe_size"])}


def probe(encoder: nn.Module, data: FoodData, image_size: int, k: int = 10) -> float:
    view = CenterView(image_size)
    train, val = (extract_views(encoder, split, view) for split in (data.train, data.val))
    return knn_accuracy(train, val, k)


def seconds_per_epoch(model: nn.Module, task: ContrastiveTask, config: dict) -> float:
    """Train a throwaway copy for one epoch and time it."""
    trial = copy.deepcopy(model).train()
    optimizer = make_optimizer(trial, config)
    use_amp = task.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    batches = task.batches(torch.Generator().manual_seed(0))
    # The first batch pays for compiling GPU kernels, so it is run but not timed.
    counted, started = 0, None
    for batch in batches:
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = task.loss(trial, batch)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        loss.item()  # waits for the GPU, so the clock measures finished work
        if started is None:
            started = time.perf_counter()
        else:
            counted += 1
    elapsed = time.perf_counter() - started
    return elapsed / max(1, counted) * task.batches_per_epoch


def epochs_within(seconds: float, planned: int, hours: float) -> int:
    """How many epochs fit in the time budget, at most `planned`."""
    return max(1, min(planned, int(hours * 3600 / seconds)))


def linear_probe_model(encoder_weights: dict[str, torch.Tensor]) -> Classifier:
    """The SimCLR encoder, frozen, with a new linear head."""
    encoder = SimCLR().encoder
    encoder.load_state_dict(encoder_weights)
    return Classifier(FrozenBackbone(encoder.net, AdvancedFoodCNN.feature_dim))


def finetune_model(encoder_weights: dict[str, torch.Tensor]) -> Classifier:
    """The scratch ResNet, except that everything below the head starts from SimCLR."""
    model = Classifier(AdvancedFoodCNN())
    outcome = model.load_state_dict(encoder_weights, strict=False)
    not_loaded = [key for key in outcome.missing_keys if not key.startswith("net.classifier.")]
    if not_loaded or outcome.unexpected_keys:
        raise RuntimeError(
            f"The SimCLR weights do not fit: {not_loaded}, {outcome.unexpected_keys}"
        )
    return model
