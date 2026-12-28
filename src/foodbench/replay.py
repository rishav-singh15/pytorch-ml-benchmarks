"""What the first version's notebook 04 measured, worked out from its saved output.

Two questions: how many test images were really classified correctly, and did the scratch networks
learn anything at all?
"""

from __future__ import annotations

import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import Context
from .models import AdvancedFoodCNN

OLD_DATA_URL = (
    "https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/data/"
    "pizza_steak_sushi.zip"
)

# Test loss of the scratch ResNet, copied from the log saved in notebooks/learning/04.
LOGGED_TEST_LOSS = (
    1.12302,
    1.13011,
    1.15332,
    1.19711,
    1.24646,
    1.28061,
    1.30987,
    1.33053,
    1.34630,
    1.36858,
)


@dataclass(frozen=True)
class OldRun:
    label: str
    reported: float  # accuracy in percent, as printed by the old notebook
    claimed_epochs: int
    weights_updated: bool
    successor: str  # the corrected experiment that replaces it


# Every one of these ran for 10 epochs, whatever the epoch counter said.
OLD_EPOCHS = 10
OLD_RUNS = (
    OldRun("Food0, no augmentation", 20.833333, 1000, False, "food0_plain"),
    OldRun("Food0, augmentation, Adam", 19.791667, 1000, False, "food0_aug"),
    OldRun("Food0, augmentation, AdamW", 28.125, 1000, False, "food0_aug"),
    OldRun("Scratch ResNet", 25.0, 100, False, "resnet_scratch"),
    OldRun("EfficientNet-B0, frozen", 90.814394, 10, True, "effnet_frozen"),
)


def correct_images(reported: float, batches: tuple[int, ...] = (32, 32, 11)) -> int:
    """Recover how many test images were right from an accuracy averaged over batches.

    The old test set had 75 images in batches of 32, 32 and 11. Averaging the three percentages
    gives the 11 images in the last batch as much weight as the 32 in each of the others. For
    every figure the old notebook printed, only one count of correct images fits.
    """
    full, _, last = batches
    fits = [
        in_full + in_last
        for in_full in range(2 * full + 1)
        for in_last in range(last + 1)
        if abs((in_full / full + in_last / last) / 3 * 100 - reported) < 1e-4
    ]
    if len(fits) != 1:
        raise ValueError(f"{len(fits)} counts fit {reported}")
    return fits[0]


def old_dataset(ctx: Context) -> Path:
    """The 300-image course dataset that the old notebook used (15 MB)."""
    folder = ctx.local / "old_dataset"
    if not (folder / "test").exists():
        archive = ctx.local / "pizza_steak_sushi.zip"
        urllib.request.urlretrieve(OLD_DATA_URL, archive)
        with zipfile.ZipFile(archive) as contents:
            contents.extractall(folder)
    return folder


def replay_resnet(
    folder: Path, device: torch.device, optimizer_attached: bool, epochs: int = OLD_EPOCHS
) -> dict:
    """Run the old ResNet cell again, with its optimizer on the right model or on a stale copy.

    In the old notebook a later "set the seeds" cell built every model again. If the training
    cells are run after that, their optimizers still hold the parameters of the discarded models:
    `optimizer.step()` runs without an error and changes nothing that is being evaluated. BatchNorm
    statistics still move in training mode, so the test loss drifts and looks like training.
    """
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    plain = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    augmented = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
        ]
    )
    train = DataLoader(
        datasets.ImageFolder(folder / "train", augmented), 32, shuffle=True, num_workers=2
    )
    test = DataLoader(datasets.ImageFolder(folder / "test", plain), 32, num_workers=2)

    torch.manual_seed(42)  # the seed the old cell used
    model = AdvancedFoodCNN().to(device)
    trained = model if optimizer_attached else AdvancedFoodCNN().to(device)
    optimizer = torch.optim.AdamW(trained.parameters(), lr=0.001, weight_decay=0.01)
    before = [p.detach().clone() for p in model.parameters()]

    log = {"train_loss": [], "test_loss": [], "test_correct": []}
    for _ in range(epochs):
        model.train()
        losses = []
        for images, labels in train:
            loss = F.cross_entropy(model(images.to(device)), labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        test_loss, correct = _evaluate_as_before(model, test, device)
        log["train_loss"].append(sum(losses) / len(losses))
        log["test_loss"].append(test_loss)
        log["test_correct"].append(correct)
    changed = sum(
        not torch.equal(old, new) for old, new in zip(before, model.parameters(), strict=True)
    )
    return {**log, "changed_tensors": changed, "total_tensors": len(before)}


@torch.inference_mode()
def _evaluate_as_before(model: nn.Module, loader, device: torch.device) -> tuple[float, int]:
    """Test loss averaged over batches, the way the old notebook did it, so the logs compare."""
    model.eval()
    losses, correct = [], 0
    for images, labels in loader:
        logits, labels = model(images.to(device)), labels.to(device)
        losses.append(F.cross_entropy(logits, labels).item())
        correct += (logits.argmax(1) == labels).sum().item()
    return sum(losses) / len(losses), correct
