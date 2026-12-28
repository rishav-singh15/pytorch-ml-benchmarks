"""Food-101 splits, the cache on disk, and the view of each image a model gets.

Images are decoded once into uint8 arrays and stay in memory. Free Colab has two CPU cores, so
decoding JPEGs every epoch would take longer than the GPU work. Cropping and color changes run on
the GPU instead, one random draw per image.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import tarfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .env import Context

CLASSES = ("pizza", "steak", "sushi")
TRAIN_PER_CLASS = 75
VAL_PER_CLASS = 50
POOL_CLASSES = 20
SPLIT_SEED = 42

LABELLED_SIZE = 256  # stored side of a labelled image; models see at most 224 of it
POOL_SIZE = 160
CROP_FRACTION = 224 / 256  # the usual "resize to 256, crop 224" evaluation geometry

SPLIT_NAMES = ("train", "val", "test", "unlabelled")


# --- splits ---------------------------------------------------------------------------------


def build_splits(
    official_train: dict[str, list[str]],
    official_test: dict[str, list[str]],
    seed: int = SPLIT_SEED,
) -> dict:
    """Divide Food-101 file names into train, val, test and an unlabelled pool.

    The arguments map a class name to file names such as "pizza/1001116", as in Food-101's own
    meta/train.json and meta/test.json. Lists are sorted first, so the result depends only on the
    seed and not on the order of the source files.
    """
    rng = random.Random(seed)
    others = sorted(set(official_train) - set(CLASSES))
    extra = rng.sample(others, POOL_CLASSES - len(CLASSES))

    splits: dict = {name: {} for name in SPLIT_NAMES}
    for name in CLASSES:
        picked = rng.sample(sorted(official_train[name]), TRAIN_PER_CLASS + VAL_PER_CLASS)
        splits["train"][name] = picked[:TRAIN_PER_CLASS]
        splits["val"][name] = picked[TRAIN_PER_CLASS:]
        splits["test"][name] = sorted(official_test[name])

    held_out = set(names_in(splits["train"])) | set(names_in(splits["val"]))
    for name in sorted([*CLASSES, *extra]):
        splits["unlabelled"][name] = [f for f in sorted(official_train[name]) if f not in held_out]

    assert_disjoint(splits)
    return {"seed": seed, **splits}


def names_in(split: dict[str, list[str]]) -> list[str]:
    return [name for class_name in split for name in split[class_name]]


def assert_disjoint(splits: dict) -> None:
    owner: dict[str, str] = {}
    for split in SPLIT_NAMES:
        for name in names_in(splits[split]):
            if name in owner:
                raise AssertionError(f"{name} is in both {owner[name]} and {split}")
            owner[name] = split


# --- in-memory images -----------------------------------------------------------------------


@dataclass(frozen=True)
class ImageSet:
    """Labelled images as one uint8 tensor (N, 3, S, S)."""

    images: torch.Tensor
    labels: torch.Tensor
    names: tuple[str, ...]
    folder: Path | None = None  # holds the original JPEGs; None for synthetic images

    def __len__(self) -> int:
        return len(self.labels)

    def to(self, device: torch.device) -> ImageSet:
        return replace(self, images=self.images.to(device), labels=self.labels.to(device))

    def subset(self, indices: torch.Tensor) -> ImageSet:
        picked = indices.tolist()
        indices = indices.to(self.labels.device)
        return replace(
            self,
            images=self.images[indices.to(self.images.device)],
            labels=self.labels[indices],
            names=tuple(self.names[i] for i in picked),
        )

    def first_per_class(self, n: int) -> ImageSet:
        """The first n images of each class in file order: a fixed rule, not a selection."""
        return self.subset(
            torch.cat([(self.labels.cpu() == c).nonzero()[:n, 0] for c in range(len(CLASSES))])
        )

    def pil(self, i: int) -> Image.Image:
        """The original photo, for models that bring their own resizing."""
        if self.folder is not None:
            return Image.open(self.folder / f"{self.names[i]}.jpg").convert("RGB")
        return Image.fromarray(self.images[i].permute(1, 2, 0).cpu().numpy())


@dataclass(frozen=True)
class FoodData:
    train: ImageSet
    val: ImageSet
    test: ImageSet
    pool: torch.Tensor | None = None  # uint8 (N, 3, 160, 160), no labels attached

    def to(self, device: torch.device) -> FoodData:
        """Move the labelled images. The pool is over a gigabyte, so it stays in main memory."""
        return replace(
            self, train=self.train.to(device), val=self.val.to(device), test=self.test.to(device)
        )


def nested_subset(train: ImageSet, per_class: int, seed: int) -> ImageSet:
    """Keep `per_class` images of each class, in an order drawn from the seed.

    For one seed the subsets nest: the 10-image set sits inside the 25-image set, and so on. Each
    seed draws its own order, so the spread over seeds includes which images got a label.
    """
    generator = torch.Generator().manual_seed(seed)
    keep = []
    for label in range(len(CLASSES)):
        members = (train.labels.cpu() == label).nonzero()[:, 0]
        keep.append(members[torch.randperm(len(members), generator=generator)[:per_class]])
    return train.subset(torch.cat(keep))


# --- batches and views ----------------------------------------------------------------------


def n_batches(n: int, batch_size: int) -> int:
    return math.ceil(n / batch_size)


def shuffled_batches(n: int, batch_size: int, generator: torch.Generator) -> Iterator[torch.Tensor]:
    """Yield every index once, in batches whose sizes differ by at most one.

    Cutting 225 images into batches of 32 leaves a last batch holding a single image, and
    BatchNorm would compute its statistics from that one photo.
    """
    yield from torch.randperm(n, generator=generator).tensor_split(n_batches(n, batch_size))


def to_float(batch: torch.Tensor) -> torch.Tensor:
    return batch.float() / 255


class CenterView:
    """Evaluation view: the middle 7/8 of the stored square, resized to `size` if needed."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        x = TF.center_crop(to_float(batch), round(batch.shape[-1] * CROP_FRACTION))
        if x.shape[-1] != self.size:
            x = F.interpolate(
                x, (self.size, self.size), mode="bilinear", align_corners=False, antialias=True
            )
        return x


class RandomView:
    """Training view: random crop, flip and color change, drawn separately for every image."""

    def __init__(self, size: int, crop_scale=(0.5, 1.0), color_jitter: float = 0.2):
        import kornia.augmentation as K

        self.pipeline = K.AugmentationSequential(
            K.RandomResizedCrop((size, size), scale=tuple(crop_scale), cropping_mode="resample"),
            K.RandomHorizontalFlip(p=0.5),
            K.ColorJitter(color_jitter, color_jitter, color_jitter, 0.0, p=1.0),
            data_keys=["input"],
            same_on_batch=False,
        )

    def __call__(self, batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.pipeline(to_float(batch)).clamp(0, 1)


View = Callable[[torch.Tensor], torch.Tensor]


# --- loading --------------------------------------------------------------------------------


def load_food(ctx: Context, with_pool: bool = False) -> FoodData:
    """Return the splits, downloading Food-101 the first time.

    A FAST_DEV_RUN never triggers the 5 GB download. It takes a small slice of the real data if
    the cache exists, and synthetic images otherwise.
    """
    if ctx.offline or (ctx.fast_dev_run and not _cache_is_complete(ctx)):
        print("Data:     synthetic images (Food-101 is not cached yet, or this run is offline).")
        return synthetic_food(with_pool=with_pool)

    splits = _prepare(ctx, with_pool)
    per_class = 8 if ctx.fast_dev_run else None
    folder = ctx.local / "labelled"
    sets = {name: _decode_split(folder / name, splits[name], per_class) for name in SPLIT_NAMES[:3]}

    pool = None
    if with_pool:
        array = np.load(ctx.local / "unlabelled.npy", mmap_mode="r" if ctx.fast_dev_run else None)
        pool = torch.from_numpy(np.array(array[:256]) if ctx.fast_dev_run else array)

    data = FoodData(**sets, pool=pool)
    sizes = ", ".join(f"{name} {len(s)}" for name, s in sets.items())
    print(f"Data:     {sizes}" + (f", unlabelled {len(pool):,}" if with_pool else ""))
    return data


def decode_square(path: Path, size: int) -> np.ndarray:
    """Shorter side to `size`, then a center crop: the geometry pretrained models expect."""
    with Image.open(path) as image:
        image = TF.resize(image.convert("RGB"), size, InterpolationMode.BICUBIC)
    return np.asarray(TF.center_crop(image, size)).transpose(2, 0, 1)


def _parallel(function, items):
    # PIL releases the interpreter lock while decoding, so threads are enough.
    with ThreadPoolExecutor(os.cpu_count()) as threads:
        yield from threads.map(function, items)


def _decode_split(folder: Path, split: dict[str, list[str]], per_class: int | None) -> ImageSet:
    names = [name for c in CLASSES for name in split[c][:per_class]]
    labels = [i for i, c in enumerate(CLASSES) for _ in split[c][:per_class]]
    arrays = _parallel(lambda name: decode_square(folder / f"{name}.jpg", LABELLED_SIZE), names)
    return ImageSet(
        torch.from_numpy(np.stack(list(arrays))), torch.tensor(labels), tuple(names), folder
    )


def _cache_is_complete(ctx: Context) -> bool:
    """True if the build finished. `complete.json` is written last and lists the file sizes."""
    marker = ctx.data / "complete.json"
    if not marker.exists():
        return False
    sizes = json.loads(marker.read_text())
    return all(
        (ctx.data / name).exists() and (ctx.data / name).stat().st_size == size
        for name, size in sizes.items()
    )


def _prepare(ctx: Context, with_pool: bool) -> dict:
    """Make sure the labelled JPEGs, and the pool if needed, are on the fast disk."""
    if not _cache_is_complete(ctx):
        _build_cache(ctx)
    committed = ctx.project / "configs" / "splits.json"
    if not committed.exists():
        shutil.copyfile(ctx.data / "splits.json", committed)
    if not (ctx.local / "labelled" / ".done").exists():
        with tarfile.open(ctx.data / "labelled.tar") as tar:
            tar.extractall(ctx.local, filter="data")
        (ctx.local / "labelled" / ".done").touch()
    local_pool = ctx.local / "unlabelled.npy"
    cached_pool = ctx.data / "unlabelled.npy"
    if with_pool and not (
        local_pool.exists() and local_pool.stat().st_size == cached_pool.stat().st_size
    ):
        shutil.copyfile(cached_pool, local_pool)
    splits = json.loads((ctx.data / "splits.json").read_text())
    assert_disjoint(splits)
    return splits


def _build_cache(ctx: Context) -> None:
    from torchvision.datasets import Food101

    source = ctx.local / "source"
    print("Downloading Food-101 (about 5 GB). This happens once: later sessions use the cache.")
    try:
        Food101(source, split="train", download=True)
    except Exception as error:
        raise RuntimeError(
            "Food-101 did not download. The ETH Zurich server is sometimes slow or offline. Try "
            f"again later, or put food-101.tar.gz in {source} yourself and re-run this cell; "
            "torchvision checks the file's MD5 sum before using it."
        ) from error
    meta = source / "food-101" / "meta"
    photos = source / "food-101" / "images"
    official = [json.loads((meta / f"{name}.json").read_text()) for name in ("train", "test")]
    splits = build_splits(*official)

    committed = ctx.project / "configs" / "splits.json"
    if committed.exists() and json.loads(committed.read_text()) != splits:
        raise RuntimeError(f"{committed} differs from the split built from Food-101's own lists.")

    print("Packing the labelled photos and the unlabelled pool.")
    with tarfile.open(ctx.local / "labelled.tar", "w") as tar:
        for split in SPLIT_NAMES[:3]:
            for name in names_in(splits[split]):
                tar.add(photos / f"{name}.jpg", arcname=f"labelled/{split}/{name}.jpg")

    pool = names_in(splits["unlabelled"])
    array = np.lib.format.open_memmap(
        ctx.local / "unlabelled.npy",
        mode="w+",
        dtype=np.uint8,
        shape=(len(pool), 3, POOL_SIZE, POOL_SIZE),
    )
    decoded = _parallel(lambda name: decode_square(photos / f"{name}.jpg", POOL_SIZE), pool)
    for i, image in enumerate(decoded):
        array[i] = image
    array.flush()

    (ctx.local / "splits.json").write_text(json.dumps(splits, indent=1))
    sizes = {}
    for name in ("labelled.tar", "unlabelled.npy", "splits.json"):
        shutil.copyfile(ctx.local / name, ctx.data / name)
        sizes[name] = (ctx.local / name).stat().st_size
    (ctx.data / "complete.json").write_text(json.dumps(sizes))
    shutil.copyfile(ctx.data / "splits.json", committed)


# --- synthetic stand-in ---------------------------------------------------------------------


def synthetic_images(labels: np.ndarray, size: int, seed: int) -> torch.Tensor:
    """Simple shapes on noise, one kind per label. For tests and dry runs, not for results."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    yy, xx = np.mgrid[0:size, 0:size] / size
    center = rng.uniform(0.35, 0.65, (n, 2, 1, 1))
    dy, dx = yy - center[:, :1, 0], xx - center[:, 1:, 0]
    shapes = np.stack(
        [
            dy**2 + dx**2 < 0.09,  # disc
            (abs(dy) < 0.14) & (abs(dx) < 0.36),  # bar
            (abs(dy) < 0.32) & (abs(dx) < 0.32) & (np.sin(xx * 40) > 0),  # stripes
        ],
        axis=1,
    )[np.arange(n), labels % 3]
    colors = np.array([[210, 90, 40], [120, 60, 45], [235, 235, 225]])[labels % 3]
    image = rng.integers(60, 180, (n, 3, 1, 1)) * np.ones((1, 1, size, size))
    image = np.where(shapes[:, None], colors[:, :, None, None], image)
    image += rng.normal(0, 12, image.shape)
    return torch.from_numpy(image.clip(0, 255).astype(np.uint8))


def synthetic_food(
    train: int = 8, val: int = 4, test: int = 8, pool: int = 64, with_pool: bool = False
) -> FoodData:
    """A FoodData of synthetic images; the sizes are per class, except for the pool."""

    def make(name: str, per_class: int, seed: int) -> ImageSet:
        labels = np.repeat(np.arange(len(CLASSES)), per_class)
        names = tuple(f"{CLASSES[c]}/{name}{i:04d}" for i, c in enumerate(labels))
        return ImageSet(
            synthetic_images(labels, LABELLED_SIZE, seed), torch.from_numpy(labels), names
        )

    pool_labels = np.random.default_rng(3).integers(0, 3, pool)
    return FoodData(
        make("train", train, 0),
        make("val", val, 1),
        make("test", test, 2),
        synthetic_images(pool_labels, POOL_SIZE, 3) if with_pool else None,
    )
