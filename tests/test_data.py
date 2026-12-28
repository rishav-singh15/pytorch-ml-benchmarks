import json
from pathlib import Path

import pytest
import torch

from foodbench.data import (
    CLASSES,
    SPLIT_NAMES,
    CenterView,
    RandomView,
    assert_disjoint,
    build_splits,
    names_in,
    nested_subset,
    shuffled_batches,
    synthetic_food,
)


@pytest.fixture(scope="module")
def official():
    """File lists shaped like Food-101's: 101 classes, 750 training and 250 test images each."""
    classes = [*CLASSES, *(f"dish_{i:02d}" for i in range(98))]
    train = {c: [f"{c}/{i}" for i in range(750)] for c in classes}
    test = {c: [f"{c}/{i}" for i in range(750, 1000)] for c in classes}
    return train, test


def test_split_sizes(official):
    splits = build_splits(*official)
    assert {name: len(names_in(splits[name])) for name in SPLIT_NAMES} == {
        "train": 225,
        "val": 150,
        "test": 750,
        "unlabelled": 20 * 750 - 225 - 150,
    }
    assert set(CLASSES) <= set(splits["unlabelled"])
    assert len(splits["unlabelled"]) == 20


def test_splits_are_disjoint_and_the_check_notices_a_leak(official):
    splits = build_splits(*official)
    assert_disjoint(splits)
    splits["val"]["pizza"].append(splits["train"]["pizza"][0])
    with pytest.raises(AssertionError, match="both train and val"):
        assert_disjoint(splits)


def test_splits_are_reproducible(official):
    train, test = official
    reversed_order = {c: files[::-1] for c, files in reversed(train.items())}
    assert build_splits(train, test) == build_splits(reversed_order, test)
    assert build_splits(train, test, seed=1)["train"] != build_splits(train, test)["train"]


def test_committed_splits_are_disjoint():
    path = Path(__file__).parents[1] / "configs" / "splits.json"
    if not path.exists():
        pytest.skip("notebook 05 writes configs/splits.json on its first full run")
    splits = json.loads(path.read_text())
    assert_disjoint(splits)
    assert len(names_in(splits["train"])) == 225


def test_label_subsets_nest_and_depend_on_the_seed(food):
    small, large = nested_subset(food.train, 3, seed=1), nested_subset(food.train, 7, seed=1)
    assert set(small.names) < set(large.names)
    assert small.labels.bincount().tolist() == [3, 3, 3]
    assert set(small.names) != set(nested_subset(food.train, 3, seed=2).names)


def test_batches_cover_every_image_once_without_a_tiny_last_batch():
    batches = list(shuffled_batches(225, 32, torch.Generator().manual_seed(0)))
    assert sorted(torch.cat(batches).tolist()) == list(range(225))
    assert [len(b) for b in batches] == [29] + [28] * 7


def test_center_view_is_the_middle_of_the_stored_image():
    images = synthetic_food(train=1, val=1, test=1).train.images
    expected = images[:, :, 16:240, 16:240].float() / 255
    assert torch.equal(CenterView(224)(images), expected)
    assert CenterView(160)(images).shape[-2:] == (160, 160)


def test_augmentation_differs_between_images_of_one_batch():
    image = synthetic_food(train=1, val=1, test=1).train.images[:1]
    views = RandomView(48)(image.repeat(6, 1, 1, 1))
    assert views.min() >= 0 and views.max() <= 1
    assert len({round(v.mean().item(), 6) for v in views}) == 6
