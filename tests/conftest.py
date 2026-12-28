"""Shared fixtures. Everything runs on a CPU with synthetic images and random weights."""

import pytest
import torch

from foodbench.data import synthetic_food
from foodbench.env import Context

# With batches this small, coordinating threads costs more than it saves, and on a busy machine
# the suite would slow down many times over.
torch.set_num_threads(1)


@pytest.fixture(scope="session")
def food():
    """33 training images, so that the number of images never divides evenly into batches."""
    return synthetic_food(train=11, val=4, test=5, pool=40, with_pool=True)


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "project" / "configs").mkdir(parents=True)
    return Context(
        project=tmp_path / "project",
        cache=tmp_path / "cache",
        local=tmp_path / "local",
        device=torch.device("cpu"),
        fast_dev_run=False,
        offline=True,
    )


@pytest.fixture
def config():
    """A complete set of training settings that runs in a second or two."""
    return {
        "experiment": "example",
        "epochs": 2,
        "batch_size": 8,
        "image_size": 32,
        "augment": True,
        "crop_scale": [0.5, 1.0],
        "color_jitter": 0.2,
        "lr": 0.001,
        "weight_decay": 0.01,
        "schedule": "cosine",
    }
