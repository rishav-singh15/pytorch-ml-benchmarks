import math

import pytest
import torch

from foodbench import engine
from foodbench.simclr import ContrastiveTask, SimCLR, epochs_within, nt_xent, seconds_per_epoch

CPU = torch.device("cpu")


def slow_nt_xent(z1, z2, temperature):
    """The definition from the SimCLR paper, one pair and one similarity at a time."""
    views = [v / v.norm() for v in torch.cat([z1, z2])]
    n = len(z1)
    total = 0.0
    for i in range(2 * n):
        partner = i + n if i < n else i - n
        others = [k for k in range(2 * n) if k != i]
        positive = math.exp(float(views[i] @ views[partner]) / temperature)
        everything = sum(math.exp(float(views[i] @ views[k]) / temperature) for k in others)
        total -= math.log(positive / everything)
    return total / (2 * n)


@pytest.mark.parametrize("temperature", [0.1, 0.2, 1.0])
def test_nt_xent_matches_the_definition(temperature):
    torch.manual_seed(0)
    z1, z2 = torch.randn(6, 16), torch.randn(6, 16)
    expected = slow_nt_xent(z1.double(), z2.double(), temperature)
    assert nt_xent(z1, z2, temperature).item() == pytest.approx(expected, abs=1e-4)


def test_nt_xent_is_lower_for_matching_pairs():
    torch.manual_seed(0)
    z = torch.randn(32, 64)
    matching = nt_xent(z, z + 0.05 * torch.randn(32, 64), 0.2)
    unrelated = nt_xent(z, torch.randn(32, 64), 0.2)
    assert matching < 0.5 * unrelated


def test_nt_xent_is_finite_in_half_precision():
    """exp(1 / 0.01) does not fit in 16 bits, so the loss has to be computed in 32."""
    z = torch.randn(8, 32).half().requires_grad_(True)
    loss = nt_xent(z, z.detach(), 0.01)
    loss.backward()
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()


@pytest.fixture
def settings():
    return {
        "experiment": "simclr_pretrain",
        "epochs": 2,
        "batch_size": 16,
        "image_size": 32,
        "crop_scale": [0.2, 1.0],
        "jitter_strength": 0.5,
        "blur_probability": 0.5,
        "temperature": 0.2,
        "lr": 0.001,
        "weight_decay": 0.0001,
        "validate_every": 1,
        "probe_size": 32,
    }


def test_pretraining_uses_the_shared_loop(food, settings):
    task = ContrastiveTask(food, settings, CPU)
    result = engine.fit(SimCLR(), task, settings, seed=0, device=CPU)
    assert task.batches_per_epoch == 40 // 16
    assert result.optimizer_steps == 2 * 2
    assert result.best_epoch is None  # no validation loss, so the final weights are kept
    assert len(result.history["val_knn_accuracy"]) == 2


def test_the_two_views_of_an_image_differ(food, settings):
    task = ContrastiveTask(food, settings, CPU)
    batch = next(task.batches(torch.Generator().manual_seed(0)))
    first, second = batch.chunk(2)
    assert not torch.allclose(first, second)


def test_epochs_are_cut_to_the_time_budget(food, settings):
    assert epochs_within(60, planned=100, hours=3) == 100
    assert epochs_within(216, planned=100, hours=3) == 50
    assert epochs_within(1e6, planned=100, hours=3) == 1
    assert seconds_per_epoch(SimCLR(), ContrastiveTask(food, settings, CPU), settings) > 0
