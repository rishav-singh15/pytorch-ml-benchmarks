import math

import pytest
import torch

from foodbench import engine, results
from foodbench.metrics import accuracy, accuracy_margin, confusion_matrix, macro_f1, mean_std
from foodbench.models import AdvancedFoodCNN, Classifier, TinyFoodCNN

CPU = torch.device("cpu")


def student():
    return Classifier(TinyFoodCNN())


def make_task(food, config):
    return engine.SupervisedTask(
        food.train, food.val, config["batch_size"], *engine.make_views(config)
    )


def test_steps_equal_epochs_times_batches(food, config, ctx):
    """The first version skipped 99 of every 100 epochs. This test would have caught it."""
    run = engine.run_experiment(ctx, {**config, "epochs": 3}, 0, food, student)
    assert run["epochs_completed"] == 3
    assert run["batches_per_epoch"] == math.ceil(33 / 8)
    assert run["optimizer_steps"] == 3 * 5
    assert len(run["history"]["train_loss"]) == 3
    assert results.problems(run) == []


def test_training_changes_the_weights(food, config):
    engine.seed_everything(0)
    model = student()
    before = [p.detach().clone() for p in model.parameters()]
    engine.fit(model, make_task(food, config), config, seed=0, device=CPU)
    assert all(not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))


def test_an_optimizer_for_another_copy_is_refused(food, config):
    """Re-creating a model after its optimizer was the other bug in the first version."""
    stale = engine.make_optimizer(student(), config)
    with pytest.raises(RuntimeError, match="does not match the model"):
        engine.fit(
            student(),
            make_task(food, config),
            config,
            seed=0,
            device=CPU,
            optimizer_factory=lambda model, config: stale,
        )


def test_accuracy_with_an_uneven_last_batch():
    """75 images in batches of 32, 32 and 11: the case where averaging batches goes wrong."""
    labels = torch.tensor([0] * 25 + [1] * 19 + [2] * 31)
    logits = torch.zeros(75, 3)
    logits[:, 1] = 1.0  # always predicts steak

    class Constant(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.unused = torch.nn.Parameter(torch.zeros(1))

        def forward(self, rows):
            return logits[rows[:, 0].long()]

    predicted = engine.predict(Constant(), torch.arange(75.0)[:, None], batch_size=32)
    matrix = confusion_matrix(labels, predicted.argmax(1))
    assert accuracy(matrix) == pytest.approx(19 / 75)

    averaged = sum(
        (p.argmax(1) == y).float().mean().item()
        for p, y in zip(predicted.split(32), labels.split(32), strict=True)
    )
    assert averaged / 3 == pytest.approx(0.1979, abs=1e-4)  # what the old notebook reported


def test_macro_f1_against_a_worked_example():
    # Class F1 scores: 2*2/(3+3), 2*1/(2+2) and 2*1/(1+1).
    matrix = [[2, 1, 0], [1, 1, 0], [0, 0, 1]]
    assert macro_f1(matrix) == pytest.approx((4 / 6 + 2 / 4 + 2 / 2) / 3)
    assert macro_f1([[3, 0, 0], [3, 0, 0], [3, 0, 0]]) == pytest.approx((6 / 12) / 3)


def test_spread_is_the_sample_standard_deviation():
    assert mean_std([0.8, 0.9, 1.0]) == (pytest.approx(0.9), pytest.approx(0.1))
    assert mean_std([0.8]) == (0.8, None)
    assert accuracy_margin(750) == pytest.approx(0.0358, abs=1e-4)


def test_overflowing_steps_are_counted_separately(food, config, monkeypatch):
    """Mixed precision skips a step whose gradients overflow, which must not count as an update.

    On a GPU this happens in the first few steps of many runs. PyTorch's CPU scaler follows the
    same rules, so the bookkeeping can be checked without a GPU.
    """
    scaler = torch.amp.GradScaler
    monkeypatch.setattr(torch.amp, "GradScaler", lambda device, enabled: scaler("cpu"))
    task = make_task(food, config)
    normal_loss, calls = task.loss, []

    def huge_once(model, batch):
        calls.append(1)
        return normal_loss(model, batch) * (1e35 if len(calls) == 2 else 1)

    task.loss = huge_once
    result = engine.fit(student(), task, config, seed=0, device=CPU)
    assert (result.optimizer_steps, result.amp_skipped_steps) == (9, 1)


def test_an_interrupted_run_ends_like_an_uninterrupted_one(food, config, tmp_path):
    config = {**config, "epochs": 3, "checkpoint_every": 1}

    def train(folder, stop_during_epoch=None):
        engine.seed_everything(0)
        model, task = student(), make_task(food, config)
        if stop_during_epoch:
            batches, started = task.batches, []

            def cut_off(generator):
                started.append(1)
                if len(started) == stop_during_epoch:
                    raise KeyboardInterrupt
                yield from batches(generator)

            task.batches = cut_off
        result = engine.fit(model, task, config, seed=0, device=CPU, checkpoint_folder=folder)
        return model.state_dict(), result

    expected, _ = train(tmp_path / "a")
    with pytest.raises(KeyboardInterrupt):
        train(tmp_path / "b", stop_during_epoch=3)
    # A damaged newest file, as a disconnect would leave it, costs one epoch and not the run.
    newest = max((tmp_path / "b").glob("last_*.pt"), key=lambda p: p.stat().st_mtime_ns)
    newest.write_bytes(newest.read_bytes()[:1000])
    resumed, result = train(tmp_path / "b")

    assert result.optimizer_steps == 3 * 5
    assert all(torch.equal(expected[k], resumed[k]) for k in expected)
    assert not list((tmp_path / "b").iterdir())


def test_early_stopping_is_recorded(food, config, ctx):
    config = {**config, "epochs": 30, "lr": 0.0, "patience": 2}
    run = engine.run_experiment(ctx, config, 0, food, student)
    assert run["stopped_early"] and run["epochs_completed"] < 30
    assert results.problems(run) == []


def test_finished_runs_are_skipped_unless_the_settings_change(food, config, ctx, capsys):
    engine.run_experiment(ctx, config, 0, food, student)
    capsys.readouterr()
    engine.run_experiment(ctx, config, 0, food, student)
    assert "already finished" in capsys.readouterr().out
    engine.run_experiment(ctx, {**config, "lr": 0.002}, 0, food, student)
    assert "different settings" in capsys.readouterr().out


def test_a_finished_run_without_its_weights_is_repeated(food, config, ctx, capsys):
    """Otherwise a later notebook would ask for weights that this one refuses to make."""
    config = {**config, "save_weights": True}
    engine.run_experiment(ctx, config, 0, food, student)
    ctx.weights_path("example", 0).unlink()
    capsys.readouterr()
    engine.run_experiment(ctx, config, 0, food, student)
    assert "weights are not" in capsys.readouterr().out
    assert ctx.weights_path("example", 0).exists()


def test_backbone_learning_rate_factor(config):
    model = Classifier(AdvancedFoodCNN())
    optimizer = engine.make_optimizer(model, {**config, "backbone_lr_factor": 0.1})
    engine.check_optimizer(model, optimizer)
    head, backbone = optimizer.param_groups
    assert (head["lr"], backbone["lr"]) == (0.001, pytest.approx(0.0001))
    assert len(head["params"]) == 2


def test_the_scratch_resnet_can_memorize_a_batch(food):
    fitted, _, _ = engine.overfits_one_batch(
        lambda: Classifier(AdvancedFoodCNN()),
        food.train.images[::2][:16],
        food.train.labels[::2][:16],
        engine.CenterView(48),
        CPU,
    )
    assert fitted
