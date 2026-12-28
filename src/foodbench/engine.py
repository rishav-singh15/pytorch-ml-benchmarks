"""The one training loop in this repository, with evaluation and checkpointing.

Every trained model goes through `fit`. It counts the optimizer steps it takes and refuses an
optimizer that belongs to another model, because the first version of this project went wrong in
exactly those two places.
"""

from __future__ import annotations

import copy
import math
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import results
from .data import (
    CenterView,
    FoodData,
    ImageSet,
    RandomView,
    View,
    n_batches,
    shuffled_batches,
)
from .env import Context
from .metrics import score
from .models import count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Repeatable convolutions. A few GPU operations stay nondeterministic, so two runs of the same
    # seed agree closely but not bit for bit.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --- what is being trained ------------------------------------------------------------------


class Task(Protocol):
    """Batches, loss and validation. `fit` handles everything else.

    A task that goes through `run_experiment` also needs an `eval_view` for the final test.
    """

    batches_per_epoch: int

    def batches(self, generator: torch.Generator) -> Iterator: ...

    def loss(self, model: nn.Module, batch) -> torch.Tensor: ...

    def validate(self, model: nn.Module) -> dict: ...


class SupervisedTask:
    """Cross-entropy on labelled images, or on precomputed features when no view is given."""

    def __init__(
        self,
        train: ImageSet,
        val: ImageSet,
        batch_size: int,
        train_view: View | None = None,
        eval_view: View | None = None,
    ):
        self.train, self.val, self.batch_size = train, val, batch_size
        self.train_view = train_view or (lambda x: x)
        self.eval_view = eval_view or (lambda x: x)
        self.batches_per_epoch = n_batches(len(train), batch_size)

    def batches(self, generator: torch.Generator) -> Iterator:
        for index in shuffled_batches(len(self.train), self.batch_size, generator):
            yield self.train_view(self.train.images[index]), self.train.labels[index]

    def loss(self, model: nn.Module, batch) -> torch.Tensor:
        inputs, labels = batch
        return F.cross_entropy(model(inputs), labels)

    def validate(self, model: nn.Module) -> dict:
        return evaluate(model, self.val, self.eval_view)


# --- evaluation -----------------------------------------------------------------------------


@torch.inference_mode()
def predict(
    model: nn.Module, images: torch.Tensor, view: View | None = None, batch_size: int = 64
) -> torch.Tensor:
    """Logits for all images, in eval mode and full precision."""
    model.eval()
    view = view or (lambda x: x)
    device = next(model.parameters()).device
    chunks = [model(view(batch.to(device))).float().cpu() for batch in images.split(batch_size)]
    return torch.cat(chunks)


def evaluate(model: nn.Module, split: ImageSet, view: View | None = None) -> dict:
    return score(predict(model, split.images, view), split.labels)


# --- optimizer and schedule -----------------------------------------------------------------


def make_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """AdamW. `backbone_lr_factor` slows down everything except the classification head."""
    lr, factor = config["lr"], config.get("backbone_lr_factor", 1.0)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if factor == 1.0:
        groups = [{"params": trainable, "lr": lr}]
    else:
        head = {id(p) for p in model.head_parameters()}
        groups = [
            {"params": [p for p in trainable if id(p) in head], "lr": lr},
            {"params": [p for p in trainable if id(p) not in head], "lr": lr * factor},
        ]
    return torch.optim.AdamW(groups, weight_decay=config["weight_decay"])


def check_optimizer(model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """Raise unless the optimizer holds exactly this model's trainable parameters.

    If a model is re-created after its optimizer, training still runs and prints a loss, but the
    steps go to the old copy and the new model never changes.
    """
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if trainable != held:
        raise RuntimeError(
            f"The optimizer does not match the model: {len(trainable - held)} trainable tensors "
            f"are missing from it and {len(held - trainable)} belong to something else."
        )


def make_scheduler(optimizer: torch.optim.Optimizer, config: dict, steps_per_epoch: int):
    """A per-step schedule: constant or cosine, with an optional linear warmup."""
    total = config["epochs"] * steps_per_epoch
    warmup = config.get("warmup_epochs", 0) * steps_per_epoch

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if config.get("schedule", "constant") == "constant":
            return 1.0
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


# --- checkpoints ----------------------------------------------------------------------------


class Checkpoints:
    """Two files written in turn, so a disconnect during a write cannot spoil both."""

    def __init__(self, folder: Path | None):
        self.slots = [folder / f"last_{i}.pt" for i in range(2)] if folder else []
        self.turn = 0
        if folder:
            folder.mkdir(parents=True, exist_ok=True)

    def save(self, state: dict) -> None:
        if self.slots:
            torch.save(state, self.slots[self.turn])
            self.turn = 1 - self.turn

    def load(self, config: dict) -> dict | None:
        """The newest readable checkpoint that was made with the same settings."""
        newest = None
        for i, path in enumerate(self.slots):
            if not path.exists():
                continue
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
            except Exception:
                print(f"{path.name} is damaged, probably by a disconnect. Skipping it.")
                continue
            if state["config"] == config and (newest is None or state["epoch"] > newest["epoch"]):
                newest, self.turn = state, 1 - i
        return newest

    def clear(self) -> None:
        for path in self.slots:
            if path.exists():
                # Google Drive moves deleted files to the bin, where they still use up the quota.
                # Emptying the file first keeps the bin small.
                path.write_bytes(b"")
                path.unlink()


# --- the loop -------------------------------------------------------------------------------


@dataclass
class FitResult:
    epochs_completed: int = 0
    batches_per_epoch: int = 0
    optimizer_steps: int = 0
    amp_skipped_steps: int = 0  # mixed precision skips a step when its gradients overflow
    stopped_early: bool = False
    best_epoch: int | None = None
    train_seconds: float = 0.0
    history: dict[str, list] = field(default_factory=dict)


def fit(
    model: nn.Module,
    task: Task,
    config: dict,
    *,
    seed: int,
    device: torch.device,
    checkpoint_folder: Path | None = None,
    optimizer_factory: Callable = make_optimizer,
) -> FitResult:
    """Train every epoch, keep the weights with the lowest validation loss, and resume if cut off.

    Settings read from `config`: epochs, lr, weight_decay, and optionally schedule, warmup_epochs,
    backbone_lr_factor, patience, validate_every and checkpoint_every. A task whose `validate`
    returns no loss (self-supervised pretraining) keeps its final weights instead.
    """
    epochs = config["epochs"]
    validate_every = config.get("validate_every", 1)
    patience = config.get("patience")
    use_amp = device.type == "cuda"

    optimizer = optimizer_factory(model, config)
    check_optimizer(model, optimizer)
    scheduler = make_scheduler(optimizer, config, task.batches_per_epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    shuffle = torch.Generator().manual_seed(seed)

    result = FitResult(batches_per_epoch=task.batches_per_epoch)
    best = {"loss": math.inf, "weights": None}
    checkpoints = Checkpoints(checkpoint_folder)

    saved = checkpoints.load(config)
    if saved:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        shuffle.set_state(saved["shuffle_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if use_amp and saved["cuda_rng"] is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        best = saved["best"]
        result = FitResult(**saved["result"])
        print(f"  resuming after epoch {result.epochs_completed}")

    for epoch in range(result.epochs_completed + 1, epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_sum = torch.zeros((), device=device)
        for batch in task.batches(shuffle):
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = task.loss(model, batch)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < scale:
                result.amp_skipped_steps += 1
            else:
                result.optimizer_steps += 1
                scheduler.step()
            loss_sum += loss.detach()

        train_loss = loss_sum.item() / task.batches_per_epoch
        if not math.isfinite(train_loss):
            raise RuntimeError(f"The training loss became {train_loss} in epoch {epoch}.")
        result.epochs_completed = epoch
        record = {"epoch": epoch, "train_loss": round(train_loss, 5)}

        if epoch % validate_every == 0 or epoch == epochs:
            validation = task.validate(model)
            record |= {f"val_{k}": round(v, 5) for k, v in validation.items() if _is_number(v)}
            if validation.get("loss", math.inf) < best["loss"]:
                best = {"loss": validation["loss"], "weights": _cpu_copy(model)}
                result.best_epoch = epoch

        for key, value in record.items():
            result.history.setdefault(key, []).append(value)
        seconds = time.perf_counter() - started
        result.train_seconds += seconds
        _report_progress(record, result.train_seconds, seconds, epochs)

        waited = epoch - (result.best_epoch or epoch)
        if patience and waited >= patience and epoch < epochs:
            print(f"  stopped early: no better validation loss for {patience} epochs")
            result.stopped_early = True
            break
        if epoch < epochs and epoch % config.get("checkpoint_every", epochs) == 0:
            checkpoints.save(
                {
                    "config": config,
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "shuffle_rng": shuffle.get_state(),
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state() if use_amp else None,
                    "best": best,
                    "result": copy.deepcopy(vars(result)),
                }
            )

    if best["weights"] is not None:
        model.load_state_dict(best["weights"])
    checkpoints.clear()
    model.eval()
    return result


def _is_number(value) -> bool:
    return isinstance(value, (int, float))


def _cpu_copy(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def _report_progress(record: dict, elapsed: float, seconds: float, epochs: int) -> None:
    """Print about ten lines per run, and a time projection early on."""
    epoch = record["epoch"]
    if epoch == 2 < epochs:
        # The first epoch includes one-off start-up work, so the second gives a better estimate.
        total = elapsed + seconds * (epochs - epoch)
        print(f"  {seconds:.1f} s per epoch, about {_minutes(total)} for the whole run")
    if epoch == epochs or epoch % max(1, epochs // 10) == 0:
        numbers = "  ".join(f"{k} {v:.3f}" for k, v in record.items() if k != "epoch")
        print(f"  epoch {epoch:>4}/{epochs}  {numbers}")


def _minutes(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


# --- experiments ----------------------------------------------------------------------------


def make_views(config: dict) -> tuple[View, View]:
    """The training and evaluation views an experiment's settings ask for."""
    size = config["image_size"]
    evaluation = CenterView(size)
    if config["augment"]:
        return RandomView(size, config["crop_scale"], config["color_jitter"]), evaluation
    return evaluation, evaluation


def run_experiment(
    ctx: Context,
    config: dict,
    seed: int,
    data: FoodData,
    build_model: Callable[[], nn.Module],
    make_task: Callable[[FoodData, dict], Task] | None = None,
    fixed_params: int = 0,
) -> dict:
    """Train one experiment with one seed, test it once and save the result file.

    The test split is read in exactly one place, after `fit` has already picked the epoch on the
    validation split. `fixed_params` counts a frozen network that produced the inputs beforehand,
    so the reported size covers everything needed for a prediction.
    """
    name = config["experiment"]
    weights_path = ctx.weights_path(name, seed)
    done = results.finished_run(ctx, config, seed)
    if done and config.get("save_weights") and not weights_path.exists():
        print(f"{name}, seed {seed}: the result is here but its weights are not, so it runs again")
    elif done:
        print(f"{name}, seed {seed}: already finished, test accuracy {done['test_accuracy']:.1%}")
        return done

    print(f"{name}, seed {seed}")
    seed_everything(seed)
    model = build_model().to(ctx.device)
    if make_task is not None:
        task = make_task(data, config)
    else:
        task = SupervisedTask(data.train, data.val, config["batch_size"], *make_views(config))

    fitted = fit(
        model,
        task,
        config,
        seed=seed,
        device=ctx.device,
        checkpoint_folder=ctx.checkpoints / name / f"seed{seed}",
    )
    validation = evaluate(model, data.val, task.eval_view)
    test = evaluate(model, data.test, task.eval_view)
    params = count_parameters(model) + fixed_params
    run = {
        "experiment": name,
        "seed": seed,
        "epochs_completed": fitted.epochs_completed,
        "batches_per_epoch": fitted.batches_per_epoch,
        "optimizer_steps": fitted.optimizer_steps,
        "amp_skipped_steps": fitted.amp_skipped_steps,
        "stopped_early": fitted.stopped_early,
        "best_epoch": fitted.best_epoch,
        "train_images": len(data.train),
        "val_accuracy": validation["accuracy"],
        "val_loss": validation["loss"],
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "confusion_matrix": test["confusion_matrix"],
        "params": params,
        "size_mb": round(params * 4 / 1e6, 2),
        "train_seconds": round(fitted.train_seconds, 1),
        "device": results.device_name(ctx.device),
        "torch_version": torch.__version__,
        "config": config,
        "history": fitted.history,
    }
    if config.get("save_weights"):
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(_cpu_copy(model), weights_path)
    results.write_run(ctx, run)
    print(f"  test accuracy {test['accuracy']:.1%}, macro F1 {test['macro_f1']:.3f}")
    return run


def load_weights(model: nn.Module, path: Path) -> nn.Module:
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def overfits_one_batch(
    build_model: Callable[[], nn.Module],
    images: torch.Tensor,
    labels: torch.Tensor,
    view: View,
    device: torch.device,
    max_steps: int = 200,
) -> tuple[bool, int, float]:
    """Try to memorize one batch: a model that cannot do this has a bug, not a data problem.

    Returns whether it succeeded, the steps it took and the final loss in eval mode.
    """
    seed_everything(0)
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    check_optimizer(model, optimizer)
    inputs, labels = view(images.to(device)), labels.to(device)
    for step in range(1, max_steps + 1):
        model.train()
        loss = F.cross_entropy(model(inputs), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 10 == 0 or step == max_steps:
            model.eval()
            with torch.inference_mode():
                logits = model(inputs)
            fitted = bool((logits.argmax(1) == labels).all())
            final_loss = F.cross_entropy(logits, labels).item()
            if fitted and final_loss < 0.1:
                return True, step, final_loss
    return False, max_steps, final_loss
