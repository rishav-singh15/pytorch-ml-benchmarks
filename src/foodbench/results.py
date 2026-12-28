"""Result files. Every number in the README comes from a JSON written here."""

from __future__ import annotations

import datetime
import json
from collections import defaultdict
from pathlib import Path

import torch

from .env import Context
from .metrics import mean_std

RUN_KEYS = (
    "experiment",
    "seed",
    "epochs_completed",
    "optimizer_steps",
    "val_accuracy",
    "test_accuracy",
    "test_macro_f1",
    "confusion_matrix",
    "params",
    "train_seconds",
    "device",
    "torch_version",
    "config",
)


def run_path(folder: Path, experiment: str, seed: int) -> Path:
    return Path(folder) / f"{experiment}_seed{seed}.json"


def device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"


def write_json(path: Path, payload: dict) -> Path:
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    path.write_text(json.dumps({**payload, "written_at": stamp}, indent=1) + "\n")
    return path


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_run(ctx: Context, run: dict) -> dict:
    """Check a finished run and save it as results/<experiment>_seed<k>.json."""
    run = {"kind": "run", **run, "fast_dev_run": ctx.fast_dev_run}
    found = problems(run)
    if found:
        raise ValueError(f"Refusing to save {run['experiment']}: {'; '.join(found)}")
    write_json(run_path(ctx.results, run["experiment"], run["seed"]), run)
    return run


def finished_run(ctx: Context, config: dict, seed: int) -> dict | None:
    """A saved run with the same settings, so a restarted notebook skips finished work."""
    path = run_path(ctx.results, config["experiment"], seed)
    if ctx.fast_dev_run or not path.exists():
        return None
    run = read_json(path)
    if run["config"] != config:
        print(f"{path.name} was made with different settings, so it runs again.")
        return None
    return run


def problems(run: dict) -> list[str]:
    """Reasons not to trust a run. The report leaves out any run that has one.

    The first version of this project logged "1000 epochs" after training for ten. These checks
    compare what a run says it did with what its settings asked for.
    """
    found = [f"no {key}" for key in RUN_KEYS if key not in run]
    if found:
        return found
    planned, done = run["config"].get("epochs"), run["epochs_completed"]
    if planned is not None:
        early = run.get("stopped_early", False) and 0 < done < planned
        if done != planned and not early:
            found.append(f"{done} epochs completed, {planned} planned")
        steps = run["optimizer_steps"] + run.get("amp_skipped_steps", 0)
        expected = done * run["batches_per_epoch"]
        if steps != expected:
            found.append(f"{steps} optimizer steps, {expected} expected")
    return found


def load_runs(folder: Path) -> tuple[dict[str, list[dict]], list[str]]:
    """Return the trusted runs grouped by experiment, and a note for each rejected file."""
    runs, rejected = defaultdict(list), []
    for path in sorted(Path(folder).glob("*_seed*.json")):
        try:
            run = read_json(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            rejected.append(f"{path.name}: not readable")
            continue
        found = problems(run)
        if run.get("fast_dev_run") and Path(folder).name != "_smoke":
            found.append("made with FAST_DEV_RUN")
        if found:
            rejected.append(f"{path.name}: {'; '.join(found)}")
        else:
            runs[run["experiment"]].append(run)
    return dict(runs), rejected


def load_kind(folder: Path, kind: str) -> dict[str, dict]:
    """Other result files (benchmarks, checks), keyed by their name."""
    found = {}
    for path in sorted(Path(folder).glob("*.json")):
        try:
            payload = read_json(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if payload.get("kind") == kind:
            found[payload["name"]] = payload
    return found


def summarize(runs: list[dict], key: str = "test_accuracy") -> dict:
    values = [run[key] for run in runs]
    mean, std = mean_std(values)
    return {"mean": mean, "std": std, "n": len(values)}
