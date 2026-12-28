"""Experiment settings. One YAML file per experiment in configs/."""

from __future__ import annotations

from pathlib import Path

import yaml

SEEDS = (0, 1, 2)


def load_config(folder: Path, name: str, fast_dev_run: bool = False, **overrides) -> dict:
    """Read configs/<name>.yaml.

    Each file has a `fast_dev` block with the values that make the experiment finish in seconds.
    An override that is not already a key in the file raises, so a typo cannot pass unnoticed.
    """
    path = Path(folder) / f"{name}.yaml"
    config = yaml.safe_load(path.read_text())
    fast_dev = config.pop("fast_dev", {})
    changes = {**(fast_dev if fast_dev_run else {}), **overrides}
    unknown = set(changes) - set(config)
    if unknown:
        raise KeyError(f"{path.name} has no setting called {', '.join(sorted(unknown))}")
    config.update(changes)
    if config["experiment"] != name and "experiment" not in overrides:
        raise ValueError(f"{path.name} says experiment: {config['experiment']}")
    return config
