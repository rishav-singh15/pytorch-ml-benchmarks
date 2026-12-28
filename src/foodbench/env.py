"""What a notebook needs before it can start: paths, device and missing packages."""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import SEEDS, load_config


class MissingOutput(RuntimeError):
    """An earlier notebook has to run first."""


@dataclass(frozen=True)
class Context:
    """Where things live for this session.

    `cache` survives a Colab disconnect (it is on Google Drive); `local` is the session's fast
    disk. A FAST_DEV_RUN writes to separate `_smoke` folders, so it can never be mistaken for a
    real result.
    """

    project: Path
    cache: Path
    local: Path
    device: torch.device
    fast_dev_run: bool
    offline: bool

    def _output(self, base: Path) -> Path:
        path = base / "_smoke" if self.fast_dev_run else base
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def seeds(self) -> tuple[int, ...]:
        return SEEDS[:2] if self.fast_dev_run else SEEDS

    @property
    def results(self) -> Path:
        return self._output(self.project / "results")

    @property
    def assets(self) -> Path:
        path = self.results / "assets" if self.fast_dev_run else self.project / "assets"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def checkpoints(self) -> Path:
        return self._output(self.cache / "checkpoints")

    @property
    def exports(self) -> Path:
        return self._output(self.cache / "exports")

    @property
    def data(self) -> Path:
        path = self.cache / "data"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def config(self, name: str, **overrides) -> dict:
        return load_config(self.project / "configs", name, self.fast_dev_run, **overrides)

    def weights_path(self, experiment: str, seed: int) -> Path:
        return self.checkpoints / experiment / f"seed{seed}.pt"

    def require(self, path: Path, notebook: str) -> Path:
        """Return `path`, or say which notebook writes it."""
        if not path.exists():
            mode = "True" if self.fast_dev_run else "False"
            raise MissingOutput(
                f"{path.name} is missing. Run notebooks/{notebook}.ipynb first, "
                f"with FAST_DEV_RUN = {mode}.\n(looked in {path.parent})"
            )
        return path


def setup(project: str | Path, fast_dev_run: bool = False, packages: tuple[str, ...] = ()):
    """Install what is missing, pick a device, print the environment and return a Context.

    Setting FOODBENCH_OFFLINE=1 replaces downloads with synthetic images and randomly initialised
    backbones. It exists for CI and machines without internet, and only works in a FAST_DEV_RUN.
    """
    project = Path(project).resolve()
    on_colab = "google.colab" in sys.modules
    offline = os.environ.get("FOODBENCH_OFFLINE", "0") == "1"
    if offline and not fast_dev_run:
        raise RuntimeError(
            "FOODBENCH_OFFLINE uses synthetic images and random weights, so its numbers mean "
            "nothing. Set FAST_DEV_RUN = True or unset the variable."
        )

    if not offline:
        _install_missing(packages)

    # On Colab the cache goes next to the project folder. Inside it, more than a gigabyte of
    # arrays and checkpoints would come along every time the folder is downloaded.
    default_cache = project.parent / "foodbench-cache" if on_colab else project / ".cache"
    cache = Path(os.environ.get("FOODBENCH_CACHE", default_cache))
    local = Path("/content/foodbench") if on_colab else cache / "local"
    for folder in (cache, local):
        folder.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = Context(project, cache, local, device, fast_dev_run, offline)
    _describe(ctx)
    return ctx


def _install_missing(packages: tuple[str, ...]) -> None:
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if missing:
        print("Installing", ", ".join(missing))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()


def _describe(ctx: Context) -> None:
    if ctx.device.type == "cuda":
        properties = torch.cuda.get_device_properties(0)
        gpu = f"{properties.name}, {properties.total_memory / 1e9:.1f} GB"
    else:
        gpu = "none"
    print(f"GPU:      {gpu}")
    print(f"Versions: torch {torch.__version__}, Python {platform.python_version()}")
    print(f"Project:  {ctx.project}")
    print(f"Cache:    {ctx.cache} ({_free_gb(ctx.cache):.0f} GB free)")
    print(f"Local:    {ctx.local} ({_free_gb(ctx.local):.0f} GB free)")
    if ctx.fast_dev_run:
        print("Mode:     FAST_DEV_RUN. Tiny data, one epoch, output in results/_smoke/.")
    elif ctx.device.type == "cpu":
        print("Warning:  no GPU. In Colab choose Runtime > Change runtime type > T4 GPU.")


def _free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9
