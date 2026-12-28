"""Figures. One visual style, and one fixed color per kind of model."""

from __future__ import annotations

import functools
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator, NullLocator
from matplotlib.transforms import Bbox

from .data import CLASSES
from .metrics import accuracy_margin, mean_std

# A palette that stays distinguishable with common color vision deficiencies.
BLUE, ORANGE, TEAL = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])

STYLE = {
    "figure.dpi": 110,
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.titlelocation": "left",
    "axes.labelcolor": MUTED,
    "axes.edgecolor": "#c2c2c2",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "lines.linewidth": 2,
}


def styled(draw: Callable[..., Figure]) -> Callable[..., Figure]:
    """Draw in this module's style and hand back the figure without showing it.

    Closing it takes it out of pyplot's list, so a notebook shows it where a cell ends with
    `figure`, once, and not a second time by itself.
    """

    @functools.wraps(draw)
    def wrapper(*args, **kwargs) -> Figure:
        with plt.rc_context(STYLE):
            figure = draw(*args, **kwargs)
        plt.close(figure)
        return figure

    return wrapper


def save(figure: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"dpi": 200}
    if path.suffix == ".jpg":  # photo grids, which would take megabytes as PNG
        options = {"dpi": 140, "pil_kwargs": {"quality": 88}}
    figure.savefig(path, bbox_inches="tight", facecolor="white", **options)
    return path


# --- main figure ----------------------------------------------------------------------------

FAMILY_COLORS = {"pretrained": BLUE, "scratch": ORANGE, "student": TEAL}
FAMILY_LABELS = {
    "pretrained": "pretrained backbone, new linear head",
    "scratch": "trained from scratch",
    "student": "distilled student",
}


def _megabytes(size: float) -> str:
    digits = 0 if size >= 100 else 1 if size >= 10 else 2
    return f"{size:.{digits}f} MB"


def _marker_area(size_mb: float) -> float:
    # The constant keeps a 0.3 MB file visible next to a 110 MB one.
    return 45 + 10 * size_mb


@styled
def accuracy_vs_latency(benchmarks: list[dict]) -> Figure:
    """Test accuracy against single-thread CPU latency, with marker area for file size.

    Each benchmark needs label, family, latency_ms_median, size_mb, test_accuracy, test_images.
    """
    figure, ax = plt.subplots(figsize=(7.6, 4.7), layout="constrained")
    x = [b["latency_ms_median"] for b in benchmarks]
    y = [100 * b["test_accuracy"] for b in benchmarks]
    margin = [100 * accuracy_margin(b["test_images"], b["test_accuracy"]) for b in benchmarks]
    ax.errorbar(x, y, yerr=margin, fmt="none", ecolor="#a8a8a8", elinewidth=1.2, zorder=2)
    for family, color in FAMILY_COLORS.items():
        members = [i for i, b in enumerate(benchmarks) if b["family"] == family]
        if members:
            area = [_marker_area(benchmarks[i]["size_mb"]) for i in members]
            points = [x[i] for i in members], [y[i] for i in members]
            ax.scatter(*points, s=area, color=color, edgecolor="white", linewidth=1.5, zorder=3)
            ax.scatter([], [], s=70, color=color, label=FAMILY_LABELS[family])
    _latency_axis(ax, x)
    ax.set_ylim(max(0, min(y) - 14), 104)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Accuracy, speed and file size of the exported models", pad=22)
    ax.text(
        0,
        1.025,
        "marker area: file size    vertical bar: 95% interval of the test accuracy",
        transform=ax.transAxes,
        color=MUTED,
        fontsize=9,
    )
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    figure.legend(loc="outside lower center", ncols=3, fontsize=9, handletextpad=0.3)
    _label_points(
        figure,
        ax,
        list(zip(x, y, strict=True)),
        [f"{b['label']}\n{_megabytes(b['size_mb'])}" for b in benchmarks],
        [np.sqrt(_marker_area(b["size_mb"]) / np.pi) for b in benchmarks],
        margin,
    )
    return figure


def _latency_axis(ax, values: list[float]) -> None:
    ax.set_xscale("log")
    # Room on both sides, so that labels fit next to the fastest and the slowest model.
    low, high = min(values) / 3, max(values) * 7
    ax.set_xlim(low, high)
    ticks = [m * 10.0**e for e in range(-2, 5) for m in (1, 2, 5)]
    ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if low <= t <= high]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_xlabel("CPU latency per image, one thread, median (ms, log scale)")


def _label_points(figure, ax, points, labels, radii, error_bars) -> None:
    """Put each label on the first side of its marker where it overlaps nothing."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    pixels = figure.dpi / 72
    taken, bar_lengths = [], []
    for (x, y), radius, bar in zip(points, radii, error_bars, strict=True):
        cx, cy = ax.transData.transform((x, y))
        half_bar = ax.transData.transform((x, y + bar))[1] - cy
        r = radius * pixels
        taken.append(Bbox.from_extents(cx - r, cy - r, cx + r, cy + r))
        taken.append(Bbox.from_extents(cx - 2, cy - half_bar, cx + 2, cy + half_bar))
        bar_lengths.append(half_bar / pixels)
    for point, label, radius, bar in zip(points, labels, radii, bar_lengths, strict=True):
        beside, beyond = radius + 5, max(radius, bar) + 4
        sides = [
            ((beside, 0), "left", "center"),
            ((-beside, 0), "right", "center"),
            ((0, -beyond), "center", "top"),
            ((0, beyond), "center", "bottom"),
        ]
        for offset, horizontal, vertical in sides:
            text = ax.annotate(
                label,
                point,
                xytext=offset,
                textcoords="offset points",
                ha=horizontal,
                va=vertical,
                fontsize=9,
                linespacing=1.25,
                zorder=4,
            )
            box = text.get_window_extent(renderer)
            inside = ax.bbox.x0 <= box.x0 and box.x1 <= ax.bbox.x1 and ax.bbox.y0 <= box.y0
            if inside and not any(box.overlaps(other) for other in taken):
                break
            if (offset, horizontal, vertical) != sides[-1]:
                text.remove()
        taken.append(box)


# --- learning curve -------------------------------------------------------------------------


@styled
def learning_curve(curves: dict[str, dict[int, list[float]]], test_images: int) -> Figure:
    """Test accuracy against labelled images per class. `curves[label][n]` lists the seeds."""
    styles = zip((ORANGE, TEAL, BLUE), ("o", "s", "D"), (-0.7, 0.0, 0.7), strict=True)
    figure, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    sizes = sorted({n for points in curves.values() for n in points})
    for (label, points), (color, marker, offset) in zip(curves.items(), styles, strict=False):
        x = sorted(points)
        stats = [mean_std(points[n]) for n in x]
        means = [100 * mean for mean, _ in stats]
        spread = [100 * (std or 0) for _, std in stats]
        # Shifted sideways by less than one image, so overlapping error bars stay readable.
        ax.errorbar(
            [n + offset for n in x],
            means,
            yerr=spread,
            color=color,
            marker=marker,
            markersize=7,
            markeredgecolor="white",
            elinewidth=1.2,
            capsize=3,
            label=label,
        )
    ax.axhline(100 / len(CLASSES), color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    ax.annotate(
        "guessing, 33.3%",
        (sizes[-1], 100 / len(CLASSES)),
        xytext=(0, 4),
        textcoords="offset points",
        ha="right",
        color=MUTED,
        fontsize=9,
    )
    ax.set_xticks(sizes)
    ax.set_ylim(20, 102)
    ax.set_xlabel("labelled training images per class")
    ax.set_ylabel(f"accuracy on {test_images} test images (%)")
    ax.set_title("What more labels buy each approach (mean ± standard deviation, 3 seeds)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    figure.legend(loc="outside lower center", ncols=3, fontsize=9)
    return figure


# --- training curves and confusion matrices -------------------------------------------------


@styled
def training_curves(runs: dict[str, list[dict]], labels: dict[str, str]) -> Figure:
    """Training and validation loss per experiment, one thin line per seed."""
    figure, axes = plt.subplots(
        1,
        len(runs),
        figsize=(3.0 * len(runs), 3.0),
        layout="constrained",
        squeeze=False,
    )
    for ax, (name, seeds) in zip(axes[0], runs.items(), strict=True):
        for run in seeds:
            history = run["history"]
            style = {"lw": 1.1, "alpha": 0.85, "marker": _marker(history["epoch"])}
            ax.plot(history["epoch"], history["train_loss"], color=BLUE, **style)
            ax.plot(_validated_epochs(run), history["val_loss"], color=ORANGE, **style)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 3)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title(labels.get(name, name))
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    axes[0, 0].set_ylabel("loss (log scale)")
    axes[0, 0].plot([], [], color=BLUE, label="training")
    axes[0, 0].plot([], [], color=ORANGE, label="validation")
    figure.legend(loc="outside lower center", ncols=2, fontsize=9)
    return figure


def _marker(epochs: list[int]) -> str | None:
    # A dry run has a single epoch, and a line through one point is invisible.
    return "o" if len(epochs) < 3 else None


def _validated_epochs(run: dict) -> list[int]:
    every, last = run["config"].get("validate_every", 1), run["epochs_completed"]
    return [e for e in run["history"]["epoch"] if e % every == 0 or e == last]


@styled
def pretraining_curves(history: dict, probe_every: int) -> Figure:
    """The contrastive loss next to the k-NN accuracy that says whether it is worth anything."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(8, 3), layout="constrained")
    epochs = history["epoch"]
    probed = [e for e in epochs if e % probe_every == 0 or e == epochs[-1]]
    left.plot(epochs, history["train_loss"], color=BLUE, marker=_marker(epochs))
    left.set(title="Contrastive loss", xlabel="epoch")
    accuracy = [100 * value for value in history["val_knn_accuracy"]]
    right.plot(probed, accuracy, color=ORANGE, marker="o")
    right.set(title="k-NN accuracy on the validation photos (%)", xlabel="epoch", ylim=(0, 100))
    for ax in (left, right):
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
    return figure


@styled
def confusion_matrices(runs: dict[str, list[dict]], labels: dict[str, str]) -> Figure:
    """Row-normalized confusion matrices, averaged over seeds."""
    figure, axes = plt.subplots(
        1, len(runs), figsize=(2.7 * len(runs), 2.9), layout="constrained", squeeze=False
    )
    for i, (ax, (name, seeds)) in enumerate(zip(axes[0], runs.items(), strict=True)):
        counts = np.array([run["confusion_matrix"] for run in seeds], dtype=float)
        share = 100 * counts.sum(0) / counts.sum(0).sum(1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=100)
        for row in range(len(CLASSES)):
            for column in range(len(CLASSES)):
                value = share[row, column]
                ink = "white" if value > 45 else INK
                ax.text(column, row, f"{value:.0f}", ha="center", va="center", color=ink)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES if i == 0 else [])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(labels.get(name, name))
        ax.set_xlabel("predicted")
    axes[0, 0].set_ylabel("true class (rows sum to 100%)")
    return figure


# --- photos and heatmaps --------------------------------------------------------------------


@styled
def photo_grid(photos: torch.Tensor, titles: list[str], columns: int = 6) -> Figure:
    """Photos (N, 3, H, W) in [0, 1] with a short title each."""
    rows = -(-len(photos) // columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(1.7 * columns, 1.95 * rows), layout="constrained", squeeze=False
    )
    for ax in axes.flat:
        ax.axis("off")
    for ax, photo, title in zip(axes.flat, photos, titles, strict=False):
        ax.imshow(photo.permute(1, 2, 0).cpu().numpy())
        ax.set_title(title, fontsize=9)
    return figure


@styled
def heatmap_grid(photos: torch.Tensor, top_titles: list[str], rows: list[dict]) -> Figure:
    """The photos in the first row, then one row of heatmap overlays per model.

    Each entry of `rows` has a name, heatmaps (N, H, W) in [0, 1] and a title per photo.
    """
    n = len(photos)
    figure, axes = plt.subplots(
        len(rows) + 1,
        n,
        figsize=(1.75 * n, 2.0 * (len(rows) + 1)),
        layout="constrained",
        squeeze=False,
    )
    pictures = photos.permute(0, 2, 3, 1).cpu().numpy()
    for column in range(n):
        axes[0, column].imshow(pictures[column])
        axes[0, column].set_title(top_titles[column], fontsize=9)
        for row, entry in enumerate(rows, start=1):
            heat = entry["heatmaps"][column].cpu().numpy()
            ax = axes[row, column]
            ax.imshow(pictures[column])
            # Cold regions stay transparent, so the photo remains visible under the map.
            overlay = plt.get_cmap("inferno")(heat)
            overlay[..., 3] = 0.75 * heat
            ax.imshow(overlay)
            ax.set_title(entry["titles"][column], fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
    for ax, name in zip(axes[:, 0], ["photo", *(r["name"] for r in rows)], strict=True):
        ax.set_ylabel(name, color=INK, fontsize=10)
    return figure
