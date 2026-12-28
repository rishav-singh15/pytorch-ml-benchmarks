"""Tables, comparisons and README text, built only from the files in results/.

Anything without a trusted result file reads "pending run". Nothing here estimates a number.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import SEEDS
from .metrics import accuracy_margin
from .replay import OLD_EPOCHS, OLD_RUNS, correct_images
from .results import load_kind, load_runs, summarize

PENDING = "pending run"


@dataclass(frozen=True)
class Experiment:
    name: str
    label: str
    group: str
    seeds: int = len(SEEDS)  # k-NN has no randomness, so one run is all there is


SCRATCH = "Trained from scratch"
SIMCLR = "Scratch ResNet, pretrained on unlabelled photos"
PRETRAINED = "Pretrained elsewhere, backbone frozen"
STUDENT = "Small student network"

EXPERIMENTS = (
    Experiment("food0_plain", "Food0, no augmentation", SCRATCH),
    Experiment("food0_aug", "Food0, augmentation", SCRATCH),
    Experiment("resnet_scratch", "Scratch ResNet", SCRATCH),
    Experiment("simclr_linear", "SimCLR, frozen, linear head", SIMCLR),
    Experiment("simclr_finetune", "SimCLR, fine-tuned", SIMCLR),
    Experiment("effnet_frozen", "EfficientNet-B0, augmented photos", PRETRAINED),
    Experiment("effnet_knn", "EfficientNet-B0 features, k-NN", PRETRAINED, seeds=1),
    Experiment("effnet_linear", "EfficientNet-B0 features, linear head", PRETRAINED),
    Experiment("dinov3_knn", "DINOv3 features, k-NN", PRETRAINED, seeds=1),
    Experiment("dinov3_linear", "DINOv3 features, linear head", PRETRAINED),
    Experiment("student_ce", "Student, labels only", STUDENT),
    Experiment("student_kd", "Student, distilled", STUDENT),
    Experiment("student_kd_unlabelled", "Student, distilled, plus unlabelled photos", STUDENT),
)
LABELS = {e.name: e.label for e in EXPERIMENTS}


@dataclass(frozen=True)
class Export:
    name: str
    label: str
    family: str  # decides the color in the main figure


EXPORTS = (
    Export("dinov3_teacher", "DINOv3 ConvNeXt-Tiny", "pretrained"),
    Export("effnet_teacher", "EfficientNet-B0", "pretrained"),
    Export("resnet", "Scratch ResNet", "scratch"),
    Export("student_fp32", "Student, FP32", "student"),
    Export("student_int8", "Student, INT8", "student"),
)


# --- formatting -----------------------------------------------------------------------------


def percent(summary: dict | None, seeds: int = len(SEEDS)) -> str:
    """Mean ± standard deviation in percent, or "pending run". Mentions seeds still missing."""
    if summary is None:
        return PENDING
    text = f"{100 * summary['mean']:.1f}%"
    if summary["std"] is not None:
        text += f" ± {100 * summary['std']:.1f}"
    if summary["n"] < seeds:
        text += f" ({summary['n']} of {seeds} seeds)"
    return text


def millions(count: int) -> str:
    return f"{count / 1e6:.1f}M" if count >= 1e6 else f"{count / 1e3:.0f}k"


def milliseconds(value: float) -> str:
    return f"{value:.2f}" if value < 10 else f"{value:.1f}"


def markdown_table(header: list[str], rows: list[list[str]], align: str) -> str:
    """`align` has one letter per column: l or r."""
    rule = [":---" if a == "l" else "---:" for a in align]
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, rule, *rows])


# --- tables ---------------------------------------------------------------------------------


def results_table(runs: dict[str, list[dict]]) -> str:
    rows = []
    group = None
    for experiment in EXPERIMENTS:
        if experiment.group != group:
            group = experiment.group
            rows.append([f"**{group}**", "", "", ""])
        found = runs.get(experiment.name)
        if found:
            f1 = summarize(found, "test_macro_f1")["mean"]
            cells = [
                percent(summarize(found), experiment.seeds),
                f"{f1:.3f}",
                millions(found[0]["params"]),
            ]
        else:
            cells = [PENDING] * 3
        rows.append([experiment.label, *cells])
    return markdown_table(["Model", "Test accuracy", "Macro F1", "Parameters"], rows, "lrrr")


def export_points(benchmarks: dict[str, dict]) -> list[dict]:
    """The timed models in table order, with the label and family the main figure needs."""
    return [
        {**benchmarks[e.name], "label": e.label, "family": e.family}
        for e in EXPORTS
        if e.name in benchmarks
    ]


def export_table(benchmarks: dict[str, dict]) -> str:
    rows = []
    for export in EXPORTS:
        b = benchmarks.get(export.name)
        if b:
            median, p95 = milliseconds(b["latency_ms_median"]), milliseconds(b["latency_ms_p95"])
            speed = f"{median} ms ({p95})"
            cells = [f"{b['size_mb']:.2f} MB", speed, f"{100 * b['test_accuracy']:.1f}%"]
        else:
            cells = [PENDING] * 3
        rows.append([export.label, *cells])
    header = ["Exported model", "File size", "CPU latency, median (p95)", "Test accuracy"]
    return markdown_table(header, rows, "lrrr")


def before_after_table(runs: dict[str, list[dict]]) -> str:
    """The first version's figures next to what replaced them."""
    rows = []
    for old in OLD_RUNS:
        found = runs.get(old.successor)
        right = correct_images(old.reported)
        rows.append(
            [
                old.label,
                f"{old.reported:.1f}%",
                f"{right}/75 = {100 * right / 75:.1f}%",
                f"{old.claimed_epochs:,}",
                str(OLD_EPOCHS),
                "yes" if old.weights_updated else "no",
                percent(summarize(found)) if found else PENDING,
            ]
        )
    header = [
        "First version",
        "Reported accuracy",
        "Counted per image",
        "Epochs claimed",
        "Epochs run",
        "Weights updated",
        "Corrected run",
    ]
    return markdown_table(header, rows, "lrrrrlr")


def replay_table(checks: dict[str, dict]) -> str:
    """Logged test loss of the old ResNet next to the replay with a detached optimizer."""
    replay = checks.get("old_notebook_replay")
    if not replay:
        return f"Replay of the old ResNet cell: {PENDING}."
    rows = [
        [str(i * 10), f"{logged:.3f}", f"{detached:.3f}", f"{attached:.3f}"]
        for i, (logged, detached, attached) in enumerate(
            zip(
                replay["logged_test_loss"],
                replay["detached"]["test_loss"],
                replay["attached"]["test_loss"],
                strict=False,
            )
        )
    ]
    header = [
        "Epoch counter",
        "Saved log",
        "Replay, optimizer on a stale copy",
        "Replay, optimizer on this model",
    ]
    return markdown_table(header, rows, "rrrr")


# --- comparisons ----------------------------------------------------------------------------


def _gap(runs: dict[str, list[dict]], better: str, base: str, question: str) -> str:
    a, b = runs.get(better), runs.get(base)
    if not a or not b:
        missing = [name for name, found in ((better, a), (base, b)) if not found]
        return f"{question}\n    {PENDING}: {', '.join(missing)}"
    first, second = summarize(a), summarize(b)
    gap = 100 * (first["mean"] - second["mean"])
    images = sum(map(sum, a[0]["confusion_matrix"]))
    margin = 100 * accuracy_margin(images)
    verdict = (
        f"inside the ±{margin:.1f}-point margin of a {images}-image test set, so call it a tie"
        if abs(gap) <= margin
        else f"larger than the ±{margin:.1f}-point margin of a {images}-image test set"
    )
    return (
        f"{question}\n    {better} {percent(first)} against {base} {percent(second)}: "
        f"{gap:+.1f} points, {verdict}."
    )


def _export_gap(benchmarks: dict[str, dict], small: str, large: str, question: str) -> str:
    a, b = benchmarks.get(small), benchmarks.get(large)
    if not a or not b:
        missing = [name for name, found in ((small, a), (large, b)) if not found]
        return f"{question}\n    {PENDING}: {', '.join(missing)}"
    gap = 100 * (a["test_accuracy"] - b["test_accuracy"])
    return (
        f"{question}\n    {small} against {large}: {gap:+.1f} points, "
        f"{b['size_mb'] / a['size_mb']:.1f}x smaller, "
        f"{b['latency_ms_median'] / a['latency_ms_median']:.1f}x the speed."
    )


# name: (experiment, the one it is measured against, the question the pair answers)
PAIRS = {
    "augmentation": ("food0_aug", "food0_plain", "Does augmentation help Food0?"),
    "architecture": ("resnet_scratch", "food0_aug", "Does the ResNet beat the plain CNN?"),
    "pretrained": ("effnet_frozen", "resnet_scratch", "Pretrained against scratch, same labels?"),
    "unlabelled": ("simclr_finetune", "resnet_scratch", "Do unlabelled photos help the ResNet?"),
    "labels_resnet": (
        "resnet_scratch",
        "resnet_scratch_n10",
        "What do 75 labels per class give the ResNet over 10?",
    ),
    "labels_effnet": (
        "effnet_frozen",
        "effnet_frozen_n10",
        "What do 75 labels per class give EfficientNet over 10?",
    ),
    "backbones": ("dinov3_linear", "effnet_linear", "DINOv3 against EfficientNet, same recipe?"),
    "distillation": ("student_kd", "student_ce", "Does the teacher help the student?"),
    "distillation_unlabelled": (
        "student_kd_unlabelled",
        "student_kd",
        "Do unlabelled photos add to that?",
    ),
}


def comparisons(
    runs: dict[str, list[dict]], benchmarks: dict[str, dict] | None = None
) -> dict[str, str]:
    """One sentence for each question this project asks, stated with its uncertainty."""
    answers = {name: _gap(runs, *pair) for name, pair in PAIRS.items()}
    benchmarks = benchmarks or {}
    teacher = next((b["teacher"] for b in benchmarks.values() if b.get("teacher")), None)
    if teacher:
        answers["teacher"] = _gap(
            runs, "student_kd_unlabelled", teacher, "How far is the student from its teacher?"
        )
    large = "dinov3_teacher" if teacher == "dinov3_linear" else "effnet_teacher"
    answers["compression"] = _export_gap(
        benchmarks, "student_fp32", large, "What does the student save?"
    )
    answers["int8"] = _export_gap(
        benchmarks, "student_int8", "student_fp32", "What does INT8 save and cost?"
    )
    return answers


def missing_runs(runs: dict[str, list[dict]]) -> list[str]:
    missing = []
    for experiment in EXPERIMENTS:
        found = len(runs.get(experiment.name, []))
        if found < experiment.seeds:
            missing.append(f"{experiment.name}: {found} of {experiment.seeds} runs")
    return missing


# --- README and docs ------------------------------------------------------------------------


def replace_block(text: str, name: str, content: str) -> str:
    """Swap the text between <!-- NAME:START --> and <!-- NAME:END -->, keeping the markers."""
    start, end = f"<!-- {name}:START -->", f"<!-- {name}:END -->"
    if text.count(start) != 1 or text.count(end) != 1:
        raise ValueError(f"expected exactly one {start} and one {end}")
    head, rest = text.split(start)
    _, tail = rest.split(end)
    return f"{head}{start}\n{content.strip()}\n{end}{tail}"


def _figure(assets: Path, name: str, alt: str) -> str:
    """An image link, or a plain note while the figure does not exist, never a broken image."""
    if (assets / name).exists():
        return f"![{alt}](assets/{name})"
    return f"*{alt}: {PENDING}.*"


def readme_results(
    runs: dict[str, list[dict]], benchmarks: dict[str, dict], assets: Path, test_images: int = 750
) -> str:
    margin = 100 * accuracy_margin(test_images)
    parts = [
        _figure(assets, "accuracy_vs_latency.png", "Accuracy, speed and size of exported models"),
        results_table(runs),
        f"Mean ± sample standard deviation over three seeds on {test_images} test photos. One "
        f"accuracy on {test_images} photos has a 95% interval of up to ±{margin:.1f} points, so "
        "treat smaller gaps as ties. k-NN involves no randomness and runs once.",
        export_table(benchmarks),
    ]
    measured = next(iter(benchmarks.values()), None)
    if measured:
        vnni = {True: "with VNNI", False: "without VNNI", None: "VNNI support unknown"}
        parts.append(
            f"Timed in ONNX Runtime on {measured['cpu']} ({vnni[measured['vnni']]}), one thread, "
            f"one image at a time, {measured['timed_runs']} runs. Accuracy is that of the exact "
            "file that was timed."
        )
    return "\n\n".join(parts)


def update_project(
    project: Path, results: Path, assets: Path, output: Path | None = None
) -> list[Path]:
    """Rewrite the generated blocks in README.md and docs/what_went_wrong.md.

    With `output`, the project's own files stay as they are and updated copies go there.
    """
    runs, _ = load_runs(results)
    benchmarks, checks = load_kind(results, "benchmark"), load_kind(results, "check")
    blocks = {
        "README.md": {"RESULTS": readme_results(runs, benchmarks, assets)},
        "docs/what_went_wrong.md": {
            "REPLAY": replay_table(checks),
            "BEFORE_AFTER": before_after_table(runs),
        },
    }
    written = []
    for name, contents in blocks.items():
        text = (project / name).read_text(encoding="utf-8")
        for block, content in contents.items():
            text = replace_block(text, block, content)
        target = (output or project) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        written.append(target)
    return written
