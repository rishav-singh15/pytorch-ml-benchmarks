import json
from dataclasses import replace

import matplotlib
import pytest

from foodbench import plots, report, results
from foodbench.env import MissingOutput
from foodbench.replay import OLD_RUNS, correct_images

matplotlib.use("Agg")


def make_run(experiment="resnet_scratch", seed=0, accuracy=0.6, epochs=100, **changes):
    right = round(250 * accuracy)
    wrong = 250 - right
    run = {
        "kind": "run",
        "experiment": experiment,
        "seed": seed,
        "epochs_completed": epochs,
        "batches_per_epoch": 8,
        "optimizer_steps": epochs * 8,
        "val_accuracy": accuracy,
        "test_accuracy": accuracy,
        "test_macro_f1": accuracy,
        "confusion_matrix": [[right, wrong, 0], [0, right, wrong], [wrong, 0, right]],
        "params": 4_907_331,
        "train_seconds": 1.0,
        "device": "CPU",
        "torch_version": "0",
        "config": {"epochs": 100},
        "fast_dev_run": False,
    }
    return {**run, **changes}


def make_benchmark(name, latency, size, accuracy):
    return {
        "kind": "benchmark",
        "name": name,
        "teacher": "effnet_frozen",
        "latency_ms_median": latency,
        "latency_ms_p95": latency * 1.2,
        "size_mb": size,
        "test_accuracy": accuracy,
        "test_images": 750,
        "cpu": "Example CPU",
        "vnni": False,
        "timed_runs": 300,
    }


def save(folder, run):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{run['experiment']}_seed{run['seed']}.json"
    path.write_text(json.dumps(run))


@pytest.fixture
def project(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "results").mkdir()
    (tmp_path / "README.md").write_text(
        "# Title\n<!-- RESULTS:START -->\nold\n<!-- RESULTS:END -->\n## My findings\n"
    )
    (tmp_path / "docs" / "what_went_wrong.md").write_text(
        "a\n<!-- REPLAY:START -->\n<!-- REPLAY:END -->\nb\n"
        "<!-- BEFORE_AFTER:START -->\n<!-- BEFORE_AFTER:END -->\n"
    )
    return tmp_path


def test_report_works_without_any_results(project):
    report.update_project(project, project / "results", project / "assets")
    text = (project / "README.md").read_text()
    assert text.count(report.PENDING) > 10
    assert "old" not in text and "## My findings" in text
    assert "![" not in text  # no link to a figure that does not exist
    assert report.PENDING in (project / "docs" / "what_went_wrong.md").read_text()
    assert all(report.PENDING in answer for answer in report.comparisons({}).values())


def test_report_uses_the_files_and_marks_what_is_missing(project):
    for seed, accuracy in enumerate((0.60, 0.64, 0.68)):
        save(project / "results", make_run(seed=seed, accuracy=accuracy))
    save(project / "results", make_run("food0_aug", 0, 0.5))
    folders = project, project / "results", project / "assets"
    report.update_project(*folders)
    first = (project / "README.md").read_text()
    assert "| Scratch ResNet | 64.0% ± 4.0 | 0.640 | 4.9M |" in first
    assert "50.0% (1 of 3 seeds)" in first
    report.update_project(*folders)
    assert (project / "README.md").read_text() == first  # running it twice changes nothing

    save(project / "results", make_run("student_ce", 0, 0.7))
    copy, _ = report.update_project(*folders, output=project / "preview")
    assert "70.0%" in copy.read_text()
    assert (project / "README.md").read_text() == first


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"epochs_completed": 10, "optimizer_steps": 80}, "10 epochs completed, 100 planned"),
        ({"optimizer_steps": 80}, "80 optimizer steps, 800 expected"),
        ({"fast_dev_run": True}, "FAST_DEV_RUN"),
    ],
)
def test_untrustworthy_runs_are_left_out(tmp_path, changes, reason):
    save(tmp_path, make_run(**changes))
    runs, rejected = results.load_runs(tmp_path)
    assert runs == {} and reason in rejected[0]


def test_recorded_early_stopping_and_skipped_steps_are_fine():
    stopped = make_run(epochs=40, stopped_early=True)
    assert results.problems(stopped) == []
    skipped = make_run(optimizer_steps=797, amp_skipped_steps=3)
    assert results.problems(skipped) == []
    assert results.problems({**stopped, "stopped_early": False}) != []


def test_unreadable_and_incomplete_files_do_not_stop_the_report(tmp_path):
    (tmp_path / "broken_seed0.json").write_text("{")
    (tmp_path / "partial_seed0.json").write_text('{"experiment": "partial"}')
    runs, rejected = results.load_runs(tmp_path)
    assert runs == {} and len(rejected) == 2


def test_a_broken_run_is_not_saved(ctx):
    with pytest.raises(ValueError, match="10 epochs completed"):
        results.write_run(ctx, make_run(epochs=10))
    assert list(ctx.results.iterdir()) == []


def test_fast_dev_runs_stay_out_of_the_results_folder(ctx):
    results.write_run(replace(ctx, fast_dev_run=True), make_run())
    assert [p.name for p in ctx.results.iterdir()] == ["_smoke"]
    assert results.load_runs(ctx.results) == ({}, [])


def test_small_gaps_are_called_ties():
    runs = {
        "food0_plain": [make_run("food0_plain", s, 0.50) for s in range(3)],
        "food0_aug": [make_run("food0_aug", s, 0.52) for s in range(3)],
        "resnet_scratch": [make_run("resnet_scratch", s, 0.60) for s in range(3)],
    }
    answers = report.comparisons(runs)
    assert "+2.0 points" in answers["augmentation"] and "tie" in answers["augmentation"]
    assert "+8.0 points" in answers["architecture"] and "larger than" in answers["architecture"]


def test_old_accuracies_recover_whole_images():
    assert [correct_images(run.reported) for run in OLD_RUNS] == [20, 19, 27, 24, 70]


def test_missing_output_names_the_notebook(ctx):
    with pytest.raises(MissingOutput, match="05_corrected_baselines.ipynb"):
        ctx.require(ctx.weights_path("resnet_scratch", 0), "05_corrected_baselines")


def test_figures_draw(tmp_path):
    benchmarks = [
        make_benchmark("dinov3_teacher", 90.0, 111.9, 0.95),
        make_benchmark("effnet_teacher", 11.0, 16.6, 0.92),
        make_benchmark("resnet", 12.0, 19.7, 0.65),
        make_benchmark("student_fp32", 1.8, 1.1, 0.80),
        make_benchmark("student_int8", 1.1, 0.35, 0.79),
    ]
    history = {"epoch": [1, 2], "train_loss": [1.0, 0.5], "val_loss": [1.0, 0.8]}
    runs = {
        "a": [make_run(epochs=2, history=history, config={"epochs": 2})],
        "b": [make_run(epochs=2, history=history, config={"epochs": 2})],
    }
    curves = {
        "one": {10: [0.4, 0.5, 0.45], 75: [0.6, 0.62, 0.61]},
        "two": {10: [0.8], 75: [0.9]},
    }
    figures = {
        "main": plots.accuracy_vs_latency(report.export_points({b["name"]: b for b in benchmarks})),
        "curve": plots.learning_curve(curves, 750),
        "training": plots.training_curves(runs, {}),
        "confusion": plots.confusion_matrices(runs, {}),
    }
    for name, figure in figures.items():
        assert plots.save(figure, tmp_path / f"{name}.png").stat().st_size > 5000
