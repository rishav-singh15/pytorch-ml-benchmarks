import numpy as np
import pytest
import torch

from foodbench.data import CenterView
from foodbench.export import (
    cpu_info,
    export_onnx,
    measure_latency,
    onnx_logits,
    open_session,
    parity_gap,
    quantize,
)
from foodbench.metrics import score
from foodbench.models import Classifier, TinyFoodCNN

VIEW = CenterView(160)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = Classifier(TinyFoodCNN())
    model(torch.rand(16, 3, 160, 160))  # moves the BatchNorm statistics away from their defaults
    model.eval()
    path = export_onnx(model, tmp_path_factory.mktemp("onnx") / "student.onnx", 160)
    return model, path


def test_onnx_matches_pytorch(exported, food):
    model, path = exported
    assert parity_gap(model, path, food.train.images[:32], VIEW) < 1e-3
    assert list(path.parent.iterdir()) == [path]  # no separate weight file


def test_batch_size_is_flexible(exported):
    session = open_session(exported[1])
    for n in (1, 7):
        image = np.random.rand(n, 3, 160, 160).astype(np.float32)
        assert session.run(None, {"image": image})[0].shape == (n, 3)


def test_quantization_shrinks_the_file_and_keeps_the_logits_close(exported, food, tmp_path):
    _, path = exported

    def accuracy(candidate):
        return score(onnx_logits(candidate, food.val.images, VIEW), food.val.labels)["accuracy"]

    int8 = tmp_path / "int8.onnx"
    report = quantize(path, int8, VIEW(food.train.images).numpy(), accuracy, max_drop=1.0)
    assert [t["variant"] for t in report["tried"]] == ["per-tensor weights, signed activations"]
    assert int8.stat().st_size < 0.4 * path.stat().st_size
    assert list(tmp_path.iterdir()) == [int8]
    gap = onnx_logits(int8, food.test.images, VIEW) - onnx_logits(path, food.test.images, VIEW)
    assert gap.abs().max() < 0.2


def test_quantization_falls_back_when_validation_accuracy_drops(exported, food, tmp_path):
    """The variant is chosen on validation accuracy, and every attempt is recorded."""
    _, path = exported
    scores = iter([0.90, 0.80, 0.85, 0.82])  # FP32 first, then the three INT8 variants
    images = VIEW(food.train.images[:4]).numpy()
    report = quantize(path, tmp_path / "q.onnx", images, lambda _: next(scores), max_drop=0.02)
    assert len(report["tried"]) == 3
    assert report["variant"] == "per-channel weights, signed activations"
    assert report["int8_val_accuracy"] == 0.85


def test_latency_report(exported):
    timing = measure_latency(exported[1], 160, warmup=1, runs=5)
    assert 0 < timing["latency_ms_median"] <= timing["latency_ms_p95"]
    assert set(cpu_info()) == {"cpu", "vnni"}
