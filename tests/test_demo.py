import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from foodbench.data import CenterView, decode_square
from foodbench.export import export_onnx
from foodbench.models import Classifier, TinyFoodCNN


@pytest.fixture(scope="module")
def app():
    path = Path(__file__).parents[1] / "demo" / "app.py"
    spec = importlib.util.spec_from_file_location("demo_app", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("shape", [(384, 512), (512, 341), (300, 300), (200, 640)])
def test_demo_prepares_photos_like_the_evaluation(app, tmp_path, shape):
    """The demo has its own preprocessing so that it runs without PyTorch. It has to agree."""
    height, width = shape
    rows, columns = np.mgrid[0:height, 0:width]
    photo = np.stack(
        [rows * 255 / height, columns * 255 / width, 127 + 120 * np.sin(columns / 9)], axis=2
    )
    path = tmp_path / "photo.png"
    Image.fromarray(photo.astype(np.uint8)).save(path)

    stored = torch.from_numpy(np.array(decode_square(path, 256)))[None]
    expected = CenterView(160)(stored).numpy()
    actual = app.preprocess(Image.open(path), 160)
    assert actual.shape == expected.shape == (1, 3, 160, 160)
    assert np.abs(actual - expected).max() < 2 / 255


def test_demo_returns_probabilities(app, tmp_path):
    model = export_onnx(Classifier(TinyFoodCNN()), tmp_path / "student.onnx", 160)
    classify = app.make_classifier(model)
    probabilities, latency = classify(Image.new("RGB", (400, 300), "red"))
    assert list(probabilities) == ["pizza", "steak", "sushi"]
    assert sum(probabilities.values()) == pytest.approx(1)
    assert latency.endswith(" ms")
    assert classify(None) == ({}, "")
