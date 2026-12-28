"""ONNX export, INT8 quantization and CPU timing."""

from __future__ import annotations

import copy
import platform
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from . import results
from .data import CenterView, ImageSet, View
from .env import Context
from .metrics import score

INPUT_NAME = "image"


def export_onnx(model: nn.Module, path: Path, image_size: int) -> Path:
    """Write one self-contained ONNX file that accepts any batch size."""
    # Eval mode fixes BatchNorm to its running statistics and removes dropout. Exporting in
    # training mode would bake in batch-dependent behavior.
    model = copy.deepcopy(model).cpu().eval()
    example = torch.rand(2, 3, image_size, image_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (example,),
        path,
        dynamo=True,
        input_names=[INPUT_NAME],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        opset_version=18,
        external_data=False,
        verbose=False,
    )
    return path


def open_session(path: Path, threads: int | None = None) -> ort.InferenceSession:
    options = ort.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def onnx_logits(path: Path, images: torch.Tensor, view: View, batch_size: int = 32) -> torch.Tensor:
    """Logits from an ONNX file for uint8 images, through the same view the model was tested on."""
    session = open_session(path)
    chunks = [
        session.run(None, {INPUT_NAME: view(batch).cpu().numpy()})[0]
        for batch in images.split(batch_size)
    ]
    return torch.from_numpy(np.concatenate(chunks))


def parity_gap(model: nn.Module, path: Path, images: torch.Tensor, view: View) -> float:
    """Largest absolute difference between PyTorch and ONNX Runtime logits."""
    model = copy.deepcopy(model).cpu().eval()
    images = images.cpu()
    with torch.inference_mode():
        expected = model(view(images))
    return (expected - onnx_logits(path, images, view)).abs().max().item()


# --- quantization ---------------------------------------------------------------------------


def quantize(
    fp32: Path,
    int8: Path,
    calibration: np.ndarray,
    val_accuracy: Callable[[Path], float],
    max_drop: float,
) -> dict:
    """Static INT8 quantization in QDQ format, with fallbacks if accuracy suffers.

    Starts with one scale per weight tensor and signed activations. If validation accuracy falls
    by more than `max_drop`, it also tries one scale per channel and unsigned activations, and
    keeps the variant with the best validation accuracy.
    """
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self.batches: Iterator = ({INPUT_NAME: image[None]} for image in calibration)

        def get_next(self) -> dict | None:
            return next(self.batches, None)

    # Without VNNI, x86 CPUs add pairs of products in 16 bits, which can overflow with unsigned
    # activations. Seven-bit weights leave room for the sum.
    seven_bit = cpu_info()["vnni"] is False
    variants = {
        "per-tensor weights, signed activations": {},
        "per-channel weights, signed activations": {"per_channel": True},
        "per-channel weights, unsigned activations": {
            "per_channel": True,
            "activation_type": QuantType.QUInt8,
            "reduce_range": seven_bit,
        },
    }
    prepared = int8.with_name("prepared.onnx")
    quant_pre_process(str(fp32), str(prepared))
    reference = val_accuracy(fp32)
    tried: list[dict] = []
    files = []
    for name, options in variants.items():
        candidate = int8.with_name(f"candidate_{len(tried)}.onnx")
        settings = {
            "quant_format": QuantFormat.QDQ,
            "activation_type": QuantType.QInt8,
            "weight_type": QuantType.QInt8,
            **options,
        }
        quantize_static(str(prepared), str(candidate), Reader(), **settings)
        tried.append({"variant": name, "val_accuracy": val_accuracy(candidate)})
        files.append(candidate)
        if reference - tried[-1]["val_accuracy"] <= max_drop:
            break
    best = max(range(len(tried)), key=lambda i: tried[i]["val_accuracy"])
    files[best].replace(int8)
    for leftover in [prepared, *files]:
        leftover.unlink(missing_ok=True)
    return {
        "variant": tried[best]["variant"],
        "fp32_val_accuracy": reference,
        "int8_val_accuracy": tried[best]["val_accuracy"],
        "tried": tried,
        "calibration_images": len(calibration),
    }


# --- timing ---------------------------------------------------------------------------------


def cpu_info() -> dict:
    """CPU model, and whether it has the VNNI instructions that make INT8 fast (None: unknown)."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return {"cpu": platform.processor() or platform.machine(), "vnni": None}
    fields = {}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        fields.setdefault(key.strip(), value.strip())
    flags = fields.get("flags", "").split()
    vnni = any(flag in flags for flag in ("avx512_vnni", "avx_vnni")) if flags else None
    return {"cpu": fields.get("model name", platform.machine()), "vnni": vnni}


def measure_latency(path: Path, image_size: int, warmup: int, runs: int) -> dict:
    """Median and 95th percentile time for one image on one CPU thread, in milliseconds."""
    session = open_session(path, threads=1)
    rng = np.random.default_rng(0)
    image = {INPUT_NAME: rng.random((1, 3, image_size, image_size), dtype=np.float32)}
    for _ in range(warmup):
        session.run(None, image)
    times = []
    for _ in range(runs):
        started = time.perf_counter()
        session.run(None, image)
        times.append((time.perf_counter() - started) * 1000)
    return {
        "latency_ms_median": float(np.median(times)),
        "latency_ms_p95": float(np.percentile(times, 95)),
        "warmup_runs": warmup,
        "timed_runs": runs,
        "threads": 1,
        "batch_size": 1,
    }


def benchmark(
    ctx: Context, name: str, path: Path, image_size: int, test: ImageSet, settings: dict, **details
) -> dict:
    """Measure size, speed and test accuracy of one exported file and save them together."""
    scored = score(onnx_logits(path, test.images, CenterView(image_size)), test.labels)
    record = {
        "kind": "benchmark",
        "name": name,
        "size_mb": path.stat().st_size / 1e6,
        "image_size": image_size,
        "test_accuracy": scored["accuracy"],
        "test_macro_f1": scored["macro_f1"],
        "test_images": len(test),
        **measure_latency(path, image_size, settings["warmup_runs"], settings["timed_runs"]),
        **cpu_info(),
        "onnxruntime_version": ort.__version__,
        **details,
    }
    results.write_json(ctx.results / f"benchmark_{name}.json", record)
    return record
