"""Photo in, pizza / steak / sushi out, with the time the network needed.

Runs the exported student in ONNX Runtime, so it needs neither PyTorch nor a GPU.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

CLASSES = ("pizza", "steak", "sushi")
MODEL = Path(__file__).with_name("student.onnx")
DESCRIPTION = (
    "A small network that tells pizza, steak and sushi apart. Those are the only three classes it "
    "knows: a photo of anything else still gets one of the three names, sometimes with high "
    "confidence."
)


def preprocess(photo: Image.Image, size: int) -> np.ndarray:
    """The view the network was evaluated on: shorter side 256, middle 224, resized to `size`.

    Normalization is part of the exported model.
    """
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    width, height = photo.size
    scale = 256 / min(width, height)
    photo = photo.resize(
        (max(256, int(width * scale)), max(256, int(height * scale))), Image.Resampling.BICUBIC
    )
    left, top = round((photo.width - 256) / 2) + 16, round((photo.height - 256) / 2) + 16
    photo = photo.crop((left, top, left + 224, top + 224))
    photo = photo.resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(photo, dtype=np.float32).transpose(2, 0, 1)[None] / 255


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def make_classifier(model: Path = MODEL):
    if not model.exists():
        raise SystemExit(f"{model} is missing. Notebook 09 writes it.")
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    size = session.get_inputs()[0].shape[-1]

    def classify(photo: Image.Image | None) -> tuple[dict[str, float], str]:
        if photo is None:
            return {}, ""
        image = preprocess(photo, size)
        started = time.perf_counter()
        logits = session.run(None, {"image": image})[0][0]
        milliseconds = (time.perf_counter() - started) * 1000
        probabilities = softmax(logits).tolist()
        return dict(zip(CLASSES, probabilities, strict=True)), f"{milliseconds:.1f} ms"

    return classify


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Pizza, steak or sushi?", page_icon="🍕")
    st.title("Pizza, steak or sushi?")
    st.write(DESCRIPTION)

    classify = st.cache_resource(make_classifier)()
    upload = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp"])
    if upload is not None:
        photo = Image.open(upload)
        probabilities, elapsed = classify(photo)
        left, right = st.columns(2)
        left.image(ImageOps.exif_transpose(photo))
        best = max(probabilities, key=probabilities.get)
        right.subheader(f"{best.capitalize()}, {probabilities[best]:.0%}")
        for name, probability in sorted(probabilities.items(), key=lambda item: -item[1]):
            right.progress(probability, text=f"{name} {probability:.1%}")
        right.caption(f"Time in the network: {elapsed}")
    st.caption(
        "Built with DINOv3: the network learned from its predictions. "
        "[Code and results](https://github.com/rishav-singh15/pytorch-ml-benchmarks)"
    )


if __name__ == "__main__":
    main()
