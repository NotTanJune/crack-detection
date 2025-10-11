import os
from typing import List, Tuple

import gradio as gr
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model  # type: ignore[import]
import requests

MODEL_PATH = os.environ.get("CRACK_MODEL_PATH", "model.h5")
MODEL_URL = os.environ.get("CRACK_MODEL_URL")
IMG_SIZE: Tuple[int, int] = (227, 227)
THRESHOLD = 0.98
_MODEL = None


def _download_model_if_needed():
    if os.path.exists(MODEL_PATH):
        return
    if not MODEL_URL:
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}'. Set CRACK_MODEL_URL env var to a direct download URL or upload the model to the repo."
        )
    os.makedirs(os.path.dirname(MODEL_PATH) or ".", exist_ok=True)
    with requests.get(MODEL_URL, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(MODEL_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def _load_model():
    global _MODEL
    if _MODEL is None:
        _download_model_if_needed()
        _MODEL = load_model(MODEL_PATH)
    return _MODEL


def _prepare_image(image: Image.Image) -> np.ndarray:
    resized = image.resize(IMG_SIZE)
    array = np.array(resized, dtype=np.float32)
    return array.reshape(1, IMG_SIZE[0], IMG_SIZE[1], 3)


def _predict_confidence(image: Image.Image) -> float:
    model = _load_model()
    prepared = _prepare_image(image)
    prediction = model.predict(prepared, verbose=0)
    return float(prediction.squeeze())


def classify(files: List[gr.File]) -> Tuple[List[Tuple[np.ndarray, str]], str, str, List[dict]]:
    if not files:
        return [], "0 cracked samples", "0 uncracked samples", []

    cracked = 0
    uncracked = 0
    gallery: List[Tuple[np.ndarray, str]] = []
    table_rows: List[dict] = []

    for file in files:
        if isinstance(file, str):
            path = file
            orig_name = os.path.basename(path)
        else:
            path = getattr(file, "name", None) or getattr(file, "path", None)
            orig_name = getattr(file, "orig_name", None) or (os.path.basename(path) if path else "image")

        if not path:
            continue

        with Image.open(path) as pil_image:
            rgb_image = pil_image.convert("RGB")
            confidence = _predict_confidence(rgb_image)

        label = "Cracked" if confidence >= THRESHOLD else "Uncracked"
        cracked += int(label == "Cracked")
        uncracked += int(label == "Uncracked")

        gallery.append((np.array(rgb_image), f"{label} ({confidence:.2%})"))
        table_rows.append(
            {
                "image": orig_name,
                "label": label,
                "confidence": round(confidence, 4),
            }
        )

    cracked_text = f"{cracked} cracked sample" + ("s" if cracked != 1 else "")
    uncracked_text = f"{uncracked} uncracked sample" + ("s" if uncracked != 1 else "")

    return gallery, cracked_text, uncracked_text, table_rows


with gr.Blocks() as demo:
    gr.Markdown("## Crack Detection Demo")
    gr.Markdown(
        "Upload surface images to classify them as cracked or uncracked. "
        "The model flags an image as cracked when the confidence exceeds 98%."
    )

    with gr.Row():
        file_input = gr.File(
            label="Upload images", file_count="multiple", file_types=["image"], type="filepath"
        )
        submit_btn = gr.Button("Predict")

    gallery_output = gr.Gallery(label="Predictions", columns=4, height="auto")
    cracked_output = gr.Textbox(label="Cracked", interactive=False)
    uncracked_output = gr.Textbox(label="Uncracked", interactive=False)
    table_output = gr.Dataframe(headers=["image", "label", "confidence"], wrap=True)

    submit_btn.click(
        fn=classify,
        inputs=file_input,
        outputs=[gallery_output, cracked_output, uncracked_output, table_output],
    )


if __name__ == "__main__":
    demo.launch()
