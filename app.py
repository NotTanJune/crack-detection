import os
from typing import List, Tuple, Optional

import gradio as gr
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model  # type: ignore[import]
from huggingface_hub import hf_hub_download
from urllib.parse import urlparse

MODEL_PATH = os.environ.get("CRACK_MODEL_PATH", "model.h5")
HF_REPO = os.environ.get(
    "CRACK_MODEL_REPO"
)  # e.g., "NotTanJune/crack-detection-model" or full URL
HF_FILENAME = os.environ.get("CRACK_MODEL_FILENAME", "model.h5")
HF_REV = os.environ.get("CRACK_MODEL_REV", "main")
IMG_SIZE: Tuple[int, int] = (227, 227)
THRESHOLD = 0.98
_MODEL = None


def _extract_repo_and_rev(repo_val: str) -> Tuple[str, Optional[str]]:
    """
    Accepts either 'namespace/repo' or a full HF URL and returns (repo_id, revision_if_any).
    Examples:
      - 'user/my-model' -> ('user/my-model', None)
      - 'https://huggingface.co/user/my-model' -> ('user/my-model', None)
      - 'https://huggingface.co/user/my-model/tree/main' -> ('user/my-model', 'main')
      - 'https://huggingface.co/models/user/my-model' -> ('user/my-model', None)
    """
    repo_val = repo_val.strip()
    if repo_val.startswith("http://") or repo_val.startswith("https://"):
        parsed = urlparse(repo_val)
        path = parsed.path.strip("/")
        # Drop optional leading section like 'models/' if present
        if path.startswith("models/"):
            path = path[len("models/") :]
        # Extract optional '/tree/<rev>'
        base, sep, rest = path.partition("/tree/")
        revision = rest if sep else None
        repo_id = base
    else:
        repo_id, revision = repo_val, None

    # Validate shape 'namespace/repo'
    if repo_id.count("/") != 1:
        raise ValueError(
            f"Invalid CRACK_MODEL_REPO='{repo_val}'. Provide 'namespace/repo' (e.g., 'nottanjune/crack-detection-model')."
        )
    return repo_id, revision


def _ensure_model_path() -> str:
    # If a local path already exists, use it.
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH

    # Otherwise, fetch from the Hugging Face Hub model repo.
    if not HF_REPO:
        raise FileNotFoundError(
            "Model file not found locally and CRACK_MODEL_REPO not set. "
            "Set CRACK_MODEL_REPO to your model repo id (e.g., 'username/crack-detection-model')."
        )
    repo_id, rev_from_url = _extract_repo_and_rev(HF_REPO)
    resolved_rev = os.environ.get("CRACK_MODEL_REV") or rev_from_url or HF_REV or "main"
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=HF_FILENAME,
        repo_type="model",
        revision=resolved_rev,
    )
    return downloaded


def _load_model():
    global _MODEL
    if _MODEL is None:
        model_path = _ensure_model_path()
        _MODEL = load_model(model_path)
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


def classify(
    files: List[gr.File],
) -> Tuple[List[Tuple[np.ndarray, str]], str, str, List[dict]]:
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
            orig_name = getattr(file, "orig_name", None) or (
                os.path.basename(path) if path else "image"
            )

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


CUSTOM_CSS = """
/* Make the whole app narrower and centered */
.gradio-container { max-width: 960px !important; margin: 0 auto !important; }

/* Slightly tighten vertical spacing between blocks */
.gr-block { padding-top: 6px !important; padding-bottom: 6px !important; }
"""

with gr.Blocks(css=CUSTOM_CSS) as demo:
    gr.Markdown("## Crack Detection Demo")
    gr.Markdown(
        "Upload surface images to classify them as cracked or uncracked. "
        "The model flags an image as cracked when the confidence exceeds 98%."
    )

    # Input row with a wider file picker and a compact predict button
    with gr.Row():
        file_input = gr.File(
            label="Upload images",
            file_count="multiple",
            file_types=["image"],
            type="filepath",
            scale=4,
        )
        submit_btn = gr.Button("Predict", scale=1)

    # Keep gallery compact and prevent inner scrolling on single images
    # by constraining height and fitting images within their tiles.
    gallery_output = gr.Gallery(label="Predictions", columns=4, height=360)

    # Put summary counts side by side to reduce vertical space
    with gr.Row():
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
