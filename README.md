# Crack Detection

A convolutional neural network that looks at a photo of a concrete surface and decides whether it shows a crack. The project began as a tool for inspecting telecom tower structures.

Try it in the browser: [huggingface.co/spaces/nottanjune/crack-detection-gradio](https://huggingface.co/spaces/nottanjune/crack-detection-gradio)

https://github.com/user-attachments/assets/46ec7ef9-85de-4b41-992b-1aa9d56ca3b8

The two-minute video above walks through the model and was animated with [3b1b/manim](https://github.com/3b1b/manim). Its source is [docs/video/crack_explainer.py](docs/video/crack_explainer.py), and the full-resolution file is [docs/media/crack-detection-explainer.mp4](docs/media/crack-detection-explainer.mp4).

## How it works

The model takes a 227 × 227 RGB image and outputs one number between 0 and 1, the probability that the image shows a crack. Both apps in this repository report a crack only when that probability is at least 0.98.

| Layer | Output shape | Weights |
| --- | --- | --- |
| Conv 3 × 3, 32 filters, ReLU | 225 × 225 × 32 | 896 |
| Max-pool 2 × 2 | 112 × 112 × 32 | 0 |
| Conv 3 × 3, 64 filters, ReLU | 110 × 110 × 64 | 18,496 |
| Max-pool 2 × 2 | 55 × 55 × 64 | 0 |
| Conv 3 × 3, 64 filters, ReLU | 53 × 53 × 64 | 36,928 |
| Max-pool 2 × 2 | 26 × 26 × 64 | 0 |
| Flatten | 43,264 | 0 |
| Dense, ReLU, then dropout 0.5 | 128 | 5,537,920 |
| Dense, sigmoid | 1 | 129 |

The network has 5,594,369 weights in total, and 99% of them sit in the first dense layer.

Training used Adam, binary cross-entropy, a batch size of 16 and 10 epochs, with early stopping on validation loss. Every training image passes through random augmentation each epoch: rotation up to 20°, width and height shifts of 10%, shear of 0.2, zoom of 20% and horizontal flips. Pixel values are scaled to the range 0 to 1.

## Dataset

The model was trained on the [Surface Crack Detection](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection) dataset from Kaggle. It has 40,000 images of concrete surfaces at 227 × 227 pixels, half with cracks and half without. The notebook splits them into 32,000 training images and 8,000 test images, with both classes equally represented in each.

## Results

Validation accuracy reached 99.06% after 10 epochs, using the default 0.5 cut-off.

At the 0.98 threshold the apps use, the model scored the 8,000 test images like this:

| | Predicted intact | Predicted cracked |
| --- | --- | --- |
| Actually intact | 3,995 | 5 |
| Actually cracked | 105 | 3,895 |

That gives 98.6% accuracy, 99.9% precision and 97.4% recall for the cracked class (F1 98.6%). The strict threshold produces 5 false alarms in 4,000 intact images and misses 105 of 4,000 cracks.

## Run it locally

Clone the repository and install the dependencies:

```sh
git clone https://github.com/NotTanJune/crack-detection
cd crack-detection
pip install -r requirements.txt
```

The trained model is not stored in this repository. Train one with the notebook (see below) or download it, then save it as `model.h5` in the project root.

### Gradio app

```sh
python app.py
```

`app.py` loads `model.h5` from the project root. If the file is missing, it downloads the model from the Hugging Face repository named in `CRACK_MODEL_REPO`.

### Django app

```sh
python manage.py runserver
```

Open http://127.0.0.1:8000, upload one or more images and click Predict. The results page sorts the images into a "Cracked" carousel and an "Uncracked" carousel.

## Train your own model

[FP.ipynb](FP.ipynb) contains the full training run. Set `data_dir` in the second cell to the folder that holds the dataset's `train` and `test` folders, each with `positive` and `negative` subfolders. The notebook builds paths with Windows backslashes, so change them to forward slashes on macOS or Linux.

To skip training, load an existing `model.h5` and run the prediction cells at the end of the notebook.

## Deploy on Hugging Face Spaces

1. Create a Space with the Gradio SDK.
2. Push this repository to it. Hugging Face reads the Space's settings from a YAML block at the top of its `README.md`, which this GitHub README leaves out. Add it before pushing to the Space:

   ```yaml
   ---
   title: Crack Detection Gradio
   emoji: 🐨
   colorFrom: yellow
   colorTo: pink
   sdk: gradio
   sdk_version: 5.49.1
   app_file: app.py
   pinned: false
   ---
   ```

   `requirements.txt` installs TensorFlow, Gradio and the other dependencies.
3. Provide the model in one of two ways:
   - Upload `model.h5` to the Space.
   - Upload it to a Hugging Face model repository and set the variable `CRACK_MODEL_REPO` in the Space settings to `namespace/repo`.

`app.py` also reads these optional variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CRACK_MODEL_PATH` | `model.h5` | Local path of the model file |
| `CRACK_MODEL_FILENAME` | `model.h5` | File name inside the model repository |
| `CRACK_MODEL_REV` | `main` | Branch, tag or commit of the model repository |

## Explainer video

The video is rendered with [ManimGL](https://github.com/3b1b/manim). From `docs/video`, run:

```sh
uv run --python 3.12 --with manimgl --with 'setuptools<81' \
    manimgl crack_explainer.py CrackExplainer -w --hd
```

The film is written to `docs/video/videos/CrackExplainer.mp4`.

## License

This project is released under the [MIT License](LICENSE).
