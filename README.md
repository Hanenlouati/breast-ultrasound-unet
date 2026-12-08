# Breast Ultrasound Tumor Segmentation with U-Net

[![CI](https://github.com/Hanenlouati/breast-ultrasound-unet/actions/workflows/ci.yml/badge.svg)](https://github.com/Hanenlouati/breast-ultrasound-unet/actions/workflows/ci.yml)

A U-Net that outlines breast tumors in ultrasound images, trained on the public **BUS-BRA** dataset and served as a web app.

**▶ Live demo: [huggingface.co/spaces/hanenlouati/breast-ultrasound-unet](https://huggingface.co/spaces/hanenlouati/breast-ultrasound-unet)**: runs entirely in your browser (ONNX Runtime Web), so images never leave your device.

![Example predictions](reports/examples.png)

> Research and portfolio project. **Not a medical device; do not use for diagnosis.**

## Results

Evaluated on **282 images from 160 patients the model never saw** during training.

| Metric | Value |
|---|---|
| Dice (mean) | **0.87** |
| Dice (median) | 0.92 |
| IoU (mean) | 0.80 |
| Dice, benign tumors | 0.89 |
| Dice, malignant tumors | 0.84 |

**Why Dice and not accuracy?** The tumor often covers less than 10% of the image, so a model that predicts "no tumor" everywhere would already reach ~90% pixel accuracy. Dice and IoU only measure overlap with the actual tumor.

The example figure shows the best, median and worst test cases. The model is very accurate on well-defined, dark lesions; it can miss lesions with blurry borders or low contrast (Dice 0 on a few hard cases), which is why the median is higher than the mean.

![Training curves](reports/history.png)

Training stopped early at epoch 32 (best validation Dice 0.87); the small gap between training and validation Dice shows limited overfitting.

## How it works

1. **Data**: 1,875 grayscale ultrasound images (1,064 patients) with expert tumor masks, resized to 128×128.
2. **Split by patient** (70% / 15% / 15%), stratified by benign/malignant. Many patients have two images (left/right views); splitting by image would put the same patient in train and test and inflate the scores.
3. **Model**: U-Net (encoder → bottleneck → decoder with skip connections), batch normalization, dropout, one sigmoid output channel (tumor probability per pixel).
4. **Loss**: binary cross-entropy + Dice loss. **Augmentation**: horizontal flips, brightness and contrast.
5. **Training**: Adam, learning-rate reduction on plateau, early stopping on validation Dice; the best checkpoint is kept.
6. **Serving**, two versions:
   - **In-browser (live demo)**: the model is exported to ONNX (8.6 MB, outputs identical to Keras within 1e-6) and runs client-side with ONNX Runtime Web in a static page. No server, no cold starts, free hosting, and patient images never leave the device.
   - **Server (Gradio + Docker)**: a Python app (`app.py`) packaged in a Docker image, for hosting on any container platform.

```
├── app.py                 # Gradio web app (server version)
├── web/                   # static in-browser demo (index.html + ONNX model)
├── export_onnx.py         # Keras → ONNX conversion + equivalence check
├── train.py               # training + test evaluation + figures
├── src/busbra/
│   ├── config.py          # shared settings (image size)
│   ├── data.py            # loading, resizing, patient-level split
│   ├── model.py           # U-Net
│   ├── metrics.py         # Dice / IoU, BCE + Dice loss
│   ├── inference.py       # predict on one image, overlay
│   └── tracking.py        # MLflow experiment tracking
├── tests/                 # pytest: metrics, split, model, ONNX
├── .github/workflows/     # CI/CD (tests + deploy to Hugging Face)
├── models/                # trained model (unet_busbra.keras)
├── reports/               # metrics.json, history.png, examples.png
├── examples/              # sample test images for the demo
├── scripts/               # download_data.sh, log_existing_run.py
├── Dockerfile
└── requirements.txt       # app dependencies (training deps in pyproject.toml)
```

## Run it

```bash
# 1. Environment (Python 3.12)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r pyproject.toml

# 2. Data (~134 MB)
./scripts/download_data.sh

# 3. Train (about 40 minutes on a laptop CPU)
.venv/bin/python train.py

# 4. Web app → http://localhost:7860
.venv/bin/python app.py
```

With Docker:

```bash
docker build -t busbra-unet .
docker run -p 7860:7860 busbra-unet
```

In-browser version (no Python needed to run it):

```bash
.venv/bin/python export_onnx.py              # needs: tf2onnx onnx==1.17.0 onnxruntime
cd web && python -m http.server 8000         # → http://localhost:8000
```

## Tests, CI/CD and experiment tracking

- **Tests** (`tests/`, `pytest`): Dice/IoU follow their definitions, the patient-level split never puts one patient in two splits, the U-Net and inference helpers return the right shapes, and the ONNX model gives the same output as the Keras model.
- **CI/CD** (`.github/workflows/ci.yml`, GitHub Actions): every push installs the project on a fresh machine and runs the tests. When they pass on `main`, the `web/` demo is published to the Hugging Face Space automatically (needs an `HF_TOKEN` repository secret).
- **Experiment tracking** (MLflow): `python train.py --track` logs each run's settings, per-epoch curves, test scores and figures. The existing run can be imported without retraining with `python scripts/log_existing_run.py`; compare runs with `mlflow ui`.

```bash
uv pip install --python .venv/bin/python pytest onnxruntime mlflow
.venv/bin/python -m pytest          # 14 tests
.venv/bin/mlflow ui                 # → http://localhost:5000
```

## Deployment

- **Live demo**: the `web/` folder is deployed as a free **static** Hugging Face Space (`sdk: static`). Hugging Face's free tier only hosts static Spaces, which is why the model runs in the browser. Updates are deployed by the CI/CD workflow.
- **Docker**: the `Dockerfile` (port 7860, non-root user) runs the Gradio app on any container host (Hugging Face Docker Spaces with PRO, Cloud Run, Fly.io, etc.).

## Limitations and next steps

- 128×128 inputs lose fine boundary detail; larger inputs or a pretrained encoder (e.g., ResNet/EfficientNet backbone) would likely improve Dice.
- Trained on images from specific ultrasound devices; performance on other machines is unknown.
- Normal (tumor-free) images are not in BUS-BRA, so the model always expects a lesion.

## Data and credits

- **Dataset:** BUS-BRA, CC BY 4.0. W. Gómez-Flores, M. J. Gregorio-Calas, W. C. de Albuquerque Pereira, "BUS-BRA: A Breast Ultrasound Dataset for Assessing Computer-aided Diagnosis Systems," *Medical Physics*, 51, 3110–3123, 2024. doi:10.1002/mp.16812. [Zenodo](https://doi.org/10.5281/zenodo.7730708)
- **U-Net:** O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI 2015.
- Inspired by the U-Net assignment of the DeepLearning.AI *Convolutional Neural Networks* course; this implementation, data pipeline and app are my own.
