"""Web demo: upload a breast ultrasound image, get the predicted tumor region.

Run locally:  python app.py   ->  http://localhost:7860
"""
import json
import os
import sys
from pathlib import Path

import gradio as gr
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from busbra.inference import load_model, overlay, segment  # noqa: E402

MODEL = load_model(ROOT / "models" / "unet_busbra.keras")
METRICS = json.loads((ROOT / "reports" / "metrics.json").read_text()) if (ROOT / "reports" / "metrics.json").exists() else {}
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.png"))


def predict(image, threshold):
    if image is None:
        return None, None, "Upload an image first."
    mask, prob = segment(MODEL, image, threshold)
    area = 100 * mask.mean()
    if mask.any():
        conf = float(prob[mask].mean())
        summary = f"Predicted region covers **{area:.1f}%** of the image (mean confidence {conf:.2f})."
    else:
        summary = "No region above the threshold. Try lowering it."
    mask_img = (mask * 255).astype(np.uint8)
    return overlay(image, mask), mask_img, summary


score = f" Test Dice: **{METRICS['dice_mean']:.2f}** on {METRICS['test_patients']} unseen patients." if METRICS else ""

with gr.Blocks(title="Breast Ultrasound Tumor Segmentation") as demo:
    gr.Markdown(
        "# Breast Ultrasound Tumor Segmentation (U-Net)\n"
        "Upload a breast ultrasound image; the model highlights the region it predicts as tumor."
        f"{score}\n\n"
        "**Research demo only, not a medical device. Do not use for diagnosis.**"
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Ultrasound image")
            thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Threshold")
            btn = gr.Button("Segment", variant="primary")
        with gr.Column():
            out_overlay = gr.Image(label="Prediction (red)")
            out_mask = gr.Image(label="Binary mask")
            out_text = gr.Markdown()
    if EXAMPLES:
        gr.Examples(EXAMPLES, inputs=inp, label="Test images (BUS-BRA, CC BY 4.0)")
    btn.click(predict, [inp, thr], [out_overlay, out_mask, out_text])

if __name__ == "__main__":
    demo.launch(server_name=os.getenv("HOST", "127.0.0.1"), server_port=int(os.getenv("PORT", "7860")))
