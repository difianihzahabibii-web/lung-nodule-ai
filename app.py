"""
app.py - Streamlit UI for Lung Nodule Detector (modern, publish-ready)
Requirements: see requirements.txt below.

Place this file at repo root alongside your `outputs/` folder (which contains best_model_resnet18.pth, metrics.json, ROC/PNG, gradcam_examples, fp_examples, fn_examples, history.csv, report.html, fp_fn_final.csv, etc.)
"""
import os
import io
import json
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image
import streamlit as st

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import torchvision.transforms as transforms
import cv2

# ------------------------
# CONFIG
# ------------------------
OUT_DIR = Path("outputs")
MODEL_PATH = OUT_DIR / "best_model_resnet18.pth"
METRICS_JSON = OUT_DIR / "metrics.json"
GRADCAM_DIR = OUT_DIR / "gradcam_examples"
FP_DIR = OUT_DIR / "fp_examples"
FN_DIR = OUT_DIR / "fn_examples"
HISTORY_CSV = OUT_DIR / "history.csv"
REPORT_HTML = OUT_DIR / "report.html"
FPFN_CSV = OUT_DIR / "fp_fn_final.csv"

INPUT_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------
# Styling (modern-ish)
# ------------------------
st.set_page_config(page_title="Lung Nodule AI — Demo", page_icon="🫁", layout="wide")
st.markdown(
    """
    <style>
    .reportview-container { background: linear-gradient(180deg, #0f172a 0%, #071032 100%); color: #e6eef8; }
    .sidebar .sidebar-content { background: linear-gradient(180deg,#071032,#0b1b2b); color: #e6eef8; }
    .card { background: linear-gradient(90deg, rgba(255,255,255,0.04), rgba(255,255,255,0.02)); padding: 16px; border-radius: 12px; box-shadow: 0 6px 20px rgba(2,6,23,0.6); }
    .metric { font-size: 20px; color: #ffffff; }
    .small { color: #a6b1c9; font-size:12px; }
    img { border-radius: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------
# Helpers
# ------------------------
def human_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

# ------------------------
# Model + Grad-CAM utilities
# ------------------------
@st.cache_resource
def load_model_and_prepare(model_path=str(MODEL_PATH)):
    # load architecture
    try:
        model = models.resnet18(weights=None)
    except Exception:
        model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, 2)
    if os.path.exists(model_path):
        state = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None
        # hook
        def forward_hook(module, input, output):
            self.activations = output
            def save_grad(grad):
                self.gradients = grad
            if hasattr(output, "requires_grad") and output.requires_grad:
                try:
                    output.register_hook(save_grad)
                except Exception:
                    pass
        self.handle = target_layer.register_forward_hook(forward_hook)

    def generate(self, input_tensor, target_class=None):
        # input_tensor: (1,C,H,W) on DEVICE, normalized
        self.activations = None
        self.gradients = None
        # ensure grads
        input_t = input_tensor.clone().detach().to(DEVICE).requires_grad_(True)
        outputs = self.model(input_t)  # logits
        probs = torch.softmax(outputs, dim=1)
        if target_class is None:
            target_class = int(torch.argmax(probs, dim=1)[0].cpu().numpy())
        score = outputs[0, target_class]
        score.backward(retain_graph=True)
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM failed to collect activations/gradients.")
        pooled = torch.mean(self.gradients, dim=[0,2,3])
        activations = self.activations[0].detach()
        for i in range(activations.shape[0]):
            activations[i] *= pooled[i]
        heatmap = torch.sum(activations, dim=0).cpu().numpy()
        heatmap = np.maximum(heatmap, 0)
        heatmap = heatmap / (heatmap.max() + 1e-8)
        heatmap = cv2.resize(heatmap, (INPUT_SIZE, INPUT_SIZE))
        hm_uint8 = np.uint8(255 * heatmap)
        # denormalize image for overlay
        img = input_t[0].detach().cpu().numpy().transpose(1,2,0)
        img = (img * np.array([0.229,0.224,0.225])) + np.array([0.485,0.456,0.406])
        img = np.clip(img, 0, 1)
        img_bgr = np.uint8(255 * img[:,:,::-1])
        hm_color = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(hm_color, 0.5, img_bgr, 0.5, 0)
        # convert BGR->RGB for PIL/streamlit
        overlay_rgb = overlay[:,:,::-1]
        return overlay_rgb, float(probs[0][1].cpu().numpy())

# Preprocess input image (PIL -> tensor)
preprocess = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

@st.cache_resource
def get_model_and_gradcam():
    model = load_model_and_prepare()
    # target layer for ResNet18 last conv block
    try:
        target = model.layer4[1].conv2
    except Exception:
        target = None
    grad = GradCAM(model, target) if target is not None else None
    return model, grad

model, gradcam = get_model_and_gradcam()

# ------------------------
# Sidebar: metadata + artifacts
# ------------------------
with st.sidebar:
    st.markdown("<div style='padding:8px'><h2 style='margin:4px'>🫁 Lung Nodule AI</h2></div>", unsafe_allow_html=True)
    st.write("**Status**:", "GPU" if torch.cuda.is_available() else "CPU")
    st.write("Loaded model:", MODEL_PATH.name if MODEL_PATH.exists() else "— not found")
    metrics = load_json(METRICS_JSON)
    if metrics:
        st.markdown("---")
        st.markdown("### Latest metrics")
        cols = st.columns(2)
        cols[0].metric("AUC", f"{metrics.get('auc', 0):.4f}")
        cols[1].metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
        st.write("Precision:", f"{metrics.get('precision', 0):.4f}", " • F1:", f"{metrics.get('f1_score', 0):.4f}")
        opt = metrics.get("optimal_threshold_final", None)
        if opt is not None:
            st.write("Optimal threshold (Youden):", f"{opt:.3f}")
    st.markdown("---")
    st.markdown("### Artifacts")
    def small_dl(path):
        if Path(path).exists():
            st.download_button(f"Download {Path(path).name}", data=open(path,"rb"), file_name=Path(path).name, key=str(path))
    small_dl(MODEL_PATH)
    small_dl(REPORT_HTML)
    small_dl(FPFN_CSV)
    small_dl(HISTORY_CSV)
    st.markdown("---")
    st.markdown(f"<div class='small'>Generated: {human_time()}</div>", unsafe_allow_html=True)

# ------------------------
# Main layout
# ------------------------
st.markdown("<div style='display:flex;align-items:center;gap:18px'>"
            "<div style='flex:1'><h1 style='margin:0;color:#fff'>Lung Nodule Detector — Demo</h1>"
            "<div class='small'>Upload an image or .npy (3-channel) — model predicts probability of nodule and shows Grad-CAM</div></div>"
            "<div style='text-align:right'><img src='https://img.icons8.com/fluency/48/000000/lungs.png' width='48'></div></div>",
            unsafe_allow_html=True)
st.write("")

# Two columns: left for upload & pred, right for artifacts & gallery
left, right = st.columns([2,1])

with left:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Run inference")
    upload = st.file_uploader("Upload image (.png/.jpg/.jpeg) or .npy (3-channel)", type=["png","jpg","jpeg","npy"])
    chosen_thresh_mode = st.radio("Threshold mode", options=["Default 0.5", "Optimal (from training)", "Custom slider"])
    custom_thresh = None
    if chosen_thresh_mode == "Optimal (from training)":
        if metrics and metrics.get("optimal_threshold_final"):
            chosen_thresh = float(metrics.get("optimal_threshold_final"))
        else:
            st.warning("Optimal threshold not found in metrics.json — falling back to 0.5")
            chosen_thresh = 0.5
    elif chosen_thresh_mode == "Custom slider":
        chosen_thresh = st.slider("Choose threshold (prob positive)", 0.0, 1.0, 0.5, 0.01)
    else:
        chosen_thresh = 0.5

    if upload is not None:
        file_bytes = upload.read()
        filename = upload.name
        # handle .npy
        if filename.lower().endswith(".npy"):
            try:
                arr = np.load(io.BytesIO(file_bytes))
                # shape handling
                if arr.ndim == 2:
                    # gray -> copy channels
                    arr = np.stack([arr]*3, axis=-1)
                if arr.ndim == 3 and arr.shape[2] == 3:
                    pil = Image.fromarray(np.uint8(255 * ( (arr - arr.min())/(arr.max()-arr.min()+1e-8) )))
                elif arr.ndim == 3 and arr.shape[0] == 3:
                    # CHW -> HWC
                    arr = np.transpose(arr, (1,2,0))
                    pil = Image.fromarray(np.uint8(255 * ( (arr - arr.min())/(arr.max()-arr.min()+1e-8) )))
                else:
                    st.error("Unsupported .npy shape. Expected (H,W,3) or (3,H,W) or (H,W)")
                    pil = None
            except Exception as e:
                st.error("Failed to load .npy: " + str(e))
                pil = None
        else:
            pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")

        if pil is not None:
            st.image(pil, caption="Input preview", use_column_width=True)
            # preprocess and predict
            tensor = preprocess(pil).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outs = model(tensor)
                probs = torch.softmax(outs, dim=1)
                prob_pos = float(probs[0,1].cpu().numpy())
                pred_label = 1 if prob_pos >= chosen_thresh else 0
            # show nice metric card
            st.markdown("<div class='card' style='margin-top:10px'>", unsafe_allow_html=True)
            c1, c2, c3 = st.columns([1,1,1])
            c1.metric("Probability (positive)", f"{prob_pos:.4f}", delta=None)
            label_text = "🔴 POSITIVE (nodule)" if pred_label==1 else "🟢 NEGATIVE (no nodule)"
            c2.metric("Prediction", label_text)
            c3.metric("Threshold used", f"{chosen_thresh:.3f}")
            st.markdown("</div>", unsafe_allow_html=True)

            # probability bar
            st.progress(min(max(prob_pos, 0.0), 1.0))

            # Grad-CAM generation
            if gradcam is not None:
                try:
                    overlay_rgb, _ = gradcam.generate(tensor, target_class=1)  # show positive gradcam
                    st.markdown("<div style='margin-top:8px'><b>Grad-CAM overlay (positive class)</b></div>", unsafe_allow_html=True)
                    st.image(overlay_rgb, use_column_width=True)
                except Exception as e:
                    st.warning("Grad-CAM generation failed: " + str(e))
            else:
                st.info("Grad-CAM not available (target layer missing).")

    st.markdown("</div>", unsafe_allow_html=True)

    # Batch / dataset inference (optional)
    st.markdown("<div style='margin-top:12px' class='card'>", unsafe_allow_html=True)
    st.subheader("Quick checks & visuals")
    col_a, col_b = st.columns(2)
    # show ROC / calibration if exist
    roc_file = OUT_DIR / "roc_final.png"
    calib_file = OUT_DIR / "calibration_curve.png"
    if roc_file.exists():
        col_a.image(str(roc_file), caption="ROC (final)", use_column_width=True)
    if calib_file.exists():
        col_b.image(str(calib_file), caption="Calibration", use_column_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Artifacts & Galleries")
    st.write("Grad-CAM examples / FP / FN snapshots (click to open)")

    def show_thumb_grid(folder, title, max_items=8):
        folder = Path(folder)
        if not folder.exists():
            st.write(f"{title}: none")
            return
        imgs = sorted([p for p in folder.glob("*.png")])[:max_items]
        if not imgs:
            st.write(f"{title}: none")
            return
        st.write(f"**{title}**")
        cols = st.columns(2)
        for i,p in enumerate(imgs):
            with cols[i%2]:
                st.image(str(p), caption=p.name, use_column_width=True)

    show_thumb_grid(GRADCAM_DIR, "Grad-CAM examples", max_items=6)
    st.write("---")
    show_thumb_grid(FP_DIR, "False Positives (examples)", max_items=6)
    show_thumb_grid(FN_DIR, "False Negatives (examples)", max_items=6)
    st.write("---")
    # quick downloads
    st.subheader("Downloads")
    if MODEL_PATH.exists():
        st.download_button("Download Model (.pth)", data=open(MODEL_PATH,"rb"), file_name=MODEL_PATH.name)
    if REPORT_HTML.exists():
        st.download_button("Download HTML Report", data=open(REPORT_HTML,"rb"), file_name=REPORT_HTML.name)
    if FPFN_CSV.exists():
        st.download_button("Download FP/FN CSV", data=open(FPFN_CSV,"rb"), file_name=FPFN_CSV.name)
    if HISTORY_CSV.exists():
        st.download_button("Download History CSV", data=open(HISTORY_CSV,"rb"), file_name=HISTORY_CSV.name)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div style='margin-top:18px; text-align:center; color:#94a3b8'>"
            "Built with ❤️ using your trained model. — Make it yours: tweak styles, add authentication, or deploy to Streamlit Cloud."
            "</div>", unsafe_allow_html=True)