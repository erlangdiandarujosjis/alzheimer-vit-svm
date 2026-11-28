import io
import os
import re
import math
import base64
import pickle
import zipfile
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from scipy.special import erf
from flask import Flask, render_template, request, redirect, url_for

app = Flask(__name__)

# ============================================================
# 1. KONFIGURASI MODEL & KELAS 
# ============================================================
IMAGE_SIZE = 224
NUM_HEADS = 12

CLASS_NAMES = [
    "Mild Demented",
    "Moderate Demented",
    "Non Demented",
    "Very Mild Demented",
]

CLASS_DESCRIPTIONS = {
    "Non Demented": "Kondisi struktur anatomi otak normal tanpa indikasi atrofi atau penyusutan jaringan otak yang signifikan.",
    "Very Mild Demented": "Tahap sangat ringan (awal) dengan indikasi perubahan halus pada area hippocampus dan sedikit pelebaran ventrikel.",
    "Mild Demented": "Tahap demensia ringan dengan penyusutan jaringan korteks dan area hippocampus yang mulai terlihat jelas pada citra MRI.",
    "Moderate Demented": "Tahap demensia sedang dengan atrofi jaringan otak dan pelebaran rongga ventrikel yang signifikan.",
}

BASE_DIR = Path(__file__).resolve().parent
VIT_WEIGHTS_PATH = BASE_DIR / "best_vit_tuned.pt"
SVM_MODEL_PATH = BASE_DIR / "vit_svm_rbf_tuned.pkl"

_LAYER_RE = re.compile(r"(?:^|\.)layers?\.(\d+)\.")


# ============================================================
# 2. PEMUATAN BOBOT Vit & SVM
# ============================================================
def load_pt_weights(pt_path):
    """Membaca state_dict PyTorch (.pt) langsung ke NumPy."""
    with zipfile.ZipFile(pt_path, "r") as z:
        prefix = z.namelist()[0].split("/")[0]

        def rebuild_tensor(storage, storage_offset, size, stride, requires_grad, backward_hooks):
            arr = storage[storage_offset : storage_offset + int(np.prod(size))]
            return arr.reshape(size)

        class PtUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name == "_rebuild_tensor_v2":
                    return rebuild_tensor
                if module.startswith("torch"):
                    return name
                return super().find_class(module, name)

            def persistent_load(self, pid):
                _, stype, key, _, _ = pid
                raw = z.read(f"{prefix}/data/{key}")
                dt = np.float16 if "Half" in str(stype) else np.float32
                return np.frombuffer(raw, dtype=dt)

        sd = PtUnpickler(io.BytesIO(z.read(f"{prefix}/data.pkl"))).load()

    if any(k.startswith("vit.") for k in sd.keys()):
        sd = {k[len("vit."):]: v for k, v in sd.items() if k.startswith("vit.")}
    return sd


def layernorm(x, w, b, eps=1e-12):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def gelu_exact(x):
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


print(f"Memuat bobot ViT dari : {VIT_WEIGHTS_PATH}")
print(f"Memuat model SVM dari : {SVM_MODEL_PATH}")
VIT_SD = load_pt_weights(VIT_WEIGHTS_PATH)
LAYER_INDICES = [int(m.group(1)) for k in VIT_SD.keys() if (m := _LAYER_RE.search(k))]
NUM_LAYERS = max(LAYER_INDICES) + 1 if LAYER_INDICES else 6
SVM_MODEL = joblib.load(SVM_MODEL_PATH)
print(f"Model ViT ({NUM_LAYERS} layers) + SVM RBF siap digunakan!")


def extract_cls_token(pil_img):
    """Tahap Preprocessing (Resize 224x224, ToTensor [0,1], Normalize [-1,1]) + Ekstraksi CLS Token ViT (768 fitur)."""
    img = pil_img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    x = arr.transpose(2, 0, 1)  # (3, 224, 224)

    # Patch Embedding (16x16 -> 14x14 = 196 patch)
    patches = x.reshape(3, 14, 16, 14, 16).transpose(1, 3, 0, 2, 4).reshape(196, -1)
    w_proj = VIT_SD["embeddings.patch_embeddings.projection.weight"].astype(np.float32).reshape(768, -1)
    b_proj = VIT_SD["embeddings.patch_embeddings.projection.bias"].astype(np.float32)
    tok = patches @ w_proj.T + b_proj

    cls_tok = VIT_SD["embeddings.cls_token"].astype(np.float32).reshape(1, 768)
    pos_emb = VIT_SD["embeddings.position_embeddings"].astype(np.float32).reshape(197, 768)
    h = np.concatenate([cls_tok, tok], axis=0) + pos_emb  # (197, 768)

    head_dim = 768 // NUM_HEADS
    scale = 1.0 / math.sqrt(head_dim)

    for i in range(NUM_LAYERS):
        p = f"layers.{i}" if f"layers.{i}.layernorm_before.weight" in VIT_SD else f"encoder.layer.{i}"
        ln1 = layernorm(
            h,
            VIT_SD[f"{p}.layernorm_before.weight"].astype(np.float32),
            VIT_SD[f"{p}.layernorm_before.bias"].astype(np.float32),
        )

        if f"{p}.attention.q_proj.weight" in VIT_SD:
            qw, qb = VIT_SD[f"{p}.attention.q_proj.weight"].astype(np.float32), VIT_SD[f"{p}.attention.q_proj.bias"].astype(np.float32)
            kw, kb = VIT_SD[f"{p}.attention.k_proj.weight"].astype(np.float32), VIT_SD[f"{p}.attention.k_proj.bias"].astype(np.float32)
            vw, vb = VIT_SD[f"{p}.attention.v_proj.weight"].astype(np.float32), VIT_SD[f"{p}.attention.v_proj.bias"].astype(np.float32)
            ow, ob = VIT_SD[f"{p}.attention.o_proj.weight"].astype(np.float32), VIT_SD[f"{p}.attention.o_proj.bias"].astype(np.float32)
        else:
            qw, qb = VIT_SD[f"{p}.attention.attention.query.weight"].astype(np.float32), VIT_SD[f"{p}.attention.attention.query.bias"].astype(np.float32)
            kw, kb = VIT_SD[f"{p}.attention.attention.key.weight"].astype(np.float32), VIT_SD[f"{p}.attention.attention.key.bias"].astype(np.float32)
            vw, vb = VIT_SD[f"{p}.attention.attention.value.weight"].astype(np.float32), VIT_SD[f"{p}.attention.attention.value.bias"].astype(np.float32)
            ow, ob = VIT_SD[f"{p}.attention.output.dense.weight"].astype(np.float32), VIT_SD[f"{p}.attention.output.dense.bias"].astype(np.float32)

        q = (ln1 @ qw.T + qb).reshape(197, NUM_HEADS, head_dim).transpose(1, 0, 2)
        k = (ln1 @ kw.T + kb).reshape(197, NUM_HEADS, head_dim).transpose(1, 0, 2)
        v = (ln1 @ vw.T + vb).reshape(197, NUM_HEADS, head_dim).transpose(1, 0, 2)

        scores = (q @ k.transpose(0, 2, 1)) * scale
        scores = scores - scores.max(axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn = attn / attn.sum(axis=-1, keepdims=True)
        ctx = (attn @ v).transpose(1, 0, 2).reshape(197, 768)
        h = h + (ctx @ ow.T + ob)

        ln2 = layernorm(
            h,
            VIT_SD[f"{p}.layernorm_after.weight"].astype(np.float32),
            VIT_SD[f"{p}.layernorm_after.bias"].astype(np.float32),
        )
        if f"{p}.mlp.fc1.weight" in VIT_SD:
            w1, b1 = VIT_SD[f"{p}.mlp.fc1.weight"].astype(np.float32), VIT_SD[f"{p}.mlp.fc1.bias"].astype(np.float32)
            w2, b2 = VIT_SD[f"{p}.mlp.fc2.weight"].astype(np.float32), VIT_SD[f"{p}.mlp.fc2.bias"].astype(np.float32)
        else:
            w1, b1 = VIT_SD[f"{p}.intermediate.dense.weight"].astype(np.float32), VIT_SD[f"{p}.intermediate.dense.bias"].astype(np.float32)
            w2, b2 = VIT_SD[f"{p}.output.dense.weight"].astype(np.float32), VIT_SD[f"{p}.output.dense.bias"].astype(np.float32)

        h = h + (gelu_exact(ln2 @ w1.T + b1) @ w2.T + b2)

    h = layernorm(h, VIT_SD["layernorm.weight"].astype(np.float32), VIT_SD["layernorm.bias"].astype(np.float32))
    return h[0:1, :]  # (1, 768) CLS token


def predict_mri_image(pil_img):
    cls_feat = extract_cls_token(pil_img)
    pred_idx = int(SVM_MODEL.predict(cls_feat)[0])
    pred_class = CLASS_NAMES[pred_idx]
    return pred_class


# ============================================================
# 3. ROUTING FLASK
# ============================================================
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return redirect(url_for("index"))
    file = request.files["file"]
    if file.filename == "":
        return redirect(url_for("index"))

    img_bytes = file.read()
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    buf = io.BytesIO()
    pil_img.resize((IMAGE_SIZE, IMAGE_SIZE)).save(buf, format="PNG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    pred_class = predict_mri_image(pil_img)

    result_data = {
        "predicted_class": pred_class,
        "description": CLASS_DESCRIPTIONS.get(pred_class, ""),
        "image_b64": img_b64,
        "filename": file.filename,
    }
    return render_template("index.html", result=result_data)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)