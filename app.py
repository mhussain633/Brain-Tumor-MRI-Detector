"""NeuroScan AI: Brain Tumor MRI classifier (Streamlit). Educational project, not a medical device."""
import io
import json
from datetime import datetime
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

# ---------------- Settings ----------------
BASE = Path(__file__).parent
# Must match the preprocessing used in your Kaggle training code:
#   "auto"      -> 0-255 if the model has its own Rescaling/Normalization layer, else divide by 255
#   "raw"       -> 0-255 (EfficientNet, MobileNetV3, or Rescaling inside the model)
#   "divide255" -> 0 to 1 (ImageDataGenerator(rescale=1/255))
#   "minus1to1" -> -1 to 1 (mobilenet_v2.preprocess_input applied outside the model)
#   "caffe"     -> resnet50 / vgg16 preprocess_input applied outside the model
PREPROCESS = "auto"
GROQ_MODEL = "openai/gpt-oss-20b"

INFO = {
    "glioma": ("Glioma", "#ff5c7a", "A tumour that starts in glial cells, the support cells of the brain and spinal cord. Grades range from slow to fast growing."),
    "meningioma": ("Meningioma", "#ffb020", "A tumour of the meninges, the membranes around the brain and spinal cord. Most are benign and slow growing."),
    "pituitary": ("Pituitary Tumor", "#a78bfa", "A growth in the pituitary gland. Most are benign, but they can affect hormones or vision."),
    "notumor": ("No Tumor", "#34d399", "The model did not find a pattern of the three tumour types it knows. This does not rule out disease."),
}


def info(name):
    key = name.lower().replace("_", "").replace(" ", "").replace("tumor", "")
    key = "notumor" if key in ("no", "") else key
    return INFO.get(key, (name.title(), "#38bdf8", "No description available."))


st.set_page_config(page_title="NeuroScan AI", page_icon="🧠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;800&display=swap');
html, body, [class*="st-"] :not([data-testid="stIconMaterial"]) {font-family:'Sora',sans-serif;}
.stApp {background:radial-gradient(900px 500px at 10% -10%,#1d3a6e66,transparent),
  radial-gradient(800px 500px at 100% 0%,#4c1d9555,transparent),#070b17;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top:2.5rem; padding-bottom:7rem; max-width:1200px;}
.hero,.card {border:1px solid #ffffff1a; background:#ffffff0a; backdrop-filter:blur(12px); border-radius:22px;}
.hero {padding:34px 38px; margin-bottom:22px; animation:up .7s ease;}
.hero h1 {font-size:2.7rem; font-weight:800; margin:0; padding:0;
  background:linear-gradient(90deg,#38bdf8,#a78bfa,#f472b6); -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
.hero p {color:#a9b4cc; margin:.5rem 0 0;}
.chip {display:inline-block; margin:14px 8px 0 0; padding:6px 14px; border-radius:99px; font-size:.78rem;
  border:1px solid #38bdf84d; color:#bae6fd;}
.card {padding:20px 24px; margin-bottom:14px; animation:up .6s ease;}
.card h3 {margin:0; padding:0;} .card p {color:#a9b4cc; margin:.4rem 0 0;}
.bar {height:10px; background:#ffffff14; border-radius:9px; overflow:hidden; margin:4px 0 14px;}
.bar div {height:100%; border-radius:9px; animation:grow 1s ease;}
.row {display:flex; justify-content:space-between; font-size:.9rem;}
@keyframes up {from{opacity:0; transform:translateY(18px)} to{opacity:1; transform:none}}
@keyframes grow {from{width:0}}
[data-testid="stFileUploaderDropzone"] {border:1.5px dashed #38bdf877; border-radius:18px; background:#38bdf80a;}
/* floating chat button */
.st-key-chatfab {position:fixed; right:24px; bottom:64px; z-index:9999; width:auto !important;}
.st-key-chatfab [data-testid="stPopover"] button {width:64px; height:64px; border-radius:50%; border:none;
  font-size:1.6rem; background:linear-gradient(135deg,#38bdf8,#a78bfa); box-shadow:0 10px 30px #38bdf866; animation:pulse 2.4s infinite;}
.st-key-chatfab [data-testid="stPopover"] button svg,
.st-key-chatfab [data-testid="stPopover"] button [data-testid="stIconMaterial"] {display:none;}
@keyframes pulse {50%{box-shadow:0 10px 45px #a78bfacc}}
.st-key-chatfab [data-testid="stPopover"] button p {font-size:1.7rem;}
[data-testid="stPopoverBody"] {width:min(390px,92vw);}
</style>""", unsafe_allow_html=True)


# ---------------- Model ----------------
@st.cache_resource(show_spinner="Model load ho raha hai...")
def load_model():
    for name in ("brain_tumor_model.keras", "best_model.keras"):
        if (BASE / name).exists():
            return keras.models.load_model(BASE / name, compile=False)
    return None


@st.cache_data
def load_classes():
    path = BASE / "class_names.json"
    if not path.exists():
        return ["glioma", "meningioma", "notumor", "pituitary"]
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("class_names", data)
    if isinstance(data, dict):  # {"0": "glioma"} or {"glioma": 0}
        if all(str(k).isdigit() for k in data):
            return [data[k] for k in sorted(data, key=int)]
        return sorted(data, key=data.get)
    return list(data)


def has_scaling_layer(layer):
    if type(layer).__name__ in ("Rescaling", "Normalization"):
        return True
    return any(has_scaling_layer(child) for child in getattr(layer, "layers", []))


def input_spec(model):
    shape = model.input_shape
    shape = shape[0] if isinstance(shape, list) else shape
    return shape[1] or 224, shape[2] or 224, shape[3] or 3


def prepare(img, model):
    h, w, c = input_spec(model)
    img = img.convert("L" if c == 1 else "RGB").resize((w, h), Image.BILINEAR)
    x = np.asarray(img, dtype="float32")
    return x[..., None] if c == 1 else x


def scale(batch, model):
    mode = PREPROCESS
    if mode == "auto":
        mode = "raw" if has_scaling_layer(model) else "divide255"
    if mode == "divide255":
        return batch / 255.0
    if mode == "minus1to1":
        return batch / 127.5 - 1.0
    if mode == "caffe":
        return batch[..., ::-1] - np.array([103.939, 116.779, 123.68], dtype="float32")
    return batch


def predict(model, batch):
    out = np.asarray(model.predict(scale(batch, model), verbose=0))
    if out.min() < 0 or not np.allclose(out.sum(axis=1), 1, atol=1e-2):  # logits -> softmax
        e = np.exp(out - out.max(axis=1, keepdims=True))
        out = e / e.sum(axis=1, keepdims=True)
    return out


def heatmap(model, x, idx, base_prob, grid=8):
    """Occlusion map: hide one patch at a time and see how much the confidence drops."""
    h, w = x.shape[:2]
    ys, xs = np.linspace(0, h, grid + 1, dtype=int), np.linspace(0, w, grid + 1, dtype=int)
    batch = np.repeat(x[None], grid * grid, axis=0)
    for i in range(grid):
        for j in range(grid):
            batch[i * grid + j, ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = x.mean()
    drop = np.clip(base_prob - predict(model, batch)[:, idx], 0, None).reshape(grid, grid)
    if drop.max() > 0:
        drop = drop / drop.max()
    m = np.asarray(Image.fromarray((drop * 255).astype("uint8")).resize((w, h), Image.BICUBIC), dtype="float32") / 255
    base = x if x.shape[-1] == 3 else np.repeat(x, 3, axis=-1)
    color = np.stack([np.full_like(m, 255), 200 * (1 - m), np.zeros_like(m)], axis=-1)
    alpha = (m * 0.6)[..., None]
    return Image.fromarray((base * (1 - alpha) + color * alpha).astype("uint8"))


# ---------------- Chatbot ----------------
def offline_answer(q):
    q = q.lower()
    for key, (title, _, text) in INFO.items():
        if key in q or title.lower() in q:
            return f"**{title}:** {text}"
    if any(w in q for w in ("use", "upload", "kaise", "chalana")):
        return "**Scan** tab mein MRI image upload karein. Result, confidence aur heatmap khud aa jayen ge."
    if any(w in q for w in ("heatmap", "map")):
        return "Heatmap dikhata hai ke image ka kon sa hissa chhupane par model ka confidence sab se zyada girta hai."
    if any(w in q for w in ("accuracy", "performance", "model")):
        return "**Model Performance** tab mein training graphs aur classification report dekhein."
    return "Main glioma, meningioma, pituitary tumor aur is app ke bare mein bata sakta hoon. Medical mashwaray ke liye doctor se milein."


def bot_answer(history, context):
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    if not key:
        return offline_answer(history[-1]["content"])
    system = ("You are the assistant inside NeuroScan AI, a student brain-MRI classification app "
              "(classes: glioma, meningioma, pituitary, no tumor). Reply briefly in the user's language "
              "(Roman Urdu or English). Give general education only, never a diagnosis or treatment plan; "
              "advise seeing a doctor. " + context)
    try:
        r = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": GROQ_MODEL, "messages": [{"role": "system", "content": system}] + history[-8:],
                  "max_completion_tokens": 900, "reasoning_effort": "low"},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or offline_answer(history[-1]["content"])
    except (requests.RequestException, KeyError, ValueError):
        return "AI service se jawab nahi mila.\n\n" + offline_answer(history[-1]["content"])


@st.fragment
def chat_widget():
    history = st.session_state.setdefault("chat", [])
    with st.container(key="chatfab"):
        with st.popover("💬"):
            st.markdown("#### 🤖 NeuroBot")
            box = st.container(height=330)
            question = st.chat_input("Sawal likhein...", key="chat_q")
            if question:
                history.append({"role": "user", "content": question})
                last = st.session_state.get("last_result", "No scan analysed yet.")
                history.append({"role": "assistant", "content": bot_answer(history, last)})
            with box:
                st.chat_message("assistant").write("Assalam o Alaikum! MRI ya is app ke bare mein poochein.")
                for msg in history:
                    st.chat_message(msg["role"]).write(msg["content"])


# ---------------- UI ----------------
st.markdown("""<div class="hero"><h1>🧠 NeuroScan AI</h1>
<p>Deep learning se brain MRI classification, confidence score aur visual heatmap ke sath.</p>
<span class="chip">4 classes</span><span class="chip">Explainable heatmap</span>
<span class="chip">Batch analysis</span><span class="chip">AI chatbot</span></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider("Low-confidence warning (%)", 40, 95, 70)
    show_map = st.toggle("Heatmap dikhayen", True)
    st.caption("Uploaded images app save nahi karti.")
    st.warning("Sirf educational project. Yeh medical diagnosis nahi hai.")

model, classes = load_model(), load_classes()
scan_tab, perf_tab, learn_tab = st.tabs(["🔬 Scan", "📊 Model Performance", "📚 Tumor Guide"])

with scan_tab:
    if model is None:
        st.error("Model file nahi mili. `brain_tumor_model.keras` ko `app.py` ke sath repo mein rakhein.")
    else:
        files = st.file_uploader("Brain MRI image(s) upload karein", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True)
        if not files:
            st.info("⬆️ Axial, coronal ya sagittal MRI ki JPG/PNG image upload karein.")
        results = []
        for f in files or []:
            try:
                img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
            except (OSError, ValueError):
                st.error(f"{f.name}: image khul nahi saki.")
                continue
            x = prepare(img, model)
            with st.spinner("Analyzing..."):
                probs = predict(model, x[None])[0]
            if len(probs) != len(classes):
                st.error("class_names.json aur model ke outputs ki tadaad match nahi karti.")
                st.stop()
            i = int(probs.argmax())
            title, color, text = info(classes[i])
            conf = float(probs[i]) * 100

            st.divider()
            left, right = st.columns([1.15, 1], gap="large")
            with left:
                if show_map:
                    a, b = st.columns(2)
                    a.image(img, caption=f.name, width="stretch")
                    with st.spinner("Heatmap ban raha hai..."):
                        b.image(heatmap(model, x, i, probs[i]), caption="Model focus", width="stretch")
                else:
                    st.image(img, caption=f.name, width="stretch")
            with right:
                st.markdown(f'<div class="card" style="border-left:6px solid {color}"><h3 style="color:{color}">{title}'
                            f' · {conf:.1f}%</h3><p>{text}</p></div>', unsafe_allow_html=True)
                for j in np.argsort(probs)[::-1]:
                    t, c, _ = info(classes[j])
                    st.markdown(f'<div class="row"><span>{t}</span><b>{probs[j] * 100:.1f}%</b></div>'
                                f'<div class="bar"><div style="width:{probs[j] * 100:.1f}%;background:{c}"></div></div>',
                                unsafe_allow_html=True)
                if conf < threshold:
                    st.warning("Confidence kam hai, is result par bharosa na karein.")

            results.append({"file": f.name, "prediction": title, "confidence_%": round(conf, 2),
                            **{f"p_{classes[k]}": round(float(p), 4) for k, p in enumerate(probs)}})

        if results:
            st.session_state["last_result"] = "Latest scan results: " + "; ".join(
                f"{r['prediction']} ({r['confidence_%']}%)" for r in results)
            st.divider()
            table = pd.DataFrame(results)
            st.subheader("📋 Summary")
            st.dataframe(table, hide_index=True, width="stretch")
            st.download_button("⬇️ Report download karein (CSV)", table.to_csv(index=False),
                               f"neuroscan_{datetime.now():%Y%m%d_%H%M}.csv", "text/csv")

with perf_tab:
    hist_path, report_path, pred_path = (BASE / n for n in (
        "training_history.json", "classification_report.txt", "brain_tumor_predictions.csv"))
    found = False
    if hist_path.exists():
        found = True
        hist = json.loads(hist_path.read_text())
        for col, metric in zip(st.columns(2), ("accuracy", "loss")):
            data = {k: v for k, v in hist.items() if k in (metric, f"val_{metric}")}
            if data:
                col.subheader(metric.title())
                col.line_chart(pd.DataFrame(data))
    if report_path.exists():
        found = True
        st.subheader("Classification report")
        st.code(report_path.read_text(), language=None)
    if pred_path.exists():
        found = True
        with st.expander("Test predictions"):
            st.dataframe(pd.read_csv(pred_path), width="stretch")
    if not found:
        st.info("Kaggle se report aur history files repo mein add karein, yahan graphs aa jayen ge.")

with learn_tab:
    for col, (title, color, text) in zip(st.columns(2) * 2, INFO.values()):
        col.markdown(f'<div class="card" style="border-top:4px solid {color}"><h3 style="color:{color}">{title}</h3>'
                     f'<p>{text}</p></div>', unsafe_allow_html=True)

chat_widget()
