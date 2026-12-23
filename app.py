"""NeuroScan AI: brain tumor MRI web app. Educational project, not a medical device."""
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
DESIGN = "A"  # "A" Emerald Mint, "B" Plum Coral, "C" Indigo Sky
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


# ---------------- Chatbot ----------------
def offline_answer(q):
    q = q.lower()
    for key, (title, _, text) in INFO.items():
        if key in q or title.lower() in q:
            return f"**{title}:** {text}"
    if any(w in q for w in ("use", "upload", "kaise", "chalana")):
        return "MRI image upload karein. Disease type, percentage aur graphs khud aa jayen ge."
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



# ---------------- Design ----------------
THEMES = {
    "A": dict(bg="#f2fbf7", card="#ffffff", text="#0f2e25", muted="#5b7a70", c1="#047857", c2="#34d399", line="#d5efe4"),
    "B": dict(bg="#1a1025", card="#27183a", text="#fdf2f8", muted="#c4a9c9", c1="#ff6b6b", c2="#ffb347", line="#412a5a"),
    "C": dict(bg="#f3f4ff", card="#ffffff", text="#1e1b4b", muted="#6b6f99", c1="#4f46e5", c2="#06b6d4", line="#e0e3fb"),
}
T = THEMES[DESIGN]
COLORS = {"glioma": "#f43f5e", "meningioma": "#f59e0b", "notumor": "#10b981", "pituitary": "#8b5cf6"}

st.set_page_config(page_title="NeuroScan AI", page_icon="🧠", layout="wide", initial_sidebar_state="collapsed")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
.stApp {background:BG; color:TEXT; font-family:'Plus Jakarta Sans',sans-serif;}
.stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp label {color:TEXT; font-family:'Plus Jakarta Sans',sans-serif;}
header[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {display:none;}
.block-container {max-width:1080px; padding-top:3.5rem; padding-bottom:7rem;}
.nav {display:flex; justify-content:space-between; align-items:center; padding:14px 24px; border-radius:18px;
  background:CARD; border:1px solid LINE; margin-bottom:22px; font-weight:800; font-size:1.25rem;}
.pill {font-size:.75rem; font-weight:600; padding:6px 14px; border-radius:99px; color:#fff;
  background:linear-gradient(90deg,C1,C2);}
.hero {text-align:center; padding:26px 16px;}
.hero h1 {font-size:2.5rem; font-weight:800; padding:0;}
.hero p, .muted {color:MUTED !important;}
.banner {border-radius:26px; padding:34px; background:linear-gradient(120deg,C1,C2); margin-bottom:20px;}
.banner h1, .banner p {color:#fff !important; margin:0; padding:0;}
.card {background:CARD; border:1px solid LINE; border-radius:22px; padding:22px; margin-bottom:16px;
  box-shadow:0 12px 32px #0000000f; animation:up .6s ease;}
.card h2, .card h4 {margin:0 0 6px; padding:0;}
[data-testid="stFileUploaderDropzone"] {background:CARD; border:2px dashed C1; border-radius:22px; padding:30px;}
[data-testid="stFileUploaderDropzone"] * {color:TEXT;}
[data-testid="stFileUploaderDropzone"] button {background:linear-gradient(90deg,C1,C2); border:none;}
[data-testid="stFileUploaderDropzone"] button * {color:#fff !important;}
[data-testid="stFileChip"] * {color:TEXT;}
[data-testid="stImage"] img {border-radius:22px;}
.track {height:12px; border-radius:9px; background:LINE; margin:5px 0 14px; overflow:hidden;}
.track div {height:100%; border-radius:9px; animation:grow 1s ease;}
.row {display:flex; justify-content:space-between; font-size:.92rem;}
.donut {width:190px; height:190px; border-radius:50%; margin:10px auto; display:grid; place-items:center;}
.donut>div {width:136px; height:136px; border-radius:50%; background:CARD; display:grid; place-content:center; text-align:center;}
.big {font-size:2rem; font-weight:800;}
.gauge {width:260px; height:130px; overflow:hidden; margin:8px auto 0; position:relative;}
.gauge i {position:absolute; left:0; top:0; width:260px; height:260px; border-radius:50%; transform:rotate(-90deg);}
.gauge b {position:absolute; left:34px; top:34px; width:192px; height:192px; border-radius:50%; background:CARD;}
.cols {display:flex; align-items:flex-end; gap:18px; height:230px;}
.col {flex:1; display:flex; flex-direction:column; justify-content:flex-end; align-items:center; height:100%; font-size:.78rem;}
.col div {width:70%; max-width:90px; border-radius:12px 12px 4px 4px; animation:rise 1s ease; min-height:4px;}
.tiles {display:grid; grid-template-columns:repeat(4,1fr); gap:14px;}
.tiles .card {text-align:center; padding:16px 8px;}
.ring {width:84px; height:84px; border-radius:50%; margin:0 auto 8px; display:grid; place-items:center;}
.ring span {width:64px; height:64px; border-radius:50%; background:CARD; display:grid; place-items:center; font-weight:800; font-size:.85rem;}
@media (max-width:700px) {.tiles {grid-template-columns:repeat(2,1fr);}}
@keyframes up {from{opacity:0; transform:translateY(16px)}}
@keyframes grow {from{width:0}}
@keyframes rise {from{height:0}}
.st-key-chatfab {position:fixed; right:24px; bottom:64px; z-index:9999; width:auto !important;}
.st-key-chatfab [data-testid="stPopover"] button {width:64px; height:64px; border-radius:50%; border:none;
  background:linear-gradient(135deg,C1,C2); box-shadow:0 10px 30px #00000040;}
.st-key-chatfab [data-testid="stPopover"] button p {font-size:1.7rem;}
.st-key-chatfab [data-testid="stPopover"] button [data-testid="stIconMaterial"] {display:none;}
[data-testid="stPopoverBody"] {width:min(390px,92vw);}
.nav {font-size:2rem; padding:20px 30px;}
.hero h1 {font-size:clamp(2.4rem,6vw,4rem); line-height:1.15;
  background:linear-gradient(90deg,C1,C2); -webkit-background-clip:text; -webkit-text-fill-color:transparent;}
.hero p {font-size:1.25rem;}
.card h2 {font-size:2.6rem;} .card h4 {font-size:1.7rem;}
.pie {width:200px; height:200px; border-radius:50%; margin:14px auto 22px;}
.dot {display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:8px;}
.card svg {display:block; max-width:420px; margin:0 auto;}
.masthead {text-align:center; padding:42px 24px 36px; border-radius:30px; margin-bottom:14px;
  background:linear-gradient(130deg,#022c22,#047857 55%,#34d399); box-shadow:0 20px 45px #04785745; animation:up .7s ease;}
.masthead .logo {width:82px; height:82px; margin:0 auto 14px; border-radius:24px; display:grid; place-items:center;
  font-size:2.8rem; background:#ffffff24; border:1px solid #ffffff55;}
.masthead .title {color:#fff; font-size:clamp(2.2rem,5.6vw,3.8rem); font-weight:800; line-height:1.12; letter-spacing:-.02em;}
.masthead .sub {display:inline-block; margin-top:16px; padding:8px 22px; border-radius:99px; color:#ecfdf5;
  font-size:1.05rem; font-weight:600; background:#ffffff1f; border:1px solid #ffffff45;}
.hero h1 {font-size:clamp(1.8rem,3.6vw,2.4rem);}
</style>"""
for token in ("bg", "card", "text", "muted", "line", "c1", "c2"):
    CSS = CSS.replace(token.upper(), T[token])
st.markdown(CSS, unsafe_allow_html=True)


def html(code):
    st.markdown(code, unsafe_allow_html=True)


def donut(rows):
    start, parts = 0.0, []
    for _, p, c in rows:
        parts.append(f"{c} {start:.2f}% {start + p:.2f}%")
        start += p
    return (f'<div class="donut" style="background:conic-gradient({",".join(parts)})"><div>'
            f'<span class="big">{rows[0][1]:.1f}%</span><span class="muted">confidence</span></div></div>')


def bars(rows):
    return "".join(f'<div class="row"><span>{n}</span><b>{p:.1f}%</b></div>'
                   f'<div class="track"><div style="width:{p:.1f}%;background:{c}"></div></div>' for n, p, c in rows)


def columns(rows):
    return '<div class="cols">' + "".join(
        f'<div class="col"><b>{p:.1f}%</b><div style="height:{p * .75:.1f}%;background:{c}"></div>{n}</div>'
        for n, p, c in rows) + "</div>"


def pie(rows):
    start, parts = 0.0, []
    for _, p, c in rows:
        parts.append(f"{c} {start:.2f}% {start + p:.2f}%")
        start += p
    legend = "".join(f'<div class="row" style="gap:18px"><span><span class="dot" style="background:{c}"></span>{n}</span>'
                     f'<b>{p:.1f}%</b></div>' for n, p, c in rows)
    return f'<div class="pie" style="background:conic-gradient({",".join(parts)})"></div>{legend}'


def radar(rows):
    pos = [(0, -1), (1, 0), (0, 1), (-1, 0)]

    def pts(values):
        return " ".join(f"{200 + x * v:.1f},{150 + y * v:.1f}" for (x, y), v in zip(pos, values))

    grid = "".join(f'<polygon points="{pts([r] * 4)}" fill="none" stroke="{T["line"]}" stroke-width="1.5"/>'
                   for r in (25, 50, 75, 100))
    axes = "".join(f'<line x1="200" y1="150" x2="{200 + x * 100}" y2="{150 + y * 100}" stroke="{T["line"]}"/>'
                   for x, y in pos)
    place = [(200, 34, "middle"), (306, 154, "start"), (200, 274, "middle"), (94, 154, "end")]
    labels = "".join(f'<text x="{x}" y="{y}" text-anchor="{a}" font-size="12" fill="{T["text"]}">{n.replace(" Tumor", "") if n != "No Tumor" else n}</text>'
                     for (n, _, _), (x, y, a) in zip(rows, place))
    shape = f'<polygon points="{pts([p for _, p, _ in rows])}" fill="{T["c2"]}55" stroke="{T["c1"]}" stroke-width="3"/>'
    return f'<svg viewBox="0 0 400 300" width="100%">{grid}{axes}{shape}{labels}</svg>'


def training_graphs():
    path = BASE / "training_history.json"
    if not path.exists():
        return
    try:
        hist = json.loads(path.read_text())
    except ValueError:
        return
    html('<div class="card"><h4>Model training graphs</h4></div>')
    for col, metric in zip(st.columns(2), ("accuracy", "loss")):
        data = {k: v for k, v in hist.items() if k in (metric, f"val_{metric}")}
        if data:
            col.markdown(f"**{metric.title()} per epoch**")
            col.line_chart(pd.DataFrame(data))


def gauge(p):
    return (f'<div class="gauge"><i style="background:conic-gradient({T["c1"]},{T["c2"]} {p / 2:.1f}%,'
            f'{T["line"]} {p / 2:.1f}% 50%,transparent 50%)"></i><b></b></div>')


def verdict(name):
    title, _, text = info(name)
    return f'<h2>{title}</h2><p class="muted">{text}</p>'


# ---------------- Page ----------------
model, classes = load_model(), load_classes()
html('<div class="masthead"><div class="logo">🧠</div><div class="title">Brain Tumor Detection Model</div>'
     '<div class="sub">NeuroScan AI · Deep Learning MRI Classifier</div></div>')

if DESIGN == "A":
    html('<div class="hero"><h1>Upload your brain MRI</h1><p>Disease type, percentage aur graphs chand seconds mein.</p></div>')
elif DESIGN == "B":
    html('<div class="banner"><h1>Brain Tumor Detection</h1><p>Ek MRI upload karein aur AI ka result dekhein.</p></div>')
else:
    html('<div class="hero" style="text-align:left;padding:4px 0"><h1>Scan Dashboard</h1><p>MRI upload karein, chaaron classes ka score dekhein.</p></div>')

if model is None:
    st.error("Model file nahi mili. `brain_tumor_model.keras` ko `app.py` ke sath rakhein.")
    st.stop()

file = st.file_uploader("MRI image upload karein", type=["jpg", "jpeg", "png"])
if file:
    try:
        img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    except (OSError, ValueError):
        st.error("Image khul nahi saki.")
        st.stop()
    with st.spinner("Analyzing..."):
        probs = predict(model, prepare(img, model)[None])[0]
    if len(probs) != len(classes):
        st.error("class_names.json aur model ke outputs ki tadaad match nahi karti.")
        st.stop()

    rows = []
    for k in np.argsort(probs)[::-1]:
        key = classes[k].lower().replace("_", "").replace(" ", "")
        rows.append((info(classes[k])[0], float(probs[k]) * 100, COLORS.get(key, T["c1"])))
    top = classes[int(probs.argmax())]
    st.session_state["last_result"] = f"Latest scan result: {rows[0][0]} ({rows[0][1]:.1f}%)"
    if rows[0][1] < 70:
        st.warning("Confidence kam hai, is result par bharosa na karein.")

    if DESIGN == "A":  # result summary with donut, then image and bars
        html(f'<div class="card" style="text-align:center">{verdict(top)}{donut(rows)}</div>')
        left, right = st.columns([1, 1.5])
        left.image(img, width="stretch")
        right.markdown(f'<div class="card"><h4>Probability breakdown</h4>{bars(rows)}</div>', unsafe_allow_html=True)
        html(f'<div class="card"><h4>Column graph</h4>{columns(rows)}</div>')
        left, right = st.columns(2)
        left.markdown(f'<div class="card"><h4>Pie chart</h4>{pie(rows)}</div>', unsafe_allow_html=True)
        right.markdown(f'<div class="card"><h4>Radar chart</h4>{radar(rows)}</div>', unsafe_allow_html=True)
        training_graphs()
    elif DESIGN == "B":  # split screen with gauge and column chart
        left, right = st.columns([1, 1.2])
        left.image(img, width="stretch")
        right.markdown(f'<div class="card" style="text-align:center">{gauge(rows[0][1])}'
                       f'<div class="big">{rows[0][1]:.1f}%</div>{verdict(top)}</div>', unsafe_allow_html=True)
        html(f'<div class="card"><h4>Comparison graph</h4>{columns(rows)}</div>')
    else:  # dashboard tiles, image, column chart
        tiles = "".join(
            f'<div class="card"><div class="ring" style="background:conic-gradient({c} {p:.1f}%,{T["line"]} 0)">'
            f'<span>{p:.1f}%</span></div><b>{n}</b></div>' for n, p, c in rows)
        html(f'<div class="tiles">{tiles}</div>')
        left, right = st.columns([1, 1.6])
        left.image(img, width="stretch")
        right.markdown(f'<div class="card" style="border-left:8px solid {T["c1"]}"><p class="muted">Detected</p>{verdict(top)}</div>'
                       f'<div class="card">{columns(rows)}</div>', unsafe_allow_html=True)

st.caption("Sirf educational project. Yeh medical diagnosis nahi hai.")
chat_widget()
