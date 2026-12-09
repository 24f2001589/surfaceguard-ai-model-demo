import base64
from io import BytesIO
from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import torch
from PIL import Image

from model import build_model

NAMES = ["defect_a", "defect_b", "defect_c", "defect_d"]
LOOKS = ["small spots", "thin vertical lines", "narrow tall regions", "large wide blobs"]
# overlay colours: straw, oxide red, patina teal, temper blue
HEX = ["#E6A817", "#D1452B", "#2BA39A", "#3B6FE0"]
COLORS = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in HEX], dtype=np.float32)
MEAN, STD = 0.449, 0.226     # same normalisation as in training

# 1-SE thresholds tuned on the validation set (v9_segformer_b3_cp)
# pix_thr: pixel probability, min_area: smallest mask kept, cls_thr: presence head probability
PARAMS = {
    "defect_a": {"pix_thr": 0.5, "min_area": 100, "cls_thr": 0.2},
    "defect_b": {"pix_thr": 0.25, "min_area": 400, "cls_thr": 0.3},
    "defect_c": {"pix_thr": 0.4, "min_area": 100, "cls_thr": 0.0},
    "defect_d": {"pix_thr": 0.4, "min_area": 400, "cls_thr": 0.0},
}


# ---------- model ----------

@st.cache_resource
def load_model():
    model = build_model()
    model.load_state_dict(torch.load(Path(__file__).with_name("weights.pt"), map_location="cpu", weights_only=True))
    return model.cpu().eval()


def preprocess(gray):
    x = np.asarray(gray, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x)[None, None]            # (1, 1, 128, 800)


def predict_once(model, x):
    seg_logits, cls_logits = model(x)
    return torch.softmax(seg_logits, dim=1)[:, 1:], torch.sigmoid(cls_logits)   # drop background channel


def predict(gray):
    model = load_model()
    x = preprocess(gray)
    with torch.no_grad():
        # flip TTA: original, left-right flip, up-down flip
        seg, cls = predict_once(model, x)
        seg_h, cls_h = predict_once(model, torch.flip(x, dims=[3]))
        seg_v, cls_v = predict_once(model, torch.flip(x, dims=[2]))
    seg = ((seg + torch.flip(seg_h, dims=[3]) + torch.flip(seg_v, dims=[2])) / 3)[0].numpy()
    cls = ((cls + cls_h + cls_v) / 3)[0].numpy()

    canvas = np.stack([np.asarray(gray, dtype=np.float32)] * 3, axis=-1)
    results = []
    for k, name in enumerate(NAMES):
        p = PARAMS[name]
        hit = seg[k] > p["pix_thr"]
        found = bool(hit.sum() > p["min_area"] and cls[k] > p["cls_thr"])
        if found:
            canvas[hit] = 0.45 * canvas[hit] + 0.55 * COLORS[k]
        results.append({"found": found, "area": int(hit.sum()) if found else 0, "prob": float(cls[k])})
    return Image.fromarray(canvas.astype(np.uint8)), seg, results


def prob_map(probs, color):
    # plate grey where the model is unsure, defect colour where it is sure
    img = probs[..., None] * color[None, None, :] + (1 - probs[..., None]) * np.array([247, 248, 249])
    return Image.fromarray(img.astype(np.uint8))


# ---------- strip viewer (image + pixel ruler) ----------

def to_png(image):
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def strip(image=None):
    if image is None:
        inside = "<div class='strip-empty'>Upload a strip image below to inspect it</div>"
    else:
        data = base64.b64encode(to_png(image)).decode()
        inside = f"<img src='data:image/png;base64,{data}' alt='steel strip'>"
    ticks = "".join(f"<span>{x}</span>" for x in range(0, 801, 100))
    return f"<div class='strip'>{inside}</div><div class='ruler'></div><div class='ruler-num'>{ticks}</div>"


def report(results=None):
    rows = ""
    for k, name in enumerate(NAMES):
        if results is None:
            status, area, prob = "", "", ""
        else:
            r = results[k]
            status = "Found" if r["found"] else "Not found"
            area = f"{r['area']:,} px" if r["found"] else ""
            prob = f"{r['prob']:.0%}"
        rows += (f"<tr><td><span class='sw' style='background:{HEX[k]}'></span>{name}</td><td>{LOOKS[k]}</td>"
                 f"<td class='{'hit' if status == 'Found' else ''}'>{status}</td><td class='num'>{area}</td>"
                 f"<td class='num'>{prob}</td></tr>")
    return ("<table class='report'><thead><tr><th>Defect</th><th>Looks like</th><th>Result</th>"
            f"<th class='num'>Marked area</th><th class='num'>Presence</th></tr></thead><tbody>{rows}</tbody></table>")


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, [data-testid="stWidgetLabel"] { font-family: 'Barlow', sans-serif; }
h1, h2, h3, h4 { font-family: 'Barlow Condensed', sans-serif !important; letter-spacing: 0.01em; }
.block-container { max-width: 1500px; padding: 2.5rem 4rem 3rem 4rem; }
@media (max-width: 800px) { .block-container { padding: 1.5rem 1rem; } }
.stMarkdown p, .stMarkdown li { max-width: 68ch; line-height: 1.55; }
h1.title { font-size: 3.2rem; font-weight: 600; line-height: 1; margin: 0; padding: 0; color: #1C252C; }
p.lede { color: #5E6A74; font-size: 1.15rem; margin: 0.4rem 0 1.2rem 0; }

.strip { width: 100%; border: 1px solid #C7CED4; background: #D5DADF; line-height: 0; }
.strip img { width: 100% !important; height: auto !important; max-width: none !important; object-fit: fill !important; display: block; margin: 0 !important; }
.strip-empty { width: 100%; aspect-ratio: 800 / 128; display: flex; line-height: 1.4; align-items: center; justify-content: center;
  color: #5E6A74; font-size: 1.05rem;
  background: repeating-linear-gradient(0deg, #D9DEE2 0 2px, #CFD5DA 2px 3px, #D6DBE0 3px 6px); }
.ruler { height: 8px; margin-top: 2px;
  background: repeating-linear-gradient(90deg, #5E6A74 0 1px, transparent 1px 12.5%),
              repeating-linear-gradient(90deg, #A9B2BA 0 1px, transparent 1px 2.5%);
  background-size: 100% 8px, 100% 4px; background-repeat: no-repeat; }
.ruler-num { display: flex; justify-content: space-between; color: #5E6A74; font-size: 0.8rem;
  font-variant-numeric: tabular-nums; margin-bottom: 1.4rem; }

table.report { width: 100%; border-collapse: collapse; margin: 0 0 1rem 0; font-size: 1rem; }
table.report th { text-align: left; font-weight: 500; color: #5E6A74; border-bottom: 1px solid #A9B2BA; padding: 6px 8px; }
table.report th, table.report td { border-left: none; border-right: none; border-top: none; }
table.report td { border-bottom: 1px solid #D5DADF; padding: 7px 8px; }
button[data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 500; }
table.report .num { text-align: right; font-variant-numeric: tabular-nums; }
table.report td.hit { font-weight: 600; }
.sw { display: inline-block; width: 14px; height: 14px; margin-right: 8px; vertical-align: -2px; }
</style>
"""

# ---------- page ----------

st.set_page_config(page_title="SurfaceGuard AI", page_icon="🔍", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

st.markdown("<h1 class='title'>SurfaceGuard AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='lede'>Upload an image of a steel strip and see where the model finds surface defects.</p>",
            unsafe_allow_html=True)

tab_inspect, tab_results, tab_how, tab_data = st.tabs(["Inspect", "Results", "How it works", "Data"])

# ---------- inspect ----------
with tab_inspect:
    viewer = st.empty()
    left, right = st.columns([3, 2], gap="large")

    # right column: upload and actions
    with right:
        st.markdown("#### Inspect a strip")
        upload = st.file_uploader("Strip image (800 × 128, or the same shape)", type=["png", "jpg", "jpeg"])
        gray = None
        if upload is not None:
            image = Image.open(upload)
            if image.width * 128 != image.height * 800:
                st.error(f"This image is {image.width} × {image.height}. "
                         "The model needs a strip with the 800 : 128 shape, like the competition images.")
            else:
                gray = image.convert("L").resize((800, 128))     # width 800, height 128

        # keep the last result while the same file is loaded
        if upload is None or st.session_state.get("file_id") != upload.file_id:
            st.session_state.pop("result", None)
        if gray is not None and st.button("Inspect strip", type="primary"):
            with st.spinner("Inspecting on CPU, about 2 seconds"):
                st.session_state["result"] = predict(gray)
                st.session_state["file_id"] = upload.file_id
        result = st.session_state.get("result")
        if result is not None:
            st.download_button("Download marked image", to_png(result[0]), "surfaceguard_result.png", "image/png")
        st.caption("The model is SegFormer-B3, the best single model of this project (Kaggle score 0.71490). "
                   "It runs on a CPU here, so the 6-model ensemble from the final submission is not used.")

    # strip on top, report on the left
    with left:
        st.markdown("#### Inspection report")
        if result is None:
            viewer.markdown(strip(gray), unsafe_allow_html=True)
            st.markdown(report(), unsafe_allow_html=True)
        else:
            overlay, seg, results = result
            viewer.markdown(strip(overlay), unsafe_allow_html=True)
            st.markdown(report(results), unsafe_allow_html=True)
            if not any(r["found"] for r in results):
                st.success("No defects found on this strip.")
            with st.expander("See the probability map for each defect"):
                st.caption("Darker colour means the model is more sure, before any threshold is applied.")
                for k, name in enumerate(NAMES):
                    st.image(prob_map(seg[k], COLORS[k]), caption=name, width="stretch")

# ---------- results ----------
with tab_results:
    st.subheader("How the work is scored")
    st.latex(r"\text{Score} = 0.7 \cdot \text{Dice on defect pairs} + 0.2 \cdot \text{FP score}"
             r" + 0.1 \cdot \text{empty accuracy}")
    st.write("Every image is scored once per defect type. Predicting nothing already scores 0.30, "
             "so every false alarm on clean steel costs points.")

    st.subheader("The three final models")
    compare = pd.DataFrame({
        "Model": ["U-Net, trained from scratch", "U-Net++ with pretrained EfficientNet-B3", "SegFormer-B3 transformer",
                  "Ensemble of 6 models"],
        "Parameters": ["20.6M", "13.6M", "47.2M", ""],
        "Validation score": ["0.7350", "0.7536", "0.7692", ""],
        "Dice a / b / c / d": [".44 / .49 / .65 / .75", ".50 / .51 / .67 / .78", ".49 / .49 / .70 / .81", ""],
        "Kaggle score": ["0.67842", "0.68941", "0.71490", "0.73266"],
    })
    st.dataframe(compare, hide_index=True, width="stretch")
    st.write("The ensemble was the final submission: rank 89 of 1,429 on the Kaggle leaderboard.")

    st.subheader("How the Kaggle score grew")
    steps = pd.DataFrame({
        "Step": ["First U-Net", "Deeper U-Net", "Tversky loss", "ResNet-34", "EfficientNet-B3",
                 "U-Net++ + EMA", "SegFormer-B2", "Copy-paste", "SegFormer-B3", "3 SegFormers",
                 "4 SegFormers", "6 models"],
        "Kaggle score": [0.54913, 0.60424, 0.66585, 0.67552, 0.68788, 0.68941, 0.70800, 0.70938,
                         0.71490, 0.72656, 0.73107, 0.73266],
    }).set_index("Step")
    st.bar_chart(steps, color="#24508F", horizontal=True, sort=False, height=420)
    st.write("28 models were trained in total, all logged in Weights & Biases. "
             "The biggest single jump came from switching to a transformer (+0.019).")

# ---------- how it works ----------
with tab_how:
    st.subheader("From image to marked defects")
    st.markdown("""
1. The strip is read as one grayscale channel, 128 × 800 pixels, and normalised like the training images.
2. SegFormer-B3 cuts it into overlapping patches. Self-attention lets every patch look at the whole strip,
   and a light decoder turns the four feature maps into one mask.
3. The model gives two outputs: for every pixel a softmax over background and the four defects,
   and for the whole image a yes/no score per defect (the presence head).
4. The strip is also predicted flipped left-right and upside-down, and the three results are averaged.
5. A defect is kept only if its pixels pass a probability threshold, the marked area is big enough,
   and the presence score is high enough.
""")
    st.subheader("Thresholds used here")
    st.write("They were picked on the validation set. Among settings that scored about the same, "
             "the stricter one was kept, because the test images give more false alarms.")
    st.dataframe(pd.DataFrame(PARAMS).T.rename(columns={"pix_thr": "Pixel probability above",
                                                         "min_area": "Area above (px)",
                                                         "cls_thr": "Presence above"}), width="content")

    st.subheader("Training")
    st.markdown("""
- Pretrained on Cityscapes street scenes, then fine-tuned on the steel images.
- Loss: focal loss and Dice loss on the masks, binary cross-entropy on the presence head.
- Augmentation: flips, small shifts and zooms, brightness, blur and noise. Two extra tricks: clean steel
  pasted over parts of the image (so the model learns not to mark it), and real defects copied onto other strips.
- AdamW, batch size 16, the learning rate halves when the score stops improving, and a slow moving
  average of the weights (EMA) is the version that gets saved.
""")

# ---------- data ----------
with tab_data:
    st.subheader("The competition data")
    st.write("11,393 training images and 3,000 test images, all 128 × 800 grayscale steel strips. "
             "48% of the training images have no defect at all.")
    counts = pd.DataFrame({"Defect": NAMES, "Looks like": LOOKS,
                           "Typical size (w × h px)": ["13 × 24", "10 × 84", "18 × 87", "74 × 57"],
                           "Training images": [1081, 313, 4100, 1707]})
    st.dataframe(counts, hide_index=True, width="stretch")
    st.bar_chart(counts.set_index("Defect")[["Training images"]], color="#24508F", sort=False, height=260)
    st.write("defect_b is the rarest (313 images), so images with it were shown to the model more often in training.")
