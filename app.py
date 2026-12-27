"""
app.py - Streamlit front-end for the Explainable AI brain-MRI project.

Run:  streamlit run app.py

Tabs: Analysis | Model performance | Methodology | Limitations & ethics
Research / educational AI tool - not a medical diagnosis.
"""
import html
import io
import json
import os
import traceback
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from config import (AUTHOR, CLASS_INFO, CLASS_NAMES, CLASSIFIER_PATH, DISPLAY_NAMES,
                    HISTORY_PATH, IMG_SIZE, INSTITUTION, LOW_CONFIDENCE, METRICS_PATH,
                    MODEL_NAME, OUTPUT_DIR, PROJECT_SUBTITLE, PROJECT_TITLE)
from gradcam import GRADCAM_DISCLAIMER, GRADCAM_THRESHOLD, build_explanation_images, get_cached_model
from image_utils import assess_mri_likeness, load_image_any_format
from predict import analyze_image, format_report
from segmentation import segmentation_available
import medical_assistant

# =============================================================================
# PAGE CONFIG + STYLE
# =============================================================================
st.set_page_config(page_title=PROJECT_TITLE, page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")


def block(s):
    """Minify an HTML snippet so Markdown never treats indented lines as code."""
    return "".join(line.strip() for line in s.splitlines())


st.markdown(block("""
<style>
html, body, [class*="css"] { font-family: 'Inter','Segoe UI',system-ui,-apple-system,sans-serif; }
.block-container { max-width: 1320px; padding-top: 1.2rem; padding-bottom: 3rem; }
#MainMenu, footer, .stDeployButton, [data-testid="stDeployButton"] { visibility: hidden; display: none; }

.hero { background: linear-gradient(135deg,#0b2545 0%,#13315c 55%,#0f766e 100%);
        border-radius: 20px; padding: 30px 36px; color: #fff; margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(11,37,69,.25); }
.hero h1 { color:#fff; font-size: 2.05rem; font-weight: 800; margin: 0 0 6px 0; padding: 0; line-height:1.2; }
.hero .sub { color:#cbd5e1; font-size: 1.05rem; margin-bottom: 14px; }
.hero .meta { color:#94a3b8; font-size: .9rem; margin-top: 12px; }
.chip { display:inline-block; background: rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.22);
        color:#e2e8f0; border-radius:999px; padding:4px 12px; margin:0 8px 6px 0; font-size:.8rem; font-weight:600; }

.pipeline { display:flex; gap:10px; margin: 6px 0 18px 0; flex-wrap:wrap; }
.step { flex:1; min-width:150px; background:#fff; border:1px solid #e2e8f0; border-radius:14px;
        padding:12px 14px; box-shadow:0 1px 3px rgba(15,23,42,.05); }
.step .n { color:#0f766e; font-weight:800; font-size:.75rem; letter-spacing:.06em; }
.step .t { color:#0f172a; font-weight:700; font-size:.95rem; }
.step .d { color:#64748b; font-size:.8rem; }

.card { background:#fff; border:1px solid #e2e8f0; border-radius:16px; padding:18px 22px;
        box-shadow:0 1px 3px rgba(15,23,42,.05); margin-bottom:14px; color:#1e293b; }
.card h4 { margin:0 0 8px 0; color:#0f172a; font-size:1.02rem; }
.card p, .card li { color:#334155; font-size:.95rem; line-height:1.6; }
.card table { width:100%; border-collapse:collapse; }
.card td { padding:6px 0; font-size:.92rem; color:#334155; border-bottom:1px solid #f1f5f9; }
.card td:first-child { color:#64748b; width:42%; }

.section { font-size:1.35rem; font-weight:800; color:#0f172a; margin: 22px 0 10px 0; }
.section small { font-weight:500; color:#64748b; font-size:.85rem; margin-left:8px; }

.banner { border-radius:16px; padding:20px 26px; margin: 8px 0 14px 0; border:1px solid; border-left-width:8px; }
.banner.tumor { background:#fff7ed; border-color:#fdba74; border-left-color:#ea580c; }
.banner.clear { background:#ecfdf5; border-color:#86efac; border-left-color:#059669; }
.banner .lbl { font-size:.78rem; font-weight:700; letter-spacing:.08em; color:#64748b; text-transform:uppercase; }
.banner .val { font-size:2rem; font-weight:800; color:#0f172a; line-height:1.15; }
.banner .desc { color:#475569; margin-top:4px; font-size:.95rem; }
.pill { display:inline-block; border-radius:999px; padding:3px 12px; font-size:.78rem; font-weight:700; margin-left:10px; vertical-align:middle; }
.pill.warn { background:#fef3c7; color:#92400e; }
.pill.ok { background:#d1fae5; color:#065f46; }
.pill.info { background:#e0f2fe; color:#075985; }

.bar-row { display:flex; align-items:center; gap:12px; margin:9px 0; }
.bar-label { width:120px; font-weight:600; color:#0f172a; font-size:.92rem; }
.bar-track { flex:1; background:#e8eef5; border-radius:8px; height:16px; overflow:hidden; }
.bar-fill { height:100%; border-radius:8px; }
.bar-val { width:70px; text-align:right; font-variant-numeric: tabular-nums; color:#334155; font-weight:600; font-size:.9rem; }

[data-testid="stMetric"] { background:#fff; border:1px solid #e2e8f0; border-radius:14px; padding:14px 18px;
                           box-shadow:0 1px 3px rgba(15,23,42,.05); }
[data-testid="stMetricLabel"] p { color:#64748b; font-weight:600; }
[data-testid="stMetricValue"] { color:#0f172a; font-weight:800; }
.stTabs [data-baseweb="tab-list"] { gap:6px; border-bottom:1px solid #e2e8f0; }
.stTabs [data-baseweb="tab"] { font-weight:700; padding:10px 18px; }
[data-testid="stImage"] img { border-radius:12px; }
.stButton > button { border-radius:10px; font-weight:700; }
.footer { text-align:center; color:#64748b; font-size:.82rem; margin-top:26px; }
</style>
"""), unsafe_allow_html=True)


# =============================================================================
# HELPERS
# =============================================================================
def esc(x):
    return html.escape(str(x))


def show_image(img, caption=None):
    """Version-proof 'fill the column' image."""
    try:
        st.image(img, caption=caption, width="stretch")
    except Exception:
        st.image(img, caption=caption, use_container_width=True)


def show_df(df):
    try:
        st.dataframe(df, width="stretch")
    except Exception:
        st.dataframe(df, use_container_width=True)


def stretch_button(label, **kw):
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:
        return st.button(label, use_container_width=True, **kw)


def section(title, sub=""):
    small = f"<small>{esc(sub)}</small>" if sub else ""
    st.markdown(f'<div class="section">{esc(title)}{small}</div>', unsafe_allow_html=True)


def card(title, body_html):
    st.markdown(block(f'<div class="card"><h4>{title}</h4>{body_html}</div>'), unsafe_allow_html=True)


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@st.cache_resource(show_spinner="Loading MobileNetV2 model…")
def get_model():
    return get_cached_model()


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def reset_analysis():
    st.session_state.analysis_result = None
    st.session_state.chat_history = []
    st.session_state.pending_question = None


for key, default in (("analysis_result", None), ("chat_history", []),
                     ("pending_question", None), ("file_key", None)):
    if key not in st.session_state:
        st.session_state[key] = default

MODEL_READY = os.path.exists(CLASSIFIER_PATH)

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    threshold = st.slider(
        "Grad-CAM highlight threshold", 0.30, 0.90, float(GRADCAM_THRESHOLD), 0.05,
        help="Higher = tighter highlighted region. Changes apply instantly after an analysis.")
    st.divider()

    st.markdown("### 🖥️ System status")
    st.markdown(
        f"{'🟢' if MODEL_READY else '🔴'} **Classifier** — "
        f"{'model file found' if MODEL_READY else 'model file missing'}")
    st.markdown(f"{'🟢' if segmentation_available() else '⚪'} **Segmentation** — "
                f"{'installed' if segmentation_available() else 'not installed (optional)'}")
    st.markdown(f"{'🟢' if medical_assistant.llm_configured() else '🟡'} **Assistant** — "
                f"{'LLM connected' if medical_assistant.llm_configured() else 'built-in knowledge base'}")
    st.divider()

    st.markdown("### 🧠 Model")
    st.caption(MODEL_NAME)
    st.markdown(f"Input: **{IMG_SIZE[0]}×{IMG_SIZE[1]}** · Classes: **{len(CLASS_NAMES)}**")
    st.markdown("Dataset: **Brain MRI Tumor Dataset**")
    st.divider()
    st.caption("Educational and research prototype. AI output must not be treated as a "
               "medical diagnosis.")

# =============================================================================
# HERO
# =============================================================================
st.markdown(block(f"""
<div class="hero">
  <h1>🧠 {esc(PROJECT_TITLE)}</h1>
  <div class="sub">{esc(PROJECT_SUBTITLE)}</div>
  <span class="chip">4-class MRI classifier</span>
  <span class="chip">Grad-CAM explainability</span>
  <span class="chip">Confidence ≠ tumor size</span>
  <span class="chip">Educational AI assistant</span>
  <div class="meta">Presented by <b>{esc(AUTHOR)}</b> · {esc(INSTITUTION)}</div>
</div>
"""), unsafe_allow_html=True)

tab_analysis, tab_perf, tab_method, tab_limits = st.tabs(
    ["🔬 Analysis", "📊 Model performance", "🧭 Methodology", "⚖️ Limitations & ethics"])


# =============================================================================
# RESULT RENDERING
# =============================================================================
def render_banner(r):
    tumor = r["tumor_detected"]
    cls = "tumor" if tumor else "clear"
    pill = ('<span class="pill warn">LOW CONFIDENCE</span>' if r["low_confidence"]
            else '<span class="pill ok">CONFIDENCE OK</span>')
    desc = CLASS_INFO[r["predicted_class"]]
    st.markdown(block(f"""
    <div class="banner {cls}">
      <div class="lbl">AI classification result</div>
      <div class="val">{esc(r['display_class'])} {pill}</div>
      <div class="desc">{esc(desc)} This is a model prediction, not a diagnosis.</div>
    </div>"""), unsafe_allow_html=True)


def render_kpis(r):
    ru_name, ru_p = r["runner_up"]
    if r["segmentation_available"] and r["tumor_percentage"] is not None:
        area = f"{r['tumor_percentage']:.2f}%"
    elif not r["tumor_detected"]:
        area = "0%"
    else:
        area = "Not measured"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted class", r["display_class"])
    c2.metric("Classification confidence", f"{r['confidence'] * 100:.2f}%",
              help="Probability of the chosen class. NOT tumor size or severity.")
    c3.metric("Runner-up", f"{DISPLAY_NAMES[ru_name]} · {ru_p * 100:.1f}%")
    c4.metric("Tumor area", area,
              help="Only measured when a real segmentation model is installed.")


def render_gradcam(r, rgb):
    imgs = r["images"]
    if r["tumor_detected"]:
        st.info(GRADCAM_DISCLAIMER + "  The red region shows where the model looked, "
                "not where the tumor boundary is.")
        cols = st.columns(4)
        for col, (key, cap) in zip(cols, (("original", "Original MRI"),
                                          ("heatmap", "Grad-CAM heatmap"),
                                          ("highlight", "Model-highlighted region"),
                                          ("overlay", "Heatmap overlay"))):
            with col:
                show_image(imgs[key], cap)
        st.caption(f"Layer: `{r['gradcam_layer']}` · threshold {r['threshold']:.2f} · "
                   f"{r['preprocessing']}")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download highlighted image (PNG)", png_bytes(imgs["highlight"]),
                           "model_highlight.png", "image/png")
        d2.download_button("⬇️ Download heatmap (PNG)", png_bytes(imgs["heatmap"]),
                           "gradcam_heatmap.png", "image/png")
    else:
        c1, c2 = st.columns([1, 1.3])
        with c1:
            show_image(imgs["original"], "Original MRI (nothing highlighted)")
        with c2:
            card("Why is nothing highlighted?",
                 "<p>The classifier selected the <b>No Tumor</b> class. Highlighting a region "
                 "would wrongly suggest that something abnormal was found, so this application "
                 "shows Grad-CAM <b>only for tumor-associated predictions</b>.</p>"
                 "<p>This does not prove that every possible condition is excluded.</p>")

    if r["segmentation_available"]:
        section("Tumor segmentation", "real U-Net mask")
        s1, s2 = st.columns(2)
        with s1:
            show_image(imgs["seg_mask"], "Segmentation mask")
        with s2:
            show_image(imgs["seg_overlay"], "Segmentation overlay")
    elif r["tumor_detected"]:
        st.caption("ℹ️ Tumor area is not measured: it requires a segmentation model trained on "
                   "expert-drawn masks (optional `train_segmentation.py`).")


def render_probabilities(r):
    rows = []
    for name, p in sorted(r["probabilities"].items(), key=lambda kv: -kv[1]):
        top = name == r["predicted_class"]
        color = ("#ea580c" if r["tumor_detected"] else "#059669") if top else "#94a3b8"
        rows.append(f"""<div class="bar-row"><div class="bar-label">{esc(DISPLAY_NAMES[name])}</div>
        <div class="bar-track"><div class="bar-fill" style="width:{p * 100:.1f}%;background:{color}"></div></div>
        <div class="bar-val">{p * 100:.2f}%</div></div>""")
    card("Softmax probabilities for the four classes", "".join(rows))
    st.caption("Probabilities sum to 100%. They express the model's relative preference between "
               f"classes - they are not a tumor measurement. Low-confidence threshold: {LOW_CONFIDENCE:.0%}.")


def render_guidance(r):
    if r["tumor_detected"]:
        card("Recommended next steps",
             "<ol><li><b>Arrange professional medical review</b> - take the original MRI and "
             "radiology report to a qualified doctor.</li>"
             "<li><b>Do not change treatment independently</b> - never start, stop or change "
             "medication based on this application.</li>"
             "<li><b>Keep your records</b> - MRI images, reports and previous scans.</li>"
             "<li><b>Monitor symptoms</b> - report new or worsening neurological symptoms.</li>"
             "<li><b>General health</b> - regular sleep, balanced nutrition, hydration and "
             "activity as advised by your clinician.</li>"
             "<li><b>Safety</b> - seek advice before driving if seizures or dizziness occur.</li></ol>")
    else:
        card("General guidance",
             "<ul><li>The classifier selected <b>No Tumor</b> for this image.</li>"
             "<li>Continue routine medical care and keep the official MRI report.</li>"
             "<li>If symptoms persist or change, consult a healthcare professional even when "
             "the AI predicts No Tumor.</li></ul>")
    st.error("🚨 **Seek urgent medical attention for:** a first or prolonged seizure · loss of "
             "consciousness · sudden weakness or numbness · new difficulty speaking · severe "
             "sudden headache · severe confusion · rapidly worsening neurological symptoms.")


def build_report(r, filename):
    return format_report(r, filename) + f"\n\nGenerated: {datetime.now():%Y-%m-%d %H:%M:%S}"


def render_report(r, filename):
    report = build_report(r, filename)
    st.code(report, language="text")
    st.download_button("⬇️ Download report (.txt)", report,
                       f"mri_report_{datetime.now():%Y%m%d_%H%M%S}.txt", "text/plain")


def render_assistant(r):
    st.caption("Ask about the result, Grad-CAM, confidence, precautions or tumor types. "
               f"Answer source: **{medical_assistant.SOURCE_LLM if medical_assistant.llm_configured() else medical_assistant.SOURCE_BUILTIN}**.")
    quick = ["What does this result mean?", "What does the highlighted area mean?",
             "Does confidence mean tumor size?", "What precautions should I take?"]
    cols = st.columns(len(quick))
    for col, q in zip(cols, quick):
        with col:
            if stretch_button(q, key=f"quick_{q}"):
                st.session_state.pending_question = q

    question = st.session_state.pending_question
    if question is not None:
        st.session_state.pending_question = None
    else:
        question = st.chat_input("Ask a question about this analysis…")

    if question:
        history = list(st.session_state.chat_history)          # excludes the new question
        try:
            answer, source = medical_assistant.answer_with_source(question, r, history)
        except Exception as e:
            answer, source = ("The assistant hit an error. Please review the results above.\n\n"
                              f"`{e}`"), "error"
        st.session_state.chat_history.append({"role": "user", "content": question})
        st.session_state.chat_history.append({"role": "assistant", "content": answer,
                                              "source": source})

    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["role"] == "assistant" and m.get("source"):
                st.caption(f"Source: {m['source']}")


# =============================================================================
# TAB 1 - ANALYSIS
# =============================================================================
with tab_analysis:
    st.markdown(block("""
    <div class="pipeline">
      <div class="step"><div class="n">STEP 1</div><div class="t">Upload MRI</div><div class="d">JPG · PNG · BMP · TIFF · DICOM</div></div>
      <div class="step"><div class="n">STEP 2</div><div class="t">Preprocess</div><div class="d">224×224 · scale 1/255</div></div>
      <div class="step"><div class="n">STEP 3</div><div class="t">MobileNetV2</div><div class="d">4-class softmax</div></div>
      <div class="step"><div class="n">STEP 4</div><div class="t">Grad-CAM</div><div class="d">where the model looked</div></div>
      <div class="step"><div class="n">STEP 5</div><div class="t">Explain</div><div class="d">assistant + report</div></div>
    </div>"""), unsafe_allow_html=True)

    if not MODEL_READY:
        st.error("**The trained classifier was not found.**")
        st.code("# 1. put the dataset in dataset/Training and dataset/Testing\n"
                "python train_model.py --epochs 10 --finetune-epochs 10\n"
                "python evaluate_model.py\n"
                "streamlit run app.py", language="bash")
        st.caption(f"Expected model file: {CLASSIFIER_PATH}")

    section("1 · Upload a brain MRI slice")
    uploaded = st.file_uploader(
        "Choose an MRI image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "dcm"],
        help="Single 2-D brain MRI slice. Everything is processed locally.")

    if uploaded is None:
        if st.session_state.file_key is not None:
            st.session_state.file_key = None
            reset_analysis()
        st.info("Upload an MRI image to begin. Try one image from each class in "
                "`dataset/Testing/` for your demonstration.")
    else:
        raw = uploaded.getvalue()
        file_key = f"{uploaded.name}:{len(raw)}"
        if st.session_state.file_key != file_key:          # new image -> drop stale results
            st.session_state.file_key = file_key
            reset_analysis()

        try:
            preview = load_image_any_format(raw)
        except Exception as e:
            st.error("The selected file could not be decoded as a medical image.")
            with st.expander("Technical details"):
                st.code(str(e))
            preview = None

        if preview is not None:
            notes = assess_mri_likeness(preview)
            left, right = st.columns([1, 1.15])
            with left:
                show_image(preview, "Uploaded MRI")
            with right:
                card("Image information", f"""<table>
                    <tr><td>File name</td><td><b>{esc(uploaded.name)}</b></td></tr>
                    <tr><td>File size</td><td>{len(raw) / 1024:.1f} KB</td></tr>
                    <tr><td>Dimensions</td><td>{preview.shape[1]} × {preview.shape[0]} px</td></tr>
                    <tr><td>Channels</td><td>{preview.shape[2]}</td></tr>
                    <tr><td>Model input</td><td>{IMG_SIZE[0]} × {IMG_SIZE[1]} (resized)</td></tr></table>""")
                for n in notes:
                    st.warning(n)
                if notes:
                    st.caption("The classifier can only answer with one of four brain-MRI classes, "
                               "so it will give a confident-looking answer even for non-MRI images.")
                if stretch_button("🔍 Analyze MRI", type="primary", disabled=not MODEL_READY):
                    try:
                        with st.spinner("Running MobileNetV2 classification and Grad-CAM…"):
                            result = analyze_image(raw, model=get_model(), threshold=threshold)
                        st.session_state.analysis_result = result
                        st.session_state.chat_history = []
                    except Exception as e:
                        st.error("MRI analysis failed.")
                        with st.expander("Technical details"):
                            st.code(f"{e}\n\n{traceback.format_exc()}")

    result = st.session_state.analysis_result
    if result is not None and uploaded is not None:
        # re-threshold instantly when the slider changes (no second forward pass needed)
        if result["tumor_detected"] and abs(result["threshold"] - threshold) > 1e-6:
            imgs, mask = build_explanation_images(result["images"]["original"], result["cam"], threshold)
            result["images"].update(imgs)
            result["highlight_mask"] = mask
            result["threshold"] = float(threshold)

        section("2 · Results")
        render_banner(result)
        if result["low_confidence"]:
            st.warning(f"Confidence is below {LOW_CONFIDENCE:.0%}. The model is uncertain - "
                       "treat this prediction with extra caution.")
        for n in result["input_warnings"]:
            st.warning(n)
        render_kpis(result)
        st.caption(f"Inference time: {result['inference_ms']:.0f} ms")

        section("3 · Explanation", "why did the model decide this?")
        t1, t2, t3, t4 = st.tabs(["🔍 Grad-CAM", "📈 Class probabilities",
                                  "🛡️ Guidance", "📄 Report"])
        with t1:
            render_gradcam(result, result["images"]["original"])
        with t2:
            render_probabilities(result)
        with t3:
            render_guidance(result)
        with t4:
            render_report(result, uploaded.name)

        section("4 · AI Medical Education Assistant")
        render_assistant(result)

# =============================================================================
# TAB 2 - MODEL PERFORMANCE
# =============================================================================
with tab_perf:
    metrics = load_json(METRICS_PATH)
    section("Held-out test performance", "computed on the Testing folder, never used for training")
    if not metrics:
        st.info("No evaluation results yet. Run `python evaluate_model.py` after training - "
                "accuracy, per-class metrics, the confusion matrix and failure cases will appear here.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        k2.metric("Macro F1-score", f"{metrics['macro_f1']:.3f}")
        k3.metric("Test images", f"{metrics['n_test']:,}")
        k4.metric("Misclassified", f"{metrics['n_misclassified']:,}")

        rows = []
        for c in metrics["class_names"]:
            m = metrics["per_class"][c]
            rows.append({"Class": DISPLAY_NAMES[c], "Precision": m["precision"],
                         "Recall": m["recall"], "F1-score": m["f1-score"],
                         "Support": int(m["support"])})
        df = pd.DataFrame(rows).set_index("Class")
        show_df(df.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}))

        cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
        cv_path = os.path.join(OUTPUT_DIR, "training_curves.png")
        if os.path.exists(cm_path):
            section("Confusion matrix")
            show_image(cm_path)
        if os.path.exists(cv_path):
            section("Training curves")
            show_image(cv_path)

        wrong = metrics.get("misclassified_examples", [])
        if wrong:
            with st.expander(f"Failure analysis - first {len(wrong)} misclassified test images"):
                wdf = pd.DataFrame(wrong)
                wdf["confidence"] = (wdf["confidence"] * 100).round(1).astype(str) + "%"
                show_df(wdf)
                st.caption("Discuss these in your presentation: which classes are confused, and "
                           "was the model confident when it was wrong?")
        st.caption(f"Evaluation generated {metrics.get('generated', '-')}")

    hist = load_json(HISTORY_PATH)
    if hist:
        with st.expander("Training configuration"):
            s1 = hist.get("stage1", {})
            s2 = hist.get("stage2", {})
            best = max(s1.get("val_accuracy", [0]) + s2.get("val_accuracy", [0]))
            st.markdown(f"- Trained: **{hist.get('trained_at', '-')}**\n"
                        f"- Stage 1 (head only): **{len(s1.get('loss', []))}** epochs, Adam 1e-3\n"
                        f"- Stage 2 (fine-tune top 30 layers): **{len(s2.get('loss', []))}** epochs, Adam 1e-5\n"
                        f"- Best validation accuracy: **{best * 100:.2f}%**\n"
                        f"- Augmentation: rotation ±20°, zoom ±20%, horizontal flip, small shifts")

# =============================================================================
# TAB 3 - METHODOLOGY
# =============================================================================
with tab_method:
    section("Methodology")
    c1, c2 = st.columns(2)
    with c1:
        card("Dataset", "<p>Brain MRI Tumor Dataset (four folders: glioma, meningioma, no tumor, "
             "pituitary). 80% of <code>Training/</code> is used for training, 20% for validation; "
             "<code>Testing/</code> is kept untouched for the final evaluation.</p>")
        card("Model", "<p><b>MobileNetV2</b> pretrained on ImageNet, with global average pooling, "
             "dropout (0.3) and a 4-unit softmax layer. Stage 1 trains the head; stage 2 fine-tunes "
             "the top 30 layers at a low learning rate with frozen BatchNorm statistics.</p>")
        card("Preprocessing", "<p>Every image is resized to 224×224 (bilinear) and scaled by 1/255. "
             "Training and inference call the <b>same</b> constants from <code>config.py</code>, so the "
             "model never sees differently-processed images at test time.</p>")
    with c2:
        card("Explainability - Grad-CAM", "<p>Gradients of the predicted class score with respect to "
             "the last convolutional feature map (<code>out_relu</code>) are averaged into channel "
             "weights. The weighted sum, ReLU-filtered and up-sampled, shows which regions increased "
             "the score. We smooth it, remove background, and keep the strongest connected regions.</p>")
        card("Three things that must not be confused",
             "<ul><li><b>Confidence</b> - probability of the chosen class; not size or severity.</li>"
             "<li><b>Grad-CAM</b> - where the model looked; not a tumor boundary.</li>"
             "<li><b>Tumor area</b> - needs a segmentation model trained on expert masks.</li></ul>")
        card("Safety design", "<ul><li>No highlight for the No Tumor class.</li>"
             "<li>Low-confidence and non-MRI warnings.</li>"
             "<li>Class-order verification between training and inference.</li>"
             "<li>Assistant rules forbid diagnosis, prescriptions and confidence-as-size claims.</li></ul>")

# =============================================================================
# TAB 4 - LIMITATIONS
# =============================================================================
with tab_limits:
    section("Limitations & ethical considerations")
    card("Known limitations",
         "<ul><li>Trained on a single public dataset; <b>no external or clinical validation</b>.</li>"
         "<li>Operates on 2-D slices, not full 3-D volumes, and ignores clinical history.</li>"
         "<li>May be confidently wrong on non-brain, low-quality or unusual scanner images.</li>"
         "<li>Possible dataset bias (scanner, protocol, slice orientation, population).</li>"
         "<li>Grad-CAM is a coarse, approximate explanation and can highlight irrelevant areas.</li>"
         "<li>Tumor area is unavailable without a mask-trained segmentation model.</li></ul>")
    card("Ethical use",
         "<ul><li>This is an <b>educational / research prototype</b>, not a medical device.</li>"
         "<li>It must never replace a radiologist, clinician or official report.</li>"
         "<li>Images are processed locally; nothing is stored by the app.</li>"
         "<li>The optional LLM assistant sends only the question and summary of the result, never the image.</li></ul>")
    card("Future work",
         "<ul><li>Train a U-Net on BraTS / Figshare masks for real tumor-area estimates.</li>"
         "<li>External validation on other hospitals' data and calibration of probabilities.</li>"
         "<li>3-D volumetric models and uncertainty estimation (e.g. MC-Dropout).</li>"
         "<li>Compare with other backbones (EfficientNet, ResNet, ViT).</li></ul>")

st.markdown(f'<div class="footer">{esc(PROJECT_TITLE)} · Educational and research prototype · '
            'AI output is not a medical diagnosis.</div>', unsafe_allow_html=True)