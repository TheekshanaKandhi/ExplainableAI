"""
medical_assistant.py - AI Medical Education Assistant.

Strategy:
    1. If OPENAI_API_KEY is set (and the openai package is installed) ask the LLM, giving it
       the current analysis as context and strict safety rules.
    2. Otherwise / on any error use the built-in educational knowledge base below.

The assistant is educational only. It never diagnoses, never prescribes, and never turns
classifier confidence into tumor size.

Research / educational AI tool - not a medical diagnosis.
"""
import os
import re

try:
    from openai import OpenAI
except ImportError:                                   # optional dependency
    OpenAI = None

DISCLAIMER = ("\n\n---\n*Educational information only. This is an AI classification, "
              "not a medical diagnosis. Please consult a qualified healthcare professional.*")

SOURCE_LLM = "LLM (OpenAI)"
SOURCE_BUILTIN = "Built-in educational knowledge base"


def _clean(text):
    return "" if text is None else str(text).strip()


def llm_configured():
    return OpenAI is not None and bool(os.getenv("OPENAI_API_KEY", "").strip())


# =============================================================================
# Intent detection (regex with word boundaries; order = priority)
# =============================================================================
INTENTS = [
    ("no_highlight", [r"\bno (red|highlight|heat)", r"why (is|are) (there )?(no|nothing)",
                      r"not highlighted", r"nothing (is )?highlighted", r"where is the (red|highlight)"]),
    ("gradcam", [r"grad-?\s?cam", r"heat\s?map", r"highlight", r"\bred\b", r"explainab",
                 r"\battention\b", r"\bxai\b"]),
    ("confidence", [r"confiden", r"how (sure|certain|accurate|reliable)"]),
    ("tumor_area", [r"tumou?r (area|size|volume|percent)", r"how (big|large)", r"segment",
                    r"\bsize\b", r"\bvolume\b", r"tumou?r.*\bpercent", r"\bpercent(age)?\b.*tumou?r"]),
    ("growth", [r"\bgrow", r"\bbigger\b", r"\blarger\b", r"\bincreas", r"\bshrink", r"\bspread"]),
    ("confidence", [r"confiden", r"how (sure|certain|accurate|reliable)", r"\bprobabilit",
                    r"\bscore\b", r"\bpercent"]),
    ("urgent", [r"emergency", r"urgent", r"hospital", r"ambulance", r"when should i (go|seek|see)"]),
    ("precautions", [r"precaution", r"what should i do", r"what (can|do) i do", r"next step",
                     r"take care", r"safety", r"\bavoid\b", r"what next"]),
    ("symptoms", [r"symptom", r"warning sign", r"headache", r"seizure", r"weakness", r"numb",
                  r"\bvision\b", r"speech", r"balance", r"vomit"]),
    ("food", [r"\bfoods?\b", r"\beat", r"\bdiet", r"nutrition", r"\bmeals?\b", r"\bdrink",
              r"hydrat", r"supplement"]),
    ("exercise", [r"exercis", r"\bwalk", r"\bgym\b", r"workout", r"physical activity", r"\byoga\b",
                  r"\bsports?\b", r"\brun(ning)?\b"]),
    ("routine", [r"routine", r"\bsleep", r"lifestyle", r"\bdaily\b", r"\bstress", r"\bdriv"]),
    ("doctor", [r"\bdoctor", r"radiolog", r"neurolog", r"specialist", r"appointment",
                r"second opinion", r"consult"]),
    ("cancer", [r"cancer", r"malignan", r"benign", r"dangerous", r"serious", r"fatal",
                r"life.?threat", r"curable", r"surviv"]),
    ("tumor_type", [r"meningioma", r"glioma", r"pituitary", r"what type", r"which type"]),
    ("model_info", [r"how (does|do) (the |this )?(model|system|ai|app)", r"mobilenet", r"dataset",
                    r"\btrained\b", r"\btraining\b", r"architecture", r"deep learning",
                    r"transfer learning", r"limitation", r"\breliab"]),
    ("result", [r"result", r"prediction", r"diagnos", r"is there a tumou?r", r"do i have",
                r"what does this mean", r"summary", r"explain"]),
]


def detect_intent(question):
    q = re.sub(r"\s+", " ", _clean(question).lower())
    for name, patterns in INTENTS:
        if any(re.search(p, q) for p in patterns):
            return name
    return "general"


# =============================================================================
# Context
# =============================================================================
def build_context(result):
    r = result or {}
    try:
        conf = float(r.get("confidence", 0)) * 100
    except Exception:
        conf = 0.0
    pct = r.get("tumor_percentage")
    if pct is not None:
        area = f"{float(pct):.2f}%"
    else:
        area = "Not available"
    runner = r.get("runner_up") or ("", 0.0)
    return {
        "has_result": bool(r),
        "prediction": str(r.get("display_class", r.get("predicted_class", "Unknown"))),
        "predicted_key": str(r.get("predicted_class", "")),
        "confidence_percent": conf,
        "tumor_detected": bool(r.get("tumor_detected", False)),
        "tumor_area": area,
        "segmentation_available": bool(r.get("segmentation_available", False)),
        "gradcam_available": bool(r.get("gradcam_available", False)),
        "low_confidence": bool(r.get("low_confidence", False)),
        "runner_up": f"{runner[0]} ({float(runner[1]) * 100:.1f}%)" if runner[0] else "n/a",
    }


# =============================================================================
# Built-in knowledge base
# =============================================================================
TYPE_TEXT = {
    "meningioma": ("What is a meningioma?",
                   "A meningioma arises from the meninges, the protective membranes around the "
                   "brain and spinal cord. Many grow slowly, but their significance depends on "
                   "size, location, growth pattern and effect on nearby structures."),
    "glioma": ("What is a glioma?",
               "Gliomas are a group of tumors arising from glial (supporting) cells of the central "
               "nervous system. They vary widely in type and behaviour; imaging, clinical "
               "information and sometimes tissue examination are used to classify them."),
    "pituitary": ("What is a pituitary tumor?",
                  "A pituitary tumor is an abnormal growth in or around the pituitary gland. Some "
                  "affect hormone production, while others mainly cause symptoms through their "
                  "position near the optic nerves and other structures."),
}

URGENT_LIST = """- A first seizure, or repeated seizures without recovery
- Loss of consciousness
- Sudden weakness or numbness, especially on one side
- Sudden difficulty speaking or understanding speech
- Severe, sudden headache
- Severe confusion or a marked change in alertness
- Rapidly worsening neurological symptoms"""


def fallback_answer(question, analysis_result):
    c = build_context(analysis_result)
    intent = detect_intent(question)
    pred, conf = c["prediction"], c["confidence_percent"]
    tumor = c["tumor_detected"]
    has = c["has_result"]

    low = ("\n\n> ⚠️ The confidence is **below 60%**, so this prediction is uncertain. "
           "Treat it with extra caution." if c["low_confidence"] else "")

    if intent == "no_highlight":
        if has and not tumor:
            return ("### 🔍 Why is nothing highlighted?\n\n"
                    "The classifier selected the **No Tumor** class, so this application "
                    "deliberately shows **no** highlighted region. A red region would suggest that "
                    "something abnormal was found, which would be misleading here.\n\n"
                    "Grad-CAM is only displayed when a tumor-associated class is predicted."
                    + DISCLAIMER)
        return ("### 🔍 About the highlighted region\n\n"
                "The red region is produced by Grad-CAM and appears only for tumor-associated "
                "predictions. It marks where the classifier looked, not an exact tumor boundary."
                + DISCLAIMER)

    if intent == "gradcam":
        return ("### 🔍 What does the highlighted region mean?\n\n"
                "It is generated with **Grad-CAM**, an explainability technique that shows which "
                "image regions contributed most to the classifier's decision.\n\n"
                "**How to interpret it:**\n"
                "- It is **not** a tumor boundary or a segmentation mask.\n"
                "- It cannot measure tumor size or area.\n"
                "- It shows *model attention*, not proof that every highlighted pixel is tumor.\n"
                "- If the highlight sits on an unrelated area, that is a warning sign that the "
                "model may be relying on the wrong cues.\n\n"
                "A separate segmentation model trained on expert masks is required for real tumor "
                "area." + DISCLAIMER)

    if intent == "tumor_area":
        if c["segmentation_available"] and tumor:
            return (f"### 🎯 Tumor area\n\nThe segmentation model estimates **{c['tumor_area']}** of the "
                    "brain area. This is an automated image-analysis estimate, not a clinical "
                    "measurement. Grad-CAM and classification confidence are **not** used for it."
                    + DISCLAIMER)
        if has and not tumor:
            return ("### 🎯 Tumor area\n\nThe classifier selected No Tumor, so the area is reported as "
                    "**0%** by convention. This is a classification outcome, not a measurement."
                    + DISCLAIMER)
        return ("### 🎯 Tumor area\n\nA tumor-area percentage is **not available** because no "
                "segmentation model is installed.\n\n"
                "- Classification confidence ≠ tumor area\n"
                "- Class probability ≠ tumor area\n"
                "- Grad-CAM ≠ tumor segmentation\n\n"
                "A real area estimate needs a U-Net trained on expert-drawn tumor masks." + DISCLAIMER)

    if intent == "growth":
        return ("### 📈 Can this result show tumor growth?\n\n"
                "No. A single classification cannot show growth. A rise in confidence (for example "
                "60% → 80%) does **not** mean a larger tumor.\n\n"
                "Assessing growth requires comparable scans from different dates, reviewed by a "
                "radiologist." + DISCLAIMER)

    if intent == "confidence":
        who = f"The model's confidence for **{pred}** is **{conf:.2f}%**." if has else \
            "Confidence is the probability the classifier assigns to its chosen class."
        return (f"### 📊 Model confidence\n\n{who}\n\n"
                "It expresses how strongly the classifier prefers this class over the others. "
                "It does **not** mean:\n"
                f"- the tumor covers {conf:.0f}% of the brain,\n"
                "- the tumor is that large or that severe,\n"
                "- the prediction is that likely to be clinically correct.\n\n"
                "Neural networks can be confidently wrong, especially on images unlike the training "
                "data." + low + DISCLAIMER)

    if intent == "urgent":
        return ("### 🚨 When to seek urgent medical attention\n\n" + URGENT_LIST +
                "\n\nIf someone may be having a medical emergency, contact your local emergency "
                "services immediately rather than relying on this application." + DISCLAIMER)

    if intent == "precautions":
        if has and not tumor:
            return ("### 🛡️ General precautions\n\nThe classifier selected **No Tumor**. This does not "
                    "rule out every medical condition, so:\n\n"
                    "1. Keep routine healthcare appointments.\n"
                    "2. Maintain regular sleep and a balanced diet.\n"
                    "3. Stay hydrated unless advised otherwise.\n"
                    "4. Seek medical evaluation for persistent or worsening symptoms.\n"
                    "5. Do not rely on an AI result alone when symptoms are concerning." + DISCLAIMER)
        head = (f"The classifier selected **{pred}** with **{conf:.2f}%** confidence. This is an AI "
                "classification, not a confirmed diagnosis." if has else
                "General precautions when an AI tool suggests a tumor-associated result:")
        return ("### 🛡️ Recommended precautions\n\n" + head + low + "\n\n"
                "1. **Arrange professional review** - take the original MRI and radiology report to a "
                "qualified doctor.\n"
                "2. **Do not change medication** without professional advice.\n"
                "3. **Keep your records** - MRI images, reports and earlier scans together.\n"
                "4. **Monitor symptoms** - new or worsening headaches, seizures, weakness, numbness, "
                "vision or speech changes, balance problems, confusion or vomiting.\n"
                "5. **Sleep, nutrition and hydration** - regular sleep, a balanced diet, adequate fluids "
                "unless restricted.\n"
                "6. **Exercise safely** as advised by your clinician.\n"
                "7. **Be careful with driving** if seizures or neurological symptoms affect safety.\n"
                "8. **Avoid smoking and recreational drugs**; discuss alcohol with your clinician.\n\n"
                "**Seek urgent care for:**\n" + URGENT_LIST + DISCLAIMER)

    if intent == "symptoms":
        return ("### ⚠️ Symptoms to monitor\n\nDepending on the underlying condition, neurological "
                "symptoms can include:\n\n"
                "- New or worsening headaches\n- Seizures\n- Vision changes\n- Weakness or numbness\n"
                "- Balance or coordination problems\n- Speech or language changes\n"
                "- Confusion\n- Nausea or vomiting\n\n"
                "These have many possible causes and cannot diagnose a tumor on their own. Sudden, "
                "severe or rapidly worsening symptoms need prompt medical attention." + DISCLAIMER)

    if intent == "food":
        return ("### 🍎 Food and nutrition\n\nNo single food treats or shrinks a brain tumor. For "
                "general health, aim for vegetables and fruit, whole grains, adequate protein, "
                "healthy fats and enough fluids.\n\nDo not use supplements or special diets instead "
                "of medical treatment. Dietary restrictions given by your care team take priority."
                + DISCLAIMER)

    if intent == "exercise":
        return ("### 🚶 Exercise\n\nWhat is appropriate depends on symptoms, treatment and medical "
                "advice. Gentle activity such as walking is often reasonable when there are no "
                "restrictions, but avoid activities that would be unsafe with seizures, dizziness, "
                "weakness or balance problems. Ask your clinician for personal guidance." + DISCLAIMER)

    if intent == "routine":
        return ("### 🕐 General daily routine\n\n1. Regular sleep and wake times\n2. Balanced meals\n"
                "3. Adequate hydration unless restricted\n4. Safe physical activity\n"
                "5. Take prescribed medicines exactly as instructed\n6. Keep medical appointments\n"
                "7. Track new or worsening symptoms\n8. Avoid smoking and recreational drugs"
                + DISCLAIMER)

    if intent == "doctor":
        return ("### 👨‍⚕️ Medical review\n\nThis application produces an AI classification, not a diagnosis. "
                "Bring the **original MRI images and the radiology report** to a qualified doctor "
                "(for example a neurologist or neurosurgeon). They decide whether further imaging or "
                "tests are needed." + DISCLAIMER)

    if intent == "cancer":
        return ("### About cancer\n\nA class such as Glioma, Meningioma or Pituitary does not by itself "
                "say whether a lesion is cancerous, dangerous or treatable. Behaviour differs between "
                "and within tumor types. Diagnosis combines the MRI, radiologist interpretation, "
                "clinical information and, when appropriate, further tests." + DISCLAIMER)

    if intent == "tumor_type":
        q = _clean(question).lower()
        key = next((k for k in TYPE_TEXT if k in q), None)
        if key is None and c["predicted_key"] in TYPE_TEXT:
            key = c["predicted_key"]
        if key:
            title, body = TYPE_TEXT[key]
            return (f"### {title}\n\n{body}\n\nAn AI prediction of this class is not a confirmed "
                    "diagnosis." + DISCLAIMER)
        return ("### Tumor classes in this project\n\n"
                "- **Glioma** - from glial cells\n- **Meningioma** - from the meninges\n"
                "- **Pituitary** - in or near the pituitary gland\n- **No Tumor** - none of the above "
                "was selected" + DISCLAIMER)

    if intent == "model_info":
        return ("### 🧠 How the system works\n\n"
                "1. **Preprocessing** - the image is resized to 224×224 and scaled to [0, 1].\n"
                "2. **MobileNetV2** - an ImageNet-pretrained CNN, fine-tuned on brain MRI slices, "
                "outputs four class probabilities.\n"
                "3. **Grad-CAM** - gradients of the predicted class w.r.t. the last convolutional "
                "layer show which regions mattered.\n"
                "4. **Assistant** - explains the result in plain language.\n\n"
                "**Limitations:** one public dataset, no external clinical validation, only 2D "
                "slices, and it can be confidently wrong on non-brain or unusual images." + DISCLAIMER)

    if intent == "result":
        if not has:
            return "Please analyse an MRI image first, then ask me about the result."
        if tumor:
            area = (f"Tumor-area estimate: **{c['tumor_area']}**." if c["segmentation_available"]
                    else "A tumor-area percentage is not available (no segmentation model installed).")
            return (f"### 📊 Your analysis\n\nThe classifier predicted **{pred}** with "
                    f"**{conf:.2f}%** confidence (runner-up: {c['runner_up']}).\n\n{area}\n\n"
                    "This is an **AI classification result**, not a confirmed diagnosis. The "
                    "highlighted region shows where the model looked, not an exact tumor boundary. "
                    "Please have the original MRI reviewed by a qualified professional." + low + DISCLAIMER)
        return (f"### 📊 Your analysis\n\nThe classifier selected the **No Tumor** class with "
                f"**{conf:.2f}%** confidence (runner-up: {c['runner_up']}).\n\n"
                "This means none of the tumor classes was preferred for this image. It does not "
                "prove that every possible condition is excluded. If symptoms are present or "
                "persistent, professional evaluation remains appropriate." + low + DISCLAIMER)

    summary = (f"Your current AI classification is **{pred}** ({conf:.2f}% confidence)."
               if has else "No MRI has been analysed yet.")
    return ("### 🤖 AI Medical Education Assistant\n\n" + summary + "\n\nYou can ask me:\n\n"
            "- What does this result mean?\n- What does the red highlighted region mean?\n"
            "- Does the confidence mean tumor size?\n- What precautions should I take?\n"
            "- What is a meningioma / glioma / pituitary tumor?\n- What symptoms should I watch for?\n"
            "- When should I seek urgent care?\n- How does this system work?" + DISCLAIMER)


# =============================================================================
# LLM answer
# =============================================================================
SYSTEM_PROMPT = """You are the AI Medical Education Assistant inside a final-year research
project called "Explainable AI for Brain MRI Tumor Classification".
Your role is EDUCATIONAL, not diagnostic. The app classifies MRI slices as Glioma, Meningioma,
No Tumor or Pituitary with MobileNetV2 and explains the decision with Grad-CAM.

Rules:
1. Classification confidence is NOT tumor size, area, growth or severity.
2. Grad-CAM is an explanation of the classifier, NOT a segmentation or tumor boundary.
3. Tumor area exists only when a real segmentation model produced it (see context).
4. A single prediction cannot show tumor growth.
5. Never present the AI prediction as a confirmed diagnosis.
6. Never prescribe or advise starting/stopping/changing medication.
7. Do not claim any food or supplement treats or shrinks a tumor.
8. Never invent measurements that are not in the context.
9. If the prediction is No Tumor, do not describe a tumor region or highlighted area.
10. If low_confidence is true, say the prediction is uncertain.
11. For urgent neurological symptoms recommend urgent medical care.
12. Keep answers clear, structured, and understandable to a student or faculty evaluator.
13. End with a one-line reminder that this is educational and not a diagnosis."""


def _context_block(context, question):
    return (f"CURRENT ANALYSIS\n"
            f"Prediction: {context['prediction']}\n"
            f"Model confidence: {context['confidence_percent']:.2f}%\n"
            f"Runner-up: {context['runner_up']}\n"
            f"low_confidence: {context['low_confidence']}\n"
            f"Tumor-associated class: {context['tumor_detected']}\n"
            f"Tumor area: {context['tumor_area']}\n"
            f"Segmentation model available: {context['segmentation_available']}\n"
            f"Grad-CAM shown: {context['gradcam_available']}\n\n"
            f"USER QUESTION: {question}")


def _openai_answer(question, analysis_result, history):
    if not llm_configured():
        return None
    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    context = build_context(analysis_result)

    msgs = []
    for m in (history or [])[-8:]:
        if m.get("role") in ("user", "assistant") and m.get("content"):
            msgs.append({"role": m["role"], "content": str(m["content"])})
    msgs.append({"role": "user", "content": _context_block(context, question)})

    try:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY").strip())
        try:
            resp = client.responses.create(model=model_name, instructions=SYSTEM_PROMPT,
                                           input=msgs, max_output_tokens=900)
            text = getattr(resp, "output_text", None)
        except Exception:
            resp = client.chat.completions.create(
                model=model_name, max_tokens=900,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + msgs)
            text = resp.choices[0].message.content
        return text.strip() if text else None
    except Exception:
        return None


# =============================================================================
# Public API
# =============================================================================
def answer_with_source(question, analysis_result=None, history=None):
    """Returns (answer_text, source_label). `history` must NOT include the current question."""
    question = _clean(question)
    if not question:
        return "Please enter a question about the current MRI analysis.", SOURCE_BUILTIN
    llm = _openai_answer(question, analysis_result, history)
    if llm:
        return llm, SOURCE_LLM
    return fallback_answer(question, analysis_result), SOURCE_BUILTIN


def answer_question(question, analysis_result=None, history=None):
    return answer_with_source(question, analysis_result, history)[0]