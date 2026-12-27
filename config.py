"""
config.py - single source of truth for the whole project.

Training (train_model.py), evaluation (evaluate_model.py), inference (predict.py),
Grad-CAM (gradcam.py), segmentation (segmentation.py) and the Streamlit app (app.py)
all import their constants from here, so preprocessing can never drift apart.

If you change class order, image size, rescaling or interpolation, change it HERE only.

Research / educational AI tool - not a medical diagnosis.
"""
import json
import os

import numpy as np
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

try:                                    # optional: read a local .env file
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"))
except Exception:
    pass

# ----------------------------------------------------------------------------
# Project identity (shown in the app header - edit in .env)
# ----------------------------------------------------------------------------
PROJECT_TITLE = "Explainable AI for Brain MRI Tumor Classification"
PROJECT_SUBTITLE = "MobileNetV2 transfer learning with Grad-CAM explainability"
AUTHOR = os.getenv("PROJECT_AUTHOR", "Your Name")
INSTITUTION = os.getenv("PROJECT_INSTITUTION", "Your University / Department")

# ----------------------------------------------------------------------------
# Classes  (alphabetical = the order Keras uses for folder names)
# ----------------------------------------------------------------------------
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}
CLASS_INFO = {
    "glioma": "Tumors arising from glial (supporting) cells of the brain and spinal cord.",
    "meningioma": "Tumors arising from the meninges, the membranes covering the brain.",
    "notumor": "The classifier did not select any tumor-associated class.",
    "pituitary": "Tumors arising in or around the pituitary gland at the base of the brain.",
}

# ----------------------------------------------------------------------------
# Classifier preprocessing
#   RGB image -> PIL bilinear resize to 224x224 -> float32 * (1/255)
# Training uses ImageDataGenerator(rescale=RESCALE, interpolation="bilinear"), which
# resizes with PIL exactly like preprocess_rgb() below.
# ----------------------------------------------------------------------------
IMG_SIZE = (224, 224)
RESCALE = 1.0 / 255.0
INTERPOLATION = "bilinear"
_PIL_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "Training")
TEST_DIR = os.path.join(BASE_DIR, "dataset", "Testing")
SEG_DIR = os.path.join(BASE_DIR, "dataset", "Segmentation")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

CLASS_MAP_PATH = os.path.join(MODELS_DIR, "class_names.json")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
SEGMENTATION_MODEL_PATH = os.path.join(MODELS_DIR, "segmentation_model.h5")


def _resolve_classifier_path():
    """MODEL_PATH from .env wins; otherwise models/brain_tumor_model.keras (or legacy .h5)."""
    env = os.getenv("MODEL_PATH", "").strip()
    if env:
        return env if os.path.isabs(env) else os.path.join(BASE_DIR, env)
    keras_path = os.path.join(MODELS_DIR, "brain_tumor_model.keras")
    h5_path = os.path.join(MODELS_DIR, "brain_tumor_model.h5")
    if not os.path.exists(keras_path) and os.path.exists(h5_path):
        return h5_path
    return keras_path


CLASSIFIER_PATH = _resolve_classifier_path()

MODEL_NAME = "MobileNetV2 (ImageNet transfer learning, 4-class softmax head)"
LOW_CONFIDENCE = 0.60          # below this the app shows a "low confidence" warning


# ----------------------------------------------------------------------------
# Class-order safety
# ----------------------------------------------------------------------------
def verify_class_indices(class_indices):
    """Raises if a Keras generator's class_indices differ from CLASS_NAMES."""
    expected = {name: i for i, name in enumerate(CLASS_NAMES)}
    if dict(class_indices) != expected:
        raise ValueError(
            "Class order mismatch!\n"
            f"  generator:          {dict(class_indices)}\n"
            f"  config.CLASS_NAMES: {expected}\n"
            "Fix the dataset folder names or config.CLASS_NAMES so they agree."
        )


def save_class_map(class_indices, path=CLASS_MAP_PATH):
    verify_class_indices(class_indices)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ordered = sorted(class_indices, key=class_indices.get)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ordered, f)


def check_saved_class_map(path=CLASS_MAP_PATH):
    """Called when the model loads: verifies the mapping saved at training time."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    if saved != CLASS_NAMES:
        raise RuntimeError(
            f"The model was trained with class order {saved}, but config.CLASS_NAMES is "
            f"{CLASS_NAMES}. Retrain the model or fix config.CLASS_NAMES.")


# ----------------------------------------------------------------------------
# THE classifier preprocessing (used by predict.py / gradcam.py)
# ----------------------------------------------------------------------------
def preprocess_rgb(rgb, size=IMG_SIZE):
    """Returns shape (1, H, W, 3), float32 in [0, 1] - identical to training."""
    img = Image.fromarray(np.asarray(rgb).astype("uint8")).convert("RGB")
    img = img.resize((int(size[0]), int(size[1])), _PIL_BILINEAR)
    x = np.asarray(img, dtype="float32") * RESCALE
    return np.expand_dims(x, 0)