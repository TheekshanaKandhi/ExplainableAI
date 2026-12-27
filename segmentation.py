"""
segmentation.py - OPTIONAL real tumor segmentation (U-Net or compatible binary model).

A tumor-area percentage is only ever computed from a mask produced by this model.
It is NEVER derived from Grad-CAM and NEVER from classifier confidence.

If models/segmentation_model.h5 does not exist:
    segmentation_available() -> False, segment_tumor() -> None
and the app reports "Tumor area: Not measured".

Model contract (what train_segmentation.py produces):
    input  (None, H, W, C)  C = 1 or 3, pixels scaled by 1/255
    output (None, H, W, 1)  sigmoid probability of "tumor"

Research / educational AI tool - not a medical diagnosis.
"""
import os
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from config import SEGMENTATION_MODEL_PATH

SEGMENTATION_THRESHOLD = 0.5      # probability >= threshold -> tumor pixel
BRAIN_INTENSITY_THRESHOLD = 15    # pixels darker than this are background
SEG_RESCALE = 1.0 / 255.0
SEG_COLOR_RGB = (0, 220, 255)     # cyan: deliberately different from the red Grad-CAM colour

_last_error = None
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR


def preprocess_seg_image(rgb, size, channels):
    """Segmentation preprocessing shared by training and inference -> (H, W, channels)."""
    img = Image.fromarray(np.asarray(rgb).astype("uint8")).convert("RGB")
    img = img.resize((int(size[0]), int(size[1])), _BILINEAR)
    if channels == 1:
        arr = np.asarray(img.convert("L"), dtype="float32")[..., None]
    else:
        arr = np.asarray(img, dtype="float32")
    return arr * SEG_RESCALE


def brain_mask(gray):
    """Rough boolean mask of the head/brain (largest bright connected area)."""
    _, m = cv2.threshold(gray, BRAIN_INTENSITY_THRESHOLD, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    return out > 0


@lru_cache(maxsize=1)
def load_segmentation_model():
    """Return the segmentation model, or None if missing / unloadable."""
    global _last_error
    if not os.path.exists(SEGMENTATION_MODEL_PATH):
        _last_error = "segmentation model not installed"
        return None
    try:
        import tensorflow as tf
        model = tf.keras.models.load_model(SEGMENTATION_MODEL_PATH, compile=False)
        _last_error = None
        return model
    except Exception as e:                   # an optional model must never crash the app
        _last_error = f"segmentation model could not be loaded: {e}"
        print(f"[segmentation] {_last_error}")
        return None


def segmentation_available():
    return load_segmentation_model() is not None


def segmentation_status_message():
    load_segmentation_model()
    return _last_error or "segmentation model loaded"


def segment_tumor(rgb, threshold=SEGMENTATION_THRESHOLD):
    """Binary uint8 mask (H x W, 1 = tumor) at ORIGINAL size, or None if no model."""
    model = load_segmentation_model()
    if model is None:
        return None
    _, h, w, c = model.input_shape
    x = np.expand_dims(preprocess_seg_image(rgb, (w, h), int(c)), 0)
    pred = np.asarray(model(x, training=False))[0]
    if pred.ndim == 3:
        pred = pred[..., 0]
    prob = cv2.resize(pred.astype("float32"), (rgb.shape[1], rgb.shape[0]),
                      interpolation=cv2.INTER_LINEAR)
    return (prob >= threshold).astype("uint8")


def tumor_area_percentage(tumor_mask, rgb):
    """tumor_pixels_inside_brain / brain_pixels * 100 (real segmentation mask only)."""
    gray = cv2.cvtColor(np.asarray(rgb).astype("uint8"), cv2.COLOR_RGB2GRAY)
    brain = brain_mask(gray)
    brain_pixels = int(np.count_nonzero(brain))
    if brain_pixels == 0:
        return None
    tumor_pixels = int(np.count_nonzero((tumor_mask > 0) & brain))
    return tumor_pixels / brain_pixels * 100.0


def make_mask_image(tumor_mask):
    """Black/white RGB picture of the mask."""
    return np.stack([(tumor_mask > 0).astype("uint8") * 255] * 3, axis=-1)


def make_segmentation_overlay(rgb, tumor_mask, alpha=0.45):
    """Semi-transparent cyan fill + outline over the greyscale MRI."""
    gray = cv2.cvtColor(np.asarray(rgb).astype("uint8"), cv2.COLOR_RGB2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype("float32")
    m = (tumor_mask > 0)[..., None].astype("float32")
    color = np.zeros_like(base)
    color[:] = SEG_COLOR_RGB
    out = np.clip(base * (1 - alpha * m) + color * alpha * m, 0, 255).astype("uint8")
    cnts, _ = cv2.findContours((tumor_mask > 0).astype("uint8"), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, SEG_COLOR_RGB, 2)
    return out