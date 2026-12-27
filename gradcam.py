"""
gradcam.py - model loading and Grad-CAM explainability.

Grad-CAM indicates image regions that influenced the classifier. It is NOT a tumor
segmentation, its outline is NOT a tumor boundary, and it must never be used to measure
tumor size or area.

For the No Tumor class nothing is highlighted (the app shows the unmodified MRI).

Research / educational AI tool - not a medical diagnosis.
"""
import os
import re
import warnings

import cv2
import numpy as np
import tensorflow as tf

from config import CLASSIFIER_PATH, IMG_SIZE, check_saved_class_map
from segmentation import brain_mask

warnings.filterwarnings("ignore", message=".*structure of `inputs` doesn't match.*")

# ----------------------------------------------------------------------------
# Visual settings
# ----------------------------------------------------------------------------
GRADCAM_THRESHOLD = 0.60            # 0.30 (larger region) ... 0.90 (tighter region)
MAX_REGIONS = 2                     # keep at most this many strong connected regions
MIN_REGION_RATIO = 0.35             # ...each >= 35% of the strongest region's area
MIN_REGION_FRACTION = 0.002         # drop components smaller than 0.2% of the image
HIGHLIGHT_COLOR_RGB = (255, 0, 60)  # strong red/magenta
OVERLAY_ALPHA = 0.55

GRADCAM_DISCLAIMER = ("Grad-CAM indicates image regions that influenced the classifier. "
                      "It is not an exact tumor segmentation.")

_MODEL_CACHE = {}


def normalize_class(name):
    """'No Tumor', 'notumor', 'no_tumor' -> 'notumor'"""
    return re.sub(r"[^a-z]", "", str(name).lower())


def is_no_tumor(name):
    return normalize_class(name) == "notumor"


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def load_model(path=None):
    path = path or CLASSIFIER_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Trained model not found: {path}\n"
            "Train it first with:  python train_model.py --epochs 10 --finetune-epochs 10")
    check_saved_class_map()
    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception as e:
        raise RuntimeError(
            f"Could not load the model (possible TensorFlow/Keras version mismatch): {e}")


def get_cached_model(path=None):
    path = path or CLASSIFIER_PATH
    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = load_model(path)
    return _MODEL_CACHE[path]


def get_input_size(model):
    try:
        shape = model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        _, h, w, _ = shape
        if h and w:
            return (int(w), int(h))
    except Exception:
        pass
    return IMG_SIZE


# ----------------------------------------------------------------------------
# Grad-CAM computation
# ----------------------------------------------------------------------------
def _is_conv(layer):
    if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D,
                          tf.keras.layers.DepthwiseConv2D)):
        return True
    try:
        return len(layer.output.shape) == 4 and "conv" in layer.name.lower()
    except Exception:
        return False


def find_last_conv(model):
    """Return (nested_model_or_None, conv_layer_name)."""
    try:                                     # MobileNetV2: standard Grad-CAM layer
        model.get_layer("out_relu")
        return None, "out_relu"
    except ValueError:
        pass
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            try:
                layer.get_layer("out_relu")
                return layer, "out_relu"
            except ValueError:
                pass
            for inner in reversed(layer.layers):
                if _is_conv(inner):
                    return layer, inner.name
        elif _is_conv(layer):
            return None, layer.name
    raise ValueError("Grad-CAM layer not found: the model has no convolutional layer.")


def compute_gradcam(model, x, class_index=None):
    """One forward/backward pass. Returns (cam in [0,1], probabilities, class_index)."""
    model(x)                                  # make sure the model is built
    nested, conv_name = find_last_conv(model)

    if nested is None:
        grad_model = tf.keras.Model(
            model.inputs, [model.get_layer(conv_name).output, model.output])
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(x)
            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            score = preds[:, class_index]
    else:                                     # MobileNetV2 nested inside a wrapper model
        inner_model = tf.keras.Model(
            nested.inputs, [nested.get_layer(conv_name).output, nested.output])
        idx = model.layers.index(nested)
        with tf.GradientTape() as tape:
            h = x
            for layer in model.layers[:idx]:
                if not isinstance(layer, tf.keras.layers.InputLayer):
                    h = layer(h)
            conv_out, h = inner_model(h)
            for layer in model.layers[idx + 1:]:
                h = layer(h)
            preds = h
            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            score = preds[:, class_index]

    grads = tape.gradient(score, conv_out)
    if grads is None:
        raise RuntimeError("Grad-CAM failed: no gradient reached the convolutional layer.")
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.reduce_sum(conv_out * weights[:, None, None, :], axis=-1)[0]
    cam = tf.nn.relu(cam).numpy()
    cam = cam / (cam.max() + 1e-8)
    return cam, preds[0].numpy(), class_index


# ----------------------------------------------------------------------------
# Visualisation (tumor classes only)
# ----------------------------------------------------------------------------
def _prepare_cam(cam, shape_hw, gray):
    """Resize to original size, smooth, remove background, renormalise to [0,1]."""
    h, w = shape_hw
    cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam = cv2.GaussianBlur(cam, (0, 0), sigmaX=max(h, w) / 60)
    cam = np.clip(cam, 0, 1)
    cam[~brain_mask(gray)] = 0
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def _region_mask(soft, threshold):
    """Threshold -> open/close -> drop tiny parts -> keep strongest region(s)."""
    mask = (soft >= threshold).astype("uint8")
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = MIN_REGION_FRACTION * mask.shape[0] * mask.shape[1]
    comps = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            comps.append((float(soft[labels == i].sum()), int(area), i))
    keep = np.zeros_like(mask)
    if comps:
        comps.sort(reverse=True)
        biggest = max(a for _, a, _ in comps)
        for _, area, i in comps[:MAX_REGIONS]:
            if area >= MIN_REGION_RATIO * biggest:
                keep[labels == i] = 1
    return keep


def create_tumor_highlight(rgb, cam, threshold=GRADCAM_THRESHOLD):
    """Returns (highlight_image_rgb, binary_mask, soft_cam)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    soft = _prepare_cam(cam, gray.shape, gray)

    mask = np.zeros_like(gray, dtype="uint8")
    for t in (threshold, max(threshold - 0.10, 0.35), 0.35):   # relax if nothing survives
        mask = _region_mask(soft, t)
        if mask.any():
            break

    alpha = cv2.GaussianBlur(mask.astype("float32"), (0, 0), 3) * OVERLAY_ALPHA
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype("float32")
    color = np.zeros_like(base)
    color[:] = HIGHLIGHT_COLOR_RGB
    out = np.clip(base * (1 - alpha[..., None]) + color * alpha[..., None],
                  0, 255).astype("uint8")
    if mask.any():
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, HIGHLIGHT_COLOR_RGB, 2)
    return out, mask, soft


def make_single_color_heatmap(soft):
    """One-hue heatmap (black -> strong colour); weak activation suppressed."""
    h = np.clip((soft - 0.25) / 0.75, 0, 1) ** 1.5
    heat = np.zeros((*soft.shape, 3), dtype="float32")
    for c in range(3):
        heat[..., c] = h * HIGHLIGHT_COLOR_RGB[c]
    return np.clip(heat, 0, 255).astype("uint8"), h


def make_overlay(rgb, h):
    """Transparent single-colour heatmap over the greyscale MRI."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype("float32")
    color = np.zeros_like(base)
    color[:] = HIGHLIGHT_COLOR_RGB
    a = (h * 0.70)[..., None]
    return np.clip(base * (1 - a) + color * a, 0, 255).astype("uint8")


def build_explanation_images(rgb, cam, threshold=GRADCAM_THRESHOLD):
    """Returns ({'heatmap','highlight','overlay'}, binary_highlight_mask)."""
    highlight, mask, soft = create_tumor_highlight(rgb, cam, threshold)
    heatmap, h = make_single_color_heatmap(soft)
    images = {"heatmap": heatmap, "highlight": highlight, "overlay": make_overlay(rgb, h)}
    return images, mask