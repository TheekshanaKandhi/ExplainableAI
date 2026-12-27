"""
predict.py - complete analysis pipeline used by the app, the tests and the CLI.

    image -> decode -> validate -> preprocess (config.preprocess_rgb) -> MobileNetV2
          -> Grad-CAM (same forward pass) -> optional segmentation -> result dict

CLI demo:   python predict.py path/to/mri.jpg

Research / educational AI tool - not a medical diagnosis.
"""
import os
import sys
import time

import numpy as np

from config import (CLASS_NAMES, CLASSIFIER_PATH, DISPLAY_NAMES, LOW_CONFIDENCE,
                    OUTPUT_DIR, RESCALE, preprocess_rgb)
from gradcam import (GRADCAM_THRESHOLD, build_explanation_images, compute_gradcam,
                     find_last_conv, get_cached_model, get_input_size, is_no_tumor)
from image_utils import assess_mri_likeness, load_image_any_format, validate_mri_like
from segmentation import (make_mask_image, make_segmentation_overlay, segment_tumor,
                          segmentation_available, tumor_area_percentage)


def model_file_exists():
    return os.path.exists(CLASSIFIER_PATH)


def analyze_image(image, model=None, threshold=GRADCAM_THRESHOLD, use_segmentation=True):
    """
    image: bytes, file-like, path, PIL image or RGB array.
    Returns a dict with prediction, probabilities, Grad-CAM images and (optional)
    segmentation output. tumor_percentage semantics:
        No Tumor class            -> 0.0
        tumor class + seg model   -> measured value
        tumor class, no seg model -> None  (Grad-CAM is never used to estimate area)
    """
    started = time.perf_counter()

    rgb = load_image_any_format(image)
    validate_mri_like(rgb)
    input_notes = assess_mri_likeness(rgb)

    model = model if model is not None else get_cached_model()
    size = get_input_size(model)
    x = preprocess_rgb(rgb, size)                       # SAME function as training

    cam, probs, idx = compute_gradcam(model, x)
    probs = np.asarray(probs, dtype="float64").reshape(-1)
    if probs.shape[0] != len(CLASS_NAMES):
        raise ValueError(
            f"Model returned {probs.shape[0]} outputs but the app expects "
            f"{len(CLASS_NAMES)} classes.")

    class_name = CLASS_NAMES[idx]
    confidence = float(probs[idx])
    tumor_detected = not is_no_tumor(class_name)

    order = np.argsort(probs)[::-1]
    runner_up = (CLASS_NAMES[int(order[1])], float(probs[int(order[1])]))

    images = {"original": rgb}
    highlight_mask = None
    if tumor_detected:
        expl, highlight_mask = build_explanation_images(rgb, cam, threshold)
        images.update(expl)

    result = {
        "predicted_class": class_name,
        "display_class": DISPLAY_NAMES[class_name],
        "confidence": confidence,
        "probabilities": {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)},
        "runner_up": runner_up,
        "low_confidence": confidence < LOW_CONFIDENCE,
        "tumor_detected": tumor_detected,
        "input_warnings": input_notes,
        "images": images,
        "cam": cam,                                     # lets the app re-threshold instantly
        "highlight_mask": highlight_mask,
        "threshold": float(threshold),
        "gradcam_available": tumor_detected,
        "gradcam_layer": find_last_conv(model)[1],
        "input_size": size,
        "preprocessing": f"PIL bilinear resize to {size}, pixel x {RESCALE:.6f}",
        "segmentation_available": False,
        "tumor_percentage": 0.0 if not tumor_detected else None,
    }

    if tumor_detected and use_segmentation and segmentation_available():
        seg_mask = segment_tumor(rgb)
        if seg_mask is not None:
            pct = tumor_area_percentage(seg_mask, rgb)
            result["segmentation_available"] = pct is not None
            result["tumor_percentage"] = pct
            images["seg_mask"] = make_mask_image(seg_mask)
            images["seg_overlay"] = make_segmentation_overlay(rgb, seg_mask)

    result["inference_ms"] = (time.perf_counter() - started) * 1000.0
    return result


def format_report(result, filename=None):
    """Plain-text report (used by the download button and the CLI)."""
    pct = result.get("tumor_percentage")
    if pct is None:
        area = "Not measured (no segmentation model)"
    else:
        area = f"{float(pct):.2f}% of brain area"
    ru_name, ru_p = result.get("runner_up", ("-", 0.0))
    lines = [
        "EXPLAINABLE AI FOR BRAIN MRI CLASSIFICATION - ANALYSIS REPORT",
        "=" * 62,
        f"File                    : {filename or '-'}",
        f"Predicted class         : {result['display_class']}",
        f"Classification confidence: {result['confidence'] * 100:.2f}%",
        f"Runner-up class         : {DISPLAY_NAMES.get(ru_name, ru_name)} ({ru_p * 100:.2f}%)",
        f"Low-confidence flag     : {'YES' if result.get('low_confidence') else 'no'}",
        f"Tumor-associated class  : {'yes' if result['tumor_detected'] else 'no'}",
        f"Tumor area              : {area}",
        f"Grad-CAM                : {'available' if result['gradcam_available'] else 'not shown (No Tumor class)'}",
        f"Grad-CAM layer          : {result.get('gradcam_layer', '-')}",
        f"Preprocessing           : {result.get('preprocessing', '-')}",
        f"Inference time          : {result.get('inference_ms', 0):.0f} ms",
        "",
        "Class probabilities:",
    ]
    for name, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
        lines.append(f"  - {DISPLAY_NAMES.get(name, name):<12} {p * 100:6.2f}%")
    if result.get("input_warnings"):
        lines += ["", "Input warnings:"] + [f"  ! {w}" for w in result["input_warnings"]]
    lines += [
        "",
        "Interpretation notes:",
        "  - Confidence is a probability for the chosen class, NOT tumor size or severity.",
        "  - Grad-CAM shows regions that influenced the classifier, NOT a tumor boundary.",
        "  - Tumor area needs a segmentation model trained on expert-drawn masks.",
        "",
        "Educational / research prototype. NOT a medical diagnosis.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python predict.py <path_to_mri_image>")
    import cv2
    res = analyze_image(sys.argv[1])
    print(format_report(res, os.path.basename(sys.argv[1])))
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for key, img in res["images"].items():
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{key}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print(f"\nImages saved to {OUTPUT_DIR}")