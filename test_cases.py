"""
test_cases.py - sanity checks for the four cases (glioma, meningioma, pituitary, no tumor).

Run:  python test_cases.py

Part A (always runs, no model needed): checks the assistant's safety logic.
Part B (needs the trained model + dataset/Testing): runs the real pipeline on one image
per class and checks the output contract.
"""
import glob
import os

import medical_assistant as ma


def fake(cls, conf=0.92, seg=False):
    tumor = cls != "notumor"
    names = {"glioma": "Glioma", "meningioma": "Meningioma",
             "notumor": "No Tumor", "pituitary": "Pituitary"}
    return {"predicted_class": cls, "display_class": names[cls], "confidence": conf,
            "tumor_detected": tumor, "low_confidence": conf < 0.6,
            "gradcam_available": tumor, "segmentation_available": seg,
            "tumor_percentage": (4.2 if seg else None) if tumor else 0.0,
            "runner_up": ("notumor" if tumor else "glioma", 0.05)}


def part_a():
    print("Part A - assistant safety logic")
    for cls in ("glioma", "meningioma", "pituitary"):
        r = fake(cls)
        a = ma.fallback_answer("What is the tumor percentage?", r).lower()
        assert "not available" in a, "must not invent a tumor area"
        c = ma.fallback_answer("Does confidence mean tumor size?", r).lower()
        assert "does **not** mean" in c or "not** mean" in c
        g = ma.fallback_answer("What does the red highlighted area mean?", r).lower()
        assert "not** a tumor boundary" in g or "not a tumor boundary" in g
        print(f"  OK  {cls}")

    r = fake("notumor")
    for q in ("What is the result?", "Is there a tumor?", "Why is there no red area?",
              "What precautions should I take?"):
        a = ma.fallback_answer(q, r).lower()
        assert "tumor detected" not in a and "tumor region" not in a, (q, a)
    a = ma.fallback_answer("What is the tumor percentage?", r)
    assert "0%" in a
    print("  OK  notumor")

    assert ma.detect_intent("What does the highlighted area mean?") == "gradcam"
    assert ma.detect_intent("What precautions should I take?") == "precautions"
    assert ma.detect_intent("How confident is the AI?") == "confidence"
    assert ma.detect_intent("What is a meningioma?") == "tumor_type"
    print("  OK  intent detection")


def part_b():
    print("\nPart B - real model pipeline")
    from config import CLASSIFIER_PATH, TEST_DIR
    if not os.path.exists(CLASSIFIER_PATH):
        print("  skipped: model not trained yet (python train_model.py)")
        return
    import predict
    from gradcam import load_model
    model = load_model()
    correct = 0
    for folder in ("glioma", "meningioma", "pituitary", "notumor"):
        files = sorted(glob.glob(os.path.join(TEST_DIR, folder, "*.jpg")))
        if not files:
            print(f"  [{folder}] no images found")
            continue
        r = predict.analyze_image(files[0], model=model)
        ok = r["predicted_class"] == folder
        correct += ok
        print(f"  [{folder}] predicted={r['display_class']} conf={r['confidence'] * 100:.1f}% "
              f"{'OK' if ok else 'WARN: differs from folder'}")
        assert abs(sum(r["probabilities"].values()) - 1) < 1e-3
        if r["tumor_detected"]:
            assert r["gradcam_available"] and {"heatmap", "highlight", "overlay"} <= set(r["images"])
            assert r["tumor_percentage"] is None or r["segmentation_available"]
        else:
            assert r["tumor_percentage"] == 0 and not r["gradcam_available"]
            assert set(r["images"]) == {"original"}
    print(f"  {correct}/4 sample images matched their folder")


if __name__ == "__main__":
    part_a()
    part_b()
    print("\nAll checks passed.")