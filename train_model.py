"""
train_model.py - trains the 4-class MobileNetV2 classifier.

Dataset layout (Kaggle "Brain Tumor MRI Dataset", Masoud Nickparvar):
    dataset/Training/<glioma|meningioma|notumor|pituitary>/*.jpg
    dataset/Testing/<glioma|meningioma|notumor|pituitary>/*.jpg

Run (recommended for the final submission):
    python train_model.py --epochs 10 --finetune-epochs 10

Stage 1 trains only the new classification head on a frozen MobileNetV2.
Stage 2 (optional) fine-tunes the top 30 layers with a very small learning rate.

Preprocessing comes from config.py (rescale 1/255, bilinear resize to 224x224) and is the
same code path used at inference. Class order is verified against config.CLASS_NAMES.

Research / educational AI tool - not a medical diagnosis.
"""
import argparse
import json
import os
from datetime import datetime

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from config import (CLASSIFIER_PATH, CLASS_NAMES, HISTORY_PATH, IMG_SIZE, INTERPOLATION,
                    MODELS_DIR, RESCALE, TEST_DIR, TRAIN_DIR, save_class_map,
                    verify_class_indices)

SEED = 42


def build_generators(batch_size):
    # Augmentation only for the training subset; validation/test are only rescaled.
    train_datagen = ImageDataGenerator(
        rescale=RESCALE, validation_split=0.2,
        rotation_range=20, zoom_range=0.2, horizontal_flip=True,
        width_shift_range=0.05, height_shift_range=0.05)
    val_datagen = ImageDataGenerator(rescale=RESCALE, validation_split=0.2)

    common = dict(target_size=IMG_SIZE, batch_size=batch_size, class_mode="categorical",
                  interpolation=INTERPOLATION, seed=SEED)
    train_gen = train_datagen.flow_from_directory(TRAIN_DIR, subset="training", **common)
    val_gen = val_datagen.flow_from_directory(TRAIN_DIR, subset="validation",
                                              shuffle=False, **common)
    return train_gen, val_gen


def callbacks():
    return [
        EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1),
    ]


def history_to_dict(history):
    return {k: [float(v) for v in vals] for k, vals in history.history.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10, help="stage 1: train the head")
    ap.add_argument("--finetune-epochs", type=int, default=10,
                    help="stage 2: fine-tune top of MobileNetV2 (0 = skip)")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    if not os.path.isdir(TRAIN_DIR):
        raise SystemExit(f"Training folder not found: {TRAIN_DIR}\n"
                         "Expected dataset/Training/<glioma|meningioma|notumor|pituitary>/")

    tf.keras.utils.set_random_seed(SEED)
    train_gen, val_gen = build_generators(args.batch_size)

    print("Class indices:", train_gen.class_indices)
    verify_class_indices(train_gen.class_indices)          # stops here if order != CLASS_NAMES
    save_class_map(train_gen.class_indices)
    print("Class order verified and saved:", CLASS_NAMES)

    base_model = MobileNetV2(weights="imagenet", include_top=False,
                             input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    base_model.trainable = False                           # stage 1: frozen base

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dropout(0.3)(x)
    output = Dense(len(CLASS_NAMES), activation="softmax")(x)
    model = Model(inputs=base_model.input, outputs=output)

    history = {"args": vars(args), "trained_at": datetime.now().isoformat(timespec="seconds")}

    print("\n=== Stage 1: training the classification head ===")
    model.compile(optimizer=Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_gen, validation_data=val_gen, epochs=args.epochs, callbacks=callbacks())
    history["stage1"] = history_to_dict(h1)

    if args.finetune_epochs > 0:
        print("\n=== Stage 2: fine-tuning the top of MobileNetV2 ===")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        for layer in base_model.layers:                    # keep BatchNorm statistics stable
            if isinstance(layer, BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=Adam(1e-5), loss="categorical_crossentropy",
                      metrics=["accuracy"])
        h2 = model.fit(train_gen, validation_data=val_gen, epochs=args.finetune_epochs,
                       callbacks=callbacks())
        history["stage2"] = history_to_dict(h2)

    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(CLASSIFIER_PATH)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nModel saved to {CLASSIFIER_PATH}")
    print(f"Training history saved to {HISTORY_PATH}")

    if os.path.isdir(TEST_DIR):
        test_gen = ImageDataGenerator(rescale=RESCALE).flow_from_directory(
            TEST_DIR, target_size=IMG_SIZE, batch_size=args.batch_size,
            class_mode="categorical", interpolation=INTERPOLATION, shuffle=False)
        verify_class_indices(test_gen.class_indices)
        loss, acc = model.evaluate(test_gen, verbose=0)
        print(f"Test accuracy: {acc * 100:.2f}%  (loss {loss:.4f})")
        print("Next step:  python evaluate_model.py   (confusion matrix + per-class metrics)")

    print("Model training completed successfully!")


if __name__ == "__main__":
    main()