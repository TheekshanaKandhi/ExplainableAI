"""
train_segmentation.py - OPTIONAL: trains a U-Net on real image + pixel-mask pairs.

Expected dataset (file NAMES must match, extensions may differ):

    dataset/
      Segmentation/
        images/  image001.jpg  image002.jpg ...
        masks/   image001.png  image002.png ...   (white/non-zero = tumor, black = background)

IMPORTANT: the classification dataset (dataset/Training/<class>/...) only has class labels,
NOT pixel masks. A real tumor-area percentage CANNOT be trained from it. Masks must be drawn
by experts (e.g. BraTS or the Figshare brain-tumor dataset). This script never creates masks
from Grad-CAM or from classifier output.

Run:    python train_segmentation.py --epochs 30
Output: models/segmentation_model.h5   (picked up automatically by the app)

Research / educational AI tool - not a medical diagnosis.
"""
import argparse
import os

import numpy as np
from PIL import Image

from config import MODELS_DIR, SEG_DIR, SEGMENTATION_MODEL_PATH
from segmentation import preprocess_seg_image

SEED = 42
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def find_pairs(images_dir, masks_dir):
    masks = {os.path.splitext(f)[0]: f for f in os.listdir(masks_dir)
             if f.lower().endswith(IMG_EXT)}
    pairs, missing = [], []
    for f in sorted(os.listdir(images_dir)):
        if not f.lower().endswith(IMG_EXT):
            continue
        stem = os.path.splitext(f)[0]
        if stem in masks:
            pairs.append((os.path.join(images_dir, f), os.path.join(masks_dir, masks[stem])))
        else:
            missing.append(f)
    return pairs, missing


def load_dataset(pairs, size, channels):
    xs, ys = [], []
    for img_path, mask_path in pairs:
        rgb = np.array(Image.open(img_path).convert("RGB"))
        xs.append(preprocess_seg_image(rgb, size, channels))
        m = Image.open(mask_path).convert("L").resize(size, Image.NEAREST)
        ys.append((np.asarray(m) > 127).astype("float32")[..., None])
    return np.stack(xs), np.stack(ys)


def build_unet(size, channels):
    from tensorflow.keras import layers, Model

    def block(x, f):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        return x

    inp = layers.Input((size[1], size[0], channels))
    skips, x = [], inp
    for f in (16, 32, 64, 128):
        x = block(x, f)
        skips.append(x)
        x = layers.MaxPooling2D()(x)
    x = block(x, 256)
    for f, skip in zip((128, 64, 32, 16), reversed(skips)):
        x = layers.UpSampling2D()(x)
        x = layers.Concatenate()([x, skip])
        x = block(x, f)
    out = layers.Conv2D(1, 1, activation="sigmoid")(x)
    return Model(inp, out, name="unet")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--channels", type=int, default=1, choices=[1, 3])
    args = ap.parse_args()

    images_dir = os.path.join(SEG_DIR, "images")
    masks_dir = os.path.join(SEG_DIR, "masks")
    if not (os.path.isdir(images_dir) and os.path.isdir(masks_dir)):
        raise SystemExit(
            f"Segmentation dataset not found ({images_dir} and {masks_dir}).\n\n"
            "A real tumor-area percentage cannot be trained from the classification dataset\n"
            "alone, because it contains class folders but no pixel-level tumor masks.\n"
            "Provide MRI images and expert-drawn masks with matching file names.\n"
            "Masks are never generated from Grad-CAM or classifier output.")

    pairs, missing = find_pairs(images_dir, masks_dir)
    if missing:
        print(f"WARNING: {len(missing)} image(s) have no matching mask and are skipped.")
    if len(pairs) < 20:
        raise SystemExit(f"Only {len(pairs)} image/mask pairs found - need many more to train.")

    import tensorflow as tf
    size = (args.size, args.size)
    x, y = load_dataset(pairs, size, args.channels)

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(x))
    n_val = max(1, int(0.2 * len(x)))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    print(f"{len(tr_idx)} training pairs, {len(val_idx)} validation pairs")

    def augment(img, mask):                       # same random flip for image and mask
        both = tf.concat([img, mask], axis=-1)
        both = tf.image.random_flip_left_right(both)
        return both[..., :args.channels], both[..., args.channels:]

    train_ds = (tf.data.Dataset.from_tensor_slices((x[tr_idx], y[tr_idx]))
                .shuffle(len(tr_idx), seed=SEED).map(augment)
                .batch(args.batch_size).prefetch(1))
    val_ds = tf.data.Dataset.from_tensor_slices((x[val_idx], y[val_idx])).batch(args.batch_size)

    def dice_coef(yt, yp, smooth=1.0):
        yt = tf.reshape(yt, [tf.shape(yt)[0], -1])
        yp = tf.reshape(yp, [tf.shape(yp)[0], -1])
        inter = tf.reduce_sum(yt * yp, axis=1)
        return tf.reduce_mean((2 * inter + smooth) /
                              (tf.reduce_sum(yt, 1) + tf.reduce_sum(yp, 1) + smooth))

    def dice_bce_loss(yt, yp):
        return (1.0 - dice_coef(yt, yp)) + tf.reduce_mean(
            tf.keras.losses.binary_crossentropy(yt, yp))

    model = build_unet(size, args.channels)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=dice_bce_loss,
                  metrics=[dice_coef])
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_dice_coef", mode="max", patience=6,
                                            restore_best_weights=True)
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=[stop])

    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(SEGMENTATION_MODEL_PATH)
    print(f"Segmentation model saved to {SEGMENTATION_MODEL_PATH}")


if __name__ == "__main__":
    main()