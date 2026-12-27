"""
image_utils.py - image decoding (JPG/PNG/BMP/TIFF/DICOM) and input sanity checks.

Research / educational AI tool - not a medical diagnosis.
"""
import os
from io import BytesIO

import numpy as np
from PIL import Image


def _to_uint8(arr):
    """Min-max normalise any numeric array to uint8 (used for 16-bit / DICOM data)."""
    arr = np.nan_to_num(np.asarray(arr, dtype="float64"))
    lo, hi = float(arr.min()), float(arr.max())
    if hi == lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def _gray_to_rgb(arr):
    return np.stack([arr, arr, arr], axis=-1)


def _dicom_to_rgb(raw_bytes):
    try:
        import pydicom
    except ImportError:
        raise ValueError("DICOM support needs pydicom:  pip install pydicom")
    ds = pydicom.dcmread(BytesIO(raw_bytes), force=True)
    arr = ds.pixel_array
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] not in (3, 4):
        arr = arr[arr.shape[0] // 2]                    # volume -> middle slice
    if arr.ndim == 2:
        arr = _to_uint8(arr)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            arr = 255 - arr
        return _gray_to_rgb(arr)
    if arr.ndim == 3:
        return _to_uint8(arr[..., :3])
    raise ValueError(f"Unsupported DICOM pixel shape: {arr.shape}")


def _pil_to_rgb(img):
    img.load()
    if img.mode in ("I;16", "I;16B", "I", "F"):          # high bit-depth greyscale
        return _gray_to_rgb(_to_uint8(np.asarray(img)))
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_image_any_format(image):
    """Accepts ndarray, PIL image, bytes, file-like object or path. Returns RGB uint8."""
    if isinstance(image, np.ndarray):
        a = image
        if a.ndim == 2:
            a = _gray_to_rgb(a)
        return a[..., :3].astype("uint8")
    if isinstance(image, Image.Image):
        return _pil_to_rgb(image)
    if isinstance(image, (bytes, bytearray)):
        raw = bytes(image)
    elif hasattr(image, "read"):
        raw = image.read()
    elif isinstance(image, (str, os.PathLike)):
        if not os.path.exists(image):
            raise FileNotFoundError(f"Image not found: {image}")
        with open(image, "rb") as f:
            raw = f.read()
    else:
        raise TypeError("Unsupported image input type.")

    try:
        return _pil_to_rgb(Image.open(BytesIO(raw)))
    except Exception:
        pass
    try:
        return _dicom_to_rgb(raw)
    except Exception as e:
        raise ValueError(
            "The file could not be decoded as an image (JPG, PNG, BMP, TIFF or DICOM). "
            f"Details: {e}")


def validate_mri_like(rgb):
    """Hard checks - raises ValueError for unusable input."""
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected a 3-channel image.")
    h, w = rgb.shape[:2]
    if h < 32 or w < 32:
        raise ValueError("The uploaded image is too small for analysis (minimum 32x32 px).")
    if float(np.std(rgb)) < 2:
        raise ValueError("The uploaded image appears to be blank or nearly blank.")
    return True


def assess_mri_likeness(rgb):
    """
    Soft checks - returns a list of human-readable warnings (empty list = looks typical).
    The classifier can only choose between 4 brain-MRI classes, so it will give a
    confident-looking answer even for a photograph. These heuristics catch obvious cases.
    """
    notes = []
    a = rgb.astype(np.int16)
    chroma = float((np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])).mean() / 2)
    if chroma > 18:
        notes.append("The image is strongly coloured; brain MRI slices are normally greyscale.")

    gray = a.mean(axis=2)
    h, w = gray.shape
    b = max(2, int(0.05 * min(h, w)))
    border = np.concatenate([gray[:b].ravel(), gray[-b:].ravel(),
                             gray[:, :b].ravel(), gray[:, -b:].ravel()])
    if border.mean() > 100:
        notes.append("The image border is bright; MRI slices usually have a dark background.")

    ratio = w / h
    if ratio > 2.0 or ratio < 0.5:
        notes.append("The image has an unusual aspect ratio for a single MRI slice.")
    return notes