"""Shared by training and serving, so preprocessing cannot drift."""
import numpy as np
from PIL import Image, ImageOps

SIZE = (224, 224)

def to_array(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img).convert("RGB").resize(SIZE, Image.BILINEAR)
    return np.asarray(img, dtype="float32")  # 0..255

def preprocess(x, mode: str):
    if mode == "raw":   # EfficientNet rescales inside the model
        return x
    if mode == "unit":  # custom CNN, and models from the old script
        return x / 255.0
    if mode == "resnet50":
        from tensorflow.keras.applications.resnet50 import preprocess_input
        return preprocess_input(x * 1.0)
    raise ValueError(f"Unknown preprocessing: {mode}")
