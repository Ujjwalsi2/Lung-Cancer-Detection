"""Your training script, multi-class. Run: python train.py [--models cnn] [--epochs 10]"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np, pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0, ResNet50
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
from ml.core import preprocess

DATA, OUT = Path(os.getenv("DATA_DIR", "data")), Path(os.getenv("MODEL_DIR", "models"))
EXT = {".png", ".jpg", ".jpeg", ".bmp"}

def collect():
    classes = sorted(p.name for p in (DATA / "base").iterdir() if p.is_dir())
    if len(classes) < 2: raise SystemExit("Need at least 2 class folders in data/base")
    rows, seen, digests = [], set(), []
    for source in ("base", "new"):
        for c in classes:
            for f in sorted((DATA / source / c).glob("*")):
                if f.suffix.lower() not in EXT: continue
                h = hashlib.sha256(f.read_bytes()).hexdigest()
                if h in seen: continue
                seen.add(h)
                digests.append(h)
                b = int(h, 16) % 100  # a file keeps its split as data grows
                split = "train" if source == "new" or b < 70 else "val" if b < 85 else "test"
                rows.append((str(f.resolve()), c, split))
    df = pd.DataFrame(rows, columns=["filename", "class", "split"])
    for s in ("train", "val", "test"):
        if df[df.split == s]["class"].nunique() < len(classes): raise SystemExit(f"{s} split is missing a class: add images")
    digest = hashlib.sha256("".join(sorted(digests)).encode()).hexdigest()
    return classes, df, digest

def flow(df, classes, split, mode):
    aug = dict(rotation_range=10, width_shift_range=.05, height_shift_range=.05, zoom_range=.1) if split == "train" else {}
    gen = ImageDataGenerator(preprocessing_function=lambda x: preprocess(x, mode), **aug)
    return gen.flow_from_dataframe(df[df.split == split], classes=classes, target_size=(224, 224),
        interpolation="bilinear", class_mode="categorical", batch_size=32, shuffle=split == "train")

def head(body, n, optimizer="adam"):
    model = keras.Sequential([*body, layers.Dense(n, activation="softmax")])
    model.compile(optimizer=optimizer, loss="categorical_crossentropy", metrics=["accuracy"])
    return model

def build_cnn(n):
    return head([keras.Input((224, 224, 3)),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dense(128, activation="relu")], n)

def build_efficientnet(n):
    base = EfficientNetB0(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    return head([base, layers.GlobalAveragePooling2D(), layers.Dense(128, activation="relu")], n)

def build_resnet(n):
    base = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    for i, l in enumerate(base.layers):
        l.trainable = i >= 100 and not isinstance(l, layers.BatchNormalization)
    return head([base, layers.GlobalAveragePooling2D(), layers.Dense(256, activation="relu"), layers.Dropout(.5)],
                n, keras.optimizers.SGD(learning_rate=.001, momentum=.9))

MODELS = {"cnn": (build_cnn, "unit"), "efficientnetb0": (build_efficientnet, "raw"), "resnet50": (build_resnet, "resnet50")}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    keras.utils.set_random_seed(42)
    classes, df, digest = collect()
    OUT.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name in a.models:
        build, mode = MODELS[name]
        artifact = f"{name}-{stamp}"  # versioned: old runs stay available for comparison/rollback
        print(f"Training {name}...", flush=True)
        train, val, test = (flow(df, classes, s, mode) for s in ("train", "val", "test"))
        model = build(len(classes))
        model.fit(train, validation_data=val, epochs=a.epochs, verbose=2, callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=2)])
        y, pred, ids = test.classes, model.predict(test).argmax(1), list(range(len(classes)))
        model.save(OUT / f"{artifact}.tmp.keras")
        os.replace(OUT / f"{artifact}.tmp.keras", OUT / f"{artifact}.keras")
        (OUT / f"{artifact}.json").write_text(json.dumps({
            "version": stamp, "classes": classes, "preprocessing": mode,
            "dataset_digest": digest,
            "split_sizes": df.split.value_counts().to_dict(),
            "test_metrics": {"per_class": classification_report(y, pred, labels=ids, target_names=classes, output_dict=True, zero_division=0),
                             "confusion_matrix": confusion_matrix(y, pred, labels=ids).tolist()}}, indent=2))

if __name__ == "__main__":
    main()
