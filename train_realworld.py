"""
Train a real-world RGB image classifier for the 10 project classes.

This uses transfer learning with MobileNetV2 ImageNet weights. It expects images
prepared in class folders by prepare_realworld_dataset.py.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
import os
from pathlib import Path

from classifier_config import (
    BASE_DIR,
    CLASS_NAMES,
    MODEL_METADATA_PATH,
    PREPARED_DATASET_DIR,
    REALWORLD_IMAGE_SIZE,
    REALWORLD_MODEL_PATH,
)
from prepare_realworld_dataset import CLASS_DIR_NAMES

os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras"))

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


AUTOTUNE = tf.data.AUTOTUNE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PREPARED_DATASET_DIR)
    parser.add_argument("--model-path", type=Path, default=REALWORLD_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine-tune-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-split", type=float, default=0.2)
    args = parser.parse_args()

    train(args)


def train(args: argparse.Namespace) -> keras.Model:
    validate_dataset(args.data_dir)
    args.model_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = load_datasets(args.data_dir, args.batch_size, args.validation_split)
    train_ds = configure_dataset(train_ds, training=True)
    val_ds = configure_dataset(val_ds, training=False)
    class_weight = compute_class_weight(args.data_dir)

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.ModelCheckpoint(args.model_path, monitor="val_accuracy", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
    ]

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=3, name="top_3_accuracy")],
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weight,
    )

    if args.fine_tune_epochs > 0:
        base_model = get_backbone(model)
        base_model.trainable = True
        for layer in base_model.layers[:-35]:
            layer.trainable = False

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=3, name="top_3_accuracy")],
        )
        fine_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
            class_weight=class_weight,
        )
    else:
        fine_history = keras.callbacks.History()
        fine_history.history = {}

    save_metadata(args.model_path, args.data_dir, history.history, fine_history.history)
    print(f"Saved model: {args.model_path}")
    print(f"Saved metadata: {MODEL_METADATA_PATH}")
    return model


def validate_dataset(data_dir: Path) -> None:
    missing = []
    empty = []
    for label in CLASS_NAMES:
        class_dir = data_dir / CLASS_DIR_NAMES[label]
        if not class_dir.exists():
            missing.append(class_dir)
            continue
        if not any(class_dir.iterdir()):
            empty.append(class_dir)

    if missing or empty:
        lines = ["Prepared real-world dataset is incomplete."]
        if missing:
            lines.append("Missing class folders:")
            lines.extend(f"  - {path}" for path in missing)
        if empty:
            lines.append("Empty class folders:")
            lines.extend(f"  - {path}" for path in empty)
        lines.append("Run prepare_realworld_dataset.py after downloading the raw dataset.")
        raise SystemExit("\n".join(lines))


def load_datasets(data_dir: Path, batch_size: int, validation_split: float):
    common = dict(
        directory=data_dir,
        labels="inferred",
        label_mode="categorical",
        class_names=[CLASS_DIR_NAMES[label] for label in CLASS_NAMES],
        image_size=REALWORLD_IMAGE_SIZE,
        batch_size=batch_size,
        validation_split=validation_split,
        seed=42,
    )
    train_ds = keras.utils.image_dataset_from_directory(subset="training", shuffle=True, **common)
    val_ds = keras.utils.image_dataset_from_directory(subset="validation", shuffle=False, **common)
    return train_ds, val_ds


def configure_dataset(dataset: tf.data.Dataset, *, training: bool) -> tf.data.Dataset:
    if training:
        dataset = dataset.shuffle(1024)
    return dataset.prefetch(AUTOTUNE)


def get_backbone(model: keras.Model) -> keras.Model:
    for layer in model.layers:
        if isinstance(layer, keras.Model) and "mobilenetv2" in layer.name.lower():
            return layer
    raise ValueError("MobileNetV2 backbone layer was not found.")


def compute_class_weight(data_dir: Path) -> dict[int, float]:
    counts: Counter[int] = Counter()
    for index, label in enumerate(CLASS_NAMES):
        class_dir = data_dir / CLASS_DIR_NAMES[label]
        counts[index] = sum(1 for path in class_dir.iterdir() if path.is_file())

    total = sum(counts.values())
    weights = {
        index: total / (len(CLASS_NAMES) * max(count, 1))
        for index, count in counts.items()
    }
    print("Class weights:")
    for index, weight in weights.items():
        print(f"  {CLASS_NAMES[index]:12s} count={counts[index]:5d} weight={weight:.2f}")
    return weights


def build_model() -> keras.Model:
    inputs = keras.Input(shape=(*REALWORLD_IMAGE_SIZE, 3), name="image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)
    x = layers.RandomFlip("horizontal", name="augment_flip")(x)
    x = layers.RandomRotation(0.05, name="augment_rotate")(x)
    x = layers.RandomZoom(0.1, name="augment_zoom")(x)
    x = layers.RandomContrast(0.15, name="augment_contrast")(x)
    x = keras.applications.mobilenet_v2.preprocess_input(x * 255.0)

    backbone = keras.applications.MobileNetV2(
        input_shape=(*REALWORLD_IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
        pooling="avg",
    )
    backbone.trainable = False
    x = backbone(x, training=False)
    x = layers.Dropout(0.35)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax", name="class_probabilities")(x)
    return keras.Model(inputs, outputs, name="fashion_realworld_mobilenetv2")


def save_metadata(
    model_path: Path,
    data_dir: Path,
    history: dict[str, list[float]],
    fine_history: dict[str, list[float]],
) -> None:
    MODEL_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_type": "realworld_mobilenetv2",
        "model_path": str(model_path),
        "dataset": "Kaggle Fashion Product Images Small mapped to Fashion-MNIST-compatible labels",
        "data_dir": str(data_dir),
        "class_names": CLASS_NAMES,
        "input_size": list(REALWORLD_IMAGE_SIZE),
        "input_channels": 3,
        "color_mode": "RGB",
        "preprocessing": "mobilenetv2",
        "history": history,
        "fine_tune_history": fine_history,
    }
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


if __name__ == "__main__":
    main()
