"""
Fashion-MNIST training pipeline for Image Classifier Studio.

The optimized CNN uses convolutional blocks, batch normalization, dropout, L2
regularization, augmentation, early stopping, and learning-rate reduction.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from tensorflow.keras import callbacks, layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator


CONFIG = {
    "img_size": (28, 28, 1),
    "num_classes": 10,
    "batch_size": 64,
    "epochs": 30,
    "learning_rate": 0.001,
    "dropout_rate": 0.4,
    "l2_reg": 0.001,
    "model_path": "models/fashion_cnn.keras",
    "history_path": "models/history.json",
}

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def load_and_preprocess():
    """Load Fashion-MNIST, normalize pixels, reshape channels, and encode labels."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)

    y_train = keras.utils.to_categorical(y_train, CONFIG["num_classes"])
    y_test = keras.utils.to_categorical(y_test, CONFIG["num_classes"])

    print(f"Train: {x_train.shape}, Test: {x_test.shape}")
    return (x_train, y_train), (x_test, y_test)


def get_augmentation() -> ImageDataGenerator:
    return ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1,
    )


def build_baseline_model() -> keras.Model:
    return keras.Sequential(
        [
            layers.Input(shape=CONFIG["img_size"]),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(CONFIG["num_classes"], activation="softmax"),
        ],
        name="baseline_cnn",
    )


def build_optimized_model() -> keras.Model:
    reg = keras.regularizers.l2(CONFIG["l2_reg"])

    return keras.Sequential(
        [
            layers.Input(shape=CONFIG["img_size"]),
            layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.3),
            layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(CONFIG["dropout_rate"]),
            layers.Dense(256, activation="relu", kernel_regularizer=reg),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(CONFIG["num_classes"], activation="softmax"),
        ],
        name="optimized_cnn",
    )


def get_callbacks() -> list[callbacks.Callback]:
    os.makedirs("models", exist_ok=True)
    return [
        callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        callbacks.ModelCheckpoint(CONFIG["model_path"], monitor="val_accuracy", save_best_only=True, verbose=1),
    ]


def train(model_type: str = "optimized"):
    print(f"\n{'=' * 50}")
    print(f"Training {model_type} model")
    print(f"{'=' * 50}\n")

    (x_train, y_train), (x_test, y_test) = load_and_preprocess()
    model = build_optimized_model() if model_type == "optimized" else build_baseline_model()
    model.summary()

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG["learning_rate"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    datagen = get_augmentation()
    datagen.fit(x_train)

    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=CONFIG["batch_size"]),
        steps_per_epoch=len(x_train) // CONFIG["batch_size"],
        epochs=CONFIG["epochs"],
        validation_data=(x_test, y_test),
        callbacks=get_callbacks(),
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Test Loss: {test_loss:.4f}")

    with open(CONFIG["history_path"], "w", encoding="utf-8") as file:
        json.dump(
            {
                "accuracy": history.history["accuracy"],
                "val_accuracy": history.history["val_accuracy"],
                "loss": history.history["loss"],
                "val_loss": history.history["val_loss"],
                "test_accuracy": float(test_acc),
                "test_loss": float(test_loss),
            },
            file,
            indent=2,
        )

    return model, history


def predict(model: keras.Model, image: np.ndarray) -> dict:
    if image.ndim == 2:
        image = np.expand_dims(image, -1)
    image = image.astype("float32") / 255.0
    image = np.expand_dims(image, 0)

    probabilities = model.predict(image, verbose=0)[0]
    top_indices = np.argsort(probabilities)[::-1]

    return {
        "predicted_class": CLASS_NAMES[top_indices[0]],
        "confidence": float(probabilities[top_indices[0]]),
        "top_3": [
            {"class": CLASS_NAMES[index], "probability": float(probabilities[index])}
            for index in top_indices[:3]
        ],
    }


def plot_training_history(history_path: str = CONFIG["history_path"]) -> None:
    with open(history_path, encoding="utf-8") as file:
        h = json.load(file)

    figure, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(h["accuracy"], label="Train")
    ax1.plot(h["val_accuracy"], label="Validation")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(h["loss"], label="Train")
    ax2.plot(h["val_loss"], label="Validation")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    figure.tight_layout()
    Path("models").mkdir(exist_ok=True)
    figure.savefig("models/training_history.png", dpi=150)
    print("Saved: models/training_history.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "optimized"], default="optimized")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    if args.plot and os.path.exists(CONFIG["history_path"]):
        plot_training_history()
    else:
        train(args.model)
