from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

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

REALWORLD_MODEL_PATH = BASE_DIR / "models" / "fashion_realworld.keras"
LEGACY_MODEL_PATH = BASE_DIR / "models" / "fashion_cnn.keras"
MODEL_METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"

REALWORLD_IMAGE_SIZE = (224, 224)
LEGACY_IMAGE_SIZE = (28, 28)

REALWORLD_DATASET_DIR = BASE_DIR / "data" / "realworld"
PREPARED_DATASET_DIR = BASE_DIR / "data" / "prepared"

