"""
Production-minded FastAPI service for clothing image classification.

The app prefers a real-world RGB transfer-learning model when one exists. If no
trained model is available, it stays runnable in demo mode with a deterministic
image-statistics classifier so the full-stack experience can still be reviewed.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from classifier_config import (
    CLASS_NAMES,
    LEGACY_MODEL_PATH,
    MODEL_METADATA_PATH,
    REALWORLD_IMAGE_SIZE,
    REALWORLD_MODEL_PATH,
)

try:
    from tensorflow import keras
except Exception:  # pragma: no cover - depends on local ML runtime
    keras = None


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = Path(os.getenv("MODEL_PATH", REALWORLD_MODEL_PATH))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
HISTORY_LIMIT = int(os.getenv("HISTORY_LIMIT", "25"))


class PredictionItem(BaseModel):
    label: str
    probability: float = Field(ge=0, le=1)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    request_id: str
    predicted_class: str
    confidence: float = Field(ge=0, le=1)
    top_predictions: list[PredictionItem]
    inference_ms: float
    model_mode: str
    image: dict[str, Any]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    model_mode: str
    model_path: str
    classes: int
    history_size: int


class HistoryItem(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    request_id: str
    predicted_class: str
    confidence: float
    inference_ms: float
    model_mode: str
    filename: str
    created_at: float


@dataclass
class RuntimeState:
    model: Any | None = None
    model_mode: str = "demo"
    model_error: str | None = None
    model_path: Path | None = None
    metadata: dict[str, Any] | None = None


state = RuntimeState()
history: deque[HistoryItem] = deque(maxlen=HISTORY_LIMIT)

app = FastAPI(
    title="Image Classifier Studio",
    version="2.0.0",
    description="Real-world clothing classifier with model serving, upload validation, and a built-in frontend.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
async def load_model() -> None:
    if keras is None:
        state.model_mode = "demo"
        state.model_error = "TensorFlow is not installed in this Python environment."
        return

    selected_model_path = resolve_model_path()
    if selected_model_path is None:
        state.model_mode = "demo"
        state.model_error = (
            f"No trained model found. Expected {REALWORLD_MODEL_PATH} "
            f"or legacy fallback {LEGACY_MODEL_PATH}."
        )
        return

    try:
        state.model = keras.models.load_model(selected_model_path)
        state.model_path = selected_model_path
        state.metadata = load_metadata(selected_model_path)
        state.model_mode = infer_model_mode(selected_model_path)
        state.model_error = None
    except Exception as exc:  # pragma: no cover - depends on local model file
        state.model = None
        state.model_mode = "demo"
        state.model_error = f"Model load failed: {exc}"


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend assets are missing.")
    return FileResponse(index_path)


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=state.model is not None,
        model_mode=state.model_mode,
        model_path=str(state.model_path or MODEL_PATH),
        classes=len(CLASS_NAMES),
        history_size=len(history),
    )


@app.get("/api/classes")
async def get_classes() -> dict[str, list[str]]:
    return {"classes": CLASS_NAMES}


@app.get("/api/model-card")
async def model_card() -> dict[str, Any]:
    return {
        "name": "Real-World Clothing Classifier",
        "task": "Single-label image classification",
        "input": describe_model_input(),
        "classes": CLASS_NAMES,
        "mode": state.model_mode,
        "model_available": state.model is not None,
        "runtime_note": state.model_error,
        "intended_use": "Classify real clothing and accessory photos into the project taxonomy.",
        "dataset": (
            state.metadata.get("dataset")
            if state.metadata
            else "Real-world transfer-learning dataset not trained yet."
        ),
        "limitations": [
            "Best results require a trained real-world model in models/fashion_realworld.keras.",
            "Images containing multiple products may be classified by the most visually dominant object.",
            "Confidence values should be treated as model scores, not guarantees.",
        ],
    }


@app.get("/api/history", response_model=list[HistoryItem])
async def get_history() -> list[HistoryItem]:
    return list(history)


@app.post("/api/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Upload an image file.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than the 5 MB limit.")

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a supported image.") from exc

    started = time.perf_counter()
    tensor, image_meta = preprocess_image(image, contents)
    probabilities = predict_probabilities(tensor, contents)
    inference_ms = round((time.perf_counter() - started) * 1000, 2)

    ranked_indices = np.argsort(probabilities)[::-1]
    top_predictions = [
        PredictionItem(label=CLASS_NAMES[index], probability=round(float(probabilities[index]), 4))
        for index in ranked_indices[:5]
    ]

    request_id = str(uuid.uuid4())
    response = PredictionResponse(
        request_id=request_id,
        predicted_class=top_predictions[0].label,
        confidence=top_predictions[0].probability,
        top_predictions=top_predictions,
        inference_ms=inference_ms,
        model_mode=state.model_mode,
        image=image_meta,
    )

    history.appendleft(
        HistoryItem(
            request_id=request_id,
            predicted_class=response.predicted_class,
            confidence=response.confidence,
            inference_ms=response.inference_ms,
            model_mode=response.model_mode,
            filename=file.filename or "upload",
            created_at=time.time(),
        )
    )
    return response


def preprocess_image(image: Image.Image, raw_bytes: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    corrected = ImageOps.exif_transpose(image)
    input_size, channels = get_model_input_spec()

    if channels == 1:
        converted = corrected.convert("L")
        resized = converted.resize(input_size, Image.Resampling.LANCZOS)
        tensor = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = np.expand_dims(tensor, axis=(0, -1))
        color_mode = "L"
    else:
        converted = corrected.convert("RGB")
        resized = converted.resize(input_size, Image.Resampling.LANCZOS)
        tensor = np.asarray(resized, dtype=np.float32)
        if state.model_mode != "realworld_mobilenetv2":
            tensor = tensor / 255.0
        tensor = np.expand_dims(tensor, axis=0)
        color_mode = "RGB"

    return tensor, {
        "original_width": corrected.width,
        "original_height": corrected.height,
        "mode": image.mode,
        "bytes": len(raw_bytes),
        "sha256": hashlib.sha256(raw_bytes).hexdigest()[:16],
        "preprocessed_shape": list(tensor.shape),
        "color_mode": color_mode,
    }


def predict_probabilities(tensor: np.ndarray, raw_bytes: bytes) -> np.ndarray:
    if state.model is not None:
        probabilities = state.model.predict(tensor, verbose=0)[0]
        return normalize_probabilities(probabilities)
    return demo_probabilities(tensor, raw_bytes)


def normalize_probabilities(values: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(values, dtype=np.float64)
    probabilities = np.clip(probabilities, 0, None)
    total = probabilities.sum()
    if total <= 0:
        return np.ones(len(CLASS_NAMES), dtype=np.float64) / len(CLASS_NAMES)
    return probabilities / total


def demo_probabilities(tensor: np.ndarray, raw_bytes: bytes) -> np.ndarray:
    """Deterministic fallback that keeps the app usable before training."""
    image = tensor[0]
    if image.ndim == 3:
        if image.max() > 1.0:
            image = image / 255.0
        image = image.mean(axis=-1)

    half_y = max(1, image.shape[0] // 2)
    half_x = max(1, image.shape[1] // 2)
    mean = float(image.mean())
    std = float(image.std())
    vertical_balance = float(image[:half_y].mean() - image[half_y:].mean())
    horizontal_balance = float(image[:, :half_x].mean() - image[:, half_x:].mean())
    edge_score = float(np.abs(np.diff(image, axis=0)).mean() + np.abs(np.diff(image, axis=1)).mean())
    seed = int(hashlib.sha256(raw_bytes).hexdigest()[:8], 16)

    features = np.array(
        [
            1.6 - mean + edge_score,
            0.8 + abs(horizontal_balance) * 4,
            1.1 + std * 2,
            0.9 + max(vertical_balance, 0) * 3,
            1.0 + edge_score * 2,
            0.7 + max(-vertical_balance, 0) * 2,
            1.0 + std + edge_score,
            0.7 + max(-horizontal_balance, 0) * 3,
            0.8 + mean,
            0.6 + ((seed % 100) / 250),
        ],
        dtype=np.float64,
    )
    return normalize_probabilities(features)


def resolve_model_path() -> Path | None:
    candidates = [MODEL_PATH, REALWORLD_MODEL_PATH, LEGACY_MODEL_PATH]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_metadata(model_path: Path) -> dict[str, Any] | None:
    if model_path == REALWORLD_MODEL_PATH and MODEL_METADATA_PATH.exists():
        with open(MODEL_METADATA_PATH, encoding="utf-8") as file:
            return json.load(file)
    if model_path == LEGACY_MODEL_PATH:
        return {
            "model_type": "fashion_mnist_cnn",
            "input_size": [28, 28],
            "input_channels": 1,
            "color_mode": "L",
            "dataset": "Fashion-MNIST grayscale benchmark",
        }
    return None


def infer_model_mode(model_path: Path) -> str:
    if state.metadata and state.metadata.get("model_type"):
        return str(state.metadata["model_type"])
    if model_path == REALWORLD_MODEL_PATH:
        return "realworld_mobilenetv2"
    if model_path == LEGACY_MODEL_PATH:
        return "fashion_mnist_cnn"
    return "keras"


def get_model_input_spec() -> tuple[tuple[int, int], int]:
    if state.metadata:
        size = state.metadata.get("input_size") or list(REALWORLD_IMAGE_SIZE)
        channels = int(state.metadata.get("input_channels") or 3)
        return (int(size[0]), int(size[1])), channels

    if state.model is not None:
        shape = state.model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        if len(shape) == 4 and shape[1] and shape[2] and shape[3]:
            return (int(shape[2]), int(shape[1])), int(shape[3])

    return REALWORLD_IMAGE_SIZE, 3


def describe_model_input() -> str:
    input_size, channels = get_model_input_spec()
    color = "RGB" if channels == 3 else "grayscale"
    return f"{input_size[0]}x{input_size[1]} {color} clothing or accessory image"


# Backward-compatible endpoints for the original README/API shape.
@app.get("/health", response_model=HealthResponse)
async def legacy_health() -> HealthResponse:
    return await health()


@app.get("/classes")
async def legacy_classes() -> dict[str, list[str]]:
    return await get_classes()


@app.post("/predict", response_model=PredictionResponse)
async def legacy_predict(file: UploadFile = File(...)) -> PredictionResponse:
    return await predict(file)
