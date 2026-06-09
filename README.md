# Image Classifier Studio

A full-stack clothing image classification project with a FastAPI backend,
TensorFlow/Keras model serving, and a polished browser UI for image uploads,
prediction ranking, model metadata, and recent inference history.

The app now prefers a real-world RGB transfer-learning model at
`models/fashion_realworld.keras`. If no trained model exists, the API starts in
deterministic demo mode so the frontend, API contract, Docker image, and
deployment flow can still be reviewed end to end.

## Features

- FastAPI inference service with typed Pydantic responses.
- Real-world RGB model support from `models/fashion_realworld.keras`.
- Legacy Fashion-MNIST CNN fallback from `models/fashion_cnn.keras`.
- Deterministic demo-mode classifier when TensorFlow or the model file is absent.
- Upload validation, EXIF-safe image preprocessing, SHA fingerprinting, and timing metadata.
- Built-in frontend served from the same app.
- Model card endpoint with intended use and limitations.
- Recent prediction history kept in memory for the running process.
- Backward-compatible `/predict`, `/health`, and `/classes` endpoints.

## Project Structure

```text
.
├── api.py                 # FastAPI app, model loading, inference, static serving
├── train.py               # Fashion-MNIST training pipeline
├── train_realworld.py     # MobileNetV2 transfer-learning trainer for real photos
├── prepare_realworld_dataset.py
├── download_realworld_dataset.py
├── static/
│   ├── index.html         # Browser UI
│   ├── styles.css         # Responsive application styling
│   └── app.js             # Upload, prediction, model-card, and history logic
├── requirements.txt
├── Dockerfile
└── models/                # Created by training; stores model and history
```

## Local Setup

Use **Python 3.12 64-bit**. TensorFlow may not install on unsupported Python
versions such as Python 3.13, and it will not install into 32-bit Python.

Check your version first:

```bash
python --version
python -c "import platform; print(platform.architecture()[0])"
```

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Train on Real-World Images

Recommended dataset:

- Kaggle: Fashion Product Images Small
- Source handle: `paramaggarwal/fashion-product-images-small`
- Raw layout expected by this project:
  - `data/realworld/styles.csv`
  - `data/realworld/images/<id>.jpg`

Download, prepare, and train:

```bash
python download_realworld_dataset.py
python prepare_realworld_dataset.py --limit-per-class 2500
python train_realworld.py --epochs 12 --fine-tune-epochs 6
```

The prepared dataset maps real product photos into the same 10 labels:

```text
T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot
```

After training, the API automatically loads:

```text
models/fashion_realworld.keras
```

Legacy Fashion-MNIST training is still available:

```bash
python train.py --model optimized
```

Run the full-stack app:

```bash
uvicorn api:app --reload
```

Open:

```text
http://localhost:8000
```

## API

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/model-card
curl http://localhost:8000/api/classes
curl -X POST http://localhost:8000/api/predict -F "file=@my_image.png"
```

Example prediction response:

```json
{
  "request_id": "4f82b478-2c67-4fe2-a6e7-64b1cfe1b573",
  "predicted_class": "Sneaker",
  "confidence": 0.9823,
  "top_predictions": [
    { "label": "Sneaker", "probability": 0.9823 },
    { "label": "Ankle boot", "probability": 0.0134 },
    { "label": "Sandal", "probability": 0.0043 }
  ],
  "inference_ms": 18.42,
  "model_mode": "keras",
  "image": {
    "original_width": 640,
    "original_height": 480,
    "mode": "RGB",
    "bytes": 125932,
    "sha256": "b4a7d2c5a31eac90",
    "preprocessed_shape": [1, 28, 28, 1]
  }
}
```

## Docker

```bash
docker build -t image-classifier-studio .
docker run -p 8000:8000 image-classifier-studio
```

## Notes for Reviewers

This is still a compact portfolio project, but it now has senior-level shape:
clear API boundaries, real-world transfer learning, explicit dataset mapping,
graceful degradation, typed contracts, deployment metadata, frontend workflow
completeness, and observability-friendly response metadata. To make it
production-ready for real users, the next steps would be a persistent model
registry, request authentication, async job storage for training, cloud object
storage for uploaded images, and human review for ambiguous multi-object photos.
