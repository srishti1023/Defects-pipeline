"""
Tata Steel Cast Iron Defect Detection API
------------------------------------------
FastAPI service that wraps a YOLOv8 defect-detection model.

Endpoints
---------
GET  /health              -> service + model status
GET  /                     -> simple HTML page to test uploads manually
POST /predict               -> upload an image, get JSON detections back
POST /predict/annotated      -> upload an image, get the annotated image (PNG) back
"""

import base64
import io
import os
import time
from contextlib import asynccontextmanager
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from fastapi import Request
from pydantic import BaseModel
from ultralytics import YOLO

# ============================================================
# Configuration (override via environment variables)
# ============================================================

MODEL_PATH = os.getenv("MODEL_PATH", r"C:\Users\ASUS\Desktop\DEFECT DETECTION\best.pt")
CONF_THRESH = float(os.getenv("CONF_THRESH", "0.25"))
IOU_THRESH = float(os.getenv("IOU_THRESH", "0.45"))
IMG_SIZE = int(os.getenv("IMG_SIZE", "1024"))

CLASS_MAPPING = {
    0: "Bend",
    1: "Blend",
    2: "Blow Hole",
    3: "Coating Peel Off",
    4: "Extra Balancing Hole",
    5: "Line Mark",
    6: "Paint Peel Off",
}

np.random.seed(42)
COLORS = {
    cls_id: tuple(int(c) for c in np.random.randint(0, 255, 3))
    for cls_id in CLASS_MAPPING
}

# ============================================================
# Model loading (once, at startup)
# ============================================================

model: YOLO | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model weights not found at '{MODEL_PATH}'. "
            f"Set the MODEL_PATH environment variable or place best.pt in ./models/"
        )
    model = YOLO(MODEL_PATH)
    print(f"Model loaded from {MODEL_PATH}. Classes: {model.names}")
    yield
    model = None


app = FastAPI(
    title="Tata Steel Cast Iron Defect Detection API",
    description="YOLOv8-based defect detection for cast iron components",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="templates")


# ============================================================
# Schemas
# ============================================================

class Detection(BaseModel):
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


class PredictionResponse(BaseModel):
    image_name: str
    detections: List[Detection]
    detection_count: int
    processing_time_sec: float


# ============================================================
# Helpers
# ============================================================

def read_image_from_upload(file_bytes: bytes) -> np.ndarray:
    array = np.frombuffer(file_bytes, dtype=np.uint8)
    frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Could not decode image file.")
    return frame


def run_inference(frame: np.ndarray):
    results = model(
        frame,
        conf=CONF_THRESH,
        iou=IOU_THRESH,
        imgsz=IMG_SIZE,
        verbose=False,
    )

    boxes = results[0].boxes.xywh.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()
    class_ids = results[0].boxes.cls.cpu().numpy()
    return boxes, confs, class_ids


def draw_annotations(frame: np.ndarray, boxes, confs, class_ids) -> np.ndarray:
    annotated = frame.copy()

    for box, conf, class_id in zip(boxes, confs, class_ids):
        cls_id = int(class_id)
        label = CLASS_MAPPING.get(cls_id, f"Unknown({cls_id})")
        x, y, w, h = box
        x1, y1 = int(x - w / 2), int(y - h / 2)
        x2, y2 = int(x + w / 2), int(y + h / 2)
        color = COLORS.get(cls_id, (0, 255, 0))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 6)

        label_text = f"{label} {conf:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale, font_thickness = 1.0, 3
        (tw, th), _ = cv2.getTextSize(label_text, font, font_scale, font_thickness)

        cv2.rectangle(annotated, (x1, y1 - th - 20), (x1 + tw + 20, y1), color, -1)
        cv2.putText(
            annotated, label_text, (x1 + 10, y1 - 8),
            font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA,
        )

    return annotated


def build_detections(boxes, confs, class_ids) -> List[Detection]:
    detections = []
    for box, conf, class_id in zip(boxes, confs, class_ids):
        cls_id = int(class_id)
        label = CLASS_MAPPING.get(cls_id, f"Unknown({cls_id})")
        x, y, w, h = box
        detections.append(
            Detection(
                label=label,
                confidence=round(float(conf), 4),
                x1=int(x - w / 2),
                y1=int(y - h / 2),
                x2=int(x + w / 2),
                y2=int(y + h / 2),
            )
        )
    return detections


# ============================================================
# Routes
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "model not loaded",
        "model_path": MODEL_PATH,
        "classes": CLASS_MAPPING,
    }


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    start = time.time()
    file_bytes = await file.read()
    frame = read_image_from_upload(file_bytes)

    boxes, confs, class_ids = run_inference(frame)
    detections = build_detections(boxes, confs, class_ids)

    return PredictionResponse(
        image_name=file.filename,
        detections=detections,
        detection_count=len(detections),
        processing_time_sec=round(time.time() - start, 4),
    )


@app.post("/predict/annotated")
async def predict_annotated(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    file_bytes = await file.read()
    frame = read_image_from_upload(file_bytes)

    boxes, confs, class_ids = run_inference(frame)
    annotated = draw_annotations(frame, boxes, confs, class_ids)

    success, encoded = cv2.imencode(".png", annotated)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to encode annotated image.")

    return StreamingResponse(io.BytesIO(encoded.tobytes()), media_type="image/png")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
