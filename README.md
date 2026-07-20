# Tata Steel Cast Iron Defect Detection API

A FastAPI service that wraps a YOLOv8 model to detect cast iron surface
defects (`Bend`, `Blend`, `Blow Hole`, `Coating Peel Off`,
`Extra Balancing Hole`, `Line Mark`, `Paint Peel Off`) from uploaded images.

## Project structure

```
.
├── app.py              # FastAPI app and inference logic
├── requirements.txt    # pip dependencies
├── pyproject.toml      # project metadata (uv/pip compatible)
├── Dockerfile           # container build
├── models/
│   └── best.pt          # YOLOv8 weights (not included — add your own)
└── templates/
    └── index.html        # minimal browser test page
```

## Setup (local)

```bash
# 1. Create a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your trained weights
mkdir -p models
cp /path/to/best.pt models/best.pt

# 4. Run the server
python app.py
# or: uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Visit `http://localhost:8000` for a simple upload page, or
`http://localhost:8000/docs` for the interactive Swagger API docs.

## API

### `GET /health`
Returns service status and the loaded class list.

### `POST /predict`
Upload an image (`multipart/form-data`, field name `file`) and get JSON detections:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@sample.jpg"
```

```json
{
  "image_name": "sample.jpg",
  "detections": [
    {"label": "Blow Hole", "confidence": 0.87, "x1": 120, "y1": 45, "x2": 210, "y2": 130}
  ],
  "detection_count": 1,
  "processing_time_sec": 0.0421
}
```

### `POST /predict/annotated`
Same input, but returns a PNG image with bounding boxes drawn on it.

```bash
curl -X POST http://localhost:8000/predict/annotated \
  -F "file=@sample.jpg" \
  --output annotated.png
```

## Configuration

All settings are environment variables (see `Dockerfile` for defaults):

| Variable      | Default            | Description                     |
|---------------|---------------------|----------------------------------|
| `MODEL_PATH`  | `models/best.pt`    | Path to YOLO weights             |
| `CONF_THRESH` | `0.25`               | Confidence threshold              |
| `IOU_THRESH`  | `0.45`               | IoU threshold for NMS              |
| `IMG_SIZE`    | `1024`               | Inference image size               |
| `PORT`        | `8000`               | Server port                        |

See `DEPLOYMENT.md` for Docker / cloud deployment instructions.
