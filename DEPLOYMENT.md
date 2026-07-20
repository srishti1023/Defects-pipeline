# Deployment Guide

## 1. Prerequisites

- Docker installed
- Trained YOLOv8 weights file (`best.pt`) placed at `models/best.pt`

## 2. Build the image

```bash
docker build -t tata-steel-defect-api .
```

## 3. Run the container

```bash
docker run -d \
  --name defect-api \
  -p 8000:8000 \
  -e CONF_THRESH=0.25 \
  -e IOU_THRESH=0.45 \
  -e IMG_SIZE=1024 \
  tata-steel-defect-api
```

Check it's healthy:

```bash
curl http://localhost:8000/health
```

## 4. Updating the model

The weights are baked into the image at `models/best.pt` during `docker build`.
To ship a new model version, replace `models/best.pt` locally and rebuild the image.

If you'd rather not rebuild for every model update, mount the weights as a volume instead:

```bash
docker run -d \
  --name defect-api \
  -p 8000:8000 \
  -v /path/to/local/best.pt:/app/models/best.pt \
  tata-steel-defect-api
```

## 5. Deploying to the cloud

Any container platform works out of the box (the image just needs a GPU if you
want faster inference — CPU works fine for moderate throughput):

- **Google Cloud Run**: `gcloud run deploy --source .` (CPU only; good for light/medium traffic)
- **AWS ECS / Fargate**: push the image to ECR, deploy as a Fargate service
- **Azure Container Apps**: `az containerapp up --source .`
- **Any VM**: `docker run` as above behind nginx/Caddy for TLS

For GPU inference, use a CUDA-enabled base image (e.g. `nvidia/cuda:12.1.0-runtime-ubuntu22.04`)
and install `torch` with CUDA support before `ultralytics`.

## 6. Environment variables reference

| Variable      | Default            | Notes                                   |
|---------------|---------------------|-------------------------------------------|
| `MODEL_PATH`  | `models/best.pt`    | Change if weights are mounted elsewhere    |
| `CONF_THRESH` | `0.25`               | Lower = more (noisier) detections           |
| `IOU_THRESH`  | `0.45`               | Controls duplicate box suppression           |
| `IMG_SIZE`    | `1024`               | Larger = more accurate, slower                |
| `PORT`        | `8000`               | Container listen port                          |

## 7. Health checks

`GET /health` returns `200` with `{"status": "ok"}` once the model has loaded
successfully — use this as the liveness/readiness probe in your orchestrator.
