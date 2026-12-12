# PDC Assignment 2 - FA23-BCS-129 (Dua Fatima)

Food-101 classifier (ResNet-50, 2x T4 on Kaggle) served by FastAPI in Docker,
retrained automatically by Jenkins when a batch CSV is pushed to `data/`.

- `split.py`, `config/FA23-BCS-129.json`: per-student split (seed 1721941055)
- `kaggle/`: `train.py` (first run + retrain modes) and `kernel-metadata.json`
- `app/main.py`: `GET /accuracy`, `POST /predict`
- `Dockerfile`: image `dua9875/fa23-bcs-129-food101`
- `ci/jenkins_build.sh`: the Jenkins "Execute shell" script
