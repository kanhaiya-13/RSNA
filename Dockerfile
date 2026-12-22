FROM python:3.11-slim

WORKDIR /app

COPY requirements-deploy.txt .

RUN pip install --no-cache-dir "torch>=2.1.0,<3.0.0" "torchvision>=0.16.0,<1.0.0" --index-url https://download.pytorch.org/whl/cpu \
    && grep -vE '^(torch|torchvision)' requirements-deploy.txt > requirements-rest.txt \
    && pip install --no-cache-dir -r requirements-rest.txt \
    && rm -f requirements-rest.txt

COPY backend.py .
COPY data/config_backend.py ./data/config_backend.py
COPY outputs/best_model_fold*.pt ./outputs/

ENV PYTHONUNBUFFERED=1 \
    MODEL_DIR=/app/outputs \
    REQUIRE_MODELS=1

CMD uvicorn backend:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1
