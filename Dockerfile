# ---------- Stage 1: build deps ----------
FROM python:3.13-slim AS builder

WORKDIR /build
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt


# ---------- Stage 2: runtime ----------
FROM python:3.13-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy app code + model artifacts
COPY app/ ./app/
COPY model.pkl .
COPY model_metrics.json .

EXPOSE 8000

# Non-root user for safety
RUN useradd --create-home --uid 1001 appuser && \
    chown -R appuser:appuser /app
USER appuser

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
