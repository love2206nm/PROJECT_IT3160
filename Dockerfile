# ==============================================================================
# Production Dockerfile for AI Career Copilot
# Optimized for Render (512MB RAM, Dynamic $PORT) & Hugging Face Spaces (UID 1000)
# ==============================================================================

FROM python:3.11-slim

# Set environment variables for Python, Threading & Server
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=10000 \
    HOST=0.0.0.0 \
    APP_ENV=production \
    DEBUG=false \
    DEBIAN_FRONTEND=noninteractive

# Install minimal OS dependencies (libgomp1 for FAISS/XGBoost/ONNX, curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user compatible with Render and Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 appuser && \
    mkdir -p /app/logs /app/data/sessions && \
    chown -R appuser:appuser /app

WORKDIR /app

# Install Python dependencies first for optimal Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source code, models (XGBoost, Clustering, FAISS, ONNX embedder), clean datasets, and static frontend
COPY --chown=appuser:appuser . .

# Ensure appuser owns runtime writable directories
RUN mkdir -p /app/logs /app/data/sessions && \
    chown -R appuser:appuser /app && \
    chmod -R 775 /app/logs /app/data/sessions

# Switch to non-root user
USER appuser

# Render uses $PORT (default 10000), Cloud Run 8080, local 8000, HF Spaces 7860
EXPOSE 8080 8000 10000 7860

# Health check to ensure the service is running
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Launch FastAPI ASGI server via main.py
CMD ["python", "main.py"]
