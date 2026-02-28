# FASHN VTON v1.5 Dockerfile
# Supports GPU inference with CUDA

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# Prevent interactive prompts during installation
ENV DEBIAN_FRONTEND=noninteractive

# Set Python environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3-pip \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

# Set working directory
WORKDIR /app

# Copy project files
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY examples/ ./examples/
COPY scripts/ ./scripts/

# Install Python dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install -e .

# Create weights directory
RUN mkdir -p /app/weights

# Download model weights (optional - can be mounted as volume instead)
# Uncomment the following line to download weights during build:
# RUN python scripts/download_weights.py --weights-dir /app/weights

# Set environment variables for HuggingFace cache
ENV HF_HOME=/app/.cache/huggingface

# Expose port for potential API usage
EXPOSE 8000

# Install FastAPI and Uvicorn for API serving
RUN pip install fastapi uvicorn

# Default command: run FastAPI server for API endpoint
CMD ["uvicorn", "fashn_vton.api:app", "--host", "0.0.0.0", "--port", "8000"]
