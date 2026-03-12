# Dockerfile for autoresearch-brats
# Optimized for NVIDIA A100 GPUs with CUDA 12.x and PyTorch 2.x

# Use NVIDIA's official PyTorch image with CUDA 12.4 support
# This image is optimized for A100 GPUs
FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Set up Python and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3

# Install uv (fast Python package manager)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy dependency files first for better caching
COPY pyproject.toml uv.lock ./

# Install dependencies with uv
# Use --system to install into the system Python
RUN uv sync --frozen --no-dev

# Copy application code
COPY prepare.py train.py ./
COPY splits.json ./

# Create directories for data (will be mounted as volumes)
RUN mkdir -p /app/data /app/processed

# Environment variables for optimal A100 performance
# Enable TensorFloat-32 (TF32) for faster matrix operations on A100
ENV NVIDIA_TF32_OVERRIDE=1
# PyTorch memory allocation optimization
ENV PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Disable Python buffering for real-time logs
ENV PYTHONUNBUFFERED=1

# Default command - can be overridden at runtime
CMD ["uv", "run", "train.py"]
