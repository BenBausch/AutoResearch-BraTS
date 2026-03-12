#!/bin/bash
# run.sh - Run autoresearch-brats training on a specific GPU
#
# Usage:
#   ./run.sh              # Use GPU 0 (default), 10h timeout
#   ./run.sh 0            # Use GPU 0
#   ./run.sh 1            # Use GPU 1
#   ./run.sh 2            # Use GPU 2
#   ./run.sh 3            # Use GPU 3
#   ./run.sh --timeout 5h # Set max runtime to 5 hours
#   ./run.sh --timeout 30m # Set max runtime to 30 minutes
#   ./run.sh --prepare    # Run data preparation first
#   ./run.sh --build      # Rebuild the container image
#
# On a 4x A100 cluster, GPUs are typically numbered 0-3
#
# Supports both Docker and Podman (auto-detects, prefers podman)

set -e

# Default GPU
GPU_ID="${1:-0}"

# Default max timeout: 10 hours (prevents runaway token consumption)
MAX_TIMEOUT="10h"

# Parse flags
BUILD=false
PREPARE=false
INTERACTIVE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --build)
            BUILD=true
            shift
            ;;
        --prepare)
            PREPARE=true
            shift
            ;;
        --interactive|-i)
            INTERACTIVE=true
            shift
            ;;
        --timeout|-t)
            MAX_TIMEOUT="$2"
            shift 2
            ;;
        [0-3])
            GPU_ID=$1
            shift
            ;;
        *)
            shift
            ;;
    esac
done

# Validate GPU ID
if ! [[ "$GPU_ID" =~ ^[0-3]$ ]]; then
    echo "Error: GPU_ID must be 0, 1, 2, or 3"
    echo "Usage: $0 [GPU_ID] [--build] [--prepare] [--interactive]"
    exit 1
fi

# Auto-detect container runtime (prefer podman over docker)
if command -v podman &>/dev/null; then
    CONTAINER_RT="podman"
elif command -v docker &>/dev/null; then
    CONTAINER_RT="docker"
else
    echo "Error: Neither podman nor docker found in PATH"
    exit 1
fi

echo "=========================================="
echo "autoresearch-brats Container Runner"
echo "=========================================="
echo "Container runtime: $CONTAINER_RT"
echo "GPU ID: $GPU_ID"
echo "Max timeout: $MAX_TIMEOUT"
echo ""

# Show available GPUs
echo "Available GPUs:"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "  (nvidia-smi not available on host)"
echo ""

# Build image if requested or if it doesn't exist
IMAGE_NAME="autoresearch-brats:latest"

if $BUILD || ! $CONTAINER_RT image inspect "$IMAGE_NAME" &>/dev/null; then
    echo "Building container image..."
    $CONTAINER_RT build -t "$IMAGE_NAME" .
    echo ""
fi

# Create output directory if it doesn't exist
mkdir -p output

# GPU flags differ between docker and podman
# Docker: --gpus "device=X"
# Podman: --device nvidia.com/gpu=X (with nvidia-container-toolkit/CDI)
#         or use NVIDIA_VISIBLE_DEVICES env var
get_gpu_flags() {
    local gpu_id=$1
    if [ "$CONTAINER_RT" = "docker" ]; then
        echo "--gpus device=$gpu_id"
    else
        # Podman with CDI (Container Device Interface) for NVIDIA GPUs
        # Requires nvidia-container-toolkit with CDI support
        # Falls back to environment variable method if CDI not available
        if $CONTAINER_RT info 2>/dev/null | grep -q "nvidia.com/gpu"; then
            echo "--device nvidia.com/gpu=$gpu_id"
        else
            # Fallback: use hooks and env var (requires nvidia-container-toolkit)
            echo "--hooks-dir=/usr/share/containers/oci/hooks.d --security-opt=label=disable"
        fi
    fi
}

GPU_FLAGS=$(get_gpu_flags "$GPU_ID")

# Run data preparation if requested
if $PREPARE; then
    echo "Running data preparation on GPU $GPU_ID..."
    $CONTAINER_RT run --rm \
        $GPU_FLAGS \
        --shm-size=8g \
        -v "$(pwd)/data:/app/data" \
        -v "$(pwd)/processed:/app/processed" \
        -v "$(pwd)/splits.json:/app/splits.json" \
        -v "${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}:/root/.kaggle:ro" \
        -e "CUDA_VISIBLE_DEVICES=0" \
        -e "NVIDIA_VISIBLE_DEVICES=$GPU_ID" \
        "$IMAGE_NAME" \
        uv run prepare.py
    echo ""
fi

# Run training
echo "Starting training on GPU $GPU_ID..."
echo "Container will be killed after $MAX_TIMEOUT to prevent runaway execution."
echo ""

# Build the run command array
RUN_CMD=(
    $CONTAINER_RT run --rm
    $GPU_FLAGS
    --shm-size=16g
    -v "$(pwd)/data:/app/data:ro"
    -v "$(pwd)/processed:/app/processed:ro"
    -v "$(pwd)/splits.json:/app/splits.json:ro"
    -v "$(pwd)/output:/app/output"
    -e "CUDA_VISIBLE_DEVICES=0"
    -e "NVIDIA_VISIBLE_DEVICES=$GPU_ID"
    -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
    -e "NVIDIA_TF32_OVERRIDE=1"
)

if $INTERACTIVE; then
    echo "Starting interactive shell (no timeout in interactive mode)..."
    "${RUN_CMD[@]}" -it "$IMAGE_NAME" /bin/bash
else
    # Use timeout to enforce max runtime and prevent runaway token consumption
    # timeout sends SIGTERM first, then SIGKILL after 30s grace period
    if timeout --signal=SIGTERM --kill-after=30s "$MAX_TIMEOUT" "${RUN_CMD[@]}" "$IMAGE_NAME" uv run train.py; then
        echo ""
        echo "Training complete!"
    else
        EXIT_CODE=$?
        if [ $EXIT_CODE -eq 124 ]; then
            echo ""
            echo "=========================================="
            echo "TIMEOUT: Training stopped after $MAX_TIMEOUT"
            echo "This is expected behavior to prevent runaway execution."
            echo "=========================================="
        else
            echo ""
            echo "Training exited with code $EXIT_CODE"
        fi
        exit $EXIT_CODE
    fi
fi
