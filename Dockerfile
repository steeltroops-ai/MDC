# Multi-stage Dockerfile for Make Data Count ML Project
# Optimized for production deployment with GPU support

# Build stage
FROM nvidia/cuda:11.8-devel-ubuntu20.04 as builder

# Prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3.10-distutils \
    python3-pip \
    build-essential \
    curl \
    git \
    libxml2-dev \
    libxslt1-dev \
    libffi-dev \
    libssl-dev \
    zlib1g-dev \
    libjpeg-dev \
    libpng-dev \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic links for python
RUN ln -s /usr/bin/python3.10 /usr/bin/python
RUN ln -s /usr/bin/python3.10 /usr/bin/python3

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Production stage
FROM nvidia/cuda:11.8-runtime-ubuntu20.04

# Environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONPATH=/app
ENV MODEL_CACHE_DIR=/app/models
ENV DATA_CACHE_DIR=/app/data
ENV LOG_LEVEL=INFO
ENV CUDA_VISIBLE_DEVICES=0

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-distutils \
    python3-pip \
    libxml2 \
    libxslt1.1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic links
RUN ln -s /usr/bin/python3.10 /usr/bin/python
RUN ln -s /usr/bin/python3.10 /usr/bin/python3

# Create non-root user for security
RUN groupadd -r mdcuser && useradd -r -g mdcuser mdcuser

# Set working directory
WORKDIR /app

# Copy Python packages from builder stage
COPY --from=builder /usr/local/lib/python3.10/dist-packages /usr/local/lib/python3.10/dist-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY config.py .
COPY utils.py .
COPY preprocessing.py .
COPY models.py .
COPY evaluation.py .
COPY visualization.py .
COPY requirements.txt .
COPY environment.yml .

# Create necessary directories
RUN mkdir -p /app/models /app/data /app/logs /app/plots /app/cache
RUN mkdir -p /home/mdcuser/.cache/huggingface

# Set permissions
RUN chown -R mdcuser:mdcuser /app /home/mdcuser
RUN chmod +x /app/*.py

# Switch to non-root user
USER mdcuser

# Download required models and data (optional, can be done at runtime)
RUN python -c "from transformers import AutoTokenizer, AutoModel; \
    AutoTokenizer.from_pretrained('allenai/scibert_scivocab_uncased'); \
    AutoModel.from_pretrained('allenai/scibert_scivocab_uncased')" || true

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import torch; import transformers; print('Health check passed')" || exit 1

# Expose port for API (if needed)
EXPOSE 8000

# Default command
CMD ["python", "-c", "print('Make Data Count ML Container Ready')"]

# Build instructions:
# docker build -t mdc-ml:latest .
# docker build -t mdc-ml:gpu --build-arg CUDA_VERSION=11.8 .

# Run instructions:
# CPU only: docker run -it --rm -v $(pwd):/workspace mdc-ml:latest
# GPU: docker run -it --rm --gpus all -v $(pwd):/workspace mdc-ml:latest
# With Jupyter: docker run -it --rm -p 8888:8888 --gpus all -v $(pwd):/workspace mdc-ml:latest jupyter lab --ip=0.0.0.0 --allow-root

# Production deployment:
# docker run -d --name mdc-ml-prod --gpus all \
#   -v /data:/app/data \
#   -v /models:/app/models \
#   -v /logs:/app/logs \
#   -e LOG_LEVEL=INFO \
#   -e CUDA_VISIBLE_DEVICES=0 \
#   --restart unless-stopped \
#   mdc-ml:latest

# Multi-stage build for smaller production image:
# docker build --target builder -t mdc-ml:builder .
# docker build -t mdc-ml:production .

# Security considerations:
# - Non-root user execution
# - Minimal attack surface with runtime-only base image
# - No unnecessary packages in production stage
# - Health checks for container monitoring
# - Proper file permissions and ownership

# Performance optimizations:
# - Multi-stage build reduces final image size
# - Layer caching for faster rebuilds
# - Pre-downloaded models (optional)
# - Optimized CUDA runtime image

# Monitoring and logging:
# - Structured logging to stdout/stderr
# - Health check endpoint
# - Resource usage monitoring
# - Error tracking and alerting

# Development vs Production:
# Development: Include Jupyter, debugging tools, source code mounting
# Production: Minimal runtime, pre-built models, security hardening
