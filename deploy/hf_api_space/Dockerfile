# Lean FastAPI + Acoustic DSP backend for Hugging Face Docker Spaces (Free CPU tier).
# AI vocal separation is delegated to the companion ZeroGPU Space via gradio_client,
# so PyTorch / CUDA (~2.6 GB) is NOT installed in this image.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VOCAL_ANALYZER_CORS_ORIGINS="https://aclouditation.github.io" \
    VOCAL_ANALYZER_MAX_UPLOAD_MB="35"

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg libsndfile1 && \
    rm -rf /var/lib/apt/lists/*

# Hugging Face Docker Spaces runs containers as non-root UID 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH"

WORKDIR /home/user/app

# Install lean runtime dependencies (no torch / audio-separator).
RUN pip install --user --no-cache-dir \
    "fastapi>=0.115" \
    "uvicorn[standard]>=0.32" \
    "numpy>=1.26" \
    "scipy>=1.13" \
    "soundfile>=0.12" \
    "audioread>=3.0" \
    "imageio-ffmpeg>=0.6" \
    "google-genai>=3.5.0" \
    "python-dotenv>=1.0" \
    "python-multipart>=0.0.18" \
    "gradio-client>=1.5"

COPY --chown=user:user pyproject.toml README.md LICENSE ./
COPY --chown=user:user src ./src

# Install vocal-analyzer without pulling heavy GPU dependencies from pyproject.toml.
RUN pip install --user --no-cache-dir --no-deps .

EXPOSE 7860

CMD ["uvicorn", "vocal_analyzer.web.app:app", "--host", "0.0.0.0", "--port", "7860"]
