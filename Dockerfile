FROM python:3.11-slim

# HF Spaces runs containers as a non-root UID 1000 — build for that
# from the start rather than fixing permission errors after the fact.
RUN useradd -m -u 1000 appuser

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    zstd \
    && rm -rf /var/lib/apt/lists/*

# Ollama itself — only serving ANALYZER_MODEL (llama3.2:1b) locally.
# Generation moved to OpenRouter, so this is the ONLY model that needs
# to run in-container; ~1.3GB, comfortable within the 16GB free tier.
RUN curl -fsSL https://ollama.com/install.sh | sh

# Explicit shared path for BOTH the build-time pull (runs as root) and
# the runtime server (runs as appuser, uid 1000, per HF Spaces'
# requirement below). Without this, `ollama pull` during build stores
# the model under /root/.ollama, appuser can't read it at runtime, and
# every container start would silently re-download ~1.3GB instead of
# using what was baked into the image.
ENV OLLAMA_MODELS=/app/.ollama

COPY requirements.txt .

# sentence-transformers depends on torch, and PyPI's default Linux
# wheel for torch bundles full CUDA/cuDNN support — several GB of GPU
# libraries this app never touches, since Ollama (a separate binary)
# handles all actual LLM inference, and torch here only ever runs a
# small CPU embedding model (bge-small). Installing the CPU-only build
# FIRST, from PyTorch's own CPU wheel index, means the later `pip
# install -r requirements.txt` sees torch already satisfied and won't
# pull the CUDA version instead. This alone should cut the image by
# several GB.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

# NOTE: no `playwright install --with-deps chromium` here anymore.
# Scraping moved entirely to GitHub Actions (see
# scripts/daily_scrape_sync.py + .github/workflows/daily-scrape.yml) —
# this container only ever reads job data from Supabase and
# embeds/reindexes it, it never launches a browser. Dropping Playwright's
# browser install here also meaningfully shrinks this image and its
# build time, since Chromium + its OS-level deps were the single
# heaviest thing this Dockerfile used to install.

COPY . .

# Bake the model into the image at build time so a fresh container
# start doesn't need to re-download ~1.3GB before it can serve a
# single request. Starts Ollama's server just long enough to pull,
# then lets the build step exit — the model persists in this layer,
# at OLLAMA_MODELS above, readable by appuser after the chown below.
RUN (ollama serve &) && sleep 5 && ollama pull llama3.2:1b

RUN mkdir -p data/vectorstore logs && \
    sed -i 's/\r$//' entrypoint.sh && \
    chmod +x entrypoint.sh && \
    chown -R appuser:appuser /app

USER appuser

# HF Spaces only routes traffic to port 7860 — this is not
# configurable from the Dockerfile side, it's fixed by the platform.
EXPOSE 7860

# entrypoint.sh starts Ollama's server in the background, waits for it
# to actually be ready (not just "process started"), then hands off to
# uvicorn — HF Spaces expects one container, one process tree, not a
# separate docker-compose service per component like the Oracle plan.
CMD ["./entrypoint.sh"]