# syntax=docker/dockerfile:1

# FinTrust Gemma — production image (packaging only; no app behavior changes).
#
# Runs the FastAPI pipeline (upload -> extract -> score -> report). The Isolation
# Forest fits from data/training_financial_profiles.json during startup, so no
# pre-trained artifact is shipped — it is rebuilt fresh inside the container on
# first boot. Ships with GEMMA_BACKEND=mock so the container is fully self-contained
# and needs no model download or API key to run the demo.

FROM python:3.12-slim

# libgomp1 is the OpenMP runtime scikit-learn links against; the slim base omits it
# and `import sklearn` / model fitting would otherwise fail with
# "libgomp.so.1: cannot open shared object file". It is a small runtime shared
# library, not a compiler — all deps install from prebuilt manylinux wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GEMMA_BACKEND=mock \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

# --- dependency layer -------------------------------------------------------
# Copy only requirements first so editing app code doesn't invalidate the (slow)
# pip install layer. Production deps only — requirements-dev.txt is for CI.
COPY requirements.txt requirements-gemma.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Optional: a REAL local Gemma model (GEMMA_BACKEND=local). The deps (transformers
# + torch) and weights are multi-GB, so they are NOT baked into the default image.
# To enable:
#   docker build --build-arg INSTALL_GEMMA=true -t fintrust-gemma .
# and mount a Hugging Face cache so weights download once, not per container:
#   docker run -e GEMMA_BACKEND=local -v hf-cache:/home/appuser/.cache/huggingface ...
ARG INSTALL_GEMMA=false
RUN if [ "$INSTALL_GEMMA" = "true" ]; then \
        pip install torch --index-url https://download.pytorch.org/whl/cpu \
        && pip install -r requirements-gemma.txt; \
    fi

# --- application layer ------------------------------------------------------
# .dockerignore keeps out .env / secrets, the venv, caches and the *.joblib model
# (refit fresh here). data/ ships, so the training profiles + demo documents are
# present for the fit and the /demo endpoint.
COPY . .

# Run as an unprivileged user (own the app dir so it can write the refit joblib).
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# A 200 from /health means the Isolation Forest fit (in the lifespan startup) is
# done and the service is ready. Uses stdlib urllib — the slim base has no curl.
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"

CMD ["python", "app.py"]
