FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install build and runtime libraries in one stage. Installing the venv in the
# final image avoids copying a multi-GB Docling environment between stages.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        libgomp1 \
        libgl1 \
        libglib2.0-0 \
        libstdc++6 \
        libmagic1 \
    && rm -rf /var/lib/apt/lists/*

COPY parser/requirements.txt /tmp/requirements.txt

RUN python -m pip install --no-cache-dir --no-compile -r /tmp/requirements.txt \
    && apt-get purge -y --auto-remove build-essential gcc \
    && rm -rf /var/lib/apt/lists/* /root/.cache/pip /tmp/requirements.txt \
    && find /usr/local/lib/python3.11/site-packages -type d -name "__pycache__" -prune -exec rm -rf '{}' + \
    && find /usr/local/lib/python3.11/site-packages -type d -name "tests" -prune -exec rm -rf '{}' + \
    && find /usr/local/lib/python3.11/site-packages -type d -name "test" -prune -exec rm -rf '{}' +

COPY --chown=10001:10001 parser/app/ ./app/

RUN useradd --uid 10001 --create-home appuser \
    && chown -R 10001:10001 /app

USER 10001

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
