FROM python:3.11-slim

ARG PDF_PARSER=pymupdf

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    BUILT_PDF_PARSER=${PDF_PARSER} \
    PDF_PARSER=${PDF_PARSER}

WORKDIR /app

# Install only the system libraries required by the selected parser.
RUN set -eux; \
    case "${PDF_PARSER}" in \
      pymupdf|pymupdf4llm) ;; \
      docling) \
        apt-get update; \
        apt-get install -y --no-install-recommends \
          libgomp1 libgl1 libglib2.0-0 libstdc++6 libmagic1; \
        rm -rf /var/lib/apt/lists/* ;; \
      *) echo "Unsupported PDF_PARSER: ${PDF_PARSER}" >&2; exit 1 ;; \
    esac

COPY parser/requirements.txt parser/requirements-docling.txt parser/requirements-pymupdf4llm.txt parser/requirements-pymupdf.txt /tmp/

RUN set -eux; \
    case "${PDF_PARSER}" in \
      docling) REQUIREMENTS=/tmp/requirements-docling.txt ;; \
      pymupdf4llm) REQUIREMENTS=/tmp/requirements-pymupdf4llm.txt ;; \
      pymupdf) REQUIREMENTS=/tmp/requirements-pymupdf.txt ;; \
      *) echo "Unsupported PDF_PARSER: ${PDF_PARSER}" >&2; exit 1 ;; \
    esac; \
    python -m pip install --no-cache-dir --no-compile -r "${REQUIREMENTS}"; \
    rm -rf /root/.cache/pip /tmp/requirements*.txt; \
    find /usr/local/lib/python3.11/site-packages -type d -name "__pycache__" -prune -exec rm -rf '{}' +; \
    find /usr/local/lib/python3.11/site-packages -type d -name "tests" -prune -exec rm -rf '{}' +; \
    find /usr/local/lib/python3.11/site-packages -type d -name "test" -prune -exec rm -rf '{}' +

COPY --chown=10001:10001 common/ ./common/
COPY --chown=10001:10001 parser/app/ ./app/

# The parsed-data PVC is mounted here. Create the mount point in the image
# so containerd does not need to create it in a read-only container rootfs.
RUN useradd --uid 10001 --create-home appuser \
    && mkdir -p /data-parsed \
    && chown -R 10001:10001 /app /data-parsed

USER 10001

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
