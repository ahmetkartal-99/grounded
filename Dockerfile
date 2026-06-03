# syntax=docker/dockerfile:1

# ---- Base image ----------------------------------------------------------
# Slim keeps the image small; 3.11 is current and fast. The package itself
# only requires >=3.10, so this stays comfortably in range.
FROM python:3.11-slim AS runtime

# Don't write .pyc files; stream stdout/stderr straight to the logs.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first, in their own layer, so application code changes
# don't bust the (slow) dependency cache. We copy only the metadata needed to
# resolve and install the package.
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

# Copy the rest of the project (sample corpus, web UI, evals, etc.).
COPY . .

# The API binds 0.0.0.0 inside the container; map it on the host with -p.
EXPOSE 8000

# Run as a non-root user. Good hygiene anywhere, expected in most customer
# environments doing a security review.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

# Start the HTTP API + web UI. Override the command to run `ingest` or `ask`.
CMD ["grounded", "serve", "--host", "0.0.0.0", "--port", "8000"]
