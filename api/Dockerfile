# Build context is the repository root (the image also carries db/migrations).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MIGRATIONS_DIR=/srv/migrations MODEL_PATH=/srv/models
# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY api/requirements.txt .
RUN pip install -r requirements.txt
COPY api/creditlens ./creditlens
COPY db/migrations ./migrations
# Models are trained at build time from the deterministic synthetic generator (a few seconds), so the image is self-contained.
RUN python -m creditlens train --out /srv/models
RUN useradd -m svc && chown -R svc /srv
USER svc
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=3s --retries=30 CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["python", "-m", "creditlens", "serve", "--port", "8000"]
