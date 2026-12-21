# Used Car Price Intelligence - one image, two services (Streamlit app on 8501, REST API on 8000).
# Build:  docker build -t used-cars-ds .
# Run:    docker compose up         (both services)   or see README for single-container commands.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

# Code + trained artifacts only (raw data and notebooks are not needed to serve predictions)
COPY src/ src/
COPY app/ app/
COPY api/ api/
COPY models/ models/
COPY data/processed/train.csv data/processed/test.csv data/processed/split_meta.json data/processed/
COPY data/samples/ data/samples/
COPY reports/results/ reports/results/
COPY reports/figures/ reports/figures/

EXPOSE 8501 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
