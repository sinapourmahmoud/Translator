# Model API: FastAPI + the trained EN→IT transformer.
#
# CPU build (default):  docker build -t en-it-translator-api .
# GPU build:            docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t en-it-translator-api .
FROM python:3.14-slim

ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements-serve.txt .
RUN pip install torch==${TORCH_VERSION} --index-url ${TORCH_INDEX} \
 && pip install -r requirements-serve.txt

# Code, tokenizers and the averaged checkpoint (the image is self-contained).
COPY config.py dataset.py model.py translate.py server.py ./
COPY tokenizer_opus100_en.json tokenizer_opus100_it.json ./
COPY opus100_weights/averaged.pt opus100_weights/averaged.pt

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
