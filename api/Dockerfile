# syntax=docker/dockerfile:1
# Imagem da API ArquivoIA: Flask + TrOCR + Kraken (Python 3.12) e, ao lado, o PyLaia num
# Python 3.10 próprio (o PyLaia não corre em 3.12), usado só pelo /transcricao/combinado.
#
# Construir a partir da RAIZ do repositório (precisa de api/ e de research/):
#   docker compose -f api/docker-compose.yml up --build
# Os modelos NÃO vão na imagem: montam-se em /modelos (o zip do research/exportar_modelos.py).

FROM python:3.12-slim

## CPU por omissão. GPU: ver api/docker-compose.gpu.yml (cu124 para a API, cu117 para o PyLaia)
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG PYLAIA_TORCH_INDEX=https://download.pytorch.org/whl/cpu
## 0 = imagem só com o TrOCR (mais pequena; o /transcricao/combinado responde 503)
ARG COM_PYLAIA=1

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

## bibliotecas de sistema do OpenCV / Kraken (libgl, glib) e do torch/torchaudio do PyLaia (libgomp)
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

## ---- 1. ambiente da API (= env arquivoia): torch + dependências
COPY api/requirements.txt /tmp/requirements.txt
RUN pip install --extra-index-url ${TORCH_INDEX} torch==2.6.0 torchvision==0.21.0 -r /tmp/requirements.txt

## ---- 2. ambiente do PyLaia (= env pylaia): Python 3.10 instalado pelo uv em /opt/pylaia
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN if [ "$COM_PYLAIA" = "1" ]; then \
      uv venv --python 3.10 /opt/pylaia \
   && uv pip install --python /opt/pylaia/bin/python --extra-index-url ${PYLAIA_TORCH_INDEX} \
        --index-strategy unsafe-best-match \
        torch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 \
   && uv pip install --python /opt/pylaia/bin/python pylaia==1.1.2 setuptools==65.5.0 ; \
    fi

## o PyLaia chama o `git` ao ser importado (para a versão) e rebenta se não existir
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

## ---- 3. código: a API e as partes do research/ que ela usa
COPY research/pipeline /app/research/pipeline
COPY research/evaluation /app/research/evaluation
COPY research/train/pylaia /app/research/train/pylaia
COPY api /app/api

WORKDIR /app/api
ENV ARQUIVOIA_MODELOS=/modelos \
    ARQUIVOIA_RESEARCH=/app/research \
    ARQUIVOIA_PYLAIA_PYTHON=/opt/pylaia/bin/python

EXPOSE 5000
## 1 processo (os modelos ficam em memória uma só vez); timeout longo: o modo combinado é lento
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "900", "--bind", "0.0.0.0:5000", "app:create_app()"]
