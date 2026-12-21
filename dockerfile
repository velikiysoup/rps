ARG BASE_IMAGE=python:3.14-slim
FROM ${BASE_IMAGE}

ARG TORCH_VARIANT=cpu

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

RUN pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/${TORCH_VARIANT}

RUN apt-get update && apt-get install -y --no-install-recommends \
    libxcb1 \
    libgl1 \
    libglib2.0-0 \
    libx11-6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -e .

COPY scripts ./scripts
COPY configs ./configs

ENTRYPOINT ["python"]
CMD ["scripts/predict.py", "--help"]
