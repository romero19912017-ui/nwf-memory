# NWF Memory Server — автономный контейнер
FROM python:3.11-slim

WORKDIR /app

# системные зависимости (torch CPU + sentence-transformers)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# код
COPY pyproject.toml README.md ./
COPY nwf ./nwf
COPY nwf_memory ./nwf_memory

# зависимости (сервер + энкодер на CPU)
RUN pip install --no-cache-dir ".[server]"

ENV NWF_DEVICE=cpu \
    NWF_DATA_DIR=/data \
    NWF_MODEL_DIR=/models \
    NWF_Z_DIM=128 \
    NWF_RECALL_SIGMA=query

# хранилище (зарядное поле) и модели (nwf_head.pt + encoder) — монтируются
VOLUME /data
VOLUME /models

EXPOSE 8001

CMD ["uvicorn", "nwf_memory.app:app", "--host", "0.0.0.0", "--port", "8001"]
