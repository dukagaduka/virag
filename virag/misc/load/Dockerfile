# The load stand's stub and runner: virag's own image (FastAPI, uvicorn, httpx2, numpy,
# orjson are there already) plus a progress bar.
ARG VIRAG_IMAGE=virag:2.0.0
FROM ${VIRAG_IMAGE}

USER root
RUN pip install --no-cache-dir "tqdm>=4.66,<5"
COPY stub.py load.py /load/
USER 10001:10001
WORKDIR /load
