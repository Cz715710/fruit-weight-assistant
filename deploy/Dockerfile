FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    XDG_CACHE_HOME=/tmp/fruit-cache \
    FRUIT_VISION_DEVICE=cpu \
    FRUIT_RTDETR_DIR=/app/models/rtdetr \
    FRUIT_SAM2_DIR=/app/models/sam2 \
    FRUIT_OCR_BACKEND=paddle_inference \
    FRUIT_OCR_DET_DIR=/app/models/ppocrv5/PP-OCRv5_mobile_det_infer \
    FRUIT_OCR_REC_DIR=/app/models/ppocrv5/PP-OCRv5_mobile_rec_infer
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 media-types \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 fruit \
    && useradd --uid 10001 --gid fruit --no-create-home fruit \
    && install -d -m 0750 -o fruit -g fruit /data \
    && mkdir -p /srv/fruit/outputs /srv/fruit/work \
    && ln -s /app "/srv/fruit/outputs/菜市场估重助手_接续开发"
COPY deploy/requirements-linux-amd64.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements-linux-amd64.txt \
    && python -m pip check
COPY server.py workspace_read.py model.py orders.py vision.py vision_adapter.py reference_proposals.py ./
COPY fruit_storage.py migrate_rds.py dcs_cache.py cloud_check.py ./
COPY product_specs.py reference_clues.py receipt_ocr.py multiview.py density_training.py ./
COPY reference_assistant.py reference_assistant_cloud.py reference_dialogue.py standard_sizes.py ruler_reference.py ./
COPY reference_multiphoto.py reference_visual_search.py market_image_search.py object_surface.py ./
COPY fruit_open_vocab.py fruit_selection.py moge_visible_geometry.py strawberry_mass.py ./
COPY scene_router.py scene_router_cloud.py mass_router.py mass_pair_models.py coin_perspective.py ./
COPY product_catalog.json references.json densities.json templates.json ./
COPY web/ ./web/
COPY models/ ./models/
USER 10001:10001
RUN python -c "import paddle.inference, server, zxingcpp, psycopg, redis; from cryptography.hazmat.primitives.ciphers.aead import AESGCM; from transformers import RTDetrForObjectDetection, Sam2Model, YolosForObjectDetection, YolosImageProcessorFast"
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 CMD ["python", "-c", "import json, urllib.request; response = urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3); raise SystemExit(json.load(response).get('ok') is not True)"]
ENTRYPOINT ["python", "server.py"]
CMD ["--host", "0.0.0.0", "--port", "8765", "--data-dir", "/data"]
