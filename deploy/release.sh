#!/bin/sh
set -eu

deploy_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
compose() {
    if [ -n "${FRUIT_EXTRA_MODELS_DIR:-}" ]; then
        docker compose -f "$deploy_dir/compose.yaml" -f "$deploy_dir/compose.models.yaml" "$@"
    else
        docker compose -f "$deploy_dir/compose.yaml" "$@"
    fi
}


: "${FRUIT_APPLE_TEST_JPEG:?Provide a non-personal JPEG with one full apple}"
: "${FRUIT_RECEIPT_TEST_JPEG:?Provide a synthetic receipt JPEG with net weight 680g}"
for fixture in "$FRUIT_APPLE_TEST_JPEG" "$FRUIT_RECEIPT_TEST_JPEG"; do
    test -f "$fixture" && test -r "$fixture" || { echo "Missing local validation image" >&2; exit 2; }
done
if [ -e "${FRUIT_RELEASE_ROOT:-/opt/h100-release}/private/managed.active" ] || [ -n "${FRUIT_SERVICES_DIR:-}" ]; then
    echo "此站点使用托管数据源。请使用包含 compose.managed.yaml 的专用发布流程。" >&2
    exit 1
fi
current=$(docker ps -aq --filter label=com.docker.compose.project=fruit-review --filter label=com.docker.compose.service=app)
for id in $current; do
    managed=$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/fruit-services"}}managed{{end}}{{end}}' "$id")
    if [ -n "$managed" ]; then
        echo "检测到运行过托管数据源的容器，已阻止降级到 SQLite。" >&2
        exit 1
    fi
done
compose config --quiet
case "${1:-}" in
    "") compose up -d --build --wait --wait-timeout 180 ;;
    --pull)
        : "${FRUIT_IMAGE:?使用 --pull 时需要指定 SWR 镜像标签或摘要}"
        compose pull app
        compose up -d --no-build --wait --wait-timeout 180
        ;;
    *) printf 'Usage: sh %s [--pull]\n' "$0" >&2; exit 2 ;;
esac
set --
if [ -n "${FRUIT_EXTRA_MODELS_DIR:-}" ]; then
    set -- --require-mass-pair
fi
compose exec -T app python - "$@" < "$deploy_dir/smoke.py"

python_check_ocr='
import sys
from receipt_ocr import inspect_jpeg

result = inspect_jpeg(sys.stdin.buffer.read(), "receipt")
if result.get("ocr_status") != "ok" or not any(
    item.get("net_g") == 680 for item in result.get("candidates", [])
):
    raise SystemExit("PP-OCRv5 未从合成小票中读出净重 680 g")
print("PP-OCRv5 CPU 推理通过。合成小票净重 680 g。")
'
compose exec -T app python -c "$python_check_ocr" < "$FRUIT_RECEIPT_TEST_JPEG"

apple_probe=$(cat <<'PY'
from base64 import b64encode
import sys
from vision_adapter import analyze_request

image = sys.stdin.buffer.read()
result = analyze_request({
    "image_base64": b64encode(image).decode("ascii"),
    "species": "apple",
    "suggest_references": True,
})
if not any(item.get("mask_area_px", 0) > 0 for item in result.get("instances", [])):
    raise SystemExit(f"RT-DETR / SAM 2 未获得样图果实掩膜：{result.get('status')}")
print(f"RT-DETR / SAM 2 CPU 推理通过。{len(result['instances'])} 个果实实例。")
PY
)
compose exec -T app python -c "$apple_probe" < "$FRUIT_APPLE_TEST_JPEG"
