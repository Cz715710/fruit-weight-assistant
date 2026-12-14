#!/usr/bin/env python3
"""本地 RT-DETR + SAM 2 + 参照模板视觉适配器。

协议与 vision.py 一致：从标准输入读取一条 JSON 请求，向标准输出写一条 JSON 结果。
本文件只使用本地权重目录，不调用 Hugging Face Hub，也不会自动下载模型：

- FRUIT_RTDETR_DIR：含 config.json、preprocessor_config.json 和 *.safetensors 的目录
- FRUIT_SAM2_DIR：含 config.json、preprocessor_config.json 和 *.safetensors 的目录

参照候选可由当前画面的物体轮廓生成，也可按登记模板匹配。轮廓候选不带实体尺寸。
"""
import base64
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ADAPTER_VERSION = "vision-adapter-6"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

CONFIG_NAMES = ("config.json",)
PROCESSOR_NAMES = ("preprocessor_config.json", "processor_config.json")

_ALIASES = {
    "auto": ("apple", "orange", "banana", "strawberry"),
    "apple": ("apple",),
    "orange": ("orange",),
    "banana": ("banana",),
    "pear": ("pear",),
    "peach": ("peach",),
    "grape": ("grape",),
    "strawberry": ("strawberry",),
    "watermelon": ("watermelon",),
    "lemon": ("lemon",),
    "mango": ("mango",),
}

_CACHE = {}


def _env(name, default=""):
    value = os.environ.get(name, "").strip()
    return value if value else default


def _env_float(name, default):
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return float(default)


def _env_int(name, default):
    try:
        return int(float(_env(name, str(default))))
    except ValueError:
        return int(default)


def _rounded(value, digits=4):
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


def _resolve_dir(env_name):
    value = os.environ.get(env_name, "").strip()
    if not value:
        return None, "missing_env"
    path = Path(value)
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    else:
        path = path.resolve()
    if not path.exists():
        return path, "missing_dir"
    if path.is_file():
        if path.suffix.lower() == ".safetensors":
            path = path.parent
        else:
            return path, "not_directory"
    if not path.is_dir():
        return path, "not_directory"
    return path, None


def _safetensors_files(path):
    direct = sorted(item.name for item in path.glob("*.safetensors") if item.is_file())
    if direct:
        return direct, None
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        return [], "missing_safetensors"
    try:
        with index.open(encoding="utf-8") as stream:
            weight_map = json.load(stream).get("weight_map", {})
    except (OSError, ValueError):
        return [], "invalid_index"
    shards = sorted({str(name) for name in weight_map.values()})
    if not shards:
        return [], "empty_index"
    missing = [name for name in shards if not (path / name).is_file()]
    if missing:
        return [], "missing_shards"
    return shards, None


def _model_entry(env_name, task, label):
    path, error = _resolve_dir(env_name)
    entry = {
        "task": task,
        "label": label,
        "env": env_name,
        "path": str(path) if path is not None else None,
        "ready": False,
        "state": error or "ready",
        "weights": [],
        "missing_models": [],
    }
    if error:
        return entry
    if not any((path / name).is_file() for name in CONFIG_NAMES):
        entry["state"] = "missing_config"
        return entry
    if not any((path / name).is_file() for name in PROCESSOR_NAMES):
        entry["state"] = "missing_preprocessor_config"
        return entry
    weights, weights_error = _safetensors_files(path)
    entry["weights"] = weights
    if weights_error:
        entry["state"] = weights_error
        return entry
    entry["ready"] = True
    return entry


def _template_path(value):
    path = Path(str(value))
    if not path.is_absolute():
        path = (ROOT / path).resolve()
    return path


def _valid_quad(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return False
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return False
        if type(point[0]) not in (int, float) or type(point[1]) not in (int, float):
            return False
        if not math.isfinite(float(point[0])) or not math.isfinite(float(point[1])):
            return False
    return True


def reference_inventory():
    """只检查 references.json 中显式登记的模板，不生成或猜测模板。"""
    candidate = ROOT / "references.json"
    entries = []
    try:
        with candidate.open(encoding="utf-8-sig") as stream:
            catalog = json.load(stream)
    except (OSError, ValueError) as exc:
        return {
            "ready": 0,
            "registered": 0,
            "state": "references-unreadable",
            "reason": "references.json 无法读取：" + str(exc)[:160],
            "entries": [],
        }
    registrations = catalog.get("registrations") or []
    for registration in registrations:
        if not isinstance(registration, dict):
            continue
        spec = registration.get("auto_template")
        item = {
            "reference_id": registration.get("id"),
            "state": "template-not-registered",
            "path": None,
            "reason": "references.json 未登记 auto_template",
        }
        if isinstance(spec, str):
            spec = {"path": spec}
        if isinstance(spec, dict):
            path_value = spec.get("path")
            if not path_value:
                item["state"] = "template-path-missing"
                item["reason"] = "auto_template 缺少 path"
            else:
                path = _template_path(path_value)
                item["path"] = str(path)
                quad = spec.get("quad")
                full_frame = spec.get("full_frame") is True or spec.get("geometry") == "full-frame"
                if not path.is_file():
                    item["state"] = "template-file-missing"
                    item["reason"] = "模板图不存在：" + str(path)
                elif not (_valid_quad(quad) or full_frame):
                    item["state"] = "template-geometry-missing"
                    item["reason"] = "模板图需要显式 quad 四角，或显式设置 full_frame=true"
                elif type(registration.get("length_mm")) not in (int, float) or not math.isfinite(
                        float(registration["length_mm"])) or float(registration["length_mm"]) <= 0:
                    item["state"] = "template-spec-invalid"
                    item["reason"] = "参照物 length_mm 无效"
                else:
                    item["state"] = "ready"
                    item["reason"] = "模板图与标定几何已登记"
        entries.append(item)
    ready = sum(1 for item in entries if item["state"] == "ready")
    registered = sum(1 for item in entries if item.get("state") != "template-not-registered")
    if ready:
        state = "ready"
    elif registered:
        state = "template-incomplete"
    else:
        state = "template-not-registered"
    return {
        "ready": ready,
        "registered": registered,
        "state": state,
        "reason": ("已登记模板可用" if ready else
                   "references.json 中没有可用的 auto_template 模板图和几何元数据"),
        "entries": entries,
    }


def model_status():
    rtdetr = _model_entry("FRUIT_RTDETR_DIR", "instance_detection", "RT-DETR")
    sam2 = _model_entry("FRUIT_SAM2_DIR", "instance_segmentation", "SAM 2")
    templates = reference_inventory()
    missing = []
    if not rtdetr["ready"]:
        missing.append({
            "task": "instance_detection",
            "models": ["RT-DETR 本地 safetensors 权重"],
            "protocol": "FRUIT_RTDETR_DIR",
            "state": rtdetr["state"],
        })
    if not sam2["ready"]:
        missing.append({
            "task": "instance_segmentation",
            "models": ["SAM 2 本地 safetensors 权重"],
            "protocol": "FRUIT_SAM2_DIR",
            "state": sam2["state"],
        })
    if not templates["ready"]:
        missing.append({
            "task": "registered_reference_detection",
            "models": ["已登记普通参照物模板图与标定几何"],
            "protocol": "references.json auto_template",
            "state": templates["state"],
        })
    models_ready = rtdetr["ready"] and sam2["ready"]
    return {
        "schema": 1,
        "status": "ok",
        "adapter_version": ADAPTER_VERSION,
        "models_ready": models_ready,
        "reference_ready": bool(templates["ready"]),
        "ready": models_ready and bool(templates["ready"]),
        "models": {"rtdetr": rtdetr, "sam2": sam2},
        "reference_templates": templates,
        "missing_models": missing,
        "device": _env("FRUIT_VISION_DEVICE", "auto"),
        "offline": True,
    }


def _cv():
    import cv2
    import numpy as np
    return cv2, np


def decode_image(value):
    import numpy as np
    cv2, _ = _cv()
    if not isinstance(value, str) or not value:
        raise ValueError("请求缺少 image_base64")
    if value.startswith("data:"):
        value = value.split(",", 1)[-1]
    raw = base64.b64decode(value, validate=True)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("图像超过 16 MiB")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("OpenCV 无法解码该 JPEG/PNG")
    return image


def _resize_max(image, max_side):
    cv2, _ = _cv()
    height, width = image.shape[:2]
    scale = min(1.0, float(max_side) / max(height, width))
    if scale >= 0.999:
        return image, 1.0
    return cv2.resize(image, (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
                      interpolation=cv2.INTER_AREA), scale


def assess_quality(image):
    cv2, np = _cv()
    max_side = max(320, _env_int("FRUIT_QUALITY_MAX_SIDE", 1600))
    small, scale = _resize_max(image, max_side)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    focus_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())
    low = float(np.percentile(gray, 5))
    high = float(np.percentile(gray, 95))
    total = float(gray.size)
    over = float((gray >= 250).sum()) / total
    under = float((gray <= 5).sum()) / total
    focus_threshold = _env_float("FRUIT_FOCUS_MIN", 70.0)
    dark_threshold = _env_float("FRUIT_EXPOSURE_DARK", 20.0)
    bright_threshold = _env_float("FRUIT_EXPOSURE_BRIGHT", 235.0)
    over_limit = _env_float("FRUIT_OVEREXPOSED_RATIO", 0.25)
    under_limit = _env_float("FRUIT_UNDEREXPOSED_RATIO", 0.25)
    dynamic_min = _env_float("FRUIT_DYNAMIC_RANGE_MIN", 25.0)
    focus_ok = focus_score >= focus_threshold
    exposure_reasons = []
    if mean < dark_threshold:
        exposure_reasons.append("整体偏暗")
    if mean > bright_threshold:
        exposure_reasons.append("整体过亮")
    if over > over_limit:
        exposure_reasons.append("过曝像素比例过高")
    if under > under_limit:
        exposure_reasons.append("欠曝像素比例过高")
    if high - low < dynamic_min:
        exposure_reasons.append("灰度动态范围过低")
    exposure_ok = not exposure_reasons
    quality = {
        "focus_ok": bool(focus_ok),
        "exposure_ok": bool(exposure_ok),
        "focus_score": _rounded(focus_score, 3),
        "focus_threshold": _rounded(focus_threshold, 3),
        "mean_gray": _rounded(mean, 3),
        "gray_p05": _rounded(low, 3),
        "gray_p95": _rounded(high, 3),
        "overexposed_ratio": _rounded(over, 4),
        "underexposed_ratio": _rounded(under, 4),
        "analysis_scale": _rounded(scale, 4),
        "reasons": exposure_reasons + ([] if focus_ok else ["拉普拉斯方差低于清晰度阈值"]),
    }
    return quality


def _subject_exposure(image, items, quality):
    """A white backdrop may clip. Check every foreground mask before allowing it."""
    cv2, np = _cv()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for item in items:
        pixels = gray[item["_mask"] > 0]
        if not pixels.size or (pixels >= 250).mean() > _env_float("FRUIT_OVEREXPOSED_RATIO", .25):
            return False
        if (pixels <= 5).mean() > _env_float("FRUIT_UNDEREXPOSED_RATIO", .25):
            return False
        low, high = np.percentile(pixels, (5, 95))
        if high - low < _env_float("FRUIT_DYNAMIC_RANGE_MIN", 25.):
            return False
    quality.update(exposure_ok=True, exposure_method="fruit_masks", reasons=[])
    return True


def _outline_sectors(image, mask, threshold):
    """Measure visible outline contrast at a fixed *relative* scale for geometry."""
    cv2, np = _cv()
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 128:
        return 0
    pad = int(max(w, h) * .08)
    roi = np.s_[max(y-pad, 0):y+h+pad, max(x-pad, 0):x+w+pad]
    scale = 96 / max(w, h)
    crop = cv2.resize(image[roi], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = (cv2.resize(mask[roi].astype("float32"), crop.shape[1::-1],
                       interpolation=cv2.INTER_AREA) >= .5).astype("uint8")
    ring = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    yy, xx = np.nonzero(ring)
    x, y, w, h = cv2.boundingRect(mask)
    angle = np.arctan2(yy - (y + h / 2), xx - (x + w / 2))
    sectors = np.floor(angle * 4 / np.pi).astype(int) % 8
    # A shadow can nearly cancel the luminance transition on one side of the
    # fruit. The colour transition must also be localised to the contour.
    visible = set()
    for channel in (cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                    cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]):
        lap = cv2.Laplacian(channel, cv2.CV_32F)[yy, xx]
        slope_sq = sum(cv2.Sobel(channel, cv2.CV_32F, dx, dy, scale=1 / 8)[yy, xx] ** 2
                       for dx, dy in ((1, 0), (0, 1)))
        for i in range(8):
            keep = sectors == i
            if keep.sum() < 16:
                continue
            slope = slope_sq[keep].mean()
            if slope >= threshold and lap[keep].var() >= max(threshold, .36 * slope):
                visible.add(i)
    return len(visible)


def _review_subject_focus(image, items, quality):
    """Recheck a sparse scene on the outer boundaries of all segmented fruit."""
    cv2, np = _cv()
    threshold = quality.get("focus_threshold")
    if not threshold or not items or not quality["exposure_ok"] or any(
            item["occluded"] or not .85 <= (item["sam_iou"] or 0) <= 1 for item in items):
        return False
    # Use the same analysis resolution and threshold as the whole-frame test.
    small, _ = _resize_max(image, max(320, _env_int("FRUIT_QUALITY_MAX_SIDE", 1600)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    slope_sq = sum(cv2.Sobel(gray, cv2.CV_32F, dx, dy, scale=1 / 8) ** 2
                   for dx, dy in ((1, 0), (0, 1)))
    ring = np.zeros_like(gray)
    checks = []
    for item in items:
        mask = item["_mask"]
        if mask.shape != gray.shape:
            mask = cv2.resize(mask, gray.shape[::-1], interpolation=cv2.INTER_NEAREST)
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        if not contours:
            return False
        boundary = max(contours, key=cv2.contourArea)
        left, top, width, height = cv2.boundingRect(boundary)
        if min(width, height) < 32:
            return False
        ring.fill(0)
        cv2.drawContours(ring, [boundary], 0, 1, thickness=3)
        y, x = np.nonzero(ring)
        # Require distributed edge detail. A sharp stalk or a neighbouring object
        # cannot compensate for blur over most of the outline.
        angle = np.arctan2(y - (top + height / 2), x - (left + width / 2))
        sectors = np.floor(angle * 4 / np.pi).astype(int) % 8
        sharp = 0
        for sector in range(8):
            keep = sectors == sector
            if np.count_nonzero(keep) < 16:
                continue
            yy, xx = y[keep], x[keep]
            variance = float(lap[yy, xx].var())
            gradient = float(slope_sq[yy, xx].mean())
            # A blurred high-contrast ramp has a strong slope but little curvature.
            if variance >= gradient >= threshold:
                sharp += 1
        checks.append({"instance_id": item["instance_id"], "sharp_sectors": sharp,
                       "edge_variance": _rounded(lap[y, x].var(), 3)})
    quality["subject_focus"] = checks
    method = "fruit_edges"
    for item, check in zip(items, checks):
        if check["sharp_sectors"] >= 6:
            continue
        # For large subjects or a group of independently detected fruit, the
        # outline may be reliable for measuring size even if skin detail is soft.
        # Keep weak masks and small isolated subjects on the strict path.
        if item["sam_iou"] < .93 or (len(items) == 1 and
                item["mask_area_px"] < .10 * image.shape[0] * image.shape[1]):
            return False
        check["outline_sectors"] = _outline_sectors(image, item["_mask"], threshold)
        if check["outline_sectors"] < 6:
            return False
        method = "fruit_outline"
    quality.update(focus_ok=True, focus_method=method, reasons=[])
    return True


def _review_group(image, items, quality):
    if not items or not any(.8 <= item["confidence"] <= 1 for item in items):
        return False
    if not quality["exposure_ok"] and not _subject_exposure(image, items, quality):
        return False
    return quality["focus_ok"] or _review_subject_focus(image, items, quality)


def _review_mixed(image, items, quality):
    """Keep every label visible and admit only independently usable subjects."""
    passed = []
    for item in items:
        local = dict(quality)
        item["quality_ok"] = _review_group(image, [item], local)
        if item["quality_ok"]:
            passed.append(item["instance_id"])
    if passed:
        quality.update(exposure_ok=True, focus_ok=True, reasons=[],
                       accepted_instances=passed, focus_method="individual_masks")
    return bool(passed)


def _template_for(registration):
    cv2, np = _cv()
    spec = registration.get("auto_template")
    if isinstance(spec, str):
        spec = {"path": spec}
    if not isinstance(spec, dict) or not spec.get("path"):
        return None, "template-not-registered", "references.json 未提供 auto_template"
    path = _template_path(spec["path"])
    if not path.is_file():
        return None, "template-file-missing", "模板图不存在：" + str(path)
    length_mm = registration.get("length_mm")
    width_mm = registration.get("width_mm", length_mm)
    if type(length_mm) not in (int, float) or type(width_mm) not in (int, float):
        return None, "template-spec-invalid", "length_mm 或 width_mm 不是数值"
    if not math.isfinite(float(length_mm)) or float(length_mm) <= 0:
        return None, "template-spec-invalid", "length_mm 无效"
    if not math.isfinite(float(width_mm)) or float(width_mm) <= 0:
        return None, "template-spec-invalid", "width_mm 无效"
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None or raw.size == 0:
        return None, "template-unreadable", "模板图无法解码"
    height, width = raw.shape[:2]
    quad = spec.get("quad")
    full_frame = spec.get("full_frame") is True or spec.get("geometry") == "full-frame"
    if not _valid_quad(quad):
        if not full_frame:
            return None, "template-geometry-missing", "模板需要显式 quad 四角或 full_frame=true"
        quad = [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    quad = [[float(point[0]), float(point[1])] for point in quad]
    xs = [point[0] for point in quad]
    ys = [point[1] for point in quad]
    x0 = max(0, int(math.floor(min(xs))))
    y0 = max(0, int(math.floor(min(ys))))
    x1 = min(width, int(math.ceil(max(xs))) + 1)
    y1 = min(height, int(math.ceil(max(ys))) + 1)
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None, "template-too-small", "模板目标区域小于 24 像素"
    crop = raw[y0:y1, x0:x1]
    quad = [[point[0] - x0, point[1] - y0] for point in quad]
    max_side = max(320, _env_int("FRUIT_REF_TEMPLATE_MAX_SIDE", 1600))
    crop, scale = _resize_max(crop, max_side)
    quad = [[point[0] * scale, point[1] * scale] for point in quad]
    contour = np.float32(quad).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour.astype(np.int32)) or cv2.contourArea(contour) < 100:
        return None, "template-geometry-invalid", "模板 quad 不是有效凸四角"
    return {
        "gray": crop,
        "quad": quad,
        "length_mm": float(length_mm),
        "width_mm": float(width_mm),
        "kind": str(registration.get("kind") or ""),
        "length_axis": str(spec.get("length_axis") or ""),
        "source_path": str(path),
        "source_scale": scale,
    }, "ready", "模板可用"


def _edges(quad):
    return [math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]),
            math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]),
            math.hypot(quad[3][0] - quad[2][0], quad[3][1] - quad[2][1]),
            math.hypot(quad[0][0] - quad[3][0], quad[0][1] - quad[3][1])]


def _polygon_area(quad):
    area = 0.0
    for index in range(len(quad)):
        x1, y1 = quad[index]
        x2, y2 = quad[(index + 1) % len(quad)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _is_registered_horizontal(template, image_ratio):
    axis = template["length_axis"].lower()
    if axis in ("horizontal", "h", "x"):
        return True
    if axis in ("vertical", "v", "y"):
        return False
    source_edges = _edges(template["quad"])
    source_h = (source_edges[0] + source_edges[2]) / 2.0
    source_v = (source_edges[1] + source_edges[3]) / 2.0
    if source_h <= 0 or source_v <= 0 or image_ratio <= 0:
        return True
    source_ratio = source_h / source_v
    horizontal_error = abs(source_ratio - image_ratio)
    vertical_error = abs((1.0 / source_ratio) - image_ratio)
    return horizontal_error <= vertical_error


def _match_template(image_gray, image_scale, registration):
    cv2, np = _cv()
    template, state, reason = _template_for(registration)
    if template is None:
        return {
            "reference_id": registration.get("id"),
            "state": state,
            "reason": reason,
            "confidence": 0.0,
        }
    ratio = min(0.95, max(0.5, _env_float("FRUIT_REF_RATIO", 0.75)))
    min_matches = max(4, _env_int("FRUIT_REF_MIN_MATCHES", 10))
    ransac_px = max(1.0, _env_float("FRUIT_REF_RANSAC_PX", 4.0))
    scale_tolerance = max(0.01, _env_float("FRUIT_REF_SCALE_TOLERANCE", 0.12))
    min_confidence = min(0.99, max(0.0, _env_float("FRUIT_REF_MIN_CONFIDENCE", 0.5)))
    ambiguity_delta = max(0.0, _env_float("FRUIT_REF_AMBIGUITY", 0.06))
    max_opposite = max(1.1, _env_float("FRUIT_REF_MAX_OPPOSITE", 3.0))
    min_area_ratio = max(0.00001, _env_float("FRUIT_REF_MIN_AREA_RATIO", 0.0007))

    clahe = _env("FRUIT_REF_CLAHE", "1") == "1"
    if clahe:
        enhancer = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        image_gray = enhancer.apply(image_gray)
        template_gray = enhancer.apply(template["gray"])
    else:
        template_gray = template["gray"]

    orb = cv2.ORB_create(nfeatures=max(500, _env_int("FRUIT_REF_FEATURES", 2500)),
                         scaleFactor=1.2, nlevels=8, edgeThreshold=15,
                         patchSize=31, fastThreshold=10)
    keys_t, desc_t = orb.detectAndCompute(template_gray, None)
    keys_i, desc_i = orb.detectAndCompute(image_gray, None)
    if desc_t is None or desc_i is None or len(keys_t) < min_matches or len(keys_i) < min_matches:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "模板或照片可用 ORB 特征不足",
            "confidence": 0.0,
            "template_matches": 0,
        }

    quad = np.float32(template["quad"]).reshape(-1, 2)
    kept = []
    for keypoint, descriptor in zip(keys_t, desc_t):
        if cv2.pointPolygonTest(quad.reshape(-1, 1, 2), keypoint.pt, False) >= 0:
            kept.append((keypoint, descriptor))
    if len(kept) < min_matches:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "模板凸四角内 ORB 特征不足",
            "confidence": 0.0,
            "template_matches": len(kept),
        }
    keys_t = [item[0] for item in kept]
    desc_t = np.float32([item[1] for item in kept]).astype(np.uint8)

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(desc_t, desc_i, k=2)
    good = []
    ratios = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        first, second = pair
        if second.distance <= 1e-9:
            continue
        value = first.distance / second.distance
        if value <= ratio:
            good.append(first)
            ratios.append(value)
    if len(good) < min_matches:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "汉明 KNN 匹配点不足：{} < {}".format(len(good), min_matches),
            "confidence": 0.0,
            "template_matches": len(good),
        }

    src = np.float32([keys_t[match.queryIdx].pt for match in good]).reshape(-1, 1, 2)
    dst = np.float32([keys_i[match.trainIdx].pt for match in good]).reshape(-1, 1, 2)
    homography, inliers = cv2.findHomography(src, dst, cv2.RANSAC, ransac_px,
                                              maxIters=3000, confidence=0.995)
    if homography is None or inliers is None:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "RANSAC 未得到有效单应矩阵",
            "confidence": 0.0,
            "template_matches": len(good),
        }
    inlier_mask = inliers.reshape(-1).astype(bool)
    inlier_count = int(inlier_mask.sum())
    inlier_ratio = float(inlier_count) / float(len(good))
    if inlier_count < min_matches:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "RANSAC 内点不足：{} < {}".format(inlier_count, min_matches),
            "confidence": 0.0,
            "template_matches": len(good),
        }

    projected = cv2.perspectiveTransform(src, homography).reshape(-1, 2)
    errors = np.linalg.norm(projected - dst.reshape(-1, 2), axis=1)
    reprojection = float(np.median(errors[inlier_mask])) if inlier_count else None
    if reprojection is not None and image_scale < 0.999:
        reprojection = reprojection / image_scale

    mapped = cv2.perspectiveTransform(quad.reshape(-1, 1, 2), homography).reshape(-1, 2)
    if image_scale < 0.999:
        mapped = mapped / image_scale
    mapped_list = [[float(point[0]), float(point[1])] for point in mapped]
    if not cv2.isContourConvex(np.int32(mapped).reshape(-1, 1, 2)):
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "单应映射后的四角不是凸四边形",
            "confidence": 0.0,
            "quad": mapped_list,
            "template_matches": len(good),
            "inliers": inlier_count,
        }

    image_height, image_width = image_gray.shape[:2]
    original_width = image_width / image_scale
    original_height = image_height / image_scale
    if any(point[0] < -0.05 * original_width or point[0] > 1.05 * original_width or
           point[1] < -0.05 * original_height or point[1] > 1.05 * original_height
           for point in mapped_list):
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "映射四角明显超出照片边界",
            "confidence": 0.0,
            "quad": mapped_list,
            "template_matches": len(good),
            "inliers": inlier_count,
        }

    image_edges = _edges(mapped_list)
    if min(image_edges) < 4:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "映射四边形边长过短",
            "confidence": 0.0,
            "quad": mapped_list,
            "template_matches": len(good),
            "inliers": inlier_count,
        }
    area = _polygon_area(mapped_list)
    area_ratio = area / max(1.0, original_width * original_height)
    if area_ratio < min_area_ratio or area_ratio > 0.98:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "映射四边形面积比例不合理：{:.5f}".format(area_ratio),
            "confidence": 0.0,
            "quad": mapped_list,
            "template_matches": len(good),
            "inliers": inlier_count,
        }
    image_h = (image_edges[0] + image_edges[2]) / 2.0
    image_v = (image_edges[1] + image_edges[3]) / 2.0
    if image_h <= 0 or image_v <= 0:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "映射四边形边长为零",
            "confidence": 0.0,
            "template_matches": len(good),
            "inliers": inlier_count,
        }

    length_mm = template["length_mm"]
    width_mm = template["width_mm"]
    ratio_mm = length_mm / width_mm if width_mm > 0 else 1.0
    if abs(ratio_mm - 1.0) < 1e-6 or "circle" in template["kind"].lower():
        registered_px = (image_h + image_v) / 2.0
        orthogonal_px = registered_px
        scale = length_mm / registered_px if registered_px > 0 else float("inf")
        orthogonal_scale = scale
        scale_error = abs(image_h - image_v) / max(1.0, registered_px)
        length_axis = "diameter"
    else:
        horizontal_is_length = _is_registered_horizontal(template, ratio_mm)
        registered_px = image_h if horizontal_is_length else image_v
        orthogonal_px = image_v if horizontal_is_length else image_h
        scale = length_mm / registered_px if registered_px > 0 else float("inf")
        orthogonal_scale = width_mm / orthogonal_px if orthogonal_px > 0 else float("inf")
        scale_error = (abs(scale - orthogonal_scale) /
                       max(1e-6, (scale + orthogonal_scale) / 2.0))
        length_axis = "horizontal" if horizontal_is_length else "vertical"

    if not (math.isfinite(scale) and 0.02 <= scale <= 5.0):
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "毫米/像素尺度超出合理范围：{}".format(_rounded(scale, 6)),
            "confidence": 0.0,
            "quad": mapped_list,
            "template_matches": len(good),
            "inliers": inlier_count,
        }
    if scale_error > scale_tolerance:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "长短边尺度不一致：{:.3%} > {:.3%}".format(scale_error, scale_tolerance),
            "confidence": 0.0,
            "quad": mapped_list,
            "template_matches": len(good),
            "inliers": inlier_count,
            "scale_error": _rounded(scale_error, 4),
        }
    perspective = max(max(image_edges[0], image_edges[2]) / max(1e-6, min(image_edges[0], image_edges[2])),
                      max(image_edges[1], image_edges[3]) / max(1e-6, min(image_edges[1], image_edges[3])))
    if perspective > max_opposite:
        return {
            "reference_id": registration.get("id"),
            "state": "rejected",
            "reason": "透视畸变过大：对边比例 {:.2f} > {:.2f}".format(perspective, max_opposite),
            "confidence": 0.0,
            "quad": mapped_list,
            "template_matches": len(good),
            "inliers": inlier_count,
        }

    mean_ratio = sum(ratios) / len(ratios) if ratios else ratio
    ratio_score = max(0.0, 1.0 - mean_ratio / ratio)
    scale_score = max(0.0, 1.0 - scale_error / scale_tolerance)
    match_score = min(1.0, len(good) / 60.0)
    area_score = min(1.0, area_ratio / 0.02)
    perspective_score = max(0.5, 1.0 - 0.15 * max(0.0, perspective - 1.0))
    confidence = (0.30 * inlier_ratio + 0.25 * scale_score + 0.20 * ratio_score +
                  0.15 * match_score + 0.10 * area_score) * perspective_score
    confidence = max(0.0, min(1.0, confidence))
    accepted = confidence >= min_confidence
    candidate = {
        "reference_id": registration.get("id"),
        "label": registration.get("label"),
        "state": "matched" if accepted else "rejected",
        "reason": "单应与尺度一致性通过" if accepted else
                  "候选置信度 {:.3f} 低于阈值 {:.3f}".format(confidence, min_confidence),
        "confidence": _rounded(confidence, 4),
        "reference_length_px": _rounded(registered_px, 3),
        "orthogonal_length_px": _rounded(orthogonal_px, 3),
        "scale_mm_per_px": _rounded(scale, 6),
        "orthogonal_scale_mm_per_px": _rounded(orthogonal_scale, 6),
        "scale_error": _rounded(scale_error, 4),
        "length_axis": length_axis,
        "quad": [[_rounded(point[0], 2), _rounded(point[1], 2)] for point in mapped_list],
        "template_matches": len(good),
        "inliers": inlier_count,
        "inlier_ratio": _rounded(inlier_ratio, 4),
        "median_reprojection_px": _rounded(reprojection, 3),
        "quad_area_ratio": _rounded(area_ratio, 5),
        "perspective_ratio": _rounded(perspective, 3),
    }
    return candidate


def match_reference(image):
    cv2, _ = _cv()
    catalog_path = ROOT / "references.json"
    try:
        with catalog_path.open(encoding="utf-8-sig") as stream:
            catalog = json.load(stream)
    except (OSError, ValueError) as exc:
        return {"state": "reference_not_found", "reason": "references.json 无法读取：" + str(exc)[:160],
                "candidates": []}
    registrations = [item for item in (catalog.get("registrations") or [])
                     if isinstance(item, dict) and item.get("auto_template")]
    if not registrations:
        return {
            "state": "reference_templates_missing",
            "reason": "还没有登记可识别的参照物模板和实测尺寸，暂时无法换算重量。",
            "candidates": [],
        }
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    max_side = max(320, _env_int("FRUIT_REF_MAX_SIDE", 1600))
    gray, image_scale = _resize_max(gray, max_side)
    candidates = []
    for registration in registrations:
        try:
            candidate = _match_template(gray, image_scale, registration)
        except Exception as exc:
            candidate = {
                "reference_id": registration.get("id"),
                "state": "rejected",
                "reason": "模板匹配异常：" + type(exc).__name__ + ": " + str(exc)[:160],
                "confidence": 0.0,
            }
        candidates.append(candidate)
    candidates.sort(key=lambda item: (-float(item.get("confidence") or 0.0),
                                      str(item.get("reference_id") or "")))
    matched = [item for item in candidates if item.get("state") == "matched"]
    if not matched:
        return {
            "state": "reference_not_found",
            "reason": "已登记模板均未同时通过凸四角、单应与尺度一致性验收",
            "candidates": candidates,
        }
    top = matched[0]
    competitor = next((item for item in matched[1:]
                       if item.get("reference_id") != top.get("reference_id")), None)
    delta = max(0.0, _env_float("FRUIT_REF_AMBIGUITY", 0.06))
    if competitor is not None and float(top["confidence"]) - float(competitor["confidence"]) < delta:
        return {
            "state": "reference_ambiguous",
            "reason": "多个登记参照物的候选置信度过于接近，拒绝自动选择",
            "reference_id": None,
            "confidence": _rounded(top["confidence"], 4),
            "candidates": candidates,
        }
    return {
        "state": "matched",
        "reference_id": top["reference_id"],
        "label": top.get("label"),
        "confidence": top["confidence"],
        "reference_length_px": top["reference_length_px"],
        "scale_mm_per_px": top.get("scale_mm_per_px"),
        "length_axis": top.get("length_axis"),
        "quad": top.get("quad"),
        "candidates": candidates,
        "reason": "已通过 ORB、汉明 KNN、RANSAC 单应、凸四角与尺度一致性验收",
    }


def _select_device(torch):
    requested = _env("FRUIT_VISION_DEVICE", "")
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_rtdetr():
    if "rtdetr" in _CACHE:
        return _CACHE["rtdetr"]
    import torch
    from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
    path, error = _resolve_dir("FRUIT_RTDETR_DIR")
    if error:
        raise RuntimeError("FRUIT_RTDETR_DIR 不可用：" + error)
    torch.set_num_threads(max(1, _env_int("FRUIT_VISION_TORCH_THREADS", 2)))
    processor = RTDetrImageProcessor.from_pretrained(str(path), local_files_only=True)
    model = RTDetrForObjectDetection.from_pretrained(
        str(path), local_files_only=True, use_safetensors=True)
    device = _select_device(torch)
    model.to(device)
    model.eval()
    _CACHE["rtdetr"] = (processor, model, device, path)
    return _CACHE["rtdetr"]


def _load_sam2():
    if "sam2" in _CACHE:
        return _CACHE["sam2"]
    import torch
    try:
        from transformers import Sam2Model, Sam2Processor
    except ImportError as exc:
        raise RuntimeError("当前 transformers 不含 Sam2Model/Sam2Processor：" + str(exc)) from exc
    path, error = _resolve_dir("FRUIT_SAM2_DIR")
    if error:
        raise RuntimeError("FRUIT_SAM2_DIR 不可用：" + error)
    torch.set_num_threads(max(1, _env_int("FRUIT_VISION_TORCH_THREADS", 2)))
    processor = Sam2Processor.from_pretrained(str(path), local_files_only=True)
    model = Sam2Model.from_pretrained(str(path), local_files_only=True, use_safetensors=True)
    device = _select_device(torch)
    model.to(device)
    model.eval()
    _CACHE["sam2"] = (processor, model, device, path)
    return _CACHE["sam2"]


def _accepted_labels(model, species):
    override = _env("FRUIT_VISION_ALLOWED_LABELS", "")
    if override:
        return tuple(item.strip().lower() for item in override.replace(";", ",").split(",") if item.strip())
    aliases = _ALIASES.get(str(species).lower(), (str(species).lower(),))
    id2label = getattr(model.config, "id2label", {}) or {}
    names = {str(value).lower() for value in id2label.values()}
    if not names:
        return aliases
    accepted = tuple(alias for alias in aliases if alias in names)
    return accepted or (str(species).lower(),)


def detect_instances(image, species, object_detections=None):
    from fruit_open_vocab import Unavailable, _iou, detect_strawberries

    if species == "strawberry":
        return _ordered_detections(*detect_strawberries(image))
    import torch
    processor, model, device, path = _load_rtdetr()
    score_threshold = min(0.99, max(0.05, _env_float("FRUIT_DETECTION_THRESHOLD", 0.35)))
    rgb = image[:, :, ::-1].copy()
    inputs = processor(images=rgb, return_tensors="pt")
    inputs = {key: (value.to(device) if hasattr(value, "to") else value)
              for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    target_sizes = torch.tensor([rgb.shape[:2]], device=device)
    try:
        result = processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=score_threshold)[0]
    except TypeError:
        result = processor.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=score_threshold)[0]
    labels = _accepted_labels(model, species)
    id2label = getattr(model.config, "id2label", {}) or {}
    height, width = image.shape[:2]
    min_side = max(1, int(0.005 * min(height, width)))
    detections = []
    for score, label_id, box in zip(result["scores"], result["labels"], result["boxes"]):
        label_id = int(label_id)
        label = str(id2label.get(label_id, id2label.get(str(label_id), label_id))).lower()
        if label not in labels and object_detections is None:
            continue
        x1, y1, x2, y2 = [float(value) for value in box.tolist()]
        x1 = max(0.0, min(width - 1.0, x1))
        y1 = max(0.0, min(height - 1.0, y1))
        x2 = max(0.0, min(width - 1.0, x2))
        y2 = max(0.0, min(height - 1.0, y2))
        if x2 - x1 < min_side or y2 - y1 < min_side:
            continue
        item = {
            "label": label,
            "score": float(score),
            "box": [x1, y1, x2, y2],
        }
        if label in labels:
            detections.append(item)
        elif label != "person" and label not in _ALIASES["auto"] and len(object_detections) < 30:
            object_detections.append(item)
    version = "rtdetr-local:{}".format((path.name or "local")[:48])
    if species == "auto" and not _env("FRUIT_VISION_ALLOWED_LABELS"):
        # COCO does not know strawberries. Recheck isolated uncertain apple
        # predictions, but keep a coherent group supported by a strong apple.
        apple_group = any(d["label"] == "apple" and d["score"] >= .8 for d in detections)
        known = [item for item in detections
                 if apple_group or item["label"] != "apple" or item["score"] >= .7]
        try:
            berries, berry_version = detect_strawberries(image, known=known)
        except Unavailable:
            berries = []
        berries = [berry for berry in berries if berry["score"] >= score_threshold and
                   not any(_iou(berry["box"], d["box"]) > .5 and
                           (d in known or d["score"] >= berry["score"]) for d in detections)]
        if berries:
            detections = [d for d in detections
                          if not any(_iou(berry["box"], d["box"]) > .5 for berry in berries)]
            version = version + "+" + berry_version if detections else berry_version
            detections.extend(berries)
    return _ordered_detections(detections, version)


def _ordered_detections(detections, version):
    detections.sort(key=lambda item: (-item["score"], item["box"][0], item["box"][1]))
    max_instances = max(1, min(32, _env_int("FRUIT_MAX_INSTANCES", 12)))
    detections = detections[:max_instances]
    detections.sort(key=lambda item: (round(item["box"][0], 1), round(item["box"][1], 1)))
    for index, item in enumerate(detections):
        item["instance_id"] = "i{}".format(index + 1)
    return detections, version


def _measurable_detections(detections, min_area):
    """Do not let a speck too small for any valid mask invalidate a full subject."""
    def box_area(item):
        x, y, r, b = item["box"]
        return (r-x) * (b-y)

    if not any(item["score"] >= .8 and box_area(item) >= 10 * min_area for item in detections):
        return detections
    return [item for item in detections if box_area(item) >= min_area or item["score"] >= .8]


def _best_mask(pred, scores, batch_index, prompt_index):
    import torch
    current = pred[batch_index, prompt_index] if pred.dim() == 5 else pred[batch_index]
    if current.dim() == 2:
        best = 0
        iou = None
    else:
        iou_tensor = None
        if scores is not None:
            try:
                if scores.dim() == 3:
                    iou_tensor = scores[batch_index, prompt_index]
                elif scores.dim() == 2:
                    iou_tensor = scores[batch_index]
            except (IndexError, RuntimeError):
                iou_tensor = None
        if iou_tensor is not None and iou_tensor.numel():
            best = int(torch.argmax(iou_tensor).item())
            iou = float(iou_tensor[best].item())
        else:
            best = 0
            iou = None
        current = current[best]
    return current, iou


def _mask_to_binary(logits, height, width):
    import torch
    import torch.nn.functional as functional
    tensor = logits.detach().float()
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    resized = functional.interpolate(tensor, size=(height, width), mode="bilinear",
                                     align_corners=False)[0, 0]
    if float(resized.min()) >= 0.0 and float(resized.max()) <= 1.0:
        binary = resized > 0.5
    else:
        binary = resized > _env_float("FRUIT_SAM2_MASK_THRESHOLD", 0.0)
    return binary.cpu().numpy().astype("uint8")


def _sam2_batch(image, boxes):
    import torch
    processor, model, device, path = _load_sam2()
    height, width = image.shape[:2]
    rgb = image[:, :, ::-1].copy()
    input_boxes = [[[float(value) for value in box] for box in boxes]]
    inputs = processor(images=rgb, input_boxes=input_boxes, return_tensors="pt")
    inputs = {key: (value.to(device) if hasattr(value, "to") else value)
              for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    pred = getattr(outputs, "pred_masks", None)
    if pred is None:
        raise RuntimeError("SAM 2 输出缺少 pred_masks")
    scores = getattr(outputs, "iou_scores", None)
    if pred.dim() not in (4, 5):
        raise RuntimeError("SAM 2 pred_masks 维度异常：{}".format(tuple(pred.shape)))
    prompt_count = pred.shape[1] if pred.dim() == 5 else 1
    if prompt_count != len(boxes):
        raise RuntimeError("SAM 2 返回 {} 个提示位，期望 {}".format(prompt_count, len(boxes)))
    masks = []
    ious = []
    for index in range(len(boxes)):
        best, iou = _best_mask(pred, scores, 0, index)
        masks.append(_mask_to_binary(best, height, width))
        ious.append(iou)
    return masks, ious, path


def segment_instances(image, detections):
    height, width = image.shape[:2]
    boxes = [item["box"] for item in detections]
    masks = None
    ious = None
    path = None
    errors = []
    try:
        masks, ious, path = _sam2_batch(image, boxes)
    except Exception as batch_error:
        errors.append("批量提示失败：" + type(batch_error).__name__ + ": " + str(batch_error)[:200])
        masks = []
        ious = []
        for box in boxes:
            try:
                single_masks, single_ious, path = _sam2_batch(image, [box])
                masks.append(single_masks[0])
                ious.append(single_ious[0])
            except Exception as single_error:
                errors.append("逐框提示失败：" + type(single_error).__name__ + ": " +
                              str(single_error)[:200])
                masks.append(None)
                ious.append(None)
    if any(mask is None for mask in masks):
        raise RuntimeError("；".join(errors)[:900] or "SAM 2 未能生成完整掩膜")
    return masks, ious, path


def _mask_polygon(mask, max_points, min_area):
    cv2, np = _cv()
    mask = mask.astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None, 0.0
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    if area < min_area:
        return None, None, area
    perimeter = float(cv2.arcLength(contour, True))
    epsilon = max(1.0, perimeter * 0.005)
    approx = cv2.approxPolyDP(contour, epsilon, True)
    while len(approx) > max_points and epsilon < perimeter:
        epsilon *= 1.25
        approx = cv2.approxPolyDP(contour, epsilon, True)
    if len(approx) < 3:
        approx = cv2.convexHull(contour)
        while len(approx) > max_points and epsilon < perimeter:
            epsilon *= 1.25
            approx = cv2.approxPolyDP(approx, epsilon, True)
    if len(approx) < 3 or len(approx) > max_points:
        return None, None, area
    points = [[int(round(float(point[0][0]))), int(round(float(point[0][1])))]
              for point in approx]
    return points, contour, area


def _flag_occlusion(items, width, height):
    import numpy as np
    margin = 1
    for index, item in enumerate(items):
        mask = item["_mask"].astype(bool)
        touches_left = bool(mask[:, :margin].any())
        touches_right = bool(mask[:, -margin:].any())
        touches_top = bool(mask[:margin, :].any())
        touches_bottom = bool(mask[-margin:, :].any())
        item["occluded"] = bool(touches_left or touches_right or touches_top or touches_bottom)
        item["truncated"] = item["occluded"]
        item["quality_ok"] = not item["truncated"]
        if item["occluded"]:
            item["occluded_side"] = "left" if touches_left else ("right" if touches_right else "none")
        item["_overlap"] = 0
    for left_index, left in enumerate(items):
        for right_index in range(left_index + 1, len(items)):
            right = items[right_index]
            left_mask = left["_mask"].astype(bool)
            right_mask = right["_mask"].astype(bool)
            intersection = int(np.logical_and(left_mask, right_mask).sum())
            if not intersection:
                continue
            smaller = min(int(left_mask.sum()), int(right_mask.sum()))
            share = intersection / max(1, smaller)
            if share < 0.12:
                continue
            hidden = left if left["_mask"].sum() < right["_mask"].sum() else right
            visible = right if hidden is left else left
            hidden["occluded"] = True
            hidden["_overlap"] = max(float(hidden.get("_overlap", 0.0)), float(share))
            if hidden["occluded_side"] not in ("left", "right"):
                hidden["occluded_side"] = ("left" if hidden["centroid_px"][0] <
                                           visible["centroid_px"][0] else "right")


def _model_version(sam2_path):
    rtdetr_path, _ = _resolve_dir("FRUIT_RTDETR_DIR")
    rtdetr_name = (rtdetr_path.name if rtdetr_path else "local")[:48]
    sam2_name = (sam2_path.name if sam2_path else "local")[:48]
    return "rtdetr-local:{}|sam2-local:{}|{}".format(rtdetr_name, sam2_name, ADAPTER_VERSION)


def _rejection(status, reason, **extra):
    result = {"schema": 1, "status": status, "reason": reason,
              "adapter_version": ADAPTER_VERSION}
    result.update(extra)
    return result


def _reference_preview(reference, quality, width, height, instances):
    return _rejection(
        reference["state"],
        reference.get("reason") or "照片里没有匹配到可核验尺寸的参照物，暂时无法估重。",
        quality=quality,
        image_width=width,
        image_height=height,
        reference=reference,
        instances=instances,
    )


def analyze_request(request):
    from fruit_open_vocab import Unavailable

    started = time.time()
    state = model_status()
    if not state["models_ready"]:
        return _rejection(
            "models_missing",
            "缺少本地 RT-DETR 或 SAM 2 safetensors 模型；适配器不会联网下载。",
            missing_models=state["missing_models"],
            models=state["models"],
            reference_templates=state["reference_templates"],
        )
    species = str(request.get("species") or "apple")
    suggest = request.get("suggest_references") is True
    expanded = request.get("expanded_recognition") is True and species == "auto" and request.get("stage") == "first"
    try:
        image = decode_image(request.get("image_base64"))
    except Exception as exc:
        return _rejection("invalid_image", "图像解码失败：" + str(exc)[:200])
    height, width = image.shape[:2]
    quality = assess_quality(image)
    geometry_quality = quality["focus_ok"] and quality["exposure_ok"]

    def reject_quality():
        return _rejection(
            "quality_failed",
            "首图质检未通过：" + "、".join(quality["reasons"] or ["失焦或曝光异常"]),
            quality=quality,
            image_width=width,
            image_height=height,
            reference={"state": "not_attempted", "candidates": []},
            instances=[],
        )

    first_suggestion = suggest and request.get("stage") == "first"
    if not geometry_quality and not (first_suggestion and species in ("auto", "apple", "orange", "strawberry")):
        return reject_quality()
    reference = {"state": "reference_selection"} if suggest else match_reference(image)
    has_scale = reference["state"] == "matched"
    objects = [] if suggest else None
    try:
        if expanded:
            from fruit_open_vocab import detect
            detections, rtdetr_version = detect(image)
        else:
            detections, rtdetr_version = detect_instances(image, species, objects) if suggest else detect_instances(image, species)
    except Unavailable as exc:
        return _rejection("expanded_models_missing", str(exc), quality=quality, instances=[])
    except Exception as exc:
        return _rejection(
            "inference_failed",
            "水果检测失败：" + type(exc).__name__ + ": " + str(exc)[:300],
            quality=quality,
            reference=reference,
        )
    if not detections:
        if not geometry_quality:
            return reject_quality()
        return _rejection(
            "no_instances",
            "没有找到所选品类的整果。请确认订单品类，或把果实放在干净背景上重拍。",
            quality=quality,
            image_width=width,
            image_height=height,
            reference=reference,
            instances=[],
            metrics={"detector": rtdetr_version, "detected": 0},
        )

    min_mask_area = max(100.0, _env_float("FRUIT_MIN_MASK_AREA", 100.0))
    if first_suggestion and not expanded:
        detections = _measurable_detections(detections, min_mask_area)
    preview_boxes = [{"instance_id": item["instance_id"], "box": item["box"],
                      "confidence": item["score"], "label": item["label"]}
                     for item in detections] if not has_scale else []
    detected_labels = {item["label"] for item in detections}
    mixed_selection = first_suggestion and species == "auto" and len(detected_labels) > 1
    preview_only = expanded or detected_labels == {"banana"} or (len(detected_labels) > 1 and not mixed_selection)
    review_focus = not geometry_quality and not preview_only
    if review_focus and not mixed_selection:
        # A strong fruit in a group warrants segmentation of its neighbours.
        # Each neighbour must still independently pass the mask and edge checks.
        if not any(.8 <= d["score"] <= 1 for d in detections):
            return reject_quality()
        if not quality["exposure_ok"] and not (
                quality.get("overexposed_ratio", 0) > .0 and quality.get("gray_p05", 255) < 225):
            return reject_quality()
    try:
        masks, ious, sam2_path = segment_instances(image, detections)
    except Exception as exc:
        if review_focus:
            return reject_quality()
        if not has_scale and not suggest:
            return _reference_preview(reference, quality, width, height, preview_boxes)
        return _rejection(
            "segmentation_failed",
            "SAM 2 分割失败：" + str(exc)[:300],
            quality=quality,
            reference=reference,
            metrics={"detector": rtdetr_version, "detected": len(detections)},
        )

    if review_focus and (masks is None or ious is None or len(masks) != len(detections)
                         or len(ious) != len(detections)):
        return reject_quality()
    max_mask_points = max(8, min(400, _env_int("FRUIT_MAX_MASK_POINTS", 160)))
    cv2, _ = _cv()
    items = []
    for index, (detection, mask, iou) in enumerate(zip(detections, masks, ious)):
        points, contour, area = _mask_polygon(mask, max_mask_points, min_mask_area)
        if points is None:
            if review_focus:
                return reject_quality()
            if not has_scale and not suggest:
                return _reference_preview(reference, quality, width, height, preview_boxes)
            return _rejection(
                "segmentation_failed",
                "SAM 2 实例 {} 未生成有效闭合轮廓（面积 {:.1f} px）".format(
                    detection["instance_id"], area),
                quality=quality,
                reference=reference,
            )
        moments = cv2.moments(contour)
        if moments["m00"] > 0:
            cx = float(moments["m10"] / moments["m00"])
            cy = float(moments["m01"] / moments["m00"])
        else:
            cx = float(sum(point[0] for point in points) / len(points))
            cy = float(sum(point[1] for point in points) / len(points))
        x = [point[0] for point in points]
        y = [point[1] for point in points]
        items.append({
            "instance_id": detection["instance_id"],
            "label": detection["label"],
            "mask": points,
            "box": [_rounded(min(x), 2), _rounded(min(y), 2),
                    _rounded(max(x), 2), _rounded(max(y), 2)],
            "confidence": _rounded(detection["score"], 4),
            "detector_score": _rounded(detection["score"], 4),
            "sam_iou": _rounded(iou if iou is not None else None, 4),
            "mask_area_px": _rounded(area, 2),
            "mask_points": len(points),
            "centroid_px": [_rounded(cx, 2), _rounded(cy, 2)],
            "occluded": False,
            "occluded_side": "none",
            "_mask": mask,
        })
    items.sort(key=lambda item: (item["centroid_px"][0], item["centroid_px"][1]))
    for index, item in enumerate(items):
        item["instance_id"] = "i{}".format(index + 1)
    _flag_occlusion(items, width, height)
    whole = [item for item in items if not item["truncated"]]
    usable = bool(whole)
    if review_focus and usable:
        if mixed_selection:
            usable = _review_mixed(image, whole, quality)
        elif not _review_group(image, whole, quality):
            return reject_quality()
    output_instances = []
    for item in items:
        clean = dict(item)
        clean.pop("_mask", None)
        clean.pop("_overlap", None)
        output_instances.append(clean)

    if expanded:
        message = "已标出开放词表果类候选。请核对名称，可按果实查看单图可见表面。"
        if not geometry_quality:
            message += "整体质检未通过，本图只用于识别预览。"
        return _rejection(
            "recognition_only", message,
            image_width=width, image_height=height, instances=output_instances, quality=quality,
            metrics={"detector": rtdetr_version}, model_version=rtdetr_version+"+sam2",
        )
    if first_suggestion and not preview_only and not usable:
        return _rejection(
            "recognition_only", "已标出水果。请把完整果实拍入画面并对焦后再估重。",
            image_width=width, image_height=height, quality=quality, instances=output_instances,
            model_version=rtdetr_version+"+sam2",
        )
    if species == "auto" and len(detected_labels) != 1 and not mixed_selection:
        return _rejection(
            "mixed_fruit", "已分别标出不同品类。需要估重时，请把同一品类的苹果或甜橙放在一起拍。",
            image_width=width, image_height=height, instances=output_instances, quality=quality,
            model_version=_model_version(sam2_path),
        )
    if detected_labels == {"banana"}:
        return _rejection(
            "recognition_only", "已识别并分割香蕉。可查看单图可见表面。香蕉的估重模型还需单独校准。",
            image_width=width, image_height=height, instances=output_instances, quality=quality,
            detected_species="banana", model_version=_model_version(sam2_path),
        )

    if suggest:
        from reference_proposals import propose_references, tray_reference

        options = propose_references(image, output_instances, objects)
        tray = tray_reference(image, output_instances)
        if tray:
            options = [tray, *options][:8]
        return _rejection(
            "reference_selection",
            "请选择一个参照物并填写标线对应的实测尺寸。" if options else
            "没有找到合适的参照物。请让轮廓清楚、尺寸可量的物体完整入镜。",
            image_width=width, image_height=height, quality=quality, instances=output_instances,
            reference=reference, reference_options=options,
            detected_species="mixed" if mixed_selection else detections[0]["label"],
            model_version="{}|sam2-local:{}|{}".format(rtdetr_version, sam2_path.name, ADAPTER_VERSION),
        )
    if not has_scale:
        return _reference_preview(reference, quality, width, height, output_instances or preview_boxes)

    elapsed = time.time() - started
    return {
        "schema": 1,
        "status": "ok",
        "adapter_version": ADAPTER_VERSION,
        "model_version": _model_version(sam2_path),
        "detector_model": rtdetr_version,
        "reference": reference,
        "instances": output_instances,
        "quality": quality,
        "image_width": width,
        "image_height": height,
        "metrics": {
            "elapsed_seconds": _rounded(elapsed, 3),
            "detected": len(detections),
            "segmented": len(output_instances),
            "max_mask_points": max_mask_points,
            "offline": True,
        },
        "notes": ("本地 RT-DETR 与 SAM 2 权重推理；未连接 Hugging Face Hub。"
                  "参照匹配仅使用 references.json 中由使用者登记的模板图，未生成模板或真实照片。"
                  "自动识别精度仍须现场独立验收。"),
    }


def emit(value):
    line = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    sys.stdout.buffer.write(line.encode("utf-8"))
    sys.stdout.buffer.flush()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--status" in argv or "status" in argv:
        emit(model_status())
        return 0
    try:
        request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        if not isinstance(request, dict):
            raise ValueError("请求必须是 JSON 对象")
        result = analyze_request(request)
        emit(result)
        return 0
    except Exception as exc:
        emit(_rejection("internal_error", type(exc).__name__ + ": " + str(exc)[:300]))
        return 1


if __name__ == "__main__":
    sys.exit(main())
