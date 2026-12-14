"""视觉适配器边界。

服务端不内置 RT-DETR、SAM 2 或参照物模板检测权重，也不会用人工点标或样例答案
冒充自动识别。优先使用 FRUIT_VISION_PYTHON；未设置时自动发现仓库附带的
vision_adapter.py。适配器以子进程方式提交图像并读取结构化证据。

适配器正常拒判（缺参照、参照歧义、零果、质检失败）会保留为业务状态，不当作
HTTP 502；只有模型加载、推理或协议损坏才标记为视觉执行失败。
"""
import base64
import functools
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAX_RESULT = 4 * 1024 * 1024
TIMEOUT_SECONDS = max(30, int(os.environ.get("FRUIT_VISION_TIMEOUT", "300")))
STATUS_TIMEOUT_SECONDS = 20

MISSING_MODELS = (
    {
        "task": "registered_reference_detection",
        "models": ["已登记普通参照物模板图与标定几何"],
        "protocol": "references.json auto_template",
    },
    {
        "task": "instance_detection",
        "models": ["RT-DETR 本地 safetensors 权重"],
        "protocol": "FRUIT_RTDETR_DIR",
    },
    {
        "task": "instance_segmentation",
        "models": ["SAM 2 本地 safetensors 权重"],
        "protocol": "FRUIT_SAM2_DIR",
    },
)


class MissingModels(Exception):
    def __init__(self, missing=None):
        self.missing = list(missing or MISSING_MODELS)
        names = []
        for item in self.missing:
            models = item.get("models") or [item.get("task") or "视觉模型"]
            names.append(str(models[0]))
        super().__init__("缺少自动识别模型：" + "、".join(names))


class VisionFailure(Exception):
    def __init__(self, status, message, data=None):
        super().__init__(message)
        self.status = status
        self.data = data or {}


class VisionRejected(Exception):
    """适配器给出的正常业务拒判，不是服务端或模型执行失败。"""

    def __init__(self, status, message, persist_state=None, data=None):
        super().__init__(message)
        self.status = status
        self.persist_state = persist_state
        self.data = data or {}


def adapter_path():
    value = os.environ.get("FRUIT_VISION_PYTHON", "").strip()
    if value:
        path = Path(value)
        if not path.is_absolute():
            path = ROOT / path
        return path.resolve()
    candidate = ROOT / "vision_adapter.py"
    return candidate.resolve() if candidate.is_file() else None


def reference_runtime_signature():
    paths = [Path(__file__), adapter_path(), ROOT / "fruit_open_vocab.py",
             ROOT / "reference_proposals.py", ROOT / "ruler_reference.py", ROOT / "references.json"]
    for variable in ("FRUIT_RTDETR_DIR", "FRUIT_SAM2_DIR", "FRUIT_YOLOS_DIR"):
        configured = os.environ.get(variable, "").strip()
        if variable == "FRUIT_YOLOS_DIR" and not configured:
            configured = "models/fruit-yolos"
        if not configured:
            continue
        directory = ROOT / Path(configured)
        if directory.is_file():
            directory = directory.parent
        paths.extend(directory / name for name in ("config.json", "preprocessor_config.json", "model.safetensors.index.json"))
        paths.extend(sorted(directory.glob("model*.safetensors")))
    files = []
    for path in paths:
        if path is not None:
            try:
                resolved = path.resolve(strict=True)
                stat = resolved.stat()
            except OSError:
                files.append((str(path), None))
            else:
                files.append((str(resolved), stat.st_size, stat.st_mtime_ns))
    settings = {key: value for key, value in os.environ.items()
                if key.startswith(("FRUIT_VISION_", "FRUIT_REF_", "FRUIT_DETECTION_", "FRUIT_SAM2_",
                                   "FRUIT_FOCUS_", "FRUIT_EXPOSURE_", "FRUIT_QUALITY_", "FRUIT_MIN_MASK_"))}
    payload = json.dumps([sys.executable, files, settings], sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@functools.lru_cache(maxsize=8)
def _probe_cached(path, mtime, rtdetr_dir, sam2_dir):
    try:
        completed = subprocess.run(
            [sys.executable, path, "--status"],
            input=b"",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=STATUS_TIMEOUT_SECONDS,
            cwd=str(ROOT),
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    if completed.returncode != 0:
        return None
    try:
        data = json.loads(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("status") != "ok":
        return None
    return data


def _probe(path):
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return None
    return _probe_cached(str(path), mtime,
                         os.environ.get("FRUIT_RTDETR_DIR", ""),
                         os.environ.get("FRUIT_SAM2_DIR", ""))


def status():
    path = adapter_path()
    exists = bool(path and path.is_file())
    probe = _probe(path) if exists else None
    if probe is not None:
        models_ready = probe.get("models_ready")
        ready = bool(probe.get("ready", models_ready)) if models_ready is not None else True
        missing = probe.get("missing_models")
        if not isinstance(missing, list):
            missing = [] if models_ready else list(MISSING_MODELS)
        adapter_version = probe.get("adapter_version")
        models = probe.get("models")
        reference_templates = probe.get("reference_templates")
    else:
        models_ready = None
        ready = exists
        missing = [] if exists else list(MISSING_MODELS)
        adapter_version = None
        models = None
        reference_templates = None
    if not exists:
        mode = "auto-blocked-adapter-missing"
        note = ("未设置 FRUIT_VISION_PYTHON，且仓库内未发现 vision_adapter.py；"
                "自动参照与自动实例入口会返回缺失模型。人工确认证据会明确标记为 manual。")
    elif models_ready is False:
        mode = "auto-blocked-model-missing"
        note = "本地视觉模型未就绪。可查看缺失模型清单，或使用人工确认。"
    elif models_ready and isinstance(reference_templates, dict) and not reference_templates.get("ready"):
        mode = "auto-blocked-reference-missing"
        note = "果实识别可用。选照片中的参照物并填写它的实测尺寸后，可估重。"
    elif ready:
        mode = "auto-available"
        note = ("仓库适配器或 FRUIT_VISION_PYTHON 已就绪；真实精度仍取决于本地模型、"
                "已登记模板和现场数据，不能由接口存在与否推断。")
    else:
        mode = "auto-adapter-unverified"
        note = ("视觉适配器文件存在，但未返回 --status 模型状态；"
                "只能按适配器契约运行，模型是否完整由执行结果确认。")
    return {
        "ready": ready,
        "adapter": str(path) if path else None,
        "adapter_available": exists,
        "adapter_protocol": "FRUIT_VISION_PYTHON",
        "adapter_version": adapter_version,
        "models_ready": models_ready,
        "models": models,
        "reference_templates": reference_templates,
        "missing_models": missing,
        "mode": mode,
        "note": note,
    }


def _quality(value):
    if not isinstance(value, dict) or not all(
            type(value.get(key)) is bool for key in ("focus_ok", "exposure_ok")):
        raise VisionFailure(502, "视觉结果缺少明确的 focus_ok 与 exposure_ok",
                            {"task_state": "blocked_vision_error"})
    return dict(value)


def _copy_candidate(value):
    if not isinstance(value, dict):
        return None
    output = {}
    for key in ("reference_id", "label", "state", "reason"):
        raw = value.get(key)
        if isinstance(raw, str):
            output[key] = raw[:300]
    for key in ("confidence", "reference_length_px", "scale_mm_per_px", "scale_error",
                "inlier_ratio", "median_reprojection_px", "perspective_ratio",
                "quad_area_ratio"):
        raw = value.get(key)
        if type(raw) in (int, float) and math.isfinite(float(raw)):
            output[key] = float(raw)
    for key in ("template_matches", "inliers"):
        raw = value.get(key)
        if type(raw) is int:
            output[key] = raw
    if isinstance(value.get("length_axis"), str):
        output["length_axis"] = value["length_axis"][:16]
    quad = value.get("quad")
    if isinstance(quad, list) and len(quad) == 4:
        points = []
        for point in quad:
            if (isinstance(point, (list, tuple)) and len(point) >= 2 and
                    type(point[0]) in (int, float) and type(point[1]) in (int, float) and
                    math.isfinite(float(point[0])) and math.isfinite(float(point[1]))):
                points.append([float(point[0]), float(point[1])])
        if len(points) == 4:
            output["quad"] = points
    return output


def _copy_candidates(value):
    if not isinstance(value, list):
        return None
    copied = [_copy_candidate(item) for item in value[:8]]
    return [item for item in copied if item is not None]


def _copy_instance(raw):
    allowed = ("instance_id", "mask", "occluded", "occluded_side", "confidence",
               "box", "label", "detector_score", "sam_iou", "mask_area_px",
               "mask_points", "centroid_px", "height_mm")
    output = {}
    for key in allowed:
        if key in raw:
            output[key] = raw[key]
    label = output.get("label")
    if label is not None:
        if not isinstance(label, str) or not label.strip() or len(label) > 32:
            raise VisionFailure(502, "视觉实例标签无效", {"task_state": "blocked_vision_error"})
        output["label"] = label.strip()
    return output


def _preview_coordinate(value, limit):
    return type(value) in (int, float) and 0 <= value < limit


def _detection_preview(result, width, height, config):
    instances = result.get("instances")
    if not isinstance(instances, list):
        return []
    preview = []
    for raw in instances[:config["max_instances"]]:
        if not isinstance(raw, dict):
            continue
        box = raw.get("box")
        if not isinstance(box, list) or len(box) != 4:
            continue
        if not all(_preview_coordinate(value, limit)
                   for value, limit in zip(box, (width, height, width, height))):
            continue
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        item = {"box": box}
        if isinstance(raw.get("instance_id"), str) and 0 < len(raw["instance_id"]) <= 64:
            item["instance_id"] = raw["instance_id"]
        if isinstance(raw.get("label"), str):
            item["label"] = raw["label"][:32]
        for flag in ("occluded", "truncated", "quality_ok"):
            if type(raw.get(flag)) is bool:
                item[flag] = raw[flag]
        if raw.get("occluded_side") in ("left", "right", "none"):
            item["occluded_side"] = raw["occluded_side"]
        confidence = raw.get("confidence")
        if type(confidence) in (int, float) and 0 <= confidence <= 1:
            item["confidence"] = confidence
        mask = raw.get("mask")
        if (isinstance(mask, list) and 3 <= len(mask) <= config.get("max_mask_points", 400)
                and all(isinstance(point, list) and len(point) == 2
                        and _preview_coordinate(point[0], width)
                        and _preview_coordinate(point[1], height) for point in mask)):
            item["mask"] = mask
        if result.get("status") == "reference_selection":
            # A detection box may touch a border even when its fruit is fully visible.
            if "mask" not in item or "confidence" not in item:
                item["quality_ok"] = False
            elif any(x <= 0 or y <= 0 or x >= width - 1 or y >= height - 1 for x, y in mask):
                item["truncated"] = True
        preview.append(item)
    return preview


def _reference_options(result, width, height):
    options = result.get("reference_options")
    if not isinstance(options, list):
        return []

    def valid_points(points, minimum, maximum):
        return (isinstance(points, list) and minimum <= len(points) <= maximum
                and all(isinstance(point, list) and len(point) == 2
                        and _preview_coordinate(point[0], width)
                        and _preview_coordinate(point[1], height) for point in points))

    checked = {}
    for option in options[:12]:
        if not isinstance(option, dict):
            continue
        option_id = option.get("id")
        polygon = option.get("polygon")
        line = option.get("measurement_line")
        if not isinstance(option_id, str) or not 0 < len(option_id) <= 32 or option_id in checked:
            continue
        if not valid_points(polygon, 3, 160) or not valid_points(line, 2, 2):
            continue
        if math.hypot(line[0][0] - line[1][0], line[0][1] - line[1][1]) < 8:
            continue
        entry = {"id": option_id, "polygon": polygon, "measurement_line": line,
                 "label": str(option.get("label") or "参照物")[:64],
                 "axis_label": str(option.get("axis_label") or "标线两端的距离")[:64]}
        for key in ("object_family", "measurement_scope", "part_kind", "parent_outline_status"):
            value = option.get(key)
            if isinstance(value, str) and 0 < len(value) <= 40:
                entry[key] = value
        if entry.get("measurement_scope") == "whole":
            shape = polygon + line
            xs, ys = zip(*shape)
            box = [min(xs), min(ys), max(xs), max(ys)]
            if box[2] <= box[0] or box[3] <= box[1] or min(
                    box[0], box[1], width - 1 - box[2], height - 1 - box[3]) < 1:
                entry.update(measurement_scope="part", parent_outline_status="partial")
            else:
                entry["object_box"] = box
        parts = option.get("part_polygons")
        if isinstance(parts, list):
            entry["part_polygons"] = [part for part in parts[:8] if valid_points(part, 3, 12)]
            entry["visible_part_count"] = len(entry["part_polygons"])
        checked[option_id] = entry
    return list(checked.values())


def _rejection_data(result, status_value, quality):
    reference = result.get("reference") if isinstance(result.get("reference"), dict) else {}
    data = {
        "vision_status": status_value,
        "quality": quality,
        "reference_candidates": reference.get("candidates"),
        "reference_state": reference.get("state"),
        "missing_models": result.get("missing_models"),
        "metrics": result.get("metrics") if isinstance(result.get("metrics"), dict) else None,
    }
    return {key: value for key, value in data.items() if value not in (None, [], {})}


def analyze(image, width, height, payload, catalog, config):
    """调用外部适配器，返回经结构校验的视觉证据。"""
    path = adapter_path()
    if not path or not path.is_file():
        raise MissingModels()
    stage = payload.get("stage")
    request = {
        "schema": 1,
        "stage": stage,
        "species": payload.get("species", "apple"),
        "suggest_references": payload.get("suggest_references") is True,
        "expanded_recognition": payload.get("expanded_recognition") is True,
        "image_base64": base64.b64encode(image).decode("ascii"),
        "image_width": width,
        "image_height": height,
        "catalog_version": catalog.get("catalog_version"),
        "references": catalog.get("registrations", []),
        "requirements": {
            "reference": "返回已登记 reference_id 与 reference_length_px，并附候选匹配置信度",
            "instances": "返回 RT-DETR 框与 SAM 2 掩膜，编号稳定且不得重复",
            "quality": "返回 focus_ok、exposure_ok 布尔值及实测指标",
        },
        "config": {
            "min_instances": 1,
            "max_instances": config["max_instances"],
            "min_mask_points": 3,
            "max_mask_points": config.get("max_mask_points", 400),
        },
    }
    try:
        completed = subprocess.run(
            [sys.executable, str(path)],
            input=json.dumps(request).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=TIMEOUT_SECONDS,
            cwd=str(ROOT),
        )
    except subprocess.TimeoutExpired:
        raise VisionFailure(504, "视觉适配器超时，未生成自动证据",
                            {"task_state": "blocked_vision_timeout", "vision_status": "timeout"})
    except OSError as exc:
        raise VisionFailure(502, "视觉适配器无法启动：" + str(exc),
                            {"task_state": "blocked_vision_error", "vision_status": "spawn_error"})
    if len(completed.stdout) > MAX_RESULT:
        raise VisionFailure(502, "视觉适配器输出超出限制",
                            {"task_state": "blocked_vision_error", "vision_status": "oversize"})
    try:
        result = json.loads(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        detail = completed.stderr.decode("utf-8", "replace").strip()[:500]
        raise VisionFailure(502, "视觉适配器未返回有效 JSON：" + (detail or "无错误输出"),
                            {"task_state": "blocked_vision_error", "vision_status": "protocol_error"})
    if not isinstance(result, dict):
        raise VisionFailure(502, "视觉适配器结果必须是 JSON 对象",
                            {"task_state": "blocked_vision_error", "vision_status": "protocol_error"})
    if completed.returncode != 0 and result.get("status") not in (
            "models_missing", "quality_failed", "reference_not_found", "reference_ambiguous",
            "reference_templates_missing", "reference_selection", "mixed_fruit",
            "no_instances", "invalid_image", "species_not_supported", "recognition_only", "expanded_models_missing"):
        detail = result.get("reason") or completed.stderr.decode("utf-8", "replace").strip()[:500]
        raise VisionFailure(502, "视觉适配器执行失败：" + (detail or "无错误输出"),
                            {"task_state": "blocked_vision_error",
                             "vision_status": result.get("status") or "adapter_error"})

    state = result.get("status", "ok")
    quality = result.get("quality") if isinstance(result.get("quality"), dict) else None
    reason = str(result.get("reason") or "适配器拒判")

    if state == "models_missing":
        raise MissingModels(result.get("missing_models"))
    if state in ("reference_not_found", "reference_ambiguous", "reference_templates_missing",
                 "reference_selection", "mixed_fruit", "recognition_only"):
        data = _rejection_data(result, state, quality)
        detected = _detection_preview(result, width, height, config)
        if detected:
            data["detected_instances"] = detected
        if state in ("reference_selection", "mixed_fruit", "recognition_only"):
            if state == "reference_selection":
                data["reference_options"] = _reference_options(result, width, height)
            species, version = result.get("detected_species"), result.get("model_version")
            if species in ("apple", "orange", "banana", "strawberry", "mixed"):
                data["detected_species"] = species
            if isinstance(version, str) and version.strip():
                data["model_version"] = version.strip()[:128]
        raise VisionRejected(422, reason, persist_state="need_retake" if state in ("mixed_fruit", "recognition_only") else "need_reference",
                             data=data)
    if state in ("no_instances", "zero_instances", "species_not_supported", "expanded_models_missing"):
        raise VisionRejected(422, reason, persist_state="need_retake",
                             data=_rejection_data(result, state, quality))
    if state == "quality_failed":
        checked = _quality(quality)
        evidence = {
            "analysis_source": "auto_model",
            "model_version": str(result.get("model_version") or "vision-adapter"),
            "reference": {},
            "instances": [],
            "quality": checked,
            "vision_status": state,
            "notes": reason,
        }
        return evidence
    if state == "invalid_image":
        raise VisionRejected(422, reason, persist_state="need_retake",
                             data=_rejection_data(result, state, quality))
    if state in ("model_load_failed", "inference_failed", "segmentation_failed", "internal_error"):
        raise VisionFailure(502, reason, {"task_state": "blocked_vision_error",
                                          "vision_status": state})
    if state != "ok":
        raise VisionFailure(502, "视觉适配器返回未知状态：" + str(state),
                            {"task_state": "blocked_vision_error", "vision_status": state})

    reference = result.get("reference")
    instances = result.get("instances")
    model_version = result.get("model_version")
    if not isinstance(reference, dict) or not isinstance(instances, list):
        raise VisionFailure(502, "视觉结果缺少 reference 或 instances",
                            {"task_state": "blocked_vision_error"})
    if not isinstance(model_version, str) or not model_version.strip():
        raise VisionFailure(502, "视觉结果缺少 model_version，不能登记为自动识别",
                            {"task_state": "blocked_vision_error"})
    checked_quality = _quality(quality)
    if not instances:
        raise VisionRejected(422, "视觉适配器未返回任何果实实例；请重拍或改人工确认。",
                             persist_state="need_retake",
                             data={"vision_status": "no_instances", "quality": checked_quality})
    if not 1 <= len(instances) <= config["max_instances"]:
        raise VisionFailure(502, "自动实例数量超出支持范围",
                            {"task_state": "blocked_vision_error", "vision_status": "too_many_instances"})
    length_px = reference.get("reference_length_px")
    if type(length_px) not in (int, float) or not math.isfinite(length_px) or length_px <= 2:
        raise VisionFailure(502, "视觉结果缺少有效参照像素长度",
                            {"task_state": "blocked_vision_error", "vision_status": "bad_reference"})
    reference_evidence = {
        "reference_id": reference.get("reference_id"),
        "reference_length_px": float(length_px),
    }
    confidence = reference.get("confidence")
    if confidence is not None:
        if type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise VisionFailure(502, "参照候选匹配置信度无效",
                                {"task_state": "blocked_vision_error"})
        reference_evidence["confidence"] = float(confidence)
    for key in ("scale_mm_per_px", "label", "length_axis", "state"):
        if reference.get(key) is not None:
            reference_evidence[key] = reference[key]
    quad = _copy_candidate(reference).get("quad")
    if quad:
        reference_evidence["quad"] = quad
    candidates = _copy_candidates(reference.get("candidates"))
    if candidates:
        reference_evidence["candidates"] = candidates
    evidence = {
        "analysis_source": "auto_model",
        "model_version": model_version.strip(),
        "reference": reference_evidence,
        "instances": [_copy_instance(raw) for raw in instances if isinstance(raw, dict)],
        "quality": checked_quality,
        "vision_status": "ok",
    }
    if len(evidence["instances"]) != len(instances):
        raise VisionFailure(502, "视觉实例结构无效",
                            {"task_state": "blocked_vision_error", "vision_status": "bad_instance"})
    if result.get("notes"):
        evidence["notes"] = str(result["notes"])[:1000]
    if isinstance(result.get("metrics"), dict):
        evidence["metrics"] = result["metrics"]
    return evidence
