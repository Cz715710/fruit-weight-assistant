"""整单估重领域逻辑：闭合轮廓、形状对照、密度、补拍与独立去皮复称。

本模块只使用 Python 标准库。它不生成任何“自动识别”结论；自动证据必须由
vision.py 的外部适配器提供，人工证据与合成练习证据分别保留来源标签。
"""
import copy
import json
import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import vision
import scene_router
import strawberry_mass
import fruit_selection
import standard_sizes

ROOT = Path(__file__).resolve().parent
MAX_INSTANCES = 12
MIN_MASK_POINTS = 3
MAX_MASK_POINTS = 400
MAX_SIDE_MM = 300.0
MAX_WEIGHT_G = 100000.0
REFERENCE_INPUT_VERSION = "deepseek-reference-span-v3"

DEFAULT_CONFIG = {
    "max_instances": MAX_INSTANCES,
    "min_mask_points": MIN_MASK_POINTS,
    "max_mask_points": MAX_MASK_POINTS,
    "min_image_side": 320,
    "min_image_pixels": 320 * 240,
    "thickness_ratio": 1.0,
    "thickness_uncertainty": 0.08,
    "residual_thickness_uncertainty": 0.02,
    "occlusion_uncertainty": 0.06,
    "base_followup_seconds": 8.0,
    "per_instance_seconds": 1.2,
    "side_move_seconds": 3.0,
    "time_cost_g_per_s": 0.35,
    "min_recommendation_net_g": 1.0,
}

ASSUMPTIONS = {
    "thickness_ratio": "无侧视时第三轴按两径几何均值乘 1.0；该系数沿用旧演示模型，未经新整单数据重新拟合。",
    "thickness_uncertainty": "无侧视厚度相对歧义 8%，为工程假设，不是现场测量得到的置信区间。",
    "residual_thickness_uncertainty": "已有侧视后剩余厚度相对歧义 2%，为工程假设。",
    "occlusion_uncertainty": "被遮挡实例额外增加 6% 相对歧义，为工程假设。",
    "time_cost_g_per_s": "补拍动作时间按 0.35 克/秒折算，为工程常数，须由现场操作记录替换。",
    "density": "密度常量来自密度库 reference-constant，不是真实训练数据。",
    "acceptance": "未接入现场独立去皮复称数据，任何 B09 指标均不评分，不能声明验收。",
}


class Rejected(Exception):
    def __init__(self, status, message, persist_state=None, data=None):
        super().__init__(message)
        self.status = status
        self.persist_state = persist_state
        self.data = data or {}


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def next_updated_at(order):
    """Keep the order revision distinct even for two writes in one millisecond."""
    now = stamp()
    try:
        previous = datetime.fromisoformat(order["updated_at"])
    except (KeyError, TypeError, ValueError):
        return now
    if previous.tzinfo is not None and previous >= datetime.fromisoformat(now):
        return (previous.astimezone(timezone.utc) + timedelta(milliseconds=1)).isoformat(timespec="milliseconds")
    return now


def _check_revision(order, payload):
    if "expected_updated_at" in payload:
        version = payload["expected_updated_at"]
        if not isinstance(version, str) or not version or version != order.get("updated_at"):
            raise Rejected(409, "记录已更新，请刷新并核对最新结果。")


def finite_number(value, label, limit, allow_zero=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise Rejected(400, "{}必须是有限数值".format(label))
    if (value < 0 if allow_zero else value <= 0) or value > limit:
        raise Rejected(400, "{}超出支持范围（上限 {}）".format(label, limit))
    return float(value)


def _read_json(path, default):
    candidate = Path(path) if path else default
    with candidate.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if data.get("schema") != 1:
        raise ValueError("不支持的配置格式：" + str(candidate))
    return data


def load_catalog(path=None):
    data = _read_json(path, ROOT / "references.json")
    registrations = data.get("registrations")
    if not isinstance(registrations, list) or not registrations:
        raise ValueError("参照物目录为空")
    seen = set()
    for entry in registrations:
        for field in ("id", "label", "length_mm", "source", "calibrated", "registration_date"):
            if field not in entry:
                raise ValueError("参照物缺少字段 " + field)
        if entry["id"] in seen:
            raise ValueError("参照物 id 重复：" + entry["id"])
        seen.add(entry["id"])
        if not math.isfinite(entry["length_mm"]) or entry["length_mm"] <= 0:
            raise ValueError("参照物长度无效：" + entry["id"])
    data["by_id"] = {entry["id"]: entry for entry in registrations}
    return data


def load_density(path=None):
    data = _read_json(path, ROOT / "densities.json")
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("密度库为空")
    for entry in entries:
        if entry.get("source_type") not in ("reference-constant", "field-training"):
            raise ValueError("密度来源类型无效：" + str(entry.get("id")))
        if not math.isfinite(entry.get("value_g_ml", 0)) or entry["value_g_ml"] <= 0:
            raise ValueError("密度值无效：" + str(entry.get("id")))
    data["by_id"] = {entry["id"]: entry for entry in entries}
    if not any(entry.get("default") for entry in entries):
        data["by_id"][entries[0]["id"]]["default"] = True
    return data


def load_templates(path=None):
    data = _read_json(path, ROOT / "templates.json")
    templates = data.get("templates")
    if not isinstance(templates, list):
        raise ValueError("templates 必须是数组")
    for item in templates:
        for field in ("id", "species", "shape_factor", "source", "calibrated"):
            if field not in item:
                raise ValueError("模板缺少字段 " + field)
        if not math.isfinite(item["shape_factor"]) or item["shape_factor"] <= 0:
            raise ValueError("模板形状系数无效：" + str(item.get("id")))
    return data


def load_context(references_path=None, density_path=None, templates_path=None, vision_python=None):
    if vision_python:
        import os
        os.environ["FRUIT_VISION_PYTHON"] = str(vision_python)
    return {
        "references": load_catalog(references_path),
        "density": load_density(density_path),
        "templates": load_templates(templates_path),
        "config": dict(DEFAULT_CONFIG),
        "assumptions": dict(ASSUMPTIONS),
        "vision": vision.status(),
    }


def _default_mass_entry(density, species):
    if species == "strawberry":
        return strawberry_mass.model_entry()
    entries = [entry for entry in density["entries"] if entry.get("species") == species]
    if not entries:
        raise Rejected(422, "密度库没有该品种的整果密度条目")
    selected = next((entry for entry in entries if entry.get("default")), entries[0])
    return selected


def density_catalog_summary(catalog):
    return {
        "version": catalog.get("catalog_version"),
        "choices": [
            {key: entry[key] for key in ("id", "species", "cultivar", "label", "value_g_ml") if key in entry}
            for entry in catalog["entries"] if entry.get("cultivar")
        ],
    }


def make_order(payload, context):
    mode = payload.get("mode")
    if mode not in ("real", "practice"):
        raise Rejected(400, "请选择真实采集 real 或合成练习 practice")
    order_id = payload.get("order_id")
    if not isinstance(order_id, str) or not 0 < len(order_id.strip()) <= 96 or any(
            ord(ch) < 32 for ch in order_id):
        raise Rejected(400, "请填写 1–96 字的整单编号")
    species = payload.get("species", "apple")
    if not isinstance(species, str) or not 0 < len(species.strip()) <= 32:
        raise Rejected(400, "品种标识无效")
    species = species.strip()
    if mode == "practice" and species == "auto":
        species = "apple"
    catalog = context["density"]
    requested_density = payload.get("density_reference_id")
    selected_density = None
    if requested_density not in (None, ""):
        if not isinstance(requested_density, str) or not 0 < len(requested_density) <= 100:
            raise Rejected(422, "请输入有效的已确认品种条目。")
        selected_density = catalog["by_id"].get(requested_density)
        if not selected_density or not selected_density.get("cultivar"):
            raise Rejected(422, "密度库没有该已确认品种的参考条目。")
        allowed_species = ("apple", "orange") if species == "auto" else (species,)
        if selected_density["species"] not in allowed_species:
            raise Rejected(422, "选择的品种与整单果实品类不一致。")
    density_options = ({kind: _default_mass_entry(catalog, kind)
                        for kind in ("apple", "orange", "strawberry")} if species == "auto" else {})
    if selected_density and density_options:
        density_options[selected_density["species"]] = selected_density
    density_entry = None if density_options else (selected_density or _default_mass_entry(catalog, species))
    density_selection = {"basis": "confirmed_cultivar" if selected_density else "species_default"}
    if selected_density:
        density_selection["requested_reference_id"] = selected_density["id"]
    price = payload.get("unit_price_per_kg")
    if price is not None:
        price = finite_number(price, "每公斤单价", 1000000)
    primary = payload.get("primary_shape", "revolved")
    if primary not in ("smart", "revolved", "ellipsoid"):
        raise Rejected(400, "请选择智能分流、闭合轮廓旋转或椭球对照")
    now = stamp()
    config = dict(context["config"])
    config.update(species=species, mode=mode, primary_shape=primary)
    order = {
        "id": uuid.uuid4().hex,
        "order_id": order_id.strip(),
        "mode": mode,
        "reference_policy": "deepseek" if mode == "real" and payload.get("reference_policy") == "deepseek" else None,
        "species": species,
        "status": "open",
        "message": "请从上方拍下整单果实及至少一个可量尺寸的物体。",
        "primary_shape": primary,
        "unit_price_per_kg": price,
        "followups_used": 0,
        "max_followups": 1,
        "observations": [],
        "prediction_g": None,
        "range_g": None,
        "settlement": None,
        "truth_g": None,
        "gross_g": None,
        "tare_g": None,
        "error_g": None,
        "signed_error_g": None,
        "locked_at": None,
        "verified_at": None,
        "model_version": None,
        "analysis_source": None,
        "recommendation": None,
        "review": None,
        "created_at": now,
        "updated_at": now,
        "spec": {
            "catalog_version": context["references"].get("catalog_version"),
            "references": context["references"]["by_id"],
            "density": density_entry,
            "density_options": density_options,
            "density_catalog_version": catalog.get("catalog_version"),
            "density_selection": density_selection,
            "density_note": catalog.get("note"),
            "templates": context["templates"],
            "config": config,
            "assumptions": context["assumptions"],
            "vision_at_creation": context.get("vision"),
        },
    }
    if species == "strawberry":
        _use_strawberry_model(order)
    return order


def _use_strawberry_model(order):
    # Preserve the order's model provenance without inventing a density or third axis.
    spec = order["spec"]
    order["max_followups"] = 0
    spec["density_selection"]["basis"] = "size_mass_regression"
    spec["density_catalog_version"] = None
    spec["density_note"] = None
    spec["assumptions"] = {
        "dimensions": "用照片轮廓的长短径近似果体尺寸，未测量第三轴。",
        "range": "估重范围采用工程余量，常规尺寸至少留出 25%，超出训练范围至少留出 40%。",
        "acceptance": ASSUMPTIONS["acceptance"],
    }


def check_catalog(order, catalog):
    frozen = order["spec"].get("catalog_version")
    if frozen and frozen != catalog.get("catalog_version"):
        raise Rejected(409, "参照物目录已更新，请新建订单后再采集")


def _coerce_point(point, width, height):
    if isinstance(point, (list, tuple)) and len(point) >= 2:
        x, y = point[0], point[1]
    elif isinstance(point, dict):
        x, y = point.get("x"), point.get("y")
    else:
        raise Rejected(422, "掩膜点必须是 [x,y] 或 {x,y}")
    if type(x) not in (int, float) or type(y) not in (int, float):
        raise Rejected(422, "掩膜坐标必须是数值")
    x, y = float(x), float(y)
    if not math.isfinite(x) or not math.isfinite(y):
        raise Rejected(422, "掩膜坐标必须是有限数值")
    if not -1 <= x <= width + 1 or not -1 <= y <= height + 1:
        raise Rejected(422, "掩膜坐标超出照片边界")
    return x, y


def polygon_moments(points):
    """返回像素多边形的面积、形心、主轴、二阶矩和周长。"""
    clean = []
    for x, y in points:
        if not clean or clean[-1] != (x, y):
            clean.append((float(x), float(y)))
    if len(clean) >= 2 and clean[0] == clean[-1]:
        clean.pop()
    n = len(clean)
    if n < 3:
        raise Rejected(422, "每颗果实轮廓至少需要 3 个不重合的点")
    a2 = cx = cy = ixx = iyy = ixy = 0.0
    perimeter = 0.0
    for index in range(n):
        x1, y1 = clean[index]
        x2, y2 = clean[(index + 1) % n]
        cross = x1 * y2 - x2 * y1
        a2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
        ixx += (y1 * y1 + y1 * y2 + y2 * y2) * cross
        iyy += (x1 * x1 + x1 * x2 + x2 * x2) * cross
        ixy += (x1 * y2 + x2 * y1 + 2 * x1 * y1 + 2 * x2 * y2) * cross
        perimeter += math.hypot(x2 - x1, y2 - y1)
    area_signed = a2 / 2.0
    if abs(area_signed) < 1e-6:
        raise Rejected(422, "果实轮廓面积为零，请重新勾勒")
    sign = 1.0 if area_signed > 0 else -1.0
    area = abs(area_signed)
    cx = cx / (6.0 * area_signed)
    cy = cy / (6.0 * area_signed)
    ixx = sign * ixx / 12.0 - area * cy * cy
    iyy = sign * iyy / 12.0 - area * cx * cx
    ixy = sign * ixy / 24.0 - area * cx * cy
    trace = ixx + iyy
    det = ixx * iyy - ixy * ixy
    root = math.sqrt(max(0.0, trace * trace / 4.0 - det))
    l1 = trace / 2.0 + root
    l2 = max(0.0, trace / 2.0 - root)
    major_px = 4.0 * math.sqrt(max(0.0, l1) / area)
    minor_px = 4.0 * math.sqrt(max(0.0, l2) / area)
    if major_px < minor_px:
        major_px, minor_px = minor_px, major_px
    theta = 0.5 * math.atan2(2.0 * ixy, iyy - ixx)
    return {
        "area_px": area,
        "centroid": (cx, cy),
        "orientation_rad": theta,
        "major_diameter_px": major_px,
        "minor_diameter_px": minor_px,
        "perimeter_px": perimeter,
        "circularity": 4.0 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0,
    }


def _local_uv(points, metrics):
    cx, cy = metrics["centroid"]
    cos_a = math.cos(metrics["orientation_rad"])
    sin_a = math.sin(metrics["orientation_rad"])
    out = []
    for x, y in points:
        dx, dy = x - cx, y - cy
        out.append((dx * cos_a + dy * sin_a, -dx * sin_a + dy * cos_a))
    return out


def _cross_sections(uv, samples=64):
    u0 = min(item[0] for item in uv)
    u1 = max(item[0] for item in uv)
    if u1 - u0 < 1e-6:
        return [(u0, 0.0, 0.0)]
    rows = []
    n = len(uv)
    for step in range(samples + 1):
        u = u0 + (u1 - u0) * step / samples
        hits = []
        for index in range(n):
            ua, va = uv[index]
            ub, vb = uv[(index + 1) % n]
            if abs(ub - ua) < 1e-12:
                continue
            low, high = (ua, ub) if ua <= ub else (ub, ua)
            if not low - 1e-9 <= u <= high + 1e-9:
                continue
            t = (u - ua) / (ub - ua)
            hits.append(va + t * (vb - va))
        if len(hits) >= 2:
            rows.append((u, (max(hits) - min(hits)) / 2.0, (max(hits) + min(hits)) / 2.0))
    if len(rows) < 2:
        raise Rejected(422, "无法从轮廓得到闭合截面，请重新勾勒")
    return rows


def _interpolate(rows, u):
    for index in range(len(rows) - 1):
        ua, ra, ca = rows[index]
        ub, rb, cb = rows[index + 1]
        if ua - 1e-9 <= u <= ub + 1e-9 and ub > ua:
            t = (u - ua) / (ub - ua)
            return ra + t * (rb - ra), ca + t * (cb - ca)
    return None


def _revolved(points, metrics, scale_mm, k, bins=64):
    uv = _local_uv(points, metrics)
    rows = _cross_sections(uv, bins)
    integral = 0.0
    for index in range(len(rows) - 1):
        ua, ra, _ = rows[index]
        ub, rb, _ = rows[index + 1]
        integral += (ra * ra + rb * rb) / 2.0 * (ub - ua)
    volume_mm3 = math.pi * k * integral * scale_mm ** 3
    errors = []
    for u, v in uv:
        found = _interpolate(rows, u)
        if not found:
            continue
        radius, center = found
        errors.append((abs(abs(v - center) - radius) * scale_mm) ** 2)
    rms = math.sqrt(sum(errors) / len(errors)) if errors else None
    return {
        "volume_ml": volume_mm3 / 1000.0,
        "reprojection_error_px": (rms / scale_mm) if rms is not None else None,
        "reprojection_error_mm": rms,
        "profile_samples": len(rows),
    }


def _ellipsoid(dimensions, density_value):
    d1, d2, d3 = dimensions
    volume_mm3 = math.pi / 6.0 * d1 * d2 * d3
    return {
        "volume_ml": volume_mm3 / 1000.0,
        "reprojection_error_px": None,
        "reprojection_error_mm": None,
    }


def _ellipse_error(points, metrics, scale_mm):
    a = metrics["major_diameter_px"] / 2.0
    b = metrics["minor_diameter_px"] / 2.0
    if a <= 0 or b <= 0:
        return None
    errors = []
    for u, v in _local_uv(points, metrics):
        radius = math.hypot(u, v)
        if radius <= 0:
            continue
        q = math.hypot(u / a, v / b)
        errors.append((abs(q - 1.0) * radius) ** 2)
    if not errors:
        return None
    return math.sqrt(sum(errors) / len(errors))


def _template_shapes(spec, dimensions, density_value, revolved_volume):
    templates = [
        item for item in spec["templates"].get("templates", [])
        if item.get("species") == spec["config"]["species"]
    ]
    d1, d2, d3 = dimensions
    base = d1 * d2 * d3 / 1000.0
    if not templates:
        reason = "templates.json 中没有经真实开发果拟合、可追溯的苹果模板"
        return {
            "single_template": {"state": "unavailable", "reason": reason},
            "multi_template": {"state": "unavailable", "reason": reason},
        }
    single = next((item for item in templates if item.get("default")), templates[0])
    single_volume = base * single["shape_factor"]
    multi = min(templates, key=lambda item: abs(base * item["shape_factor"] - revolved_volume))
    multi_volume = base * multi["shape_factor"]
    return {
        "single_template": {
            "state": "estimated",
            "template_id": single["id"],
            "source": single.get("source"),
            "calibrated": bool(single.get("calibrated")),
            "shape_factor": single["shape_factor"],
            "volume_ml": single_volume,
            "weight_g": single_volume * density_value,
        },
        "multi_template": {
            "state": "estimated",
            "template_id": multi["id"],
            "source": multi.get("source"),
            "calibrated": bool(multi.get("calibrated")),
            "shape_factor": multi["shape_factor"],
            "volume_ml": multi_volume,
            "weight_g": multi_volume * density_value,
            "template_count": len(templates),
        },
    }


def normalize_evidence(evidence, width, height, spec, stage):
    if not isinstance(evidence, dict):
        raise Rejected(422, "视觉证据必须是 JSON 对象")
    source = evidence.get("analysis_source")
    if source not in ("manual", "auto_model"):
        raise Rejected(422, "证据来源必须是 manual 或 auto_model")
    reference = evidence.get("reference")
    if not isinstance(reference, dict):
        raise Rejected(422, "缺少参照物证据")
    reference_id = reference.get("reference_id")
    entry = spec["references"].get(reference_id)
    if not entry:
        raise Rejected(422, "参照物未登记：{}。请先在 references.json 登记并标定。".format(reference_id))
    length_px = finite_number(reference.get("reference_length_px"), "参照像素长度",
                              math.hypot(width, height) + 1)
    if length_px < 8:
        raise Rejected(422, "参照像素长度太短，请让参照物完整入镜")
    scale = entry["length_mm"] / length_px
    if not 0.02 <= scale <= 5.0:
        raise Rejected(422, "毫米/像素尺度超出合理范围，请检查参照标注")
    reference_evidence = {
        "reference_id": reference_id,
        "label": entry["label"],
        "length_mm": entry["length_mm"],
        "length_px": length_px,
        "scale_mm_per_px": scale,
        "calibrated": bool(entry["calibrated"]),
        "source": entry["source"],
    }
    for key in ("measurement_line", "product_spec", "selection_source"):
        if key in entry:
            reference_evidence[key] = entry[key]
    reference_confidence = reference.get("confidence")
    if reference_confidence is not None:
        reference_evidence["confidence"] = finite_number(
            reference_confidence, "参照候选匹配置信度", 1.0, allow_zero=True)
    if isinstance(reference.get("length_axis"), str):
        reference_evidence["length_axis"] = reference["length_axis"][:16]
    candidates = reference.get("candidates")
    if isinstance(candidates, list):
        clean_candidates = []
        for raw in candidates[:8]:
            if not isinstance(raw, dict):
                continue
            item = {}
            for key in ("reference_id", "label", "state", "reason", "length_axis"):
                value = raw.get(key)
                if isinstance(value, str):
                    item[key] = value[:200]
            for key in ("confidence", "reference_length_px", "scale_mm_per_px",
                        "scale_error", "inlier_ratio", "median_reprojection_px",
                        "perspective_ratio"):
                value = raw.get(key)
                if type(value) in (int, float) and math.isfinite(float(value)):
                    item[key] = float(value)
            for key in ("template_matches", "inliers"):
                value = raw.get(key)
                if type(value) is int:
                    item[key] = value
            clean_candidates.append(item)
        if clean_candidates:
            reference_evidence["candidates"] = clean_candidates
    quality = evidence.get("quality")
    if not isinstance(quality, dict) or not all(type(quality.get(key)) is bool for key in ("focus_ok", "exposure_ok")):
        raise Rejected(422, "首图质检必须明确 focus_ok 与 exposure_ok")
    if source == "auto_model":
        if not isinstance(evidence.get("model_version"), str) or not evidence["model_version"].strip():
            raise Rejected(422, "自动证据缺少 model_version")
        if reference.get("reference_length_px") is not None and reference.get("reference_id") is None:
            raise Rejected(422, "自动证据缺少参照物登记编号")
    raw_instances = evidence.get("instances")
    if not isinstance(raw_instances, list):
        raise Rejected(422, "证据缺少实例列表")
    if not 1 <= len(raw_instances) <= spec["config"]["max_instances"]:
        raise Rejected(422, "整单实例数必须在 1 到 {} 之间".format(spec["config"]["max_instances"]))
    instances = []
    seen = set()
    for index, raw in enumerate(raw_instances):
        if not isinstance(raw, dict):
            raise Rejected(422, "实例证据必须是 JSON 对象")
        instance_id = raw.get("instance_id", "i{}".format(index + 1))
        if not isinstance(instance_id, str) or not 0 < len(instance_id) <= 64 or instance_id in seen:
            raise Rejected(422, "实例编号必须唯一且为 1–64 字")
        seen.add(instance_id)
        mask = raw.get("mask")
        if not isinstance(mask, list):
            raise Rejected(422, "实例 {} 缺少 SAM 掩膜".format(instance_id))
        points = [_coerce_point(point, width, height) for point in mask]
        if not spec["config"]["min_mask_points"] <= len(points) <= spec["config"]["max_mask_points"]:
            raise Rejected(422, "实例 {} 掩膜点数超出范围".format(instance_id))
        metrics = polygon_moments(points)
        if metrics["area_px"] < 100:
            raise Rejected(422, "实例 {} 轮廓面积过小，无法估重".format(instance_id))
        occluded = raw.get("occluded", False)
        if type(occluded) is not bool:
            raise Rejected(422, "occluded 必须是布尔值")
        side = raw.get("occluded_side", "none")
        if side not in ("none", "left", "right"):
            raise Rejected(422, "occluded_side 只能是 none、left 或 right")
        confidence = raw.get("confidence")
        if confidence is not None:
            confidence = finite_number(confidence, "实例置信度", 1.0, allow_zero=True)
        elif source == "auto_model":
            raise Rejected(422, "自动实例缺少检测置信度")
        height_mm = raw.get("height_mm")
        if height_mm is not None:
            height_mm = finite_number(height_mm, "侧视高度（毫米）", MAX_SIDE_MM)
        label = raw.get("label")
        if label is not None:
            if not isinstance(label, str) or not label.strip() or len(label) > 32:
                raise Rejected(422, "实例 {} 的标签无效".format(instance_id))
            label = label.strip()
        sam_iou = raw.get("sam_iou")
        if sam_iou is not None:
            sam_iou = finite_number(sam_iou, "SAM 2 IoU 分数", 1.0, allow_zero=True)
        mask_area_px = raw.get("mask_area_px")
        if mask_area_px is not None:
            mask_area_px = finite_number(mask_area_px, "分割像素面积", width * height)
        instances.append({
            "instance_id": instance_id,
            "mask": [list(point) for point in points],
            "metrics": metrics,
            "occluded": occluded,
            "occluded_side": side,
            "confidence": confidence,
            "height_mm": height_mm,
            "box": raw.get("box"),
            "label": label,
            "sam_iou": sam_iou,
            "mask_area_px": mask_area_px,
        })
    if source == "auto_model":
        ids = set(seen)
        if len(ids) != len(raw_instances):
            raise Rejected(422, "自动实例编号重复")
    return {
        "analysis_source": source,
        "model_version": evidence.get("model_version"),
        "reference": reference_evidence,
        "quality": dict(quality),
        "instances": instances,
        "stage": stage,
        "notes": evidence.get("notes"),
        "vision_status": evidence.get("vision_status"),
        "metrics": evidence.get("metrics") if isinstance(evidence.get("metrics"), dict) else None,
        "scene_advice": evidence.get("scene_advice") if source == "auto_model" else None,
    }


def _volume_shapes(instance, d1, d2, scale, spec, density_value, config, stage):
    metrics = instance["metrics"]
    height_mm = instance.get("height_mm")
    if stage == "side" and height_mm is None:
        ys = [point[1] for point in instance["mask"]]
        height_mm = (max(ys) - min(ys)) * scale
        if not 0 < height_mm <= MAX_SIDE_MM:
            raise Rejected(422, "补拍实例 {} 的竖直高度无效".format(instance["instance_id"]))
    if height_mm is None:
        d3 = config["thickness_ratio"] * math.sqrt(d1 * d2)
    else:
        d3 = height_mm
    k = min(1.6, max(0.4, d3 / d2)) if d2 > 0 else config["thickness_ratio"]
    revolved = _revolved(instance["mask"], metrics, scale, k)
    ellipsoid = _ellipsoid((d1, d2, d3), density_value)
    ellipsoid["reprojection_error_px"] = _ellipse_error(instance["mask"], metrics, scale)
    ellipsoid["reprojection_error_mm"] = (ellipsoid["reprojection_error_px"] * scale
                                          if ellipsoid["reprojection_error_px"] is not None else None)
    for shape in (revolved, ellipsoid):
        shape["weight_g"] = shape["volume_ml"] * density_value
        shape["shape_factor"] = (shape["volume_ml"] * 1000.0 / (d1 * d2 * d3)
                                 if d1 * d2 * d3 > 0 else None)
    template_shapes = _template_shapes(spec, (d1, d2, d3), density_value, revolved["volume_ml"])
    single = dict(template_shapes["single_template"])
    multi = dict(template_shapes["multi_template"])
    if single.get("state") == "estimated":
        single["reprojection_error_px"] = None
        single["reprojection_error_mm"] = None
    if multi.get("state") == "estimated":
        multi["reprojection_error_px"] = None
        multi["reprojection_error_mm"] = None
    shapes = {
        "revolved": dict(revolved, state="estimated"),
        "ellipsoid": dict(ellipsoid, state="estimated"),
        "single_template": single,
        "multi_template": multi,
    }
    for shape in shapes.values():
        if shape.get("state") == "estimated":
            shape["weight_g"] = round(shape["weight_g"], 2)
            shape["volume_ml"] = round(shape["volume_ml"], 3)
            shape["shape_factor"] = (round(shape["shape_factor"], 4)
                                     if shape.get("shape_factor") is not None else None)
            if shape.get("reprojection_error_px") is not None:
                shape["reprojection_error_px"] = round(shape["reprojection_error_px"], 2)
            if shape.get("reprojection_error_mm") is not None:
                shape["reprojection_error_mm"] = round(shape["reprojection_error_mm"], 2)
    return shapes, round(d3, 2)


def _instance_shapes(instance, normalized, spec, density_value, config, stage):
    metrics = instance["metrics"]
    scale = normalized["reference"]["scale_mm_per_px"]
    d1 = metrics["major_diameter_px"] * scale
    d2 = metrics["minor_diameter_px"] * scale
    if config["species"] == "strawberry":
        if instance.get("label") not in (None, "strawberry"):
            raise Rejected(422, "请将草莓与其他水果分开拍摄。")
        try:
            shapes = {strawberry_mass.METHOD: strawberry_mass.predict(d1, d2)}
        except ValueError as exc:
            raise Rejected(422, str(exc)) from exc
        thickness = None
    else:
        shapes, thickness = _volume_shapes(instance, d1, d2, scale, spec, density_value, config, stage)
    return {
        "instance_id": instance["instance_id"],
        "label": instance.get("label"),
        "occupied": True,
        "mask": instance["mask"],
        "box": instance["box"],
        "centroid_px": list(metrics["centroid"]),
        "occluded": instance["occluded"],
        "occluded_side": instance["occluded_side"],
        "confidence": instance["confidence"],
        "sam_iou": instance.get("sam_iou"),
        "mask_area_px": instance.get("mask_area_px"),
        "dimensions_mm": {"major": round(d1, 2), "minor": round(d2, 2), "thickness": thickness},
        "scale_mm_per_px": round(scale, 6),
        "roundness": round(metrics["circularity"], 4),
        "shapes": shapes,
        "selected_shape": None,
        "weight_g": None,
        "range_g": None,
        "ambiguity_g": None,
        "reducible_g": None,
    }


def build_estimate(evidence, spec, width, height, stage, previous=None):
    density = spec["density"]
    normalized = normalize_evidence(evidence, width, height, spec, stage)
    normalized["image_width"] = width
    normalized["image_height"] = height
    estimate = _estimate_normalized(normalized, spec, density, density["value_g_ml"], spec["config"], stage)
    estimate["top_evidence"] = normalized
    return estimate


def _estimate_normalized(normalized, spec, density, density_value, config, stage):
    if not normalized["quality"]["focus_ok"] or not normalized["quality"]["exposure_ok"]:
        raise Rejected(422, "首图质检未通过，不应进入估重")
    instances = [_instance_shapes(item, normalized, spec, density_value, config, stage)
                 for item in normalized["instances"]]
    strawberry = config["species"] == "strawberry"
    primary = strawberry_mass.METHOD if strawberry else config.get("primary_shape", "revolved")
    advice = normalized.get("scene_advice") or {"provider": "none", "status": "disabled"}
    touching = scene_router.close_contours(instances) if primary == "smart" else set()
    for item in instances:
        available = [(name, shape) for name, shape in item["shapes"].items()
                     if shape.get("state") == "estimated" and shape.get("weight_g") is not None]
        weights = [shape["weight_g"] for _, shape in available]
        if primary == "smart":
            selected_name, item["routing"] = scene_router.choose_geometry(
                item, advice, stage, touching=item["instance_id"] in touching,
            )
        else:
            selected_name = next((name for name, _ in available if name == primary), available[0][0])
        selected = item["shapes"][selected_name]
        spread = max(weights) - min(weights)
        if strawberry:
            factor = 0.40 if selected["outside_training_range"] else 0.25
        else:
            factor = config["residual_thickness_uncertainty"] if stage == "side" else config["thickness_uncertainty"]
        if item["occluded"]:
            factor += config["occlusion_uncertainty"]
        margin = selected["weight_g"] * factor
        if strawberry:
            # Round outwards. A side photo does not reduce a projected-axis model's margin.
            margin = math.ceil(margin * 100) / 100
        reducible = 0.0 if strawberry else margin
        ambiguity = spread + margin
        item["selected_shape"] = selected_name
        item["weight_g"] = round(selected["weight_g"], 2)
        item["ambiguity_g"] = round(ambiguity, 2)
        item["reducible_g"] = round(reducible, 2)
        item["range_g"] = [round(max(0.0, selected["weight_g"] - ambiguity), 2),
                           round(selected["weight_g"] + ambiguity, 2)]
    total = round(sum(item["weight_g"] for item in instances), 2)
    if not math.isfinite(total) or total <= 0:
        raise Rejected(422, "模型未产生有效的整单估重，请检查轮廓与参照尺度")
    if any(item["weight_g"] <= 0 for item in instances):
        raise Rejected(422, "存在无效的单果估重，请检查轮廓")
    low = round(sum(max(0.0, item["range_g"][0]) for item in instances), 2)
    high = round(sum(item["range_g"][1] for item in instances), 2)
    total_ambiguity = round(sum(item["ambiguity_g"] for item in instances), 2)
    total_reducible = round(sum(item["reducible_g"] for item in instances), 2)
    result = {
        "stage": stage,
        "analysis_source": normalized["analysis_source"],
        "model_version": normalized["model_version"],
        "mode": spec["config"].get("mode"),
        "reference": normalized["reference"],
        "quality": normalized["quality"],
        "instances": instances,
        "instance_count": len(instances),
        "prediction_g": total,
        "range_g": [low, high],
        "ambiguity_g": total_ambiguity,
        "reducible_g": total_reducible,
        "primary_shape": instances[0]["selected_shape"] if instances else None,
        "density": density_snapshot(spec, density, density_value),
        "reference_calibrated": normalized["reference"]["calibrated"],
        "calibrated": bool(density.get("calibrated")) and normalized["reference"]["calibrated"],
        "assumptions": spec["assumptions"],
        "limitations": _limitations(normalized, density),
    }
    if strawberry:
        result["outside_training_range"] = any(
            item["shapes"][primary]["outside_training_range"] for item in instances)
        result["range_basis"] = "engineering_margin"
        if result["outside_training_range"]:
            result["limitations"].append("部分草莓的尺寸超出训练范围，已扩大估重范围，请核对标尺或复称。")
    elif primary == "smart":
        result["routing"] = scene_router.summary(instances, advice)
    return result


def density_snapshot(spec, density, value_g_ml):
    snapshot = {key: copy.deepcopy(density[key]) for key in (
        "id", "label", "cultivar", "source_type", "citation", "provenance",
        "selection_rule", "group_mean_range_g_ml"
    ) if key in density}
    snapshot.update(value_g_ml=value_g_ml, calibrated=bool(density.get("calibrated")))
    if spec.get("density_catalog_version"):
        snapshot["catalog_version"] = spec["density_catalog_version"]
    if spec.get("density_selection"):
        snapshot["selection"] = dict(spec["density_selection"])
    return snapshot


def _limitations(normalized, density):
    notes = []
    if normalized["reference"]["source"] == "user_measured_for_capture":
        notes.append("尺度采用本次输入的实测长度，要求参照物与果实位于同一承托平面。")
    elif normalized["reference"]["source"] == "perspective_estimate_confirmed":
        notes.append("参照存在高低差，按近似俯拍、平行支承面及已确认的拍摄距离与高差换算。")
    elif normalized["reference"]["source"] in ("catalog_spec_confirmed", "component_spec_confirmed"):
        notes.append("尺度使用核对过的型号、层级与物理边，详情见商品规格凭据。")
    elif not normalized["reference"]["calibrated"]:
        notes.append("普通参照物只登记制造名义尺寸，未做量具复核。")
    if density.get("species") == "strawberry":
        notes.append("草莓按带萼整果估重。果实朝向、遮挡和参照误差会影响结果，估重范围未经实拍校准。")
    else:
        if density.get("source_type") != "field-training":
            notes.append("密度采用文献/工程常量，不是真实训练数据。")
        if not density.get("calibrated"):
            notes.append("密度条目未由独立称重数据校准。")
    notes.append("未接入现场独立去皮复称真值，B09 短缺、正常误报、拒判、覆盖与可测率未评分。")
    return notes


def _side_for(instance, instances):
    if instance["occluded_side"] in ("left", "right"):
        return instance["occluded_side"]
    if len(instances) <= 1:
        return "right"
    centers = sorted(item["centroid_px"][0] for item in instances)
    middle = centers[len(centers) // 2]
    return "left" if instance["centroid_px"][0] < middle else "right"


def recommend_followup(estimate, order):
    if estimate["primary_shape"] == strawberry_mass.METHOD:
        return {"decision": "none", "reason": "草莓按照片中的果体尺寸估算，建议用秤复核。"}
    config = order["spec"]["config"]
    if estimate["stage"] == "side" or order.get("followups_used", 0) >= 1:
        return {"decision": "none", "reason": "本单补拍次数已用完，保留当前结果。"}
    choices = []
    for index, instance in enumerate(estimate["instances"]):
        side = _side_for(instance, estimate["instances"])
        seconds = (config["base_followup_seconds"] + config["per_instance_seconds"] * (index + 1)
                   + config["side_move_seconds"])
        cost = seconds * config["time_cost_g_per_s"]
        net = instance["reducible_g"] - cost
        choices.append({
            "instance_id": instance["instance_id"],
            "side": side,
            "expected_reduction_g": instance["reducible_g"],
            "seconds": round(seconds, 2),
            "time_cost_g": round(cost, 2),
            "net_benefit_g": round(net, 2),
        })
    choices.sort(key=lambda item: (-item["net_benefit_g"], item["instance_id"]))
    routed_ids = {item["instance_id"] for item in estimate["instances"]
                  if item.get("routing", {}).get("recommend_side")}
    routed = next((choice for choice in choices if choice["instance_id"] in routed_ids), None)
    if routed:
        return dict(routed, decision="followup", target_instance_id=routed["instance_id"],
                    reason="这颗果实的轮廓或厚度证据需要复核。请保持果实和参照物不动，从侧面补拍。",
                    options=choices)
    best = choices[0] if choices else None
    if not best or best["net_benefit_g"] < config["min_recommendation_net_g"]:
        return {
            "decision": "none",
            "reason": "预计可减少的克数歧义扣除动作时间成本后低于 {} 克，建议接受首图结果。".format(
                config["min_recommendation_net_g"]),
            "options": choices,
        }
    return {
        "decision": "followup",
        "target_instance_id": best["instance_id"],
        "side": best["side"],
        "expected_reduction_g": best["expected_reduction_g"],
        "seconds": best["seconds"],
        "time_cost_g": best["time_cost_g"],
        "net_benefit_g": best["net_benefit_g"],
        "reason": "预计减少 {} 克歧义，扣除 {} 秒动作时间成本后净收益 {} 克；本单最多补拍一次。".format(
            best["expected_reduction_g"], best["seconds"], best["net_benefit_g"]),
        "options": choices,
    }


def _quality_state(payload, evidence, order, stage):
    quality = evidence.get("quality") if isinstance(evidence, dict) else None
    if quality is None:
        quality = payload.get("quality")
    if not isinstance(quality, dict) or not all(type(quality.get(key)) is bool for key in ("focus_ok", "exposure_ok")):
        raise Rejected(422, "请明确首图质检结果 focus_ok 与 exposure_ok")
    instance_count = len(evidence.get("instances", [])) if isinstance(evidence, dict) else 0
    observation = {
        "seq": len(order["observations"]) + 1,
        "stage": stage,
        "analysis_source": evidence.get("analysis_source") if isinstance(evidence, dict) else None,
        "model_version": evidence.get("model_version") if isinstance(evidence, dict) else None,
        "quality": dict(quality),
        "accepted": bool(quality["focus_ok"] and quality["exposure_ok"]),
        "instance_count": instance_count,
        "created_at": stamp(),
    }
    if isinstance(evidence, dict):
        if isinstance(evidence.get("vision_status"), str):
            observation["vision_status"] = evidence["vision_status"]
        if isinstance(evidence.get("notes"), str):
            observation["notes"] = evidence["notes"][:500]
        if isinstance(evidence.get("metrics"), dict):
            observation["vision_metrics"] = evidence["metrics"]
    order["observations"].append(observation)
    return quality


def _prepare_manual(payload, order):
    evidence = payload.get("evidence")
    if not isinstance(evidence, dict):
        raise Rejected(422, "人工模式必须提交 evidence 对象")
    evidence = dict(evidence)
    evidence["analysis_source"] = "manual"
    evidence.pop("model_version", None)
    evidence.pop("scene_advice", None)
    return evidence


def _capture_advice(evidence, reference_state, photo, allow_image):
    quality = evidence.get("quality") or {}
    if any(quality.get(key) is not True for key in ("focus_ok", "exposure_ok")):
        return None
    instances = evidence.get("instances") or evidence.get("detected_instances") or []
    if not instances:
        return None
    labels = {item.get("label") for item in instances}
    category = next(iter(labels)) if len(labels) == 1 else "mixed"
    if category == "strawberry":
        return None
    circularities = []
    ratios = []
    for item in instances:
        try:
            metrics = polygon_moments(item.get("mask") or [])
        except (Rejected, ValueError, TypeError, OverflowError):
            continue
        if metrics["minor_diameter_px"] > 0:
            circularities.append(metrics["circularity"])
            ratios.append(metrics["major_diameter_px"] / metrics["minor_diameter_px"])
    shape = "uncertain"
    if len(ratios) == len(instances):
        shape = ("regular" if min(circularities) >= scene_router.MIN_ROUNDNESS
                 and max(ratios) <= scene_router.MAX_ROUND_AXIS_RATIO else "irregular")
    features = {
        "category": category if category in ("apple", "orange", "banana", "mixed") else "unknown",
        "fruit_count": len(instances), "shape": shape,
        "occluded_count": sum(item.get("occluded") is True for item in instances),
        "reference_state": reference_state,
    }
    if ratios:
        features.update(mean_circularity=round(min(1.0, max(0.0, sum(circularities) / len(circularities))), 3),
                        max_axis_ratio=round(min(12.0, max(ratios)), 3))
    return scene_router.advisory(features, photo, instances, allow_image)


def _resolve_species(order, species):
    if order["species"] != "auto":
        return
    if species not in ("apple", "orange", "strawberry"):
        raise Rejected(422, "请将苹果、柑橘和草莓分开拍摄，每次只拍一种。")
    spec = order["spec"]
    density = spec.get("density_options", {}).get(species)
    if not density:
        raise Rejected(422, "这类果实没有可用的密度条目。")
    order["species"] = species
    spec["config"]["species"] = species
    spec["density"] = density
    if species == "strawberry":
        _use_strawberry_model(order)
    selection = spec.get("density_selection")
    if selection and selection.get("requested_reference_id") not in (None, density["id"]):
        selection["basis"] = "species_default_mismatch"


def capture(order, payload, image, width, height, analyze):
    stage = payload.get("stage")
    multi = payload.get("multi_view") is True and order["mode"] == "real"
    if stage not in (("first", "side", "oblique") if multi else ("first", "side")):
        raise Rejected(400, "请选择有效的首图、侧视或斜视。")
    status = order["status"]
    if stage == "first":
        allowed = ("open", "need_retake", "need_reference",
                   "blocked_model_missing", "blocked_vision_error")
        if status not in allowed:
            raise Rejected(409, "首图已接受或任务已结束，不能重复提交首图")
        if order.get("followups_used", 0):
            raise Rejected(409, "补拍后不能再提交首图")
    else:
        if status != "awaiting_choice":
            raise Rejected(409, "只有已接受首图且未锁定前可以提交一次补拍")
        if order["species"] == "strawberry":
            raise Rejected(409, "草莓按首图的果体尺寸估重。请直接保存结果，或另拍一张重新估重。")
        if stage == "side" and order.get("followups_used", 0) >= 1:
            raise Rejected(409, "本单补拍次数已用完", data={"order_state": status})
        if stage == "oblique" and any(item["stage"] == stage for item in order.get("views", [])):
            raise Rejected(409, "已有一张斜视。")
    config = order["spec"]["config"]
    if width < config["min_image_side"] or height < config["min_image_side"] or width * height < config["min_image_pixels"]:
        raise Rejected(422, "照片分辨率过低，请用手机相机重新拍摄")
    analysis = payload.get("analysis")
    if analysis not in ("auto", "manual"):
        raise Rejected(400, "请选择自动识别 auto 或人工确认 manual")
    if analysis == "auto":
        if "evidence" in payload or "instances" in payload:
            raise Rejected(422, "自动模式只接受视觉适配器输出，客户端不得提交实例或掩膜")
        smart_first = stage == "first" and order.get("primary_shape") == "smart"
        allow_image = payload.get("cloud_scene_vision") is True
        try:
            evidence = analyze(image, width, height, dict(payload, species=order["species"]))
        except vision.MissingModels as exc:
            if multi and stage != "first":
                return _keep_previous_view(order, stage, "本图缺少可用的视觉模型，保留已有结果。", width, height)
            raise Rejected(503, "缺少自动识别模型，任务已记为 blocked_model_missing。可改用人工确认重新提交。",
                           persist_state="blocked_model_missing",
                           data={"missing_models": exc.missing, "order_state": "blocked_model_missing",
                                 "fallback": "manual", "stage": stage,
                                 "vision_status": "models_missing"})
        except vision.VisionRejected as exc:
            persist = exc.persist_state or "need_retake"
            message = str(exc)
            if stage == "oblique":
                return _record_oblique(order, exc.data, width, height)
            choosing_reference = (exc.data.get("vision_status") == "reference_selection" and
                                  (bool(exc.data.get("reference_options")) or order.get("reference_policy") == "deepseek"))
            if order.get("reference_policy") == "deepseek" and choosing_reference:
                message = "水果已识别，接下来由 DeepSeek 核对照片中的参照。"
            if stage == "side" and persist in ("need_reference", "need_retake") and not choosing_reference:
                persist = "awaiting_choice"
                message = "补拍未接受：" + message + " 已用掉补拍机会，可确认首图结果。"
            details = dict(exc.data, order_state=persist, stage=stage,
                           fallback="manual" if persist == "need_retake" else None)
            if (stage == "first" and choosing_reference and persist == "need_reference"
                    and order.get("reference_policy") == "deepseek"
                    and len(details.get("detected_instances") or []) > 1):
                message = "请选择本次要估重的水果。"
                details["fruit_selection_required"] = True
                # Build scene advice only after the subjects have been selected.
                if smart_first:
                    details["cloud_scene_vision"] = allow_image
            elif smart_first:
                advice = None
                if persist == "need_reference":
                    reference_state = "candidates" if details.get("reference_options") else "missing"
                    advice = _capture_advice(details, reference_state, image, allow_image)
                details["routing"] = scene_router.pending(persist, details, advice)
            raise Rejected(exc.status, message, persist_state=persist, data=details)
        except vision.VisionFailure as exc:
            if multi and stage != "first":
                return _keep_previous_view(order, stage, "本图分析失败，保留已有结果。", width, height)
            raise Rejected(exc.status, str(exc), persist_state="blocked_vision_error",
                           data=dict(exc.data, order_state="blocked_vision_error", stage=stage))
        evidence = dict(evidence)
        evidence.setdefault("image_width", width)
        evidence.setdefault("image_height", height)
        if smart_first:
            evidence["scene_advice"] = _capture_advice(evidence, "confirmed", image, allow_image)
    else:
        evidence = _prepare_manual(payload, order)
        evidence["image_width"] = width
        evidence["image_height"] = height
    quality = evidence.get("quality")
    if (order["species"] == "auto" and isinstance(quality, dict)
            and all(quality.get(key) is True for key in ("focus_ok", "exposure_ok"))):
        species = payload.get("manual_species")
        if analysis == "auto":
            labels = {item.get("label") for item in evidence.get("instances", [])}
            species = next(iter(labels)) if len(labels) == 1 else None
        _resolve_species(order, species)
    if stage == "oblique":
        return _record_oblique(order, evidence, width, height)
    return _finish_capture(order, payload, width, height, evidence, multi=multi)


def _record_oblique(order, evidence, width, height):
    instances = evidence.get("detected_instances", evidence.get("instances", []))
    quality = evidence.get("quality") or {}
    if not (quality.get("focus_ok") and quality.get("exposure_ok")):
        reason = "斜视未通过质检，保留已有结果。"
    elif len(instances) != order["draft"]["instance_count"]:
        reason = "斜视果实数与现有结果不一致，请核对遮挡或商品变动。保留已有结果。"
    else:
        reason = "斜视已供核对。缺少可靠相机位姿，厚度仍使用已有证据。"
    order["observations"].append({
        "seq": len(order["observations"]) + 1, "stage": "oblique", "image_width": width,
        "image_height": height, "quality": quality, "instance_count": len(instances),
        "analysis_source": evidence.get("analysis_source", "auto_model"), "accepted": False,
        "detected_instances": instances, "message": reason, "created_at": stamp(),
    })
    order.update(message=reason, status="awaiting_choice", updated_at=next_updated_at(order))
    return order, 3


def _keep_previous_view(order, stage, reason, width, height):
    order["observations"].append({"seq": len(order["observations"]) + 1, "stage": stage,
                                  "image_width": width, "image_height": height, "accepted": False,
                                  "message": reason, "created_at": stamp()})
    order.update(status="awaiting_choice", message=reason, updated_at=next_updated_at(order))
    if stage == "side":
        order["followups_used"] = 1
    return order, 2 if stage == "side" else 3


def _public_instances(evidence):
    return [{"id": item["instance_id"], "label": item.get("label"), "mask": item.get("mask"),
             "box": item.get("box")} for item in evidence["instances"]]


def _finish_capture(order, payload, width, height, evidence, multi=False, confirmed_pairs=None):
    stage = payload["stage"]
    quality = _quality_state(payload, evidence, order, stage)
    if not (quality["focus_ok"] and quality["exposure_ok"]):
        reasons = quality.get("reasons")
        detail = "；".join(reasons) if isinstance(reasons, list) and reasons else "失焦或曝光异常"
        evidence_note = evidence.get("notes") if isinstance(evidence, dict) else None
        if isinstance(evidence_note, str) and evidence_note.strip():
            detail = detail + "。" + evidence_note.strip()[:300]
        if stage == "first":
            order["status"] = "need_retake"
            order["message"] = "首图质检未通过（" + detail + "）。请重拍首图；重拍不消耗补拍次数。"
        else:
            order["followups_used"] = 1
            order["status"] = "awaiting_choice"
            order["message"] = "补拍质检未通过（" + detail + "），不能再补拍。可接受首图结果或停止。"
        order["updated_at"] = next_updated_at(order)
        order["analysis_source"] = evidence.get("analysis_source")
        order["observations"][-1]["message"] = order["message"]
        return order, (1 if stage == "first" else 2)
    spec = order["spec"]
    density = spec["density"]
    if stage == "first":
        normalized = normalize_evidence(evidence, width, height, spec, "first")
        normalized["image_width"] = width
        normalized["image_height"] = height
        estimate = _estimate_normalized(normalized, spec, density, density["value_g_ml"], spec["config"], "first")
        order["top_evidence"] = normalized
    else:
        top = order.get("top_evidence")
        if not top:
            raise Rejected(409, "尚无首图结果，不能补拍")
        side = normalize_evidence(evidence, width, height, spec, "side")
        pairing = None
        if multi:
            from multiview import associate

            alignment = associate(top, side, pairs=confirmed_pairs)
            order["followups_used"] = 1
            if alignment["status"] != "matched":
                if confirmed_pairs is not None:
                    raise Rejected(422, alignment["reason"])
                obs = order["observations"][-1]
                obs.update(accepted=False, message=alignment["reason"], image_width=width,
                           image_height=height, reference=side["reference"])
                order.update(message=alignment["reason"], updated_at=next_updated_at(order), status="awaiting_choice",
                             recommendation={"decision": "none", "reason": "保留首图结果。"})
                if alignment["status"] == "needs_confirmation":
                    order.update(status="need_alignment", pending_side=evidence, pending_alignment={
                        "capture_token": uuid.uuid4().hex, "base_image_index": 1, "view_image_index": 2,
                        "base_instances": _public_instances(top), "view_instances": _public_instances(side),
                        "reason": alignment["reason"], "pairs": alignment["pairs"],
                        "candidates": alignment["candidates"],
                    })
                return order, 2
            pairing = {pair["base_id"]: pair["view_id"] for pair in alignment["pairs"]}
        top_ids = {item["instance_id"] for item in top["instances"]}
        side_by_id = {item["instance_id"]: item for item in side["instances"]}
        if pairing is None and top_ids != set(side_by_id):
            raise Rejected(422, "补拍实例编号与首拍不一致，无法配对同一颗果实")
        merged = copy.deepcopy(top)
        side_scale = side["reference"]["scale_mm_per_px"]
        dimension_evidence = []
        for instance in merged["instances"]:
            base_id = instance["instance_id"]
            view_id = pairing[base_id] if pairing is not None else base_id
            observed = side_by_id[view_id]
            height_mm = observed.get("height_mm")
            if height_mm is None:
                ys = [point[1] for point in observed["mask"]]
                height_mm = (max(ys) - min(ys)) * side_scale
            if not 0 < height_mm <= MAX_SIDE_MM:
                raise Rejected(422, "补拍实例 {} 的竖直高度无效".format(instance["instance_id"]))
            instance["height_mm"] = height_mm
            dimension_evidence.append({"global_id": base_id, "side_local_id": view_id,
                                       "top_image_index": 1, "side_image_index": 2,
                                       "top_reference_id": top["reference"]["reference_id"],
                                       "side_reference_id": side["reference"]["reference_id"],
                                       "observed_height_mm": height_mm})
            if observed.get("occluded"):
                instance["occluded"] = True
                if observed.get("occluded_side") in ("left", "right"):
                    instance["occluded_side"] = observed["occluded_side"]
        sources = {top["analysis_source"], side["analysis_source"]}
        if sources == {"auto_model"}:
            merged["analysis_source"] = "auto_model"
            merged["model_version"] = "{} + {}".format(top.get("model_version"), side.get("model_version"))
        else:
            merged["analysis_source"] = "manual"
            merged["model_version"] = None
        merged["quality"] = {
            "focus_ok": top["quality"]["focus_ok"] and side["quality"]["focus_ok"],
            "exposure_ok": top["quality"]["exposure_ok"] and side["quality"]["exposure_ok"],
        }
        estimate = _estimate_normalized(merged, spec, density, density["value_g_ml"], spec["config"], "side")
        estimate["view_fusion"] = {"policy": "top_dimensions_and_side_height",
                                   "association": ("user_confirmed" if confirmed_pairs is not None
                                                   else "auto" if multi else "legacy"),
                                   "provenance": dimension_evidence}
    order.pop("missing_models", None)
    order["draft"] = estimate
    order["analysis_source"] = estimate["analysis_source"]
    order["model_version"] = estimate["model_version"] or "manual-evidence"
    order["observations"][-1].update({
        "reference": estimate["reference"] if stage == "first" else side["reference"],
        "accepted": True,
        "message": "已接受采集与质检结果。",
        "image_width": width,
        "image_height": height,
    })
    if "routing" in estimate:
        order["observations"][-1]["routing"] = estimate["routing"]
    if stage == "first":
        order["followups_used"] = 0
        order["recommendation"] = recommend_followup(estimate, order)
        order["status"] = "awaiting_choice"
        if order["recommendation"]["decision"] == "followup":
            order["message"] = "首图已形成整单估重。补拍果实 {} 的{}侧可核对厚度。".format(
                order["recommendation"]["target_instance_id"],
                "左" if order["recommendation"]["side"] == "left" else "右")
        else:
            order["message"] = "首图已形成整单估重。{}".format(order["recommendation"]["reason"])
    else:
        order["followups_used"] = 1
        order["recommendation"] = {"decision": "none", "reason": "补拍已使用，保留更新后的整单结果。"}
        order["status"] = "awaiting_choice"
        order["message"] = "补拍已合并，整单估重已更新。"
    order["updated_at"] = next_updated_at(order)
    return order, (1 if stage == "first" else 2)


def confirm_alignment(order, payload):
    pending = order.get("pending_alignment")
    if order["status"] != "need_alignment" or not pending or payload.get("capture_token") != pending["capture_token"]:
        raise Rejected(409, "该照片的关联已处理，请使用当前结果。")
    updated = copy.deepcopy(order)
    evidence = updated.pop("pending_side")
    updated.pop("pending_alignment")
    if payload.get("use_previous") is True:
        reason = "已保留首图结果。侧视未用于估重。"
        updated["observations"][-1]["message"] = reason
        updated.update(status="awaiting_choice", message=reason, updated_at=next_updated_at(updated))
        return updated
    pairs = payload.get("pairs")
    if not isinstance(pairs, list):
        raise Rejected(422, "请确认每颗果实在两张照片中的对应关系。")
    observation = updated["observations"].pop()
    updated, _ = _finish_capture(updated, {"stage": "side"}, observation["image_width"],
                                 observation["image_height"], evidence, multi=True, confirmed_pairs=pairs)
    if observation.get("selected_reference"):
        updated["observations"][-1]["selected_reference"] = observation["selected_reference"]
    return updated


def _pending_reference(order):
    if order["status"] == "need_reference" and order.get("observations"):
        return order["observations"][-1]
    return {}


def select_fruit(order, payload, image=None):
    pending = _pending_reference(order)
    if (order.get("reference_policy") != "deepseek"
            or pending.get("fruit_selection_required") is not True or pending.get("stage") != "first"
            or not pending.get("capture_token") or pending["capture_token"] != payload.get("capture_token")
            or not current_reference_input(pending)):
        raise Rejected(409, "照片或所选水果已更新，请使用最新的识别结果。")
    if set(payload) - {"capture_token", "instance_ids", "request_id"}:
        raise Rejected(422, "选择水果时只需提交当前照片中的水果编号。")
    updated = copy.deepcopy(order)
    observation = _pending_reference(updated)
    spec = updated["spec"]
    available = spec["density_options"] if updated["species"] == "auto" else {updated["species"]: spec["density"]}
    try:
        species, selected = fruit_selection.resolve(
            observation.get("detected_instances"), payload.get("instance_ids"), available)
    except ValueError as error:
        raise Rejected(422, str(error)) from error
    message = "已选中 {} 颗水果，接下来核对参照。".format(len(selected))
    # Keep unselected fruit out of reference searches, never in the mass inputs.
    kept = {item["instance_id"] for item in selected}
    excluded = [{key: item[key] for key in ("box", "mask") if item.get(key)}
                for item in observation["detected_instances"] if item.get("instance_id") not in kept]
    if excluded:
        observation["excluded_fruit_regions"] = excluded
    observation.update(detected_species=species, detected_instances=selected, instance_count=len(selected),
                       fruit_selection_required=False, capture_token=uuid.uuid4().hex, message=message)
    for field in ("reference_assist", "spec_queries", "routing"):
        observation.pop(field, None)
    if updated.get("primary_shape") == "smart":
        state = "candidates" if observation.get("reference_options") else "missing"
        advice = _capture_advice(observation, state, image, observation.pop("cloud_scene_vision", False))
        observation["routing"] = scene_router.pending("need_reference", observation, advice)
    updated.update(message=message, updated_at=next_updated_at(updated))
    return updated


def whole_reference(option):
    return option.get("measurement_scope") == "whole" and bool(option.get("object_box"))


def current_reference_input(record):
    return (record.get("reference_input_version") == REFERENCE_INPUT_VERSION
            and record.get("reference_vision_signature") == vision.reference_runtime_signature())


def current_reference_assist(pending):
    assist = pending.get("reference_assist") or {}
    if (current_reference_input(pending)
            and assist.get("reference_input_version") == REFERENCE_INPUT_VERSION
            and pending.get("capture_token") and assist.get("capture_token") == pending["capture_token"]):
        return assist
    return {}


def equivalent_reference_mm(original_mm, geometry):
    """Project a known span to the fruit support, only for modest, near-axial offsets."""
    if not isinstance(geometry, dict) or geometry.get("parallel") is not True or geometry.get("overhead") is not True:
        return None
    direction = geometry.get("direction")
    gap, distance = geometry.get("gap_mm"), geometry.get("camera_distance_mm")
    if (direction not in ("fruit_closer", "reference_closer")
            or not all(type(n) in (int, float) and 0 < n <= 10000 for n in (original_mm, gap, distance))
            or not 100 <= distance <= 3000 or original_mm > 3000 or gap > 0.20 * distance
            or not geometry.get("basis")):
        return None
    ratio = 1 + (-gap if direction == "fruit_closer" else gap) / distance
    equivalent = round(original_mm * ratio, 1)
    return equivalent if 0 < equivalent <= 3000 else None


def current_plane(assist, option):
    plane = assist.get("plane") or {}
    if (assist.get("placement") != "different_surface" or not option
            or plane.get("reference_id") != option["id"] or plane.get("measurement_line") != option["measurement_line"]
            or assist.get("needs_confirmation") or assist.get("needs_clarification")):
        return None
    computed = equivalent_reference_mm(plane.get("original_mm"), plane.get("geometry"))
    return plane if computed and computed == plane.get("equivalent_mm") else None


def confirm_reference(order, payload):
    pending = _pending_reference(order)
    if pending.get("fruit_selection_required"):
        raise Rejected(409, "请先选择本次要估重的水果。")
    token = pending.get("capture_token")
    if not token or payload.get("capture_token") != token:
        raise Rejected(409, "这张照片的参照选择已失效，请使用最新照片。")
    option = next((item for item in pending.get("reference_options", [])
                   if item["id"] == payload.get("reference_id")), None)
    if option is None:
        raise Rejected(422, "请选择这张照片里已圈出的参照物。")
    product = None
    source = "user_measured_for_capture"
    assist = pending.get("reference_assist") or {}
    spec_id = payload.get("spec_id")
    guided = order.get("reference_policy") == "deepseek" or assist.get("guided") is True
    if guided:
        assist = current_reference_assist(pending)
    used_suggestion = assist.get("reference_id") == option["id"]
    label = (assist.get("label") or option["label"]) if used_suggestion else option["label"]
    if guided and (not used_suggestion or assist.get("guided") is not True or assist.get("source") not in ("deepseek", "manual_coin")
                   or not assist.get("selection_revision")
                   or payload.get("selection_revision") != assist.get("selection_revision") or spec_id is not None):
        raise Rejected(409, "请核对 DeepSeek 最新标出的参照边和尺寸。")
    if guided and standard_sizes.span_issue(option, assist):
        raise Rejected(422, "参照物和标线不匹配，请重新标线或换个参照。")
    plane = current_plane(assist, option) if guided else None
    if payload.get("confirmed_plane") is True:
        if (not plane or plane.get("confirmed") is not True or
                any(k in payload for k in ("length_mm", "auto_spec", "confirmed_spec", "spec_id",
                                            "same_plane", "confirmed_component", "equivalent_mm", "plane"))):
            raise Rejected(422, "请先核对高低差和换算后的长度。")
    elif guided and (assist.get("placement") == "different_surface" or payload.get("same_plane") is False):
        raise Rejected(422, "当前参照物和水果有明显高低差，请换一个参照物或重拍。")
    if guided and not plane and assist.get("placement") != "same_surface":
        raise Rejected(422, "请先在对话中核对参照物和水果的摆放位置。")
    if guided and assist.get("needs_confirmation"):
        raise Rejected(422, "请先确认照片中标出的是你指的那条边。")
    if guided and assist.get("needs_clarification"):
        raise Rejected(422, "请先核对当前标线和尺寸。")
    if not guided and payload.get("same_plane") is not True:
        raise Rejected(422, "请确认参照物与果实放在同一承托平面上。")
    if plane:
        source = "perspective_estimate_confirmed"
    elif payload.get("confirmed_component") is True:
        product = assist.get("component_spec") or {}
        if (not guided or whole_reference(option) or not used_suggestion
                or product.get("provider") != "deepseek_search" or product.get("layer") != "component"
                or product.get("reference_id") != option["id"]
                or product.get("measurement_line") != option["measurement_line"]
                or not product.get("component") or product["component"] not in label
                or not product.get("edge") or not product.get("evidence") or not product.get("length_mm")
                or not str(product.get("source_url", "")).startswith("https://")
                or assist.get("lookup_status") != "verified" or assist.get("measured_length_mm") is not None
                or any(key in payload for key in ("auto_spec", "confirmed_spec", "length_mm", "spec_id"))):
            raise Rejected(422, "请核对同一型号、部件和标线方向。")
        source = "component_spec_confirmed"
    elif payload.get("auto_spec") is True:
        product = assist.get("spec")
        nominal = isinstance(product, dict) and product.get("provider") == "nominal_standard"
        verified = guided and nominal and product in standard_sizes.choices(product.get("code"), option)
        if ((not verified if nominal else not whole_reference(option)) or not used_suggestion or not product
                or payload.get("confirmed_spec") is not True or spec_id is not None or "length_mm" in payload):
            raise Rejected(422, "请核对当前参照物型号和标线对应的尺寸。")
        source = "catalog_spec_confirmed"
    elif spec_id is not None:
        if not whole_reference(option):
            raise Rejected(422, "请改选完整参照物，或只实测当前亮线的长度。")
        query = pending.get("spec_queries", {}).get(option["id"], {})
        product = next((record for record in query.get("candidates", [])
                        if record["id"] == spec_id and record.get("usable") is True), None)
        if not product or payload.get("confirmed_spec") is not True or "length_mm" in payload:
            raise Rejected(422, "请明确核对当前参照物的型号、包装层级与标线所对应的规格。")
        product = dict(product, checked_at=query.get("checked_at"), provider=query.get("provider"),
                       queried_at=query.get("queried_at"),
                       photo_clues=query.get("photo_clues"), detail_evidence=query.get("detail_evidence"),
                       detail_evidences=query.get("detail_evidences", []))
        source = "catalog_spec_confirmed"
    if guided and not plane and not product and ("length_mm" in payload or assist.get("measured_length_mm") is None):
        raise Rejected(422, "请在对话中告诉 DeepSeek 亮线的实际长度。")
    measured = assist.get("measured_length_mm") if guided else payload.get("length_mm")
    if plane:
        measured = plane["equivalent_mm"]
    length_mm = finite_number(product["length_mm"] if product else measured,
                              "参照尺寸（毫米）", 3000.0)
    line = option["measurement_line"]
    length_px = math.hypot(line[0][0] - line[1][0], line[0][1] - line[1][1])
    if not pending.get("model_version") or not pending.get("detected_instances"):
        raise Rejected(422, "照片没有可用的自动果实轮廓，请重拍。")
    updated = copy.deepcopy(order)
    _resolve_species(updated, pending.get("detected_species"))
    updated["observations"].pop()
    reference_id = "photo-" + token
    updated["spec"]["references"][reference_id] = {
        "label": product["name"] if product else label, "length_mm": length_mm,
        "calibrated": False, "source": source, "measurement_line": line,
    }
    if used_suggestion and assist.get("source"):
        updated["spec"]["references"][reference_id]["selection_source"] = assist["source"]
    if product:
        updated["spec"]["references"][reference_id]["product_spec"] = product
    if plane:
        updated["spec"]["references"][reference_id]["plane"] = copy.deepcopy(plane)
    evidence = {
        "analysis_source": "auto_model", "model_version": pending["model_version"],
        "instances": pending["detected_instances"], "quality": pending["quality"],
        "reference": {"reference_id": reference_id, "reference_length_px": length_px},
        "vision_status": "reference_confirmed",
        "scene_advice": pending.get("routing", {}).get("advice"),
    }
    updated, _ = _finish_capture(updated, {"stage": pending["stage"]},
                                 pending["image_width"], pending["image_height"], evidence,
                                 multi=pending.get("multi_view", False))
    confirmed = dict(option, label=label, length_mm=length_mm, length_px=length_px, capture_token=token,
                     scale_mm_per_px=length_mm / length_px, source=source)
    if guided:
        confirmed["placement"] = assist.get("placement", "unknown")
        if plane:
            confirmed["plane"] = copy.deepcopy(plane)
        confirmed["reference_input_version"] = REFERENCE_INPUT_VERSION
        confirmed["reference_vision_signature"] = pending["reference_vision_signature"]
        if pending["stage"] == "first":
            updated["top_evidence"]["reference"].update(
                reference_input_version=REFERENCE_INPUT_VERSION,
                reference_vision_signature=pending["reference_vision_signature"])
    else:
        confirmed["same_plane"] = True
    updated["observations"][-1]["selected_reference"] = confirmed
    if assist:
        updated["observations"][-1]["reference_assist"] = copy.deepcopy(assist)
    if product:
        updated["observations"][-1]["selected_reference"]["product_spec"] = product
    return updated


def close_order(order, payload):
    _check_revision(order, payload)
    pending = _pending_reference(order)
    keeping_first = order["status"] == "need_alignment" or pending.get("stage") == "side"
    if order["status"] != "awaiting_choice" and not keeping_first:
        raise Rejected(409, "只有已完成首图确认的订单可以锁定")
    estimate = order.get("draft")
    if not estimate:
        raise Rejected(409, "没有可锁定的整单结果")
    # The keep-first action is valid only while the same side photo is pending.
    # Old clients without preconditions still use the original close protocol.
    guarded = any(key in payload for key in ("expected_updated_at", "expected_prediction_g", "expect_side_capture_token"))
    if "expect_side_capture_token" in payload:
        side_token = payload["expect_side_capture_token"]
        if (pending.get("stage") != "side" or estimate.get("stage") != "first"
                or not isinstance(side_token, str) or not side_token.strip() or side_token != pending.get("capture_token")):
            raise Rejected(409, "补拍记录已变化，请重新核对首图结果。")
    elif guarded and keeping_first:
        raise Rejected(409, "已有待确认的补拍，请刷新后再保存。")
    if (order.get("reference_policy") == "deepseek"
            and not current_reference_input((order.get("top_evidence") or {}).get("reference", {}))):
        raise Rejected(409, "这次估重使用了旧的识别结果，请开始一次新测量。")
    if (order.get("mass_route") or {}).get("status") == "interval_unresolved":
        raise Rejected(409, "本次未得到可靠重量，请换个角度重拍。")
    declared = payload.get("merchant_declared_g")
    if declared is not None:
        declared = finite_number(declared, "商家标示净重（克）", MAX_WEIGHT_G)
    pair = None
    route_token = payload.get("mass_route_token")
    if route_token is None and (order.get("mass_route") or {}).get("status") == "estimated":
        if guarded:
            raise Rejected(409, "双模型结果需要重新核对，请刷新后再保存。")
        if keeping_first:
            route_token = order["mass_route"].get("token")
    if route_token is not None:
        pair = order.get("mass_route") or {}
        if ((order["status"] != "awaiting_choice" and not keeping_first) or estimate.get("stage") != "first"
                or pair.get("status") != "estimated" or pair.get("reference_confirmed") is not True
                or not isinstance(route_token, str) or not route_token or route_token != pair.get("token")):
            raise Rejected(409, "双模型结果已失效，或缺少本次首图的确认尺度。")
    prediction = pair["prediction_g"] if pair else round(estimate["prediction_g"], 2)
    if "expected_prediction_g" in payload:
        expected = payload["expected_prediction_g"]
        if type(expected) not in (int, float) or expected != prediction:
            raise Rejected(409, "估重结果已变化，请核对最新重量后再保存。")
    now = next_updated_at(order)
    order["prediction_g"] = prediction
    order["range_g"] = None if pair else list(estimate["range_g"])
    order["locked_evidence"] = copy.deepcopy({
        "views": order.get("views", []), "reference": estimate["reference"],
        "view_fusion": estimate.get("view_fusion"), "model_version": estimate.get("model_version"),
        "density": estimate.get("density"), "shape": estimate.get("primary_shape"),
    })
    if estimate.get("routing"):
        order["locked_evidence"]["routing"] = copy.deepcopy({
            **estimate["routing"],
            "instances": [{"instance_id": item["instance_id"], **item["routing"]}
                          for item in estimate["instances"]],
        })
    if pair:
        order["locked_evidence"]["mass_route"] = copy.deepcopy(pair)
    order["locked_at"] = now
    order["status"] = "locked"
    order.pop("pending_alignment", None)
    order.pop("pending_side", None)
    price = order.get("unit_price_per_kg")
    if price is None:
        order["settlement"] = {
            "weight_kg": round(order["prediction_g"] / 1000.0, 4),
            "unit_price_per_kg": None,
            "amount": None,
            "currency": None,
            "state": "weight-only",
        }
    else:
        amount = round(order["prediction_g"] / 1000.0 * price, 2)
        order["settlement"] = {
            "weight_kg": round(order["prediction_g"] / 1000.0, 4),
            "unit_price_per_kg": price,
            "amount": amount,
            "currency": payload.get("currency", "CNY"),
            "state": "settled-on-estimate",
        }
    order["merchant_declared_g"] = declared
    order["review"] = {
        "state": "unverified_field",
        "b09": "insufficient_field_evidence",
        "requires_verify": True,
        "notes": [
            "商家标示净重、图像估重和独立复称是三个独立记录。",
            "必须独立去皮复称；未取得真值前不得计算 B09 短缺、误报、拒判、覆盖与可测率。",
        ],
    }
    order["message"] = "整单估重已保存。"
    order["updated_at"] = now
    return order


def verify_order(order, payload):
    _check_revision(order, payload)
    if order["status"] != "locked":
        raise Rejected(409, "请先锁定整单预测，再录入复称结果")
    if payload.get("verification_source") != "independent_scale":
        raise Rejected(422, "复称必须声明 verification_source=independent_scale")
    if payload.get("tare_measured") is not True:
        raise Rejected(422, "必须使用独立去皮读数 tare_measured=true")
    gross = finite_number(payload.get("gross_g"), "毛重（克）", MAX_WEIGHT_G)
    tare = finite_number(payload.get("tare_g", 0), "皮重（克）", MAX_WEIGHT_G, allow_zero=True)
    if tare >= gross:
        raise Rejected(422, "皮重必须小于毛重")
    net = round(gross - tare, 2)
    if net <= 0:
        raise Rejected(422, "复称净重需大于 0.00 克。")
    error = round(abs(order["prediction_g"] - net), 2)
    threshold = max(5.0, 0.05 * net)
    now = next_updated_at(order)
    order.update({
        "truth_g": net,
        "gross_g": round(gross, 2),
        "tare_g": round(tare, 2),
        "error_g": error,
        "signed_error_g": round(order["prediction_g"] - net, 2),
        "error_relative": round(error / net, 4),
        "verified_at": now,
        "status": "verified",
        "message": "已记录独立去皮复称净重与绝对误差。",
        "updated_at": now,
    })
    if not isinstance(order.get("review"), dict):
        order["review"] = {}
    order["review"]["b09"] = "recorded_unscored"
    order["review"]["verification"] = {
        "state": "recorded_unscored",
        "alert": "manual_review" if error > threshold else "recorded",
        "threshold_g": round(threshold, 2),
        "note": "提醒阈值是工程规则，不是 B09 冻结方案评分；本单不能声明验收。",
    }
    return order


def amend_verification(order, payload):
    if order["status"] != "verified":
        raise Rejected(409, "没有可更正的复称记录。")
    reason = payload.get("reason")
    if not isinstance(reason, str) or not 2 <= len(reason.strip()) <= 200:
        raise Rejected(422, "请填写 2–200 字更正原因。")
    updated = copy.deepcopy(order)
    previous = {key: updated.get(key) for key in (
        "truth_g", "gross_g", "tare_g", "error_g", "verified_at", "verification_evidence")}
    updated["status"] = "locked"
    updated.pop("verification_evidence", None)
    verify_order(updated, payload)
    updated.setdefault("verification_revisions", []).append({
        "previous": previous, "reason": reason.strip(), "corrected_at": updated["verified_at"],
    })
    return updated


def stop_order(order, payload):
    if order["status"] in ("locked", "verified", "stopped"):
        raise Rejected(409, "该订单已结束")
    order["status"] = "stopped"
    order["message"] = "已主动停止本次整单采集；保留已有记录与图像。"
    order["updated_at"] = next_updated_at(order)
    return order


def apply_action(order, action, payload, image=None, width=None, height=None, analyze=None):
    if action == "capture":
        return capture(order, payload, image, width, height, analyze)
    if action == "select-fruit":
        return select_fruit(order, payload, image), None
    if action == "reference":
        return confirm_reference(order, payload), None
    if action == "alignment":
        return confirm_alignment(order, payload), None
    if action == "close":
        return close_order(order, payload), None
    if action == "verify":
        return verify_order(order, payload), None
    if action == "amend-verify":
        return amend_verification(order, payload), None
    if action == "stop":
        return stop_order(order, payload), None
    raise Rejected(404, "订单操作不存在")
