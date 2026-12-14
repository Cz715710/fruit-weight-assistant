"""Evidence-based selection of the existing, scaled fruit geometry methods."""

import base64
import io
import math
from collections import Counter
from itertools import combinations

from scene_router_cloud import advise_scene, vision_enabled


POLICY_VERSION = "scene-geometry-1"
MIN_ROUNDNESS = 0.82
MAX_ROUND_AXIS_RATIO = 1.20
MAX_BLEND_SPREAD = 0.08
MAX_ELLIPSE_RESIDUAL = 0.07
MIN_DETECTOR_SCORE = 0.65
MIN_MASK_SCORE = 0.80
REASONS = {
    "regular_agreement": "轮廓近圆，旋转体与椭球重量接近，取两者均值。",
    "contour_geometry": "轮廓偏离规整椭圆，采用轮廓旋转体。",
    "weak_contour": "遮挡或轮廓置信度偏低，建议为这颗补拍侧面。",
    "touching_contours": "邻近果实的轮廓靠得很近，建议从侧面核对是否有遮挡。",
    "methods_disagree": "同尺度下两种估重差异较大，建议补拍侧面确认厚度。",
    "advisory_review": "本地形状接近分流阈值，云端也建议复核，建议补拍侧面。",
}
REFERENCE_STATES = {
    "confirmed": "参照尺度已确认。",
    "candidates": "请核对候选参照物和标线的实际尺寸。",
    "missing": "请让已知尺寸的参照完整入镜后重拍，或使用人工标记。",
}


def _has_low_score(value, threshold):
    return type(value) in (float, int) and value < threshold


def _near_edge(point, a, b, limit):
    """Check distance to the finite segment, including zero-length edges."""
    x, y = point[0] - a[0], point[1] - a[1]
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx*dx + dy*dy
    t = max(0., min(1., (x*dx + y*dy) / length2)) if length2 else 0.
    return (x - t*dx)**2 + (y - t*dy)**2 <= limit**2


def _near_boundary(points, mask, limit):
    if not points:
        return False
    for index, b in enumerate(mask):
        a = mask[index - 1]
        lo, hi = min(a[0], b[0]) - limit, max(a[0], b[0]) + limit
        top, bottom = min(a[1], b[1]) - limit, max(a[1], b[1]) + limit
        for point in points:
            if lo <= point[0] <= hi and top <= point[1] <= bottom and _near_edge(point, a, b, limit):
                return True
    return False


def close_contours(instances):
    bounds = []
    for item in instances:
        vertices = item["mask"]
        xs, ys = zip(*vertices)
        bounds.append((item["instance_id"], (min(xs), min(ys), max(xs), max(ys)), vertices))
    result = set()
    for first, second in combinations(bounds, 2):
        id1, (x1, y1, x2, y2), mask1 = first
        id2, (u1, v1, u2, v2), mask2 = second
        limit = max(3.0, 0.025 * min(x2 - x1, y2 - y1, u2 - u1, v2 - v1))
        # Reject only boxes separated by more than the tolerance. Tangent
        # fruit can have exactly zero box overlap in one dimension.
        if max(x1, u1) - min(x2, u2) > limit or max(y1, v1) - min(y2, v2) > limit:
            continue
        # Simplifying a mask may remove the vertex at the point of contact.
        # Check against both sets of edges, not just the remaining vertices.
        interior1 = [(x, y) for x, y in mask1 if u1 - limit <= x <= u2 + limit and v1 - limit <= y <= v2 + limit]
        interior2 = [(u, v) for u, v in mask2 if x1 - limit <= u <= x2 + limit and y1 - limit <= v <= y2 + limit]
        if _near_boundary(interior1, mask2, limit) or _near_boundary(interior2, mask1, limit):
            result.update((id1, id2))
    return result


def choose_geometry(instance, advice, stage, touching=False):
    shapes = instance["shapes"]
    rotation, ellipsoid = shapes["revolved"], shapes["ellipsoid"]
    a, b = rotation["weight_g"], ellipsoid["weight_g"]
    mean = (a + b) / 2
    gap = abs(a - b) / mean if mean else 0.0
    dimensions = instance["dimensions_mm"]
    minor = max(dimensions["minor"], 0.01)
    axis_ratio = dimensions["major"] / minor
    residual = ellipsoid.get("reprojection_error_mm")
    ellipse_fit = residual / minor if residual is not None else None
    weak = (instance["occluded"] or _has_low_score(instance.get("confidence"), MIN_DETECTOR_SCORE)
            or _has_low_score(instance.get("sam_iou"), MIN_MASK_SCORE))
    regular = (instance["roundness"] >= MIN_ROUNDNESS and axis_ratio <= MAX_ROUND_AXIS_RATIO
               and ellipse_fit is not None and ellipse_fit <= MAX_ELLIPSE_RESIDUAL)
    borderline = (instance["roundness"] >= 0.74 and axis_ratio <= 1.30
                  and ellipse_fit is not None and ellipse_fit <= 0.10)
    advisory_review = (borderline and not regular and advice.get("status") == "ok"
                       and (advice.get("scene") == "irregular" or advice.get("suggestion") == "ask_for_side"))
    method = "revolved"
    reason = "contour_geometry"
    if weak:
        reason = "weak_contour"
    elif touching:
        reason = "touching_contours"
    elif gap > MAX_BLEND_SPREAD:
        reason = "methods_disagree"
    elif regular:
        method, reason = "geometry_mean", "regular_agreement"
        shapes[method] = {
            "state": "estimated",
            "volume_ml": round((rotation["volume_ml"] + ellipsoid["volume_ml"]) / 2, 3),
            "weight_g": round(mean, 2),
            "weights": {"revolved": 0.5, "ellipsoid": 0.5},
        }
    elif advisory_review:
        reason = "advisory_review"
    route = {
        "method": method, "reason_code": reason, "reason": REASONS[reason],
        "relative_method_gap": round(gap, 4),
        "recommend_side": stage == "first" and reason in (
            "weak_contour", "touching_contours", "methods_disagree", "advisory_review",
        ),
    }
    return method, route


def summary(instances, advice):
    return {
        "policy": POLICY_VERSION,
        "status": "estimated",
        "reference_state": "confirmed",
        "methods": dict(Counter(item["selected_shape"] for item in instances)),
        "advice": dict(advice),
    }


def pending(persist_state, evidence, advice=None):
    reference_state = "candidates" if evidence.get("reference_options") else "missing"
    reason = REFERENCE_STATES[reference_state] if persist_state == "need_reference" else "请按采集提示核对照片。"
    result = {
        "policy": POLICY_VERSION, "status": persist_state, "reason": reason,
        "reference_state": reference_state if persist_state == "need_reference" else None,
    }
    if advice:
        result["advice"] = dict(advice)
    return result


def _fruit_thumbnail(photo, instances):
    """Send a small contact sheet containing only pixels within fruit masks."""
    from PIL import Image, ImageDraw

    with Image.open(io.BytesIO(photo)) as opened:
        display = opened.convert("RGB")
        selected = [item["mask"] for item in instances if len(item.get("mask") or []) >= 3][:6]
        if not selected:
            return None
        tile = 128
        canvas = Image.new("RGB", (min(3, len(selected)) * tile, ((len(selected) + 2) // 3) * tile), "#efefef")
        for index, mask in enumerate(selected):
            vertex = [tuple(point) for point in mask]
            xs, ys = zip(*vertex)
            box = (max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
                   min(display.width, math.ceil(max(xs)) + 1), min(display.height, math.ceil(max(ys)) + 1))
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            crop = display.crop(box)
            polygon = Image.new("L", crop.size)
            ImageDraw.Draw(polygon).polygon([(x - box[0], y - box[1]) for x, y in vertex], fill=255)
            fruit = Image.new("RGB", crop.size, "#efefef")
            fruit.paste(crop, mask=polygon)
            fruit.thumbnail((tile - 12, tile - 12), Image.Resampling.LANCZOS)
            canvas.paste(fruit, ((index % 3) * tile + (tile - fruit.width) // 2,
                                 (index // 3) * tile + (tile - fruit.height) // 2))
        buffer = io.BytesIO()
        canvas.save(buffer, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def advisory(features, photo, instances, allow_image):
    thumbnail = None
    if allow_image and vision_enabled():
        try:
            thumbnail = _fruit_thumbnail(photo, instances)
        except (ImportError, OSError, TypeError, ValueError, KeyError):
            pass
    return advise_scene(features, image_data=thumbnail)
