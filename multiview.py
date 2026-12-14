"""Conservative one-to-one association of normalized observations of a stationary order."""

import math
from statistics import median


# Engineering gates for comparable top / oblique / side views, not calibrated probabilities.
AUTO_WIDTH_RATIO = 1.22
MAX_WIDTH_RATIO = 1.60
MIN_ASSIGNMENT_MARGIN = 0.22


def _result(status, reason, candidates=(), pairs=()):
    return {"status": status, "reason": reason, "candidates": list(candidates), "pairs": list(pairs)}


def _features(evidence):
    scale = evidence["reference"]["scale_mm_per_px"]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("无有效物理尺度")
    fruits = []
    for instance in evidence["instances"]:
        metrics = instance["metrics"]
        xs = [p[0] for p in instance["mask"]]
        width = (max(xs) - min(xs)) * scale
        aspect = metrics["minor_diameter_px"] / metrics["major_diameter_px"]
        x = metrics["centroid"][0] * scale
        if width <= 0 or aspect <= 0 or not all(map(math.isfinite, (width, aspect, x))):
            raise ValueError("轮廓尺寸无效")
        fruits.append({
            "id": instance["instance_id"], "width": width, "aspect": aspect, "x": x,
            "label": (instance.get("label") or "").strip().casefold(),
            "occluded": bool(instance.get("occluded") or instance.get("occluded_side") in ("left", "right")),
        })
    return fruits


def _candidate(first, later):
    if first["label"] and later["label"] and first["label"] != later["label"]:
        return None
    width_ratio = max(first["width"], later["width"]) / min(first["width"], later["width"])
    if width_ratio > MAX_WIDTH_RATIO:
        return None
    # The same fruit can look flatter from the side. Width carries more evidence than aspect.
    aspect_ratio = max(first["aspect"], later["aspect"]) / min(first["aspect"], later["aspect"])
    cost = math.log(width_ratio) + 0.12 * math.log(aspect_ratio)
    return {"base_id": first["id"], "view_id": later["id"], "width_ratio": width_ratio,
            "aspect_ratio": aspect_ratio, "cost": cost}


def _two_assignments(rows):
    """Keep the two lowest-cost distinct bijections. Normalized orders contain at most 12 fruit."""
    states = {0: [(0.0, ())]}
    for row in rows:
        next_states = {}
        for used, paths in states.items():
            for j, candidate in enumerate(row):
                if candidate is None or used & (1 << j):
                    continue
                target = next_states.setdefault(used | (1 << j), [])
                for cost, path in paths:
                    target.append((cost + candidate["cost"], path + (j,)))
        states = {key: sorted(paths)[:2] for key, paths in next_states.items()}
    return states.get((1 << len(rows)) - 1, [])


def _anchor(evidence):
    reference = evidence["reference"]
    line = reference.get("measurement_line")
    if not isinstance(line, (list, tuple)) or len(line) != 2:
        return None
    try:
        (x1, y1), (x2, y2) = line
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1 or not math.isfinite(length):
            return None
        center = (x1 + x2) / 2 * reference["scale_mm_per_px"]
        angle = math.atan2(y2 - y1, x2 - x1)
        return (center, angle)
    except (TypeError, ValueError):
        return None


def _layout_reason(base, other, first, aligned):
    offsets = [b["x"] - a["x"] for a, b in zip(first, aligned)]
    base_ref, other_ref = base["reference"], other["reference"]
    a, b = _anchor(base), _anchor(other)
    same_ref = (base_ref.get("reference_id") and base_ref.get("reference_id") == other_ref.get("reference_id")
                and base_ref.get("length_axis") == other_ref.get("length_axis"))
    if same_ref and a and b:
        # Reversing line endpoints leaves cosine magnitude unchanged.
        if abs(math.cos(a[1] - b[1])) < math.cos(math.radians(25)):
            return "参照边在两图中的朝向变化较大，请核对实物对应关系。"
        anchor_offset = b[0] - a[0]
        if any(abs(dx - anchor_offset) > fruit["width"] for fruit, dx in zip(first, offsets)):
            return "果实相对参照边的位置变化较大，请确认果实或参照是否移动。"
    # Ignore common camera translation. Look for changes in inter-fruit layout.
    translation = median(offsets)
    if any(abs(dx - translation) > fruit["width"] * 0.65 for fruit, dx in zip(first, offsets)):
        return "果实之间的横向排列或间距发生变化，请核对是否移动或换果。"
    for i, fruit in enumerate(first):
        for j in range(i):
            before = fruit["x"] - first[j]["x"]
            after = aligned[i]["x"] - aligned[j]["x"]
            separation = 0.30 * min(fruit["width"], first[j]["width"])
            if before * after < 0 and min(abs(before), abs(after)) > separation:
                return "果实的左右顺序改变，请逐颗核对。"
    return ""


def _manual_assignment(pairs, first, later):
    if not isinstance(pairs, list) or len(pairs) != len(first):
        return None
    mapping = {}
    later_indices = {fruit["id"]: i for i, fruit in enumerate(later)}
    for pair in pairs:
        if not isinstance(pair, dict):
            return None
        a, b = pair.get("base_id"), pair.get("view_id")
        if not isinstance(a, str) or not isinstance(b, str) or a in mapping or b not in later_indices:
            return None
        mapping[a] = later_indices[b]
    if set(mapping) != {fruit["id"] for fruit in first} or len(set(mapping.values())) != len(first):
        return None
    return tuple(mapping[fruit["id"]] for fruit in first)


def associate(base, other, pairs=None):
    """Return identity evidence; only 'matched' carries pairs usable for geometry fusion."""
    if len(base["instances"]) != len(other["instances"]) or not base["instances"]:
        return _result("changed", "两图可见果实数量不同或为空，请检查漏果、遮挡及商品是否更换。")
    if len(base["instances"]) > 12:
        return _result("needs_confirmation", "超出单次可配对的 12 个实例。")
    try:
        first, later = _features(base), _features(other)
    except (KeyError, ZeroDivisionError, ValueError, TypeError):
        return _result("needs_confirmation", "缺少有效尺度或轮廓，请先复核两张照片。")
    if any(len({fruit["id"] for fruit in group}) != len(group) for group in (first, later)):
        return _result("needs_confirmation", "同一张照片中有重复实例编号，请修正实例证据。")
    rows = [[_candidate(a, b) for b in later] for a in first]
    candidates = [entry for row in rows for entry in row if entry is not None]
    candidates.sort(key=lambda entry: (entry["base_id"], entry["cost"], entry["view_id"]))
    assignments = _two_assignments(rows)
    if not assignments:
        return _result("changed", "两图存在无法对应的类别或物理宽度，请核实实物和参照物。", candidates)
    if pairs is not None:
        path = _manual_assignment(pairs, first, later)
        if path is None:
            return _result("needs_confirmation", "请为两图的每颗果实提交各一次、不重复的完整对应。", candidates)
        if any(rows[i][j] is None for i, j in enumerate(path)):
            return _result("needs_confirmation", "人工选择的配对存在类别或物理宽度冲突，请重新核对。", candidates)
        reason = "已由操作者逐颗确认对应关系。"
    else:
        cost, path = assignments[0]
        if any(f["occluded"] for f in first + later):
            return _result("needs_confirmation", "检测到遮挡，请人工核对被遮挡的果实。", candidates)
        if any(rows[i][j]["width_ratio"] > AUTO_WIDTH_RATIO for i, j in enumerate(path)):
            return _result("needs_confirmation", "两图中的物理宽度变化较大，请逐颗核对。", candidates)
        if any(rows[i][j]["aspect_ratio"] > 2.0 for i, j in enumerate(path)):
            return _result("needs_confirmation", "匹配轮廓的长短轴比例差异较大，请核实形状与遮挡。", candidates)
        if len(assignments) == 2 and assignments[1][0] - cost < MIN_ASSIGNMENT_MARGIN:
            return _result("needs_confirmation", "有多组尺寸相近的可行配对，请在两张照片中逐颗确认。", candidates)
        layout = _layout_reason(base, other, first, [later[j] for j in path])
        if layout:
            return _result("needs_confirmation", layout, candidates)
        reason = "两图中果实的物理宽度、轮廓及可比较的横向位置相符。"
    selected = [{"base_id": first[i]["id"], "view_id": later[j]["id"]} for i, j in enumerate(path)]
    return _result("matched", reason, candidates, selected)
