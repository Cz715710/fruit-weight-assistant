"""Look up nominal dimensions separately from verifying the span in a photograph."""

import math
import re
from itertools import combinations


STANDARD_PROMPT = (
    " For a complete, clearly identified standard item, return standard_code for its selected "
    "full span. Prefer the best legible complete coin near the fruit, even if several are visible. "
    "Read denomination AND unit on the selected crop. A numeral 1 alone does not distinguish "
    "一角 (JIAO) and 一元 (YUAN). For ordinary mainland Chinese circulation coins use cny5j (五角), cny1j "
    "(兰花一角), cny1 (一元, edition uncertain), cny1_old (1999 design large 一元) or "
    "cny1_new (2019 design smaller 一元). Choose an edition only from clear inscription, "
    "distinctive design or explicit user identification. The chrysanthemum appears on both "
    "一元 editions. On the retired 菊花一角, the flower and 1角 appear on the same face. "
    "Do not label it as 兰花一角 or 菊花一元. "
    "Never guess from image size alone. "
    "A pictured date is a mint year, not necessarily the design year. When only 一元 is "
    "established, return cny1 and let the app offer both editions. Never ask a coin's brand or model. "
    "For a positively identified A4 sheet or ISO ID-1 card use a4_long, a4_short, id1_long, id1_short "
    "according to the actual edge. No identifying numbers or personal data. Omit standard_code for "
    "partial spans, uncertain identities or generic shapes. The app supplies all nominal dimensions. "
)

_YUAN = "https://www.pbc.gov.cn/rmyh/2019rmb/RMB2019.pdf#page=2"
_JIAO = "https://fuzhou.pbc.gov.cn/fuzhou/126870/3636655/2018092810152553510.pdf#page=5"
_A4 = "https://www.weihai.gov.cn/attach/0/db8f7a2aee1e4d08a931bad20e2bee2b.pdf#page=10"
_ID1 = "https://www.icao.int/sites/default/files/publications/DocSeries/9303_p5_cons_en.pdf#page=9"
_SIZES = {
    "cny1_old": ("旧版 1 元硬币", 25.0, _YUAN),
    "cny1_new": ("新版 1 元硬币", 22.25, _YUAN),
    "cny5j": ("5 角硬币", 20.5, _JIAO),
    "cny1j": ("兰花 1 角硬币", 19.0, _JIAO),
    "a4_long": ("A4 纸长边", 297.0, _A4),
    "a4_short": ("A4 纸短边", 210.0, _A4),
    "id1_long": ("ID-1 卡长边", 85.60, _ID1),
    "id1_short": ("ID-1 卡短边", 53.98, _ID1),
}


def lookup(code):
    """Return sourced specifications without claiming a match to any image or line."""
    if not isinstance(code, str):
        return []
    codes = ("cny1_old", "cny1_new") if code == "cny1" else (code,)
    specs = []
    for candidate in codes:
        if candidate in _SIZES:
            label, size, url = _SIZES[candidate]
            specs.append(dict(code=candidate, label=label, name=label, length_mm=size,
                              source_url=url, provider="nominal_standard"))
    return specs


def _on_segment(point, a, b, tolerance):
    dx, dy = b[0] - a[0], b[1] - a[1]
    if not (dx or dy):
        return math.dist(point, a) <= tolerance
    t = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (dx * dx + dy * dy)
    t = min(1, max(0, t))
    return math.dist(point, (a[0] + t * dx, a[1] + t * dy)) <= tolerance


def _diameter(polygon, line, box):
    # Compare the chosen line with the major axis, not just the bounding-box width.
    if len(polygon) < 8:
        return False
    x0, y0, x1, y1 = box
    centre = ((x0 + x1) / 2, (y0 + y1) / 2)
    midpoint = [(v + w) / 2 for v, w in zip(*line)]
    span = math.dist(*line)
    if math.dist(centre, midpoint) > .045 * span:
        return False
    radii = [math.dist(p, centre) for p in polygon]
    if not max(radii) or min(radii) < .66 * max(radii):
        return False
    # Use the actual maximum Feret diameter. Doubling the longest radius
    # mirrors a single noisy point across the centre and exaggerates the error.
    diameter = max(math.dist(a, b) for a, b in combinations(polygon, 2))
    if not diameter or not .92 <= span / diameter <= 1.03:
        return False
    # A partial arc closed by a long chord can still have a plausible area.
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    if any(math.dist(a, b) > .42 * span for a, b in edges):
        return False
    if not all(any(_on_segment(p, a, b, .035 * span) for a, b in edges) for p in line):
        return False
    # A closed round outline occupies roughly pi/4 of its enclosing rectangle.
    area = abs(sum(x * v - y * u for (x, y), (u, v) in edges)) / 2
    return .66 <= area / ((x1 - x0) * (y1 - y0)) <= .87


def _side(code, polygon, line):
    if len(polygon) != 4:
        return False
    edges = list(zip(polygon, polygon[1:] + polygon[:1]))
    lengths = [math.dist(*edge) for edge in edges]
    if min(lengths) < 8:
        return False
    ratio = 297 / 210 if code.startswith("a4_") else 85.60 / 53.98
    if not .9 <= max(lengths) / min(lengths) / ratio <= 1.1:
        return False
    for i, (a, b) in enumerate(edges):
        if abs(lengths[i] / lengths[i - 2] - 1) > .1:
            return False
        # Reject skewed or folded silhouettes, even when side lengths match.
        c = polygon[i - 1]
        dot = sum((u - v) * (w - v) for u, v, w in zip(b, a, c))
        if abs(dot) > .17 * lengths[i] * lengths[i - 1]:
            return False
    for i, edge in enumerate(edges):
        if (lengths[i] > lengths[i - 1]) != code.endswith("_long"):
            continue
        if any(max(math.dist(a, b) for a, b in zip(pair, line)) <= .035 * lengths[i]
               for pair in (edge, edge[::-1])):
            return True
    return False


def verified_span(option, code=None):
    """Check an observed diameter (default) or a particular standard's full span, without assigning a size."""
    if not isinstance(option, dict):
        return False
    circular = code is None or code.startswith("cny")
    family, kind = option.get("object_family"), option.get("part_kind")
    scope, status = option.get("measurement_scope"), option.get("parent_outline_status")
    # The detector can trace the full rim without identifying the parent object.
    # The caller supplies the denomination. A round outline alone never supplies it.
    rim = (circular and family == "round_object" and kind == "diameter"
           and scope == "visible_outline" and status == "unverified")
    if not rim and (scope != "whole" or status != "bounded_candidate"):
        return False
    key = option.get("id")
    if not isinstance(key, str) or not key.strip():
        return False
    line, polygon, box = (option.get(k) for k in ("measurement_line", "polygon", "object_box"))
    if not (isinstance(line, list) and len(line) == 2 and isinstance(polygon, list)
            and 4 <= len(polygon) <= 160):
        return False
    if not all(isinstance(p, list) and len(p) == 2 and all(
            type(n) in (int, float) and 0 < n < 1_000_000 for n in p)
            for p in line + polygon):
        return False
    xs, ys = zip(*polygon)
    bounds = [min(xs), min(ys), max(xs), max(ys)]
    if rim and box is None:
        box = bounds
    if not (isinstance(box, list) and len(box) == 4 and
            all(type(n) in (int, float) and 0 < n < 1_000_000 for n in box)):
        return False
    if (math.dist(*line) < 8 or box[2] <= box[0] or box[3] <= box[1]
            or any(abs(a - b) > 2 for a, b in zip(box, bounds))):
        return False
    if circular:
        return family == "round_object" and kind == "diameter" and _diameter(polygon, line, box)
    return family == "rectangle" and kind == "visible_edge" and _side(code, polygon, line)


def choices(code, option):
    """Return no match, one matching size or both yuan editions. Never infer identity from shape."""
    specs = lookup(code)
    if not specs or not verified_span(option, code):
        return []
    return [dict(spec, reference_id=option["id"], measurement_line=[point[:] for point in option["measurement_line"]])
            for spec in specs]


def circular_claim(label, code=None):
    """Recognize a measurement claim, not a nearby object in a positional description."""
    text = (label or "").strip()
    # Direction and edition qualifiers may follow the name; measurement terms
    # can also be inside the parentheses. Keep positional phrases intact.
    name = re.sub(r"[\(（][^()（）]{1,16}[\)）]$", "", text).rstrip()
    return bool((isinstance(code, str) and code.startswith("cny")) or
                re.search(r"(?:直径|外径)[)）]$", text) or
                re.search(r"(?:硬币|[一1五5]\s*[元角]|直径|外径)(?:标线|外缘|外沿|边缘|直径|外径)?$", name))


def span_issue(option, selection):
    """Validate the geometry independently of the dialogue and origin of the millimetres."""
    label = selection.get("label") or ""
    code = (selection.get("standard_code") or (selection.get("spec") or {}).get("code")
            or ((selection.get("plane") or {}).get("source") or {}).get("code"))
    kind = option.get("part_kind")
    # An explicitly drawn line has no observed outline. It still requires the shopper's
    # dimension or separate manual confirmation. Never upgrade it into a traced rim.
    if (kind == "edited_edge" and option.get("shopper_drawn") is True
            and option["id"].startswith("edited-") and option.get("measurement_scope") == "part"):
        return None
    if kind == "diameter" or circular_claim(label, code) or selection.get("component_axis") == "diameter":
        if not verified_span(option):
            return "diameter"
    if code in ("id1_long", "id1_short", "a4_long", "a4_short") and not verified_span(option, code):
        return "side"
    if kind == "diameter" and re.search(r"(?:长边|短边|刻度|直边)$", label):
        return "side"
    return None
