"""Check a reported metric ruler against pixels of the current photograph.

Scene inventory provides names and readings. Geometry alone can merge
proposals, never establish a unit or a physical size.
"""
import math
import re

import cv2
import numpy as np


_RULER = re.compile(r"直尺|刻度尺|厘米尺|钢尺|塑料尺|尺子|\bruler\b", re.I)
_RANGE = re.compile(r"(?<![\d.])0\s*(?:cm|厘米)?\s*[-~～–—至到]\s*([1-9]\d{0,2})\s*(?:厘米|cm(?![a-z]))", re.I)


def _boundaries(gray):
    """Require a common closed outline, even for nearby parallel lines."""
    edges = cv2.Canny(gray, 30, 60)
    # Try unconnected contours first so narrow inter-object gaps survive.
    for mask in (edges, cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))):
        for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(contour)
            if area < 2000:
                continue
            height, width = sorted(cv2.minAreaRect(contour)[1])
            if not .045 * width <= height <= .34 * width:
                continue
            hull = cv2.convexHull(contour)
            if area < .85 * cv2.contourArea(hull):
                continue
            quad = cv2.approxPolyDP(hull, .031 * width, True).reshape(-1, 2)
            if len(quad) != 4:
                continue
            if math.dist(*quad[:2]) < math.dist(*quad[1:3]):
                quad = np.roll(quad, 1, axis=0)
            lengths = [math.dist(a, b) for a, b in zip(quad, np.roll(quad, -1, axis=0))]
            if min(lengths[::2]) < .67 * width or min(lengths[1::2]) < .48 * height:
                continue
            width, height = int(max(lengths[::2])), int(max(lengths[1::2]))
            target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
            transform = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
            yield quad, transform, width, height


def _matches(choice, transform, width, height):
    try:
        line = np.asarray(choice.get("measurement_line"), dtype=np.float32)
    except (TypeError, ValueError, OverflowError):
        return False
    if line.shape != (2, 2) or not np.isfinite(line).all():
        return False
    x, y = cv2.perspectiveTransform(line[None], transform)[0].T
    return (min(x) >= -.04 * width and max(x) <= 1.04 * width and
            min(y) >= -.08 * height and max(y) <= 1.08 * height and
            abs(x[0] - x[1]) >= .35 * width and abs(y[0] - y[1]) <= .16 * height)


def _reading(group, readings):
    ids = {c["id"] for c in group}
    values = set()
    for choice in group:
        label = choice["label"]
        if re.search(r"约|不清|疑似|可能|[?？]", label):
            return None
        values.update(int(end) for end in _RANGE.findall(label))
    for row in readings:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or row["id"] not in ids:
            continue
        if (str(row.get("unit")).lower() not in ("cm", "厘米") or
                not re.fullmatch(r"0(?:\.0+)?", str(row.get("start"))) or
                not re.fullmatch(r"[1-9]\d{0,2}(?:\.0+)?", str(row.get("end")))):
            return None
        values.add(int(float(row["end"])))
    return values.pop() if len(values) == 1 else None


def _graduations(strip, cm):
    """Require ten subdivisions per cm and longer marks at each cm."""
    h, w = strip.shape
    intervals = 10 * cm
    if cm < 3 or w < 3 * intervals or h < 18:
        return None
    # Local contrast of black ink. Exclude the frame, not the ruler's margins.
    profile = strip[round(.035*h):round(.125*h)].mean(axis=0)
    left = np.maximum(np.roll(profile, 1), np.roll(profile, 2))
    right = np.maximum(np.roll(profile, -1), np.roll(profile, -2))
    marks = np.flatnonzero((profile < np.roll(profile, 1)) & (profile <= np.roll(profile, -1)) &
                           (np.minimum(left, right) - profile > 12))
    marks = marks[(marks > max(2, .006*w)) & (marks < w - max(2, .006*w))]
    if len(marks) != intervals + 1 or marks[-1] - marks[0] < .78 * w:
        return None
    # A line in perspective may have modest residual foreshortening. Check
    # every detected position against one projective grid, never fill gaps.
    t = np.linspace(0, 1, len(marks))
    a, b, c = np.linalg.lstsq(np.column_stack([t, np.ones_like(t), -t * marks]), marks, rcond=None)[0]
    pitch = (marks[-1] - marks[0]) / intervals
    if abs(c) > .25 or np.max(np.abs((a*t + b)/(1 + c*t) - marks)) > .24 * pitch:
        return None
    # A striped pattern or a square grid has no distinctive tenth tick.
    major = np.arange(len(marks)) % 10 == 0
    for depth in np.arange(.13, .38, .02):
        y = round(depth*h)
        band = strip[y-1:y+2].astype(np.float32).mean(axis=0)
        ink = np.minimum(np.roll(band, 2), np.roll(band, -2)) - band
        visible = np.maximum.reduce([ink[marks-1], ink[marks], ink[marks+1]]) > 16
        if visible[major].all() and visible[~major].mean() < .065:
            return [[marks[0], .08*h], [marks[-1], .08*h]]
    return None


def _interior_scale(strip):
    """A second dense band inside the outline may be a touching neighbour."""
    height = len(strip)
    pixels = strip.astype(np.float32)
    ink = np.minimum(np.roll(pixels, 2, axis=1), np.roll(pixels, -2, axis=1)) - pixels
    dark = (ink > 14) & (pixels <= np.roll(pixels, 1, axis=1)) & (pixels < np.roll(pixels, -1, axis=1))
    density = np.convolve(dark.sum(axis=1), np.ones(3)/3, mode="same")
    middle = density[height//3:2*height//3]
    return middle.max() > max(30, .65 * density.max())


def _span(strip, quad, transform, cm, key):
    height, width = strip.shape
    candidates = []
    for reverse in (False, True):
        line = _graduations(strip[::-1, ::-1] if reverse else strip, cm)
        if line:
            pts = np.float32(line)
            if reverse:
                pts = np.float32([width-1, height-1]) - pts
            candidates.append(pts)
    if len(candidates) != 1:
        return None
    pixels = cv2.perspectiveTransform(candidates[0][None], np.linalg.inv(transform))[0]
    return {"id": key, "measurement_line": np.rint(pixels).astype(int).tolist(),
            "polygon": quad.tolist(), "length_mm": 10 * cm, "label": f"直尺 0–{cm} cm"}


def analyze_rulers(jpeg, choices, *, active_id=None, readings=()):
    """Return (deduplicated choices, verified metric spans keyed by retained ID).

    Readings are scene observations such as {id, unit: "cm", start: 0, end: 12}.
    No input geometry is changed. Callers must register a new option for each
    verified span and independently check placement.
    """
    pending = {c["id"]: c for c in choices if _RULER.search(str(c.get("label", "")))}
    if not pending or not jpeg:
        return choices, []
    try:
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    except (TypeError, cv2.error):
        return choices, []
    if gray is None:
        return choices, []
    removed, spans = set(), []
    for quad, transform, width, height in _boundaries(gray):
        group = [c for c in pending.values() if _matches(c, transform, width, height)]
        if not group:
            continue
        strip = cv2.warpPerspective(gray, transform, (width, height))
        if _interior_scale(strip):
            continue
        retained = max(group, key=lambda c: (c["id"] == active_id, math.dist(*c["measurement_line"])))
        for choice in group:
            pending.pop(choice["id"])
            if choice != retained:
                removed.add(choice["id"])
        cm = _reading(group, readings or ())
        if cm:
            span = _span(strip, quad, transform, cm, retained["id"])
            if span:
                span["source_ids"] = [c["id"] for c in group]
                spans.append(span)
        if not pending:
            break
    return [c for c in choices if c["id"] not in removed], spans
