"""Suggest visible image segments for user verification. Outputs are pixels only.

Uses OpenCV MSER, convex hulls and polygon approximation. The grouping, ranking,
and rule for choosing a measurable edge are local heuristics.
"""
import math

import cv2
import numpy as np


def _overlap(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    inter = float(np.prod(np.maximum(hi - lo, 0)))
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter
    return inter / union if union > 0 else 0.0


def _bounds(points):
    return np.r_[points.min(axis=0), points.max(axis=0)]


def _matches_region(box, region):
    center = (box[:2] + box[2:]) / 2
    return (_overlap(box, region) >= .40 and np.all(center >= region[:2]) and
            np.all(center <= region[2:]))


def _visible_outline(family, part_kind):
    return {"object_family": family, "measurement_scope": "visible_outline",
            "part_kind": part_kind, "parent_outline_status": "unverified"}


def _whole_outline(family, part_kind):
    return {"object_family": family, "measurement_scope": "whole",
            "part_kind": part_kind, "parent_outline_status": "bounded_candidate"}


def _isolated_outline(polygon, image, enclosing):
    """Require an interior, closed silhouette with similar background on two outer rings."""
    polygon = polygon.astype(np.float32)
    center = polygon.mean(axis=0)
    h, w = image.shape[:2]
    area = cv2.contourArea(polygon)
    for contour, outer_area in enclosing:
        if outer_area > 1.30 * area and all(
            cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0 for x, y in polygon
        ):
            return False
    samples = np.concatenate([np.linspace(a,b,8,endpoint=False) for a,b in zip(polygon,np.roll(polygon,-1,axis=0))])
    offsets = samples-center
    outer1, outer2 = (np.rint(center+factor*offsets).astype(int) for factor in (1.09,1.21))
    if (outer2[:,0].min()<2 or outer2[:,1].min()<2 or outer2[:,0].max()>=w-2 or outer2[:,1].max()>=h-2):
        return False
    colors1 = image[outer1[:,1],outer1[:,0]].astype(float)
    colors2 = image[outer2[:,1],outer2[:,0]].astype(float)
    return np.mean(np.linalg.norm(colors1-colors2,axis=1)<35) >= .82


def _refine_narrow_tip(image, ends, polygon):
    """At native resolution, follow the last thin high-contrast pixels of a tapered endpoint."""
    ends = np.array(ends, dtype=float)
    axis = ends[1]-ends[0]
    axis /= max(np.linalg.norm(axis),1)
    normal = np.array([-axis[1], axis[0]])
    width = np.ptp(np.asarray(polygon) @ normal)
    radius = max(4, int(width*.24))
    offsets = np.arange(-radius,radius+1)
    h,w = image.shape[:2]
    for k, direction in enumerate((-axis,axis)):
        original = ends[k].copy()
        last = None
        for step in range(0, int(width*.4)+1):
            points = np.rint(original + step*direction + offsets[:,None]*normal).astype(int)
            x,y = points.T
            if x.min()<0 or y.min()<0 or x.max()>=w or y.max()>=h:
                break
            colors = image[y,x].astype(float)
            border = max(2,radius//4)
            background = np.linspace(np.median(colors[:border],axis=0),np.median(colors[-border:],axis=0),len(colors))
            active = np.flatnonzero((np.linalg.norm(colors-background,axis=1)>42) & (np.abs(offsets)<=radius*.54))
            if not len(active) or len(active)>max(4,width*.16):
                break
            last = points[active[len(active)//2]]
        if last is not None:
            ends[k] = last
    return np.rint(ends).astype(int)


def _trace_rod(image, blocked, center, axis, width, seed_length):
    """Follow opposing color edges from the MSER seed, including discolored barrel sections."""
    height, columns = image.shape[:2]
    span = min(int(math.hypot(height, columns)), int(38 * width))
    radius = max(7, math.ceil(1.7 * width))
    along = np.arange(-span, span + 1)
    cross = np.arange(-radius, radius + 1)
    normal = np.array([-axis[1], axis[0]])
    xy = center + along[None, :, None] * axis + cross[:, None, None] * normal
    maps = xy.astype(np.float32)
    strip = cv2.remap(image, maps[...,0], maps[...,1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.cvtColor(strip, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = cv2.GaussianBlur(lab, (5, 3), 1)
    gradient = np.zeros(lab.shape[:2], np.float32)
    gradient[1:-1] = np.linalg.norm(lab[2:] - lab[:-2], axis=2)
    sections = {}
    ends = []
    closed = []
    clipped = False
    for sign in (-1, 1):
        offset = 0.
        misses = 0
        last = None
        for distance in range(span+1):
            j = span + sign * distance
            mid = int(round(radius + offset))
            point = np.rint(xy[mid, j]).astype(int)
            if min(point[0], point[1], columns-1-point[0], height-1-point[1]) < 2:
                clipped = True
                break
            if blocked[point[1], point[0]]:
                break
            search = min(radius-1, max(5, int(width*.90)))
            left = np.arange(max(1, mid-search), mid)
            right = np.arange(mid+1, min(2*radius, mid+search)+1)
            if not len(left) or not len(right):
                break
            l = left[np.argmax(gradient[left, j])]
            r = right[np.argmax(gradient[right, j])]
            strength = sorted((gradient[l, j], gradient[r, j]))
            valid = (strength[0] >= 10 and strength[1] >= 22 and
                     r-l >= 2 and r-l <= 1.65*width)
            if valid:
                target = (l+r)*.5 - radius
                offset += np.clip(target-offset, -.45, .45)
                sections[j] = (l,r)
                last = j
                misses = 0
            else:
                misses += 1
                if misses > max(3, .60*width):
                    break
        if last is None:
            return None
        l,r = sections[last]
        end = xy[int(round((l+r)*.5)),last]
        ends.append(end)
        closed.append(misses > max(3, .60*width))
    if len(sections) < seed_length*.75:
        return None
    first, last = min(sections), max(sections)
    if last-first < seed_length + .75*width or len(sections)/(last-first+1) < .82:
        return None
    if not clipped and not all(closed):
        return None
    points = [xy[row,j] for j, limits in sections.items() for row in limits]
    hull = cv2.convexHull(np.rint(points).astype(np.int32)).reshape(-1,2)
    if len(hull)<3:
        return None
    polygon = cv2.approxPolyDP(hull, max(1, width*.045), True).reshape(-1,2)
    # An endpoint seen close to the image border may have continued outside it.
    margin = max(3, .25*width)
    bounded = all(min(x, y, columns-1-x, height-1-y) > margin for x,y in ends)
    return polygon, np.asarray(ends), bounded and not clipped and all(closed)


def _edges_supported(polygon, edge_distance):
    # A convex hull can bridge different objects. Require image edges on all sides.
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        samples = np.rint(np.linspace(a, b, max(12, int(np.linalg.norm(a - b))))).astype(int)
        if np.mean(edge_distance[samples[:, 1], samples[:, 0]] < 3.0) < .72:
            return False
    return True


def _taper_tip(image, end, direction, width):
    # Follow a narrowing, contrasting segment. Stop when it blends into background.
    height, columns = image.shape[:2]
    normal = np.array([-direction[1], direction[0]])
    radius = max(3, int(round(width * .75)))
    offsets = np.arange(-radius, radius + 1)
    last = None
    seen_taper = 0
    gaps = 0
    for step in range(0, int(2.8 * width) + 1):
        positions = np.rint(end + direction * step + offsets[:, None] * normal).astype(int)
        x, y = positions.T
        if x.min() < 0 or x.max() >= columns or y.min() < 0 or y.max() >= height:
            break
        colors = image[y, x].astype(float)
        left, right = colors[:3].mean(axis=0), colors[-3:].mean(axis=0)
        background = np.linspace(left, right, len(colors))
        active = np.linalg.norm(colors - background, axis=1) >= 27
        indices = np.flatnonzero(active)
        groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        centered = [g for g in groups if len(g) and abs(offsets[g].mean()) < width * .28
                    and 1 <= len(g) <= width * .95]
        if not centered:
            gaps += 1
            if gaps > max(3, width * .18):
                break
            continue
        gaps = 0
        group = max(centered, key=len)
        if len(group) < width * .55 and step > width * .22:
            seen_taper += 1
            last = positions[group[len(group) // 2]]
    return last if seen_taper >= max(4, width * .3) else None


def _rod_candidate(image, rods, blocked):
    points = np.concatenate([r["hull"] for r in rods])
    hull = cv2.convexHull(points.astype(np.int32)).reshape(-1, 2)
    center, (w, h), angle = cv2.minAreaRect(hull)
    theta = math.radians(angle + (90 if h > w else 0))
    axis = np.array([math.cos(theta), math.sin(theta)])
    width = min(w, h)
    projection = (hull - center) @ axis
    ends = np.array([center + axis * u for u in (projection.min(), projection.max())])
    trace = _trace_rod(image, blocked, np.asarray(center), axis, width, projection.max()-projection.min())
    if trace:
        polygon, line, whole = trace
        length = np.linalg.norm(line[0]-line[1])
        metadata = _whole_outline("rod", "full_axis") if whole else {
            "object_family":"rod", "measurement_scope":"part", "part_kind":"visible_axis",
            "parent_outline_status":"partial"}
        return (length * (1.4 if whole else .85), "完整细长物候选（疑似笔或杆）" if whole else "细长物的可见部分",
                polygon, line, "请核对尾端至尖端的全长" if whole else "只量画面内标出的部分", metadata)
    for index, outward in ((0, -axis), (1, axis)):
        tip = _taper_tip(image, ends[index], outward, width)
        if tip is not None:
            ends[index] = tip
            hull = cv2.convexHull(np.vstack([hull, tip]).astype(np.int32)).reshape(-1, 2)
    # Simplify after measuring the extreme ends; do not round a narrow tip away.
    polygon = cv2.approxPolyDP(hull, max(1.0, width * .07), True).reshape(-1, 2)
    if len(polygon) < 3:
        return None
    if blocked.any():
        # A bright reflection underneath fruit can look like a slender barrel.
        # Discard an uncorroborated fragment if its edge follows the fruit itself.
        near_fruit = cv2.dilate(blocked, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                (2 * max(1, round(.20 * width)) + 1,) * 2))
        rim = np.rint(np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(b-a))))
                                  for a, b in zip(polygon, np.roll(polygon,-1,axis=0))])).astype(int)
        if np.mean(near_fruit[rim[:,1],rim[:,0]]) > .20:
            return None
    length = np.linalg.norm(ends[0] - ends[1])
    score = length * (1.45 if len(rods) > 1 else .86)
    metadata = _visible_outline("rod", "visible_axis")
    rows, cols = image.shape[:2]
    if min(min(x, y, cols-1-x, rows-1-y) for x,y in ends) <= max(3, .6*width):
        metadata.update(measurement_scope="part", parent_outline_status="partial")
    return (score, "细长物（疑似笔或杆）", polygon, ends, "图中长轴两端，请核对实物端点",
            metadata)


def _parallel_parts(first, second):
    if abs(first["axis"] @ second["axis"]) < .985:
        return False
    length, width = first["length"], first["width"]
    if not .65 <= second["width"] / width <= 1.55:
        return False
    displacement = second["center"] - first["center"]
    along = abs(displacement @ first["axis"])
    across = abs(displacement @ first["normal"])
    gap = along - (length + second["length"]) / 2
    return (-width <= gap <= 3.2 * width and across <= .48 * width
            and np.linalg.norm(first["color"] - second["color"]) < 85)


def _fruit_mask(shape, fruits, resize):
    covered = np.zeros(shape[:2], np.uint8)
    for fruit in fruits or ():
        if not isinstance(fruit, dict):
            continue
        points = np.asarray(fruit.get("mask", []))
        if points.ndim == 2 and points.shape[1] == 2 and len(points) >= 3:
            cv2.fillPoly(covered, [np.rint(points * resize).astype(np.int32)], 1)
        else:
            box = np.asarray(fruit.get("box", []))
            if box.shape == (4,) and np.isfinite(box).all():
                a, b = np.rint(box.reshape(2, 2) * resize).astype(int)
                cv2.rectangle(covered, tuple(a), tuple(b), 1, -1)
    return covered


def _rectangle_hint(box, detections, resize, image_shape):
    names = {"cell phone": "手机", "book": "书本", "keyboard": "键盘",
             "remote": "遥控器", "laptop": "笔记本电脑"}
    best, label = .52, None
    for detection in detections or ():
        if not isinstance(detection, dict):
            continue
        name = names.get(str(detection.get("label", "")).lower())
        other = np.asarray(detection.get("box", []))
        if name and other.shape == (4,) and np.isfinite(other).all():
            observed = (other.reshape(2, 2) * resize).reshape(4)
            if name == "键盘":
                height, width = image_shape[:2]
                # A detector box on the image boundary can describe a cropped device.
                if min(observed[0], observed[1], width-1-observed[2], height-1-observed[3]) < 3:
                    continue
                dimensions = np.maximum(1, observed[2:] - observed[:2])
                if np.max(np.abs((box - observed).reshape(2, 2)) / dimensions) > .12:
                    continue
            agreement = _overlap(box, observed)
            if agreement > best:
                best, label = agreement, name
    return label


def _profile_rims(gray, blocked, nominations):
    """Recheck faint or touching rims with radial gradients at a coarser scale."""
    if not len(nominations):
        return []
    smooth = cv2.GaussianBlur(gray, (7, 7), 1.6)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    angles = np.linspace(0, 2*np.pi, 144, endpoint=False)
    normal = np.c_[np.cos(angles), np.sin(angles)]
    rays = np.arange(len(angles))
    result = []
    for x, y, radius in nominations:
        origin = center = np.array([x, y])
        expected = np.full(len(angles), radius)
        sign = 0
        # Refine the centre and perspective ellipse, then sample again in a
        # narrower band. The fitted ellipse only guides the next search.
        for turn in range(3):
            band = max(3, round(radius * (.115 if turn else .22)))
            shifts = np.arange(-band, band+1)
            steps = expected[:, None, None] + shifts[None, :, None]
            positions = np.rint(center + steps * normal[:, None, :]).astype(int)
            xx, yy = positions[:, :, 0], positions[:, :, 1]
            if (xx.min() < 1 or yy.min() < 1 or xx.max() >= gray.shape[1]-1 or yy.max() >= gray.shape[0]-1):
                break
            gx, gy = dx[yy, xx], dy[yy, xx]
            radial = gx * normal[:, 0, None] + gy * normal[:, 1, None]
            strength = np.abs(radial)
            valid = (strength > 12) & (strength > .76 * np.hypot(gx, gy)) & (blocked[yy, xx] == 0)
            supported = valid.any(axis=1)
            if supported.mean() < .93 or not supported.reshape(24, -1).any(axis=1).all():
                break
            # Prefer a consistent foreground/background transition over engraving.
            score = strength * np.where(radial*sign >= 0, 1, .65)
            score /= 1 + (.36 if turn else .11) * np.abs(shifts)
            best = np.argmax(np.where(valid, score, -1), axis=1)
            points = positions[rays, best][supported].astype(np.int32)
            sign = np.sign(np.median(radial[rays, best][supported]))
            center, (minor, major), angle = cv2.fitEllipse(points)
            if not (.8 * major < minor <= major and minor > 1 and np.linalg.norm(origin-center) < .22 * radius):
                break
            theta = math.radians(angle)
            frame = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
            radii = np.array([minor, major]) / 2
            expected = 1 / np.linalg.norm(normal @ frame.T / radii, axis=1)
        else:
            coords = (points - center) @ frame.T / radii
            observed = points[np.abs(np.linalg.norm(coords, axis=1)-1) < .076]
            if len(observed) >= .81 * len(angles):
                result.append(observed.reshape(-1, 1, 2))
    return result


def _circle_boundaries(gray, blocked, region_seeds=()):
    # Separate texture strokes sometimes touch a coin rim in the raw Canny contour.
    # A Hough hypothesis only nominates a search area; require edges around the rim.
    smooth = cv2.medianBlur(gray, 5)
    h, w = gray.shape
    side = min(h, w)
    circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, 1.2, max(16, side * .07),
                               param1=75, param2=36, minRadius=max(4, int(side * .029)),
                               maxRadius=max(7, int(side * .19)))
    if circles is None:
        return [], _profile_rims(gray, blocked, region_seeds)
    edge = cv2.Canny(smooth, 24, 75)
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    angles = np.linspace(0, 2*np.pi, 72, endpoint=False)
    normal = np.c_[np.cos(angles), np.sin(angles)]
    output, nominations = [], []
    for x, y, radius in circles[0, :48]:
        band = max(2, round(radius * .09))
        if x-radius-band < 1 or y-radius-band < 1 or x+radius+band >= w-1 or y+radius+band >= h-1:
            continue
        if blocked[round(y), round(x)]:
            continue
        nominations.append((x, y, radius))
        shifts = np.arange(-band, band + 1)
        positions = np.rint([x, y] + (radius+shifts[None,:,None]) * normal[:,None,:]).astype(int)
        xx, yy = positions[:,:,0], positions[:,:,1]
        radial = dx[yy,xx] * normal[:,0,None] + dy[yy,xx] * normal[:,1,None]
        aligned = np.abs(radial) > .76 * np.maximum(1, np.hypot(dx[yy,xx], dy[yy,xx]))
        evidence = aligned & (edge[yy,xx] != 0)
        supported = evidence.any(axis=1)
        if supported.mean() < .93 or not supported.reshape(24,3).any(axis=1).all():
            continue
        chosen = np.argmax(np.where(evidence, np.abs(radial)/(1+.35*np.abs(shifts)), -1), axis=1)
        selected = positions[np.arange(len(angles)), chosen][supported]
        output.append(selected.astype(np.int32).reshape(-1,1,2))
    nominations.extend(region_seeds)
    return output, _profile_rims(gray, blocked, nominations)


def _chroma_rim(image, rect):
    """Recover a coloured outline without including the luminance shadow."""
    x, y, w, h = rect
    pad = max(6, round(.22 * max(w, h)))
    if x < pad or y < pad or x+w+pad > image.shape[1] or y+h+pad > image.shape[0]:
        return None
    crop = image[y-pad:y+h+pad, x-pad:x+w+pad]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    border = np.concatenate([edge.reshape(-1, 3) for edge in
                             (lab[:3], lab[-3:], lab[:, :3], lab[:, -3:])])
    base = np.median(border, axis=0)
    if np.percentile(np.linalg.norm(border[:, 1:]-base[1:], axis=1), 90) > 10:
        return None
    distance = np.linalg.norm(lab[:, :, 1:]-base[1:], axis=2).astype(np.uint8)
    threshold, mask = cv2.threshold(distance, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    if threshold < 10:
        mask = cv2.threshold(distance, 10, 255, cv2.THRESH_BINARY)[1]
    if not mask.any() or np.median(distance[mask > 0]) < 25:
        return None
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2],
                  key=cv2.contourArea, default=None)
    if contour is None:
        return None
    left, top, cw, ch = cv2.boundingRect(contour)
    if (min(left, top, mask.shape[1]-left-cw, mask.shape[0]-top-ch) < 2 or
            not .8*w <= cw <= 1.2*w or not .8*h <= ch <= 1.2*h or
            cv2.pointPolygonTest(contour, (pad+w/2, pad+h/2), False) < 0):
        return None
    # A painted inset surrounded by another material is not an outer rim.
    center = np.array([left+cw/2, top+ch/2])
    outer = np.rint(center + 1.06*(contour[:, 0]-center)).astype(int)
    if np.any(outer < 0) or np.any(outer >= [mask.shape[1], mask.shape[0]]):
        return None
    if np.mean(np.linalg.norm(lab[outer[:, 1], outer[:, 0]]-base, axis=1) < 25) < .45:
        return None
    return contour + np.array([x-pad, y-pad], np.int32)


def _observed_diameter(points, center, major, shadow=None):
    """Choose opposite, actually observed pixels on a near-major diameter."""
    if len(points) < 8:
        return None
    step = math.ceil(len(points) / 192)
    points = points[::step]
    delta = points - center
    drift = np.linalg.norm(delta[:, None] + delta[None, :], axis=2)
    span_error = np.abs(np.linalg.norm(delta[:, None] - delta[None, :], axis=2) - major)
    cost = drift + 1.5 * span_error
    if shadow is not None:
        dark = shadow[::step]
        cost += .12 * major * (dark[:, None] | dark[None, :])
    cost[(drift > .05 * major) | (span_error > .06 * major)] = np.inf
    if not np.isfinite(cost).any():
        return None
    return points[list(np.unravel_index(cost.argmin(), cost.shape))]


def _shadow_free_rim(image, polygon):
    """Retest an elongated silhouette for a disk merged with a cast shadow.

    A more circular fit alone is insufficient. Require a complete second
    boundary with similar minor axis and a surround resembling the backdrop.
    """
    if len(polygon) < 5:
        return None
    center, (minor, major), _ = cv2.fitEllipse(polygon.astype(np.float32))
    if minor > .955 * major or minor < 26:
        return None
    x, y, w, h = cv2.boundingRect(polygon.astype(np.int32))
    pad = max(4, int(.12 * major))
    if min(x, y, image.shape[1]-x-w, image.shape[0]-y-h) < pad:
        return None
    offset = np.array([x-pad, y-pad])
    crop = image[y-pad:y+h+pad, x-pad:x+w+pad].astype(np.float32)
    border = np.concatenate([edge.reshape(-1, 3) for edge in
                             (crop[:3], crop[-3:], crop[:, :3], crop[:, -3:])])
    base = np.median(border, axis=0)
    if np.percentile(np.linalg.norm(border-base, axis=1), 70) > 35:
        return None
    delta = np.linalg.norm(crop-base, axis=2) / math.sqrt(3)
    center = center - offset
    cx, cy = np.rint(center).astype(int)
    radius = int(minor * .30)
    core = crop[cy-radius:cy+radius, cx-radius:cx+radius]
    inner = np.percentile(delta[cy-radius:cy+radius, cx-radius:cx+radius], 68)
    if inner < 42 or np.median(np.ptp(core, axis=2)) > 75:
        return None
    for fraction in (.42, .61):
        mask = (delta >= inner * fraction).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2],
                      key=cv2.contourArea, default=None)
        if contour is None or len(contour) < 20:
            continue
        origin, (d1, d2), angle = cv2.fitEllipse(contour)
        if not (.88*minor <= d1 <= 1.04*minor and .71*major <= d2 <= .958*major and
                d1 >= .92*d2 and np.linalg.norm(origin-center) <= .105*major and
                d1/d2 >= minor/major + .035 and .93 < cv2.contourArea(contour)*4/(np.pi*d1*d2) < 1.07):
            continue
        theta = math.radians(angle)
        frame = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
        points = contour[:, 0]
        coords = 2 * (points-origin) @ frame.T / [d1, d2]
        error = np.abs(np.linalg.norm(coords, axis=1)-1)
        if np.percentile(error, 90) > .063:
            continue
        good = error < .045
        angles = np.arctan2(coords[good, 1], coords[good, 0])
        if not np.histogram(angles, bins=24, range=(-np.pi, np.pi))[0].all():
            continue
        exterior = np.rint(origin + (points-origin)*1.075).astype(int)
        if np.any(exterior < 0) or np.any(exterior >= [crop.shape[1], crop.shape[0]]):
            continue
        # A continuous dark band outside this contour suggests an inner
        # engraving, including on an oblique coin. Retain the original rim.
        if np.median(delta[exterior[:, 1], exterior[:, 0]]) > .45*inner:
            continue
        line = _observed_diameter(points[good], origin, d2)
        if line is not None:
            poly = cv2.approxPolyDP(contour, max(.8, d1*.007), True).reshape(-1, 2)
            return poly + offset, line + offset
    return None


def _adjacent_rims(image, blocked):
    """Find coloured rims touching fruit. Never use the occlusion boundary as an endpoint."""
    if not blocked.any():
        return []
    h, w = blocked.shape
    side = min(h, w)
    # Chroma separates an object's silhouette from its cast shadow without assuming a hue.
    chroma = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 1:].astype(np.float32)
    sample = chroma[::6, ::6][blocked[::6, ::6] == 0]
    if len(sample) < 80:
        return []
    offset = chroma - np.median(sample, axis=0)
    distance = cv2.magnitude(offset[:, :, 0], offset[:, :, 1])
    distance[blocked != 0] = 0
    threshold, _ = cv2.threshold(distance.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (distance >= max(25, threshold)).astype(np.uint8)
    clearance = cv2.distanceTransform(1 - blocked, cv2.DIST_L2, 5)
    result = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[-2]:
        x, y, bw, bh = cv2.boundingRect(contour)
        size = max(bw, bh)
        if (len(contour) < 36 or min(bw, bh) < max(.057 * side, .72 * size) or size > .55 * side
                or min(x, y, w-x-bw, h-y-bh) < .12 * size or blocked[y:y+bh, x:x+bw].mean() > .14):
            continue
        # Leave a margin at the fruit mask for segmentation and antialiasing error.
        vertices = contour[:, 0]
        clear = clearance[vertices[:, 1], vertices[:, 0]] > max(3, .07 * size)
        if not .68 <= clear.mean() <= .98:
            continue
        arc = vertices[clear]
        center, (minor, major), angle = cv2.fitEllipse(arc)
        if not (.74 * major <= minor <= major and minor > 1 and
                .84 < cv2.contourArea(contour) * 4 / (np.pi * minor * major) < 1.05):
            continue
        theta = math.radians(angle)
        frame = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
        coords = 2 * (arc - center) @ frame.T / [minor, major]
        error = np.abs(np.linalg.norm(coords, axis=1) - 1)
        if np.percentile(error, 90) > .05:
            continue
        exterior = np.rint(center + 1.10 * (arc - center)).astype(int)
        if np.any(exterior < 0) or np.any(exterior >= [w, h]):
            continue
        xx, yy = exterior.T
        if np.mean(distance[yy, xx] < 18) < .75:
            continue
        # An inset or a logo has another material around it. At least part
        # of the candidate must border the same surface as the wider scene.
        local = image[yy, xx].astype(np.float32)
        pad = size // 2
        nearby = image[max(0, y-pad):y+bh+pad:4, max(0, x-pad):x+bw+pad:4]
        base = np.median(nearby, axis=(0, 1))
        if np.mean(np.linalg.norm(local - base, axis=1) < 38) < .40:
            continue
        # Pick a near-major diameter from opposite *observed* points. Prefer
        # ends against the same background to avoid a raised lip's side wall.
        indices = np.flatnonzero(error < .04)
        if len(indices) < 8:
            continue
        points = arc[indices]
        background = image[yy[indices], xx[indices]].mean(axis=1)
        shadow = np.abs(background - np.median(background)) > 30
        ends = _observed_diameter(points, center, major, shadow)
        if ends is None:
            continue
        line = np.rint(np.linspace(*ends, int(major) + 2)).astype(int)
        if blocked[line[:, 1], line[:, 0]].any():
            continue
        # Smooth JPEG speckles at the fruit contact for display only. The
        # measurement above always uses the original, unfiltered edge pixels.
        smooth = vertices.astype(np.float32)
        smooth[~clear] = np.mean([np.roll(vertices, n, axis=0)[~clear] for n in range(-3, 4)], axis=0)
        poly = np.rint(cv2.approxPolyDP(smooth, max(1, minor * .014), True)).astype(int).reshape(-1, 2)
        result.append((math.dist(*ends) * 1.2, "近圆物可见外沿", poly, ends,
                       "核对可见外径的两端", _visible_outline("round_object", "diameter")))
    return result


def _round_faces(image, gray, edges, blocked, region_seeds=()):
    """Measure the major diameter of a supported closed outline in image pixels."""
    h, w = edges.shape
    side = min(h, w)
    rims = []
    contours = list(cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[-2])
    boundary, profiles = _circle_boundaries(gray, blocked, region_seeds)
    contours.extend(boundary)
    # Bridge tiny holes in textured rims. Only retain points observed in the
    # actual image; the closure itself cannot supply missing arcs or endpoints.
    strong = cv2.Canny(gray, 35, 115)
    closed = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    repaired = []
    for c in cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[-2]:
        if len(c) < 30:
            continue
        observed = strong[c[:, 0, 1], c[:, 0, 0]] != 0
        if observed.mean() >= .85:
            repaired.append(c[observed])
    colour, seeds = [], set()
    for c in contours + repaired:
        rect = cv2.boundingRect(c)
        x, y, bw, bh = rect
        if (rect in seeds or len(c) < 30 or min(bw, bh) < max(.057*side, .60*max(bw, bh))
                or max(bw, bh) > .55*side or blocked[y:y+bh, x:x+bw].mean() > .14):
            continue
        seeds.add(rect)
        rim = _chroma_rim(image, rect)
        if rim is not None:
            colour.append(rim)
        if len(seeds) >= 48:
            break
    validated = []
    phase = np.arange(32) * (2 * np.pi / 32)
    for index, contour in enumerate(colour + contours + repaired + profiles):
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (.057 * side < min(bw, bh) and max(bw, bh) < .55 * side and len(contour) >= 30):
            continue
        if blocked[y:y+bh, x:x+bw].mean() > .14:
            continue
        center, (d1, d2), angle = cv2.fitEllipse(contour)
        if min(d1, d2) < .72 * max(d1, d2) or min(d1, d2) < 1:
            continue
        ellipse_area = np.pi * d1 * d2 / 4
        if not .93 < cv2.contourArea(contour) / ellipse_area < 1.06:
            continue
        theta = math.radians(angle)
        frame = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
        radii = np.array([d1, d2]) / 2
        # Reject open arcs, partial disks and irregular objects that merely fit a bounding ellipse.
        coords = (contour.reshape(-1, 2) - center) @ frame.T / radii
        radius_error = np.abs(np.linalg.norm(coords, axis=1) - 1)
        if np.percentile(radius_error, 90) > .055:
            continue
        sectors = np.histogram(np.arctan2(coords[:, 1], coords[:, 0]), bins=24,
                               range=(-np.pi, np.pi))[0]
        if sectors.min() == 0:
            continue
        offsets = (np.c_[np.cos(phase), np.sin(phase)] * radii) @ frame
        inside = np.rint(center + .91 * offsets).astype(int)
        outside = np.rint(center + 1.10 * offsets).astype(int)
        if (outside[:, 0].min() < 0 or outside[:, 0].max() >= w or
                outside[:, 1].min() < 0 or outside[:, 1].max() >= h):
            continue
        inner = image[inside[:,1], inside[:,0]].astype(float)
        # For saturated surfaces rely on the chroma/closed-outline paths.
        # A coarse gradient alone can turn printed badges into round objects.
        if index >= len(colour) + len(contours) + len(repaired) and np.median(np.ptp(inner, axis=1)) > 75:
            continue
        delta = inner - image[outside[:,1], outside[:,0]]
        if np.mean(np.linalg.norm(delta, axis=1) > 20) < .75:
            continue
        # Prefer a closed chromatic silhouette to its shadow. A bridged
        # candidate is a fallback only, never a replacement for a complete rim.
        box = _bounds(contour.reshape(-1, 2))
        fallback = index >= len(colour) + len(contours)
        if any((chromatic or fallback) and _overlap(box, other) > .60
               for other, chromatic in validated):
            continue
        validated.append((box, index < len(colour)))
        axis = int(np.argmax(radii))
        # Snap diameter ends to the observed boundary, independently of the polygon simplification.
        ends = np.array([center - frame[axis]*radii[axis], center + frame[axis]*radii[axis]])
        vertices = contour.reshape(-1, 2)
        ends = np.array([vertices[np.argmin(np.linalg.norm(vertices - end, axis=1))] for end in ends])
        poly = cv2.approxPolyDP(contour, max(.8, min(d1, d2) * .007), True).reshape(-1, 2)
        rims.append((np.array(center), max(d1,d2), vertices[radius_error < .055], poly, ends))
    results = []
    for center, major, points, poly, ends in rims:
        # Two touching disks may share a gradient. Do not use that junction
        # for either diameter, even when it lies along the fitted major axis.
        for other, width, *_ in rims:
            if .42 * (major+width) < np.linalg.norm(other-center) < .60 * (major+width):
                points = points[np.linalg.norm(points-other, axis=1) > .63 * width]
        if not all(np.any(np.all(points == end, axis=1)) for end in ends):
            ends = _observed_diameter(points, center, major)
            if ends is None:
                continue
        results.append((major*1.2, "近圆物（疑似硬币或盖面）", poly, ends,
                        "标出的外沿直径，请核对实物", _visible_outline("round_object", "diameter")))
    return results


def _key_groups(rectangles):
    """Find compact rectangles with similar faces, local pitch, and two grid axes."""
    keys = [rect for rect in rectangles if rect[3] < 1.45]
    centers = [rect[1].mean(axis=0) for rect in keys]
    neighbors = [set() for _ in keys]
    axes_seen = [set() for _ in keys]
    for i, (area, polygon, _, _) in enumerate(keys):
        edge_vectors = np.roll(polygon, -1, axis=0) - polygon
        axis = edge_vectors[0] / np.linalg.norm(edge_vectors[0])
        normal = np.array([-axis[1], axis[0]])
        for j, rect in enumerate(keys):
            if i == j or not .67 <= rect[0] / area <= 1.5:
                continue
            displacement = (centers[j] - centers[i]) / math.sqrt(area)
            a, b = abs(displacement @ axis), abs(displacement @ normal)
            if not (.73 < max(a, b) < 1.68 and min(a, b) < .62):
                continue
            axes_seen[i].add(int(a > b))
            neighbors[i].add(j)
            neighbors[j].add(i)
    seen = set()
    groups = []
    for start in range(len(keys)):
        if start in seen:
            continue
        members, pending = set(), [start]
        while pending:
            current = pending.pop()
            if current not in members:
                members.add(current)
                pending.extend(neighbors[current] - members)
        seen.update(members)
        # A row of buttons alone provides no evidence of a key matrix.
        if len(members) >= 4 and sum(len(axes_seen[i]) == 2 for i in members) >= 2:
            groups.append([keys[i] for i in sorted(members)])
    return groups


def _frame_around_keys(group, edge_image, edge_distance):
    """Return a closed, image-supported frame, without extrapolating past a crop."""
    h, w = edge_image.shape
    faces = np.concatenate([rect[1] for rect in group])
    extent_area = cv2.contourArea(cv2.convexHull(faces))
    median_size = math.sqrt(float(np.median([rect[0] for rect in group])))
    candidates = []
    for contour in cv2.findContours(edge_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]:
        area = cv2.contourArea(contour)
        if not extent_area * 1.10 < area < extent_area * 2.4:
            continue
        polygon = cv2.approxPolyDP(contour, .022 * cv2.arcLength(contour, True), True).reshape(-1, 2)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue
        left, top, right, bottom = _bounds(polygon)
        if min(left, top, w-1-right, h-1-bottom) < max(3, median_size * .08):
            continue
        _, (width, height), _ = cv2.minAreaRect(polygon)
        if min(width, height) < 1 or area / (width * height) < .83:
            continue
        if not (1.18 < max(width, height) / min(width, height) < 5.5):
            continue
        # Gaps separate the key faces from a different, enclosing boundary.
        if min(cv2.pointPolygonTest(polygon, (float(x), float(y)), True)
               for x, y in faces) < max(2, median_size * .045):
            continue
        if _edges_supported(polygon, edge_distance):
            candidates.append((area, polygon))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _tray_side_hits(lines, fruit_bounds, front, canvas):
    left_x, top, right_x, bottom = fruit_bounds
    x1, x2, slope, intercept = front
    width, height = canvas
    span = bottom - top
    left, right = [], []
    for start_x, start_y, end_x, end_y in lines:
        if end_y < start_y:
            start_x, start_y, end_x, end_y = end_x, end_y, start_x, start_y
        rise = end_y - start_y
        if (rise < max(30, .075 * span) or abs(end_x - start_x) > .65 * rise
                or end_y < top + .35 * span):
            continue
        drift = (end_x - start_x) / rise
        x = (start_x - drift * start_y + drift * intercept) / (1 - drift * slope)
        y = slope * x + intercept
        gap = y - end_y
        on_left = x < (left_x + right_x) / 2
        end_offset = abs(x - (x1 if on_left else x2))
        if (3 <= x < width - 3 and 3 <= y < height - 3 and -.03 * span <= gap <= .61 * span
                and end_offset <= .14 * width):
            (left if on_left else right).append((rise - .65 * max(gap, 0) - 1.1 * end_offset, x, y))
    if not left or not right:
        return None
    return max(left), max(right)


def _aligned_edge(edges, gradients, cols, rows, slope):
    """Look for a continuous edge parallel to the proposed span, including near both ends."""
    radius = max(2, round(.004 * min(edges.shape)))
    scan = np.clip(rows[:, None] + np.arange(-radius, radius + 1), 0, len(edges) - 1)
    ix = (scan, cols[:, None])
    gx, gy = (g[ix] for g in gradients)
    # Random nearby edges (e.g. wood grain) do not support an extrapolated rim.
    parallel = np.abs(gx + slope * gy) <= .55 * np.abs(gy - slope * gx)
    hits = np.any((edges[ix] != 0) & parallel, axis=1)
    end = len(hits) // 5
    return hits.mean() >= .60 and min(hits[:end].mean(), hits[-end:].mean()) >= .35


def _tray_front(gray, blocked):
    """Fit an exposed rim and extend it only to individually observed tray sides."""
    points = cv2.findNonZero(blocked)
    if points is None:
        return None
    x0, y0, fruit_width, fruit_height = cv2.boundingRect(points)
    height, width = gray.shape
    if fruit_width < .38 * width or fruit_height < .18 * height:
        return None
    cx, bottom = x0 + fruit_width / 2, y0 + fruit_height
    edges = cv2.Canny(gray, 20, 65, L2gradient=True)
    fronts = cv2.HoughLinesP(edges, 1, np.pi / 360, 42,
                             minLineLength=round(.45 * fruit_width), maxLineGap=round(.045 * width))
    sides = cv2.createLineSegmentDetector().detect(gray)[0]
    if fronts is None or sides is None:
        return None
    sides = sides.reshape(-1, 4)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    gradients = None
    best = None
    for x1, y1, x2, y2 in fronts.reshape(-1, 4):
        if x2 < x1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dx = x2 - x1
        if dx < .58 * fruit_width or abs(y2 - y1) > .24 * dx:
            continue
        slope = (y2 - y1) / dx
        intercept = y1 - slope * x1
        y = slope * cx + intercept
        if not bottom - .045 * fruit_height <= y <= bottom + .23 * fruit_height:
            continue
        hits = _tray_side_hits(sides, (x0, y0, x0 + fruit_width, bottom),
                              (x1, x2, slope, intercept), (width, height))
        if hits is None:
            continue
        left, right = hits
        end_span = right[1] - left[1]
        if (not .63 * fruit_width <= end_span <= 1.44 * fruit_width
                or left[1] > x1 + .035 * width or right[1] < x2 - .035 * width):
            continue
        samples = np.rint(np.linspace(left[1:], right[1:], 160)).astype(int)
        cols, rows = samples.T
        if np.mean(blocked[rows, cols] != 0) > .025 or any(blocked[rows[[0, -1]], cols[[0, -1]]]):
            continue
        coverage = np.mean(distance[rows, cols] <= max(3, .012 * width))
        # A serving tray should also have exposed, pale material just inside its front rim.
        strip_rows = np.maximum(0, rows - max(5, round(.018 * width)))
        clear = blocked[strip_rows, cols] == 0
        if coverage < .80 or clear.sum() < 60 or np.median(gray[strip_rows[clear], cols[clear]]) < 120:
            continue
        if gradients is None:
            gradients = (cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        if not _aligned_edge(edges, gradients, cols, rows, slope):
            continue
        score = coverage * dx / fruit_width + .0005 * (left[0] + right[0])
        if best is None or score > best[0]:
            best = score, np.asarray((left[1:], right[1:]))
    return best


def tray_reference(image, fruits):
    """Offer a geometrically supported tray edge in the original image coordinates."""
    if len(fruits) < 2:
        return None
    h, w = image.shape[:2]
    ratio = min(1.0, 1100 / min(h, w), 1650 / max(h, w))
    small = cv2.resize(image, (round(ratio * w), round(ratio * h)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    scale = np.asarray([sw / w, sh / h])
    mask = _fruit_mask(small.shape, fruits, scale)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    candidates = []
    for quarter in range(4):
        found = _tray_front(np.ascontiguousarray(np.rot90(gray, quarter)),
                            np.ascontiguousarray(np.rot90(mask, quarter)))
        if found is not None:
            candidates.append((found[0], quarter, found[1]))
    if not candidates:
        return None
    score, quarter, edge = max(candidates, key=lambda item: item[0])
    if any(quarter != other[1] and score - other[0] < .15 for other in candidates):
        return None
    if quarter == 1:
        edge = np.column_stack((sw - 1 - edge[:, 1], edge[:, 0]))
    elif quarter == 2:
        edge = np.array([sw - 1, sh - 1]) - edge
    elif quarter == 3:
        edge = np.column_stack((edge[:, 1], sh - 1 - edge[:, 0]))
    axis = edge[1] - edge[0]
    offset = 5 * np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
    polygon = np.rint(np.vstack((edge + offset, (edge - offset)[::-1])) / scale).astype(int)
    if np.any(polygon < 0) or np.any(polygon >= (w, h)):
        return None
    return {"id": "tray-rim", "label": "托盘边候选", "axis_label": "核对托盘边的两端",
            "polygon": polygon.tolist(), "measurement_line": np.rint(edge / scale).astype(int).tolist(),
            "object_box": _bounds(polygon).tolist(), **_visible_outline("tray", "tray_rim")}


def propose_references(image, fruit_instances, object_detections=(), *, search_region=None):
    """Rank up to eight size-unknown candidates, optionally within a pixel region."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3:
        return []
    height, width = image.shape[:2]
    if min(height, width) < 40 or image.shape[2] != 3:
        return []
    ratio = min(1.0, 960 / max(height, width))
    if min(height, width) * ratio < 16:
        return []
    small = cv2.resize(image, (round(width * ratio), round(height * ratio)),
                       interpolation=cv2.INTER_AREA) if ratio < 1 else image
    h, w = small.shape[:2]
    resize = np.array([w / width, h / height])
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 25, 80)
    edge_distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    blocked = _fruit_mask(small.shape, fruit_instances, resize)
    side = min(h, w)
    mser = cv2.MSER_create(6, max(45, int(side**2 * .00035)),
                           max(90, int(w * h * .48)), .35, .35)
    regions, _ = mser.detectRegions(gray)
    rods, rectangles, rim_seeds = [], [], []
    for points in regions:
        x, y, bw, bh = cv2.boundingRect(points)
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            continue
        if max(bw, bh) < side * .05:
            continue
        if blocked[points[:, 1], points[:, 0]].mean() > .12:
            continue
        hull = cv2.convexHull(points).reshape(-1, 2)
        center, (a, b), angle = cv2.minAreaRect(hull)
        length, thickness = max(a, b), min(a, b)
        if thickness < max(4, side * .012) or len(points) < length * thickness * .56:
            continue
        quality = length / thickness
        # An oblique disk can yield a Hough circle on just one end of its
        # ellipse. A dense MSER region supplies a second centre to probe.
        # It never supplies the outline: radial gradients and all normal
        # checks on the observed rim are still required in _round_faces.
        if (len(rim_seeds) < 16 and .057 * side < thickness <= length < .38 * side
                and quality < 1.33 and len(hull) >= 8
                and .70 <= len(points) / (length * thickness) <= .88
                and len(points) >= .95 * cv2.contourArea(hull)
                and not blocked[y:y+bh, x:x+bw].any()
                and not any(math.dist(center, seed[:2]) < .2 * length for seed in rim_seeds)):
            rim_seeds.append((*center, (length + thickness) / 4))
        if length >= side * .13 and 3.6 <= quality <= 36 and side * .018 <= thickness < side * .11:
            angle = math.radians(angle + (90 if b > a else 0))
            axis = np.array([math.cos(angle), math.sin(angle)])
            color = np.median(small[points[::4, 1], points[::4, 0]], axis=0)
            rods.append(dict(hull=hull, center=np.array(center), length=length, width=thickness,
                             axis=axis, normal=np.array([-axis[1], axis[0]]), color=color))
        elif thickness > side * .046 and quality < 3.5:
            poly = cv2.approxPolyDP(hull, .037 * cv2.arcLength(hull, True), True).reshape(-1, 2)
            if (len(poly) != 4 or cv2.contourArea(poly) < .80 * length * thickness or
                    not _edges_supported(poly, edge_distance)):
                continue
            rectangles.append((length * thickness, poly, _bounds(poly), quality))

    # Collapse nested extremal regions before pairing disjoint, collinear segments.
    distinct = []
    for rod in sorted(rods, key=lambda r: -r["length"] * r["width"]):
        if not any(_overlap(_bounds(rod["hull"]), _bounds(other["hull"])) > .55 for other in distinct):
            distinct.append(rod)
        if len(distinct) >= 32:
            break
    contours = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2]
    enclosing = [(c, cv2.contourArea(c)) for c in contours if cv2.contourArea(c)>side**2*.01]
    candidates = _round_faces(small, gray, edges, blocked, rim_seeds)
    for _, _, polygon, _, _, metadata in candidates:
        if _isolated_outline(polygon, small, enclosing):
            metadata.update(_whole_outline("round_object", "diameter"))
    # A partially obscured outline can be adjusted by the user but can never
    # silently qualify for the nominal dimensions of a complete standard item.
    for candidate in _adjacent_rims(small, blocked):
        # A shadow can close an otherwise occluded contour on the grayscale
        # pass. Keep the observed pigment boundary for that same rim.
        box = _bounds(candidate[2])
        candidates = [item for item in candidates if _overlap(box, _bounds(item[2])) <= .60]
        candidates.append(candidate)
    for i, rod in enumerate(distinct):
        partners = [r for r in distinct[i + 1:] if _parallel_parts(rod, r)]
        parts = [rod] + ([max(partners, key=lambda r: r["length"])] if partners else [])
        candidate = _rod_candidate(small, parts, blocked)
        if candidate:
            candidates.append(candidate)

    unique_rects = []
    for rect in sorted(rectangles, key=lambda r: -r[0]):
        if not any(_overlap(rect[2], other[2]) > .50 for other in unique_rects):
            unique_rects.append(rect)
        if len(unique_rects) >= 45:
            break
    key_faces = set()
    frame_boxes = []
    for group in _key_groups(unique_rects):
        area, polygon, _, _ = group[0]  # distinct rectangles are sorted by area
        key_faces.update(id(rect) for rect in group)
        top = min(range(4), key=lambda j: polygon[[j, (j + 1) % 4], 1].mean())
        line = polygon[[top, (top + 1) % 4]]
        frame = _frame_around_keys(group, edges, edge_distance)
        frame_is_keyboard = frame is not None and _rectangle_hint(
            _bounds(frame), object_detections, resize, small.shape) == "键盘"
        context = {"object_family": "keyboard", "measurement_scope": "part",
                   "part_kind": "keycap", "parent_outline_status": "bounded_candidate"
                   if frame_is_keyboard else "partial", "visible_part_count": len(group),
                   "part_polygons": [np.rint(rect[1] / resize).astype(int).tolist() for rect in group[:8]]}
        candidates.append((.48 * side + math.sqrt(area), "键盘区域（单个疑似键帽）",
                           polygon, line, "标出键帽的上边", context))
        if frame is not None:
            frame_boxes.append(_bounds(frame))
            sides = np.linalg.norm(np.roll(frame, -1, axis=0) - frame, axis=1)
            longest = int(np.argmax(sides))
            # A closed key bank can also be an inset in a larger keyboard or laptop.
            # Whole-device scale requires agreement with the independent object box.
            frame_meta = dict(context, part_kind="key_cluster_frame")
            label = "按键区可见边框（请核对实物边缘）"
            if frame_is_keyboard:
                frame_meta.update(measurement_scope="whole", part_kind="visible_edge")
                label = "疑似键盘外框（请核对整机）"
            candidates.append((.80 * sides[longest], label, frame,
                               frame[[longest, (longest + 1) % 4]], "标出的边框长边", frame_meta))

    families = {"手机": "phone", "书本": "book", "键盘": "keyboard",
                "遥控器": "remote", "笔记本电脑": "laptop"}
    for rect in unique_rects:
        if id(rect) in key_faces:
            continue
        area, polygon, box, aspect = rect
        if any(_overlap(box, frame_box) > .65 for frame_box in frame_boxes):
            continue
        lengths = np.linalg.norm(np.roll(polygon, -1, axis=0) - polygon, axis=1)
        long_side = int(np.argmax(lengths))
        line = polygon[[long_side, (long_side + 1) % 4]]
        label = _rectangle_hint(box, object_detections, resize, small.shape)
        if label == "键盘":
            # Without an enclosed repeated key matrix the box does not identify
            # which internal panel or other rectangular object supplied this edge.
            label = None
        if not label and (area < side**2 * .035 or aspect < 1.2):
            continue
        family = families.get(label, "rectangle")
        name = label + "轮廓候选" if label else "矩形物候选"
        scope = _whole_outline if _isolated_outline(polygon, small, enclosing) else _visible_outline
        candidates.append((lengths[long_side] * .9, name, polygon, line, "标出的可见边",
                           scope(family, "visible_edge")))

    result, seen = [], []
    search_bounds = search_region * np.tile(resize, 2) if search_region is not None else None
    for _, label, polygon, line, axis_label, meta in sorted(candidates, key=lambda c: -c[0]):
        bounds = _bounds(polygon)
        if search_bounds is not None and not _matches_region(bounds, search_bounds):
            continue
        # A measured key edge and its enclosing frame have different physical dimensions.
        if any(not (meta["part_kind"] == "keycap" and prev_kind != "keycap") and
               (_overlap(bounds, box) > .40 or
                (np.all(bounds[:2] >= box[:2] - 3) and np.all(bounds[2:] <= box[2:] + 3)))
               for box, prev_kind in seen):
            continue
        seen.append((bounds, meta["part_kind"]))
        native_polygon = np.rint(polygon / resize).astype(int)
        native_line = np.rint(line / resize).astype(int)
        if meta["part_kind"] == "full_axis":
            native_line = _refine_narrow_tip(image, native_line, native_polygon)
            native_polygon = cv2.convexHull(np.vstack((native_polygon,native_line)).astype(np.int32)).reshape(-1,2)
        elif meta["part_kind"] == "diameter":
            # Never relocate an endpoint onto a fruit or the junction of
            # touching disks after those areas were excluded above.
            x, y, right, bottom = bounds
            margin = max(3, round(.07 * max(right-x, bottom-y)))
            near_fruit = blocked[max(y-margin, 0):bottom+margin+1, max(x-margin, 0):right+margin+1]
            if not near_fruit.any():
                refined = _shadow_free_rim(image, native_polygon)
                if refined is not None:
                    poly, ends = refined
                    if all(_overlap(bounds, _bounds(other)) > .4 or
                           all(cv2.pointPolygonTest(other.astype(np.float32), tuple(pt), True) < -margin
                               for pt in ends * resize)
                           for _, _, other, _, _, info in candidates if info["part_kind"] == "diameter"):
                        native_polygon, native_line = poly, ends
        object_box = _bounds(native_polygon).astype(int).tolist()
        result.append(dict(id="ref-" + str(len(result) + 1), label=label, object_box=object_box,
                           polygon=native_polygon.tolist(), measurement_line=native_line.tolist(),
                           axis_label=axis_label, **meta))
        if len(result) >= 8:
            break
    return result


def _region_candidates(image, seed, fruit_instances, origin, end, tray=None):
    left, top = origin
    right, bottom = end
    crop = image[top:bottom, left:right]
    offset = np.tile(origin, 2)
    crop_fruits = []
    for fruit in fruit_instances or ():
        if not isinstance(fruit, dict):
            continue
        try:
            mask = np.asarray(fruit.get("mask", ()), dtype=float)
        except (TypeError, ValueError):
            mask = np.empty(0)
        if mask.ndim == 2 and mask.shape[1] == 2 and len(mask) >= 3 and np.isfinite(mask).all():
            crop_fruits.append({"mask": mask - origin})
            continue
        try:
            box = np.asarray(fruit.get("box", ()), dtype=float)
        except (TypeError, ValueError):
            continue
        if box.shape == (4,) and np.isfinite(box).all():
            crop_fruits.append({"box": box - offset})

    local_seed = seed - offset
    blocked = _fruit_mask(crop.shape, crop_fruits, np.ones(2))
    visible = np.zeros_like(blocked)
    matched = []
    proposals = propose_references(crop, crop_fruits, search_region=local_seed)
    if tray is not None:
        proposals.append(tray)
    for proposal in proposals:
        box = np.asarray(proposal["object_box"])
        if not _matches_region(box, local_seed):
            continue
        polygon = np.asarray(proposal["polygon"], np.int32)
        line = np.asarray(proposal["measurement_line"], np.int32)
        geometry = np.vstack((polygon, line))
        if (math.dist(*line) < 8 or np.any(geometry < 2) or
                np.any(geometry > end - origin - 3)):
            continue
        # Native-resolution occlusion guards against a fruit edge or a covered
        # segment surviving the proposer's resized, candidate-level checks.
        visible.fill(0)
        cv2.fillPoly(visible, [polygon], 1)
        if np.count_nonzero(visible & blocked) > .06 * np.count_nonzero(visible):
            continue
        visible.fill(0)
        cv2.line(visible, tuple(line[0]), tuple(line[1]), 1)
        if np.any(visible & blocked):
            continue
        matched.append(proposal)
    return matched


def recover_visible_span(jpeg, region, edge_line, fruits, label):
    """Snap an explicitly indicated edge to visible pixels, without inferring a whole object."""
    if not (isinstance(region, (list, tuple)) and len(region) == 4 and
            isinstance(edge_line, (list, tuple)) and len(edge_line) == 2 and
            all(isinstance(p, (list, tuple)) and len(p) == 2 for p in edge_line) and
            all(type(v) in (float, int) and 0 <= v <= 1 for v in (*region, *edge_line[0], *edge_line[1])) and
            isinstance(jpeg, bytes) and jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9")):
        return None
    gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    size = np.array(gray.shape[::-1])
    bounds = np.asarray(region).reshape(2, 2) * (size - 1)
    hint = np.asarray(edge_line) * (size - 1)
    length = math.dist(*hint)
    if (length < 28 or np.any(bounds[1] - bounds[0] < 4) or
            np.any(hint < bounds[0]) or np.any(hint > bounds[1])):
        return None

    # Include extra space so cropping cannot manufacture plausible endpoints.
    start = np.maximum(0, np.floor(hint.min(axis=0) - .2 * length).astype(int))
    end = np.minimum(size, np.ceil(hint.max(axis=0) + .2 * length).astype(int))
    patch = gray[start[1]:end[1], start[0]:end[0]]
    # Keep the sampling grid fixed when the model moves the crop by a few pixels.
    smooth = cv2.GaussianBlur(patch, (0, 0), 1.25)
    segments = cv2.createLineSegmentDetector(scale=1.).detect(smooth)[0]
    if segments is None:
        return None
    axis = (hint[1] - hint[0]) / length
    normal = np.array([-axis[1], axis[0]])
    tolerance = max(4., min(.075 * length, .05 * min(size)))
    lines = segments.reshape(-1, 2, 2) + start
    # A full-side hint can end at rounded, obscured corners. Only return the
    # observed straight portion, and only within the indicated object region.
    lines = lines[np.abs((lines[:, 1] - lines[:, 0]) @ axis) >= .65 * length]
    matches = []
    for line in lines:
        if (line[1] - line[0]) @ axis < 0:
            line = line[::-1]
        along = (line - hint) @ axis
        across = (line - hint) @ normal
        if (np.max(abs(across)) > tolerance or np.ptp(across) > .09 * length or
                np.max(abs(along)) > .22 * length or np.any(line < bounds[0] - 3) or
                np.any(line > bounds[1] + 3)):
            continue
        unit = (line[1] - line[0]) / math.dist(*line)
        error = np.mean(abs(across)) + .25 * np.mean(abs(along))
        matches.append((error, line, np.array([-unit[1], unit[0]])))
    if not matches:
        return None
    matches.sort(key=lambda m: m[0])
    cost, line, n = matches[0]
    if any(score <= cost + max(1.5, .15 * tolerance) and np.max(abs((other - line) @ n)) > 3
           for score, other, _ in matches[1:]):
        return None
    pad = max(3, min(.035 * length, .012 * min(size)))
    ribbon = np.rint(np.vstack((line + pad * n, (line - pad * n)[::-1]))).astype(np.int32)
    if np.any(ribbon < 1) or np.any(ribbon > size - 2):
        return None
    covered = _fruit_mask(gray.shape, fruits, np.ones(2))
    area = np.zeros_like(covered)
    cv2.fillConvexPoly(area, ribbon, 1)
    if np.any(area & covered):
        return None
    # No stitching through an obstruction or extrapolating to hidden corners.
    samples = np.linspace(*line, math.ceil(math.dist(*line)))
    coords = np.stack((samples - 2 * n, samples + 2 * n)).astype(np.float32)
    sides = cv2.remap(gray, coords, None, cv2.INTER_LINEAR).astype(float)
    contrast = sides[0] - sides[1]
    supported = contrast * np.sign(np.median(contrast)) >= 7
    if supported.mean() < .94 or min(chunk.mean() for chunk in np.array_split(supported, 12)) < .7:
        return None
    return {"label": label.strip()[:48] if isinstance(label, str) and label.strip() else "可见边缘",
            "object_box": _bounds(ribbon).tolist(), "polygon": ribbon.tolist(),
            "measurement_line": np.rint(line).astype(int).tolist(), "axis_label": "标出的可见边",
            "part_kind": "visible_edge", "measurement_scope": "part", "parent_outline_status": "partial"}


def recover_reference_region(jpeg: bytes, region: list, fruit_instances, label: str) -> dict | None:
    """Recover one locally supported reference near a normalized image region.

    The region locates the search only. All geometry and extent decisions come
    from the local proposer, and accepted coordinates refer to the full image.
    """
    if (not isinstance(region, (list, tuple)) or len(region) != 4 or
            any(type(value) not in (int, float) or not 0 <= value <= 1 for value in region)):
        return None
    if (not isinstance(jpeg, bytes) or not jpeg.startswith(b"\xff\xd8") or
            not jpeg.endswith(b"\xff\xd9")):
        return None
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None
    height, width = image.shape[:2]
    canvas = np.array([width, height])
    seed = np.asarray(region) * np.tile(canvas, 2)
    extent = seed[2:] - seed[:2]
    if min(extent) < 4 or max(extent) < 8:
        return None

    # Leave room for rounded shapes, isolation checks, and traced rod tips.
    padding = max(24, math.ceil(max(extent) * .80))
    origin = np.maximum(0, np.floor(seed[:2]).astype(int) - padding)
    end = np.minimum(canvas, np.ceil(seed[2:]).astype(int) + padding)
    tray = tray_reference(image, fruit_instances or ())
    if tray is not None:
        line = np.asarray(tray["measurement_line"])
        if (_matches_region(np.asarray(tray["object_box"]), seed)
                and np.all(line >= seed[:2]) and np.all(line <= seed[2:])):
            # Keep the full frame so a tight suggestion cannot change the tray geometry.
            origin, end = np.zeros(2, dtype=int), canvas
        else:
            tray = None
    matched = _region_candidates(image, seed, fruit_instances, origin, end, tray)
    if not matched and (np.any(origin > 0) or np.any(end < canvas)):
        # The size thresholds depend on canvas dimensions. If the crop misses,
        # try normal full-frame context with the same seed and the same checks.
        origin = np.zeros(2, dtype=int)
        matched = _region_candidates(image, seed, fruit_instances, origin, canvas)
    if len(matched) != 1:
        return None

    proposal = matched[0]
    proposal.pop("id", None)
    proposal["object_box"] = (np.asarray(proposal["object_box"]) + np.tile(origin, 2)).tolist()
    for field in ("polygon", "measurement_line"):
        proposal[field] = (np.asarray(proposal[field]) + origin).tolist()
    if "part_polygons" in proposal:
        proposal["part_polygons"] = [(np.asarray(part) + origin).tolist() for part in proposal["part_polygons"]]
    if isinstance(label, str) and label.strip():
        proposal["region_label"] = label.strip()[:64]
    return proposal
