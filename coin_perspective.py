"""Calibrate a single, round apple using a verified, coplanar coin.

K and the table orientation are inferred by MoGe. No known focal length is
assumed. The ellipse of a circle gives two possible orientations. Disambiguate
with the support plane only when the fit is consistent, otherwise use the
support plane itself. Never infer the coin's denomination or its size here.
"""
import math


def _project(points, inverse):
    import numpy as np
    directions = np.column_stack((points, np.ones(len(points)))) @ inverse.T
    return directions / np.linalg.norm(directions, axis=1)[:, None]


def _plane_axes(rays, normal):
    import cv2
    import numpy as np
    cosines = rays @ normal
    if cosines.min() < 0.35:
        raise ValueError("grazing view")
    plane = rays / cosines[:, None]
    plane -= plane.mean(axis=0)
    basis = np.linalg.svd(plane, full_matrices=False)[2][:2]
    axes = cv2.fitEllipse(np.float32(plane @ basis.T))[1]
    if min(axes) <= 0 or max(axes) > 1.35 * min(axes):
        raise ValueError("inconsistent coin projection")
    return sum(axes) / 2


def _pose(rim, k, prior):
    import cv2
    import numpy as np
    (x, y), (a, b), deg = cv2.fitEllipse(np.float32(rim))
    if not 0.65 * b <= a <= b or a < 22:
        raise ValueError("rim too oblique or small")
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    transform = np.array([[c, s, -c*x-s*y], [-s, c, s*x-c*y], [0, 0, 1.]])
    norm = np.column_stack((rim, np.ones(len(rim)))) @ transform.T
    error = np.abs(np.linalg.norm(norm[:, :2] / [a/2, b/2], axis=1) - 1)
    if np.median(error) > 0.055 or np.quantile(error, .9) > .13:
        raise ValueError("poor ellipse fit")
    matrix = transform @ k
    w, v = np.linalg.eigh(matrix.T @ np.diag([4/a**2, 4/b**2, -1]) @ matrix)
    if not w[0] < 0 < w[1] <= w[2]:
        raise ValueError("invalid cone")
    base = v[:, 0] * math.sqrt((w[1]-w[0])/(w[2]-w[0]))
    tilt = v[:, 2] * math.sqrt((w[2]-w[1])/(w[2]-w[0]))
    choices = [base + tilt, base - tilt]
    plane = max(choices, key=lambda q: abs(q @ prior))
    if abs(plane @ prior) < math.cos(math.radians(25)):
        return prior
    return plane * np.sign(plane @ prior)


def calibration(contour, rim, line, coin_mm, intrinsics, support_normal, pixels):
    """Return two dimensionless scale changes or None for incompatible geometry."""
    import cv2
    import numpy as np
    try:
        if not (len(contour) >= 8 and 8 <= len(rim) <= 160 and len(line) == 2
                and 10 <= coin_mm <= 50 and pixels > 0 and math.dist(*line) >= 30):
            return None
        k, prior = np.asarray(intrinsics, float), -np.asarray(support_normal, float)
        if (k.shape != (3, 3) or prior.shape != (3,) or not np.all(np.isfinite(k))
                or min(k[0, 0], k[1, 1]) <= 0 or not .99 < np.linalg.norm(prior) < 1.01
                or prior[2] < .50):
            return None
        inverse = np.linalg.inv(k)
        rim = np.asarray(rim, float)
        if not all(np.isfinite(points).all() for points in (rim, contour, line)):
            return None
        rays = _project(rim, inverse)
        plane = _pose(rim, k, prior)
        # MoGe previously used a single chord projected to the fitted plane.
        # Recalibrate it from the full observed rim on that same plane.
        ends = _project(line, inverse)
        if (ends @ prior).min() < .35:
            return None
        chord = ends / (ends @ prior)[:, None]
        depth_scale = np.linalg.norm(chord[1] - chord[0]) / _plane_axes(rays, prior)
        # Sphere silhouette rays form a cone of half-angle alpha. If the centre
        # lies t away along v, contact implies t*(n.v + sin(alpha)) = distance.
        directions = _project(contour, inverse)
        axis = np.linalg.svd(directions - directions.mean(axis=0), full_matrices=False)[2][-1]
        axis *= np.sign(axis[2])
        sine = math.sqrt(max(0, 1 - float((directions @ axis).mean())**2))
        if not .015 < sine < .45 or plane @ axis < .35:
            return None
        distance = coin_mm / _plane_axes(rays, plane)
        diameter = 2 * distance * sine / (plane @ axis + sine)
        flat = 2 * math.sqrt(pixels / math.pi) * coin_mm / math.dist(*line)
        shape_scale = diameter / flat
        if not (35 < diameter < 135 and .80 < depth_scale < 1.20 and .65 < shape_scale < 1.35):
            return None
        # Near overhead the pose inferred from a near-circular rim is poorly
        # constrained. Blend equally with the original silhouette there, then
        # progressively favour the cone as foreshortening approaches 45 degrees.
        weight = .5 + .5 * min(1., max(0., (1 - prior[2]) / (1 - math.sqrt(.5))))
        return dict(depth_scale=float(depth_scale), shape_scale=float(shape_scale ** weight),
                    cone_weight=round(float(weight), 4), diameter_mm=round(float(diameter), 2))
    except (ValueError, TypeError, np.linalg.LinAlgError, cv2.error, ArithmeticError):
        return None
