"""Local, read-only visual retrieval of product hints. No scale or verified identity.

Set FRUIT_REFERENCE_GALLERY to a local JSON manifest, for example
{"items":[{"id":"p1","label":"Product and variant","sku":"S1","images":["photos/front.jpg"]}]}.
Use authorized, tightly framed images of each product face. Image paths must be
relative to the manifest directory. Supply separate entries for similar variants.
"""
import json
import math
import os
from functools import lru_cache
from itertools import islice
from pathlib import Path, PureWindowsPath


METHOD = "SIFT + mutual Lowe ratio + RANSAC homography"
MAX_SIDE = 1024


def _result(status, candidates=None, reason=None):
    out = {"status": status, "method": METHOD, "candidates": candidates or [],
           "identity_confirmed": False, "provides_scale": False}
    if reason:
        out["reason"] = reason
    return out


def _local_manifest(config):
    raw = str(config)
    if "://" in raw or raw.startswith(("//", "\\\\")):
        raise ValueError("仅支持本机图库清单")
    path = Path(raw).expanduser().resolve(strict=True)
    if path.as_posix().startswith("//") or not path.is_file():
        raise ValueError("图库清单必须是本机文件")
    return path


def _image_path(folder, name):
    if not isinstance(name, str) or not name or "://" in name:
        raise ValueError("图库图片路径无效")
    relative = PureWindowsPath(name)
    if relative.anchor or ".." in relative.parts:
        raise ValueError("图库图片必须位于清单目录内")
    path = (folder / name).resolve(strict=True)
    path.relative_to(folder)
    if not path.is_file():
        raise ValueError("未找到图库图片")
    return path


def _features(source, polygon=None):
    import cv2
    import numpy as np

    if isinstance(source, (bytes, bytearray, memoryview)):
        if not source:
            raise ValueError("空图像")
        source = cv2.imdecode(np.frombuffer(source, np.uint8), cv2.IMREAD_GRAYSCALE)
    if not isinstance(source, np.ndarray) or source.dtype != np.uint8 or source.size == 0:
        raise ValueError("需要本机解码图像或图片字节")
    gray = source
    if source.ndim == 3 and source.shape[2] in (3, 4):
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY if source.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
    if gray.ndim != 2:
        raise ValueError("输入图像维数无效")
    mask = None
    if polygon is not None:
        poly = [[p["x"], p["y"]] if isinstance(p, dict) else p for p in polygon]
        points = np.asarray(poly, dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 512
                or not np.isfinite(points).all() or np.abs(points).max() > 1e7):
            raise ValueError("目标区域无效")
        points = np.rint(points).astype(np.int32)
        x, y, width, height = cv2.boundingRect(points)
        x0, y0 = max(0, x), max(0, y)
        gray = gray[y0:max(0, y+height), x0:max(0, x+width)]
        if not gray.size:
            raise ValueError("目标区域在图外")
        mask = np.zeros_like(gray)
        cv2.fillPoly(mask, [points - [x0, y0]], 255)
        gray = cv2.bitwise_and(gray, gray, mask=mask)
    if min(gray.shape) < 24:
        return None
    scale = min(1.0, MAX_SIDE / max(gray.shape))
    if scale < 1:
        size = (round(gray.shape[1]*scale), round(gray.shape[0]*scale))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        if mask is not None:
            mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    keys, desc = cv2.SIFT_create(nfeatures=1500).detectAndCompute(gray, mask)
    if desc is None:
        return None
    area = gray.size
    if mask is not None:
        area = cv2.countNonZero(mask)
        clearance = cv2.distanceTransform(np.pad(mask,1), cv2.DIST_L2, 3)[1:-1,1:-1]
        retained = [i for i,k in enumerate(keys)
                    if clearance[int(k.pt[1]),int(k.pt[0])] > max(3, k.size)]
        keys, desc = [keys[i] for i in retained], desc[retained]
    if len(keys) < 12:
        return None
    return (np.float32([k.pt for k in keys]), desc, area)


@lru_cache(maxsize=48)
def _template(path, mtime_ns, size):
    if size > 20 * 1024 * 1024:
        raise ValueError("图库单图超过 20 MiB")
    return _features(Path(path).read_bytes())


def _consistent_matches(qdesc, tdesc):
    import cv2

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    def ratio(left, right):
        matches = {}
        for neighbors in matcher.knnMatch(left, right, k=2):
            if len(neighbors) == 2:
                first, second = neighbors
                if first.distance < 0.75 * second.distance:
                    matches[first.queryIdx] = first
        return matches
    forward = ratio(qdesc, tdesc)
    back = ratio(tdesc, qdesc)
    return sorted((m for m in forward.values()
                   if m.trainIdx in back and back[m.trainIdx].trainIdx == m.queryIdx),
                  key=lambda m: m.distance)


def _evidence(query, template):
    import cv2
    import numpy as np

    qp, qd, qa = query
    tp, td, ta = template
    seen_q, seen_t, pairs = set(), set(), []
    for m in _consistent_matches(qd, td):
        q, t = qp[m.queryIdx], tp[m.trainIdx]
        qcell, tcell = tuple(np.rint(q/2)), tuple(np.rint(t/2))
        if qcell not in seen_q and tcell not in seen_t:
            pairs.append((q,t))
            seen_q.add(qcell)
            seen_t.add(tcell)
    if len(pairs) < 12:
        return None
    qpoints, tpoints = np.asarray(pairs, np.float32).transpose(1,0,2)
    transform, inliers = cv2.findHomography(tpoints, qpoints, cv2.RANSAC, 3.0)
    if transform is None or inliers is None or not np.isfinite(transform).all():
        return None
    keep = inliers.ravel().astype(bool)
    qin, tin = qpoints[keep], tpoints[keep]
    count = len(qin)
    if count < 12 or count / len(pairs) < 0.58:
        return None
    qhull = cv2.contourArea(cv2.convexHull(qin))
    thull = cv2.contourArea(cv2.convexHull(tin))
    if qhull < max(180, qa*0.04) or thull < max(180, ta*0.025):
        return None
    # Independent locations must fill a 2-D region, not just a line of letters.
    for pts in (qin, tin):
        eigenvalues = np.linalg.eigvalsh(np.cov(pts.T))
        if eigenvalues[0] < max(5.0, 0.012 * eigenvalues[1]):
            return None
    reproj = cv2.perspectiveTransform(tin.reshape(-1,1,2), transform).reshape(-1,2)
    error = float(np.median(np.linalg.norm(reproj-qin, axis=1)))
    if not math.isfinite(error) or error > 2:
        return None
    return {"inliers":count, "mutual_matches":len(pairs),
            "inlier_fraction":round(count/len(pairs),3),
            "query_inlier_hull_fraction":round(qhull/qa,4),
            "template_inlier_hull_fraction":round(thull/ta,4),
            "median_reprojection_px":round(error,2)}


def search(target_image, target_polygon=None, detail_images=(), gallery_path=None):
    """Images are decoded OpenCV BGR/gray arrays or encoded bytes. Polygon uses original pixels.

    Supplementary close-ups must be of the selected object. Candidate evidence
    describes only visible matched points, never inferred face bounds or true size.
    """
    config = gallery_path if gallery_path is not None else os.getenv("FRUIT_REFERENCE_GALLERY")
    if not config:
        return _result("unconfigured", reason="未配置本地授权图库")
    try:
        import cv2
        import numpy as np
    except ImportError:
        return _result("unavailable", reason="需要 OpenCV 和 NumPy")
    if not hasattr(cv2, "SIFT_create"):
        return _result("unavailable", reason="当前 OpenCV 缺少 SIFT")
    try:
        manifest = _local_manifest(config)
        if manifest.stat().st_size > 1024 * 1024:
            raise ValueError("图库清单超过 1 MiB")
        items = json.loads(manifest.read_text(encoding="utf-8-sig"))["items"]
        if not isinstance(items, list) or len(items) > 80:
            raise ValueError("图库 items 应为不超过 80 条的列表")
        queries = [("target", _features(target_image, target_polygon))] if target_image is not None else []
        queries.extend(("detail_"+str(i+1), _features(pic))
                       for i,pic in enumerate(islice(detail_images or (), 3)))
        if not any(feature is not None for _, feature in queries):
            return _result("no_match", reason="目标和特写中没有足够的可见纹理")
        best = {}
        for item in items:
            ident, label, images = item["id"], item["label"], item["images"]
            if not isinstance(ident,str) or not ident or not isinstance(label,str) or not label:
                raise ValueError("图库条目需要 id 与 label")
            if not isinstance(images,list) or not 1 <= len(images) <= 8:
                raise ValueError("每个条目需要 1 至 8 张授权图片")
            for name in images:
                path = _image_path(manifest.parent,name)
                stat = path.stat()
                template = _template(str(path), stat.st_mtime_ns, stat.st_size)
                if template is None:
                    continue
                for view,q in queries:
                    evidence = _evidence(q, template) if q is not None else None
                    if evidence is None:
                        continue
                    rank = (evidence["inliers"], evidence["inlier_fraction"],
                            evidence["template_inlier_hull_fraction"], -evidence["median_reprojection_px"])
                    if ident not in best or rank > best[ident][0]:
                        evidence["query_view"] = view
                        best[ident] = rank, {"id":ident, "label":label, "sku":str(item.get("sku") or ""),
                                             "status":"visual_hint", "method":METHOD, "evidence":evidence}
        rows = [entry for _,entry in sorted(best.values(),key=lambda pair:pair[0],reverse=True)[:5]]
        return _result("visual_hint", rows) if rows else _result("no_match", reason="有效匹配点或可见覆盖不足")
    except (OSError, ValueError, KeyError, TypeError, cv2.error, np.linalg.LinAlgError):
        return _result("unavailable", reason="请核对本地图库、图片文件和目标区域")
