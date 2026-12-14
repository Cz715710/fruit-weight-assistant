"""Validate a single solid triangle mesh and compare mesh volumes with independent fruit measurements."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path


UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
FIELDS = ("fruit_id", "batch_id", "method", "mesh_path", "unit", "source_kind", "mesh_source_id",
          "truth_source_id", "truth_method", "truth_ml")


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def _edges(poly):
    return [sub(poly[(i + 1) % len(poly)], p) for i, p in enumerate(poly)]


def _intersect(a, b, eps):
    # Separating axes for convex triangles/polygons, including axes within coplanar faces.
    ea, eb = _edges(a), _edges(b)
    na, nb = cross(ea[0], ea[1]), cross(eb[0], eb[1])
    axes = itertools.chain((na, nb), (cross(x, y) for x in ea for y in eb),
                           (cross(na, e) for e in ea), (cross(nb, e) for e in eb))
    for axis in axes:
        norm = math.hypot(*axis)
        if not norm:
            continue
        axis = tuple(v / norm for v in axis)
        ap, bp = [dot(axis, p) for p in a], [dot(axis, p) for p in b]
        if max(ap) < min(bp) - eps or max(bp) < min(ap) - eps:
            return False
    return True


def _overlap(points, face_a, face_b, eps):
    shared = set(face_a) & set(face_b)
    if len(shared) == 2:
        # Adjacent non-coplanar triangles can only meet at their common edge.
        origin, end = [points[i] for i in shared]
        edge = sub(end, origin)
        tip_a = points[next(i for i in face_a if i not in shared)]
        tip_b = points[next(i for i in face_b if i not in shared)]
        ca, cb = cross(edge, sub(tip_a, origin)), cross(edge, sub(tip_b, origin))
        return abs(dot(ca, sub(tip_b, origin))) <= eps * math.hypot(*ca) and dot(ca, cb) > 0
    a, b = [points[i] for i in face_a], [points[i] for i in face_b]
    if shared:
        # Remove the shared vertex from one triangle. The remaining quadrilateral still detects
        # any crossing away from a scale-relative tolerance around that vertex.
        i = face_a.index(next(iter(shared)))
        o, left, right = a[i], a[(i + 1) % 3], a[(i + 2) % 3]
        near = lambda p: tuple(x + (y - x) * 1e-6 for x, y in zip(o, p))
        a = [near(left), left, right, near(right)]
    return _intersect(a, b, eps)


def _check_intersections(points, faces, eps):
    bounds = []
    for i, face in enumerate(faces):
        by_axis = list(zip(*(points[k] for k in face)))
        bounds.append(([min(axis) for axis in by_axis], [max(axis) for axis in by_axis], i))
    active = []
    for low, high, i in sorted(bounds, key=lambda item: item[0][0]):
        active = [item for item in active if item[1][0] >= low[0] - eps]
        for prev_low, prev_high, j in active:
            if any(prev_high[k] < low[k] - eps or high[k] < prev_low[k] - eps for k in (1, 2)):
                continue
            if _overlap(points, faces[i], faces[j], eps):
                raise ValueError("网格有相交或重叠的三角面 {}、{}".format(j, i))
        active.append((low, high, i))


def mesh_volume(vertices, faces, unit="mm"):
    if unit not in UNIT_TO_MM or len(vertices) < 4 or len(faces) < 4:
        raise ValueError("需要有效坐标单位及至少四个顶点、四个三角面")
    points = []
    for v in vertices:
        if not isinstance(v, (tuple, list)) or len(v) != 3:
            raise ValueError("每个顶点需要三个坐标")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in v):
            raise ValueError("顶点坐标须为有限数")
        points.append(tuple(float(x) * UNIT_TO_MM[unit] for x in v))
    if len(set(points)) != len(points):
        raise ValueError("存在重复顶点，请先核对并焊接网格")
    origin = points[0]
    points = [sub(p, origin) for p in points]
    extent = max(max(axis) - min(axis) for axis in zip(*points))
    if not math.isfinite(extent) or not extent:
        raise ValueError("网格空间范围无效")
    edges, around_vertex, seen_faces = defaultdict(list), defaultdict(set), set()
    terms = []
    for i, face in enumerate(faces):
        if not isinstance(face, (list, tuple)) or len(face) != 3:
            raise ValueError("需要三角形面索引")
        if any(type(k) is not int or k < 0 or k >= len(points) for k in face):
            raise ValueError("三角面索引越界或无效")
        key = tuple(sorted(face))
        if len(set(face)) != 3 or key in seen_faces:
            raise ValueError("存在退化或重复三角面")
        seen_faces.add(key)
        a, b, c = [points[k] for k in face]
        normal = cross(sub(b, a), sub(c, a))
        if math.hypot(*normal) <= extent * extent * 1e-14:
            raise ValueError("存在近零面积的退化三角面")
        terms.append(dot(a, normal) / 6)
        for u, v in zip(face, face[1:] + face[:1]):
            edges[tuple(sorted((u, v)))].append((i, u, v))
            around_vertex[u].add(i)
    if len(around_vertex) != len(points):
        raise ValueError("存在孤立顶点")
    neighbors = defaultdict(set)
    for records in edges.values():
        if len(records) != 2:
            raise ValueError("网格开放或非流形，每条边应属于两个三角面")
        (i, u, v), (j, p, q) = records
        if (u, v) != (q, p):
            raise ValueError("相邻三角面的绕序不一致")
        neighbors[i].add(j)
        neighbors[j].add(i)

    def connected(fan):
        todo, visited = [next(iter(fan))], set()
        while todo:
            i = todo.pop()
            if i not in visited:
                visited.add(i)
                todo.extend((neighbors[i] & fan) - visited)
        return visited == fan

    if not connected(set(range(len(faces)))) or any(not connected(fan) for fan in around_vertex.values()):
        raise ValueError("要求单个连通、各顶点邻域完整的果实表面")
    _check_intersections(points, faces, extent * 1e-12)
    signed = math.fsum(terms)
    if signed < 0:
        raise ValueError("网格朝向内侧，请核实后统一调整面朝向")
    if not math.isfinite(signed) or signed <= extent ** 3 * 1e-13:
        raise ValueError("网格有向体积退化或无效")
    return {"vertices": len(points), "triangles": len(faces), "unit": unit,
            "signed_volume_mm3": signed, "volume_ml": signed / 1000}


def read_mesh(path, unit):
    path = Path(path)
    data = path.read_bytes()
    if path.suffix.lower() == ".json":
        geometry = json.loads(data)
        if geometry.get("unit", unit) != unit:
            raise ValueError("JSON 声明的坐标单位与调用参数不符")
        vertices, faces = geometry["vertices"], geometry["faces"]
    elif path.suffix.lower() == ".obj":
        vertices, faces = [], []
        for line in data.decode("utf-8-sig").splitlines():
            fields = line.partition("#")[0].split()
            if fields[:1] == ["v"]:
                vertices.append([float(x) for x in fields[1:]])
            elif fields[:1] == ["f"]:
                indices = [int(x.split("/")[0]) for x in fields[1:]]
                if 0 in indices:
                    raise ValueError("OBJ 面索引从 1 起算")
                faces.append([i - 1 if i > 0 else len(vertices) + i for i in indices])
    else:
        raise ValueError("支持三角 OBJ 或含 vertices、faces 的 JSON")
    result = mesh_volume(vertices, faces, unit)
    return dict(result, sha256=hashlib.sha256(data).hexdigest())


def _errors(records):
    valid = [r["estimated_ml"] - r["truth_ml"] for r in records if r["status"] == "measured"]
    return {"attempted": len(records), "valid": len(valid),
            "mae_ml": sum(abs(e) for e in valid) / len(valid) if valid else None,
            "mean_error_ml": sum(valid) / len(valid) if valid else None}


def compare(table):
    table = Path(table)
    with table.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("CSV 缺列 " + ", ".join(sorted(set(FIELDS) - set(reader.fieldnames or []))))
        raw = list(reader)
    if not raw:
        raise ValueError("验证表无独立实物记录")
    truth, seen, mesh_ids, groups, kinds = {}, set(), {}, defaultdict(list), set()
    for line, original in enumerate(raw, 2):
        r = {k: (original[k] or "").strip() for k in FIELDS}
        if not all(r.values()):
            raise ValueError("CSV 第 {} 行缺少来源、单位或标识".format(line))
        if r["source_kind"] not in ("synthetic", "measured", "public"):
            raise ValueError("source_kind 应为 synthetic、measured 或 public")
        if r["truth_method"] not in ("displacement", "volumeter", "independent_calibrated_3d_scan"):
            raise ValueError("真值须来自独立外形测容")
        if r["truth_source_id"] == r["mesh_source_id"]:
            raise ValueError("网格与真值的观测来源编号相同，不能作独立对照")
        volume = float(r["truth_ml"])
        if not math.isfinite(volume) or volume <= 0 or r["unit"] not in UNIT_TO_MM:
            raise ValueError("无效真值或网格坐标单位")
        fid, method = r["fruit_id"], r["method"]
        label = (r["batch_id"], volume, r["truth_source_id"], r["truth_method"], r["source_kind"])
        if (method, fid) in seen or truth.setdefault(fid, label) != label:
            raise ValueError("同一实物重复计数，或不同方法的批次和真值不一致")
        seen.add((method, fid))
        kinds.add(r["source_kind"])
        path = (table.parent / r["mesh_path"]).resolve()
        path.relative_to(table.parent.resolve())
        try:
            geometry = read_mesh(path, r["unit"])
        except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
            record = dict(r, truth_ml=volume, status="rejected", reason=str(error))
        else:
            if mesh_ids.setdefault(geometry["sha256"], fid) != fid:
                raise ValueError("同一模型文件被当成多个不同实物")
            record = dict(r, truth_ml=volume, status="measured", estimated_ml=geometry["volume_ml"],
                          sha256=geometry["sha256"])
        groups[method].append(record)
    if "synthetic" in kinds and len(kinds) > 1:
        raise ValueError("合成验证和独立实物验证需要分表")
    by_method = {m: dict(_errors(rows), batches={
        b: _errors([r for r in rows if r["batch_id"] == b]) for b in sorted({r["batch_id"] for r in rows})},
        rows=rows) for m, rows in groups.items()}
    paired = []
    for m, n in itertools.combinations(sorted(groups), 2):
        a, b = ({r["fruit_id"]: r for r in groups[k] if r["status"] == "measured"} for k in (m, n))
        common = sorted(a.keys() & b.keys())
        paired.append({"methods": [m, n], "fruit_ids": common, "n_paired": len(common),
                       "mae_ml": [_errors([items[f] for f in common])["mae_ml"] for items in (a, b)]})
    return {"csv_sha256": hashlib.sha256(table.read_bytes()).hexdigest(), "source_kinds": sorted(kinds),
            "methods": by_method, "paired": paired, "market_validated": False,
            "interpretation": "结果用于给定坐标尺度和独立实物标签的网格体积比较。失败保留在 attempted 分母。"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("mesh")
    one.add_argument("file", type=Path)
    one.add_argument("--unit", choices=tuple(UNIT_TO_MM), default="mm")
    bench = commands.add_parser("compare", description="CSV 列：" + ",".join(FIELDS))
    bench.add_argument("csv", type=Path)
    bench.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        result = read_mesh(args.file, args.unit) if args.command == "mesh" else compare(args.csv)
        payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if getattr(args, "out", None):
            with args.out.open("x", encoding="utf-8") as handle:
                handle.write(payload + "\n")
        else:
            print(payload)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
