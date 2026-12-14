"""Offline lens, ArUco and video/IMU tools. Run 'python camera_tools.py --help'.

calibrate manifest: device_id, lens_id, capture_mode, image_size [w,h], board
{columns,rows,square_mm}, views [{id,path|corners,split:fit|validation}].
Paths are relative to the manifest. Corners are checkerboard INTERSECTIONS in row-major order.
compare manifest: cases [{id,profile,image,device_id,lens_id,capture_mode,marker_id,side_mm,
points:[[x,y],[x,y]],known_distance_mm}]. Measure the independent coplanar segment offline.
IMU CSV: timestamp_ms plus ax,ay,az and/or gx,gy,gz. Clock offset is IMU time minus video time.
Method sources: https://docs.opencv.org/4.11.0/d9/d0c/group__calib3d.html and
https://docs.opencv.org/4.11.0/d5/dae/tutorial_aruco_detection.html .
"""
import argparse
import bisect
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _image(path):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("无法读取图片 " + str(path))
    return image


def _positive(value, name):
    if isinstance(value, bool):
        raise ValueError(name)
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(name + " 必须是正数")
    return number


def _capture(settings):
    keys = ("device_id", "lens_id", "capture_mode")
    if any(not isinstance(settings.get(k), str) or not settings[k].strip() for k in keys):
        raise ValueError("标定必须指定设备、物理镜头与采集模式（含焦段/裁切/防抖设置）")
    return {k: settings[k] for k in keys}


def _size(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or any(type(n) is not int or n < 2 for n in value)):
        raise ValueError("image_size 应为正整数 [宽, 高]")
    return tuple(value)


def require_profile(profile, capture, size):
    if _capture(profile) != _capture(capture) or _size(profile["image_size"]) != tuple(size):
        raise ValueError("标定档案与本次设备、镜头、采集模式或原始分辨率不符")
    matrix = np.asarray(profile["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(profile["distortion"], dtype=np.float64)
    if (matrix.shape != (3, 3) or distortion.size not in (4, 5, 8, 12, 14)
            or not np.isfinite(matrix).all() or not np.isfinite(distortion).all()
            or min(matrix[0, 0], matrix[1, 1]) <= 0):
        raise ValueError("无效的相机内参")
    return matrix, distortion.reshape(-1, 1)


def _pose_diversity(points, grid, size):
    # Zhang's two constraints per planar homography, in normalized image/board coordinates.
    # Five independent constraints are necessary to recover the pinhole intrinsic matrix.
    def constraint(a, b):
        return [a[0]*b[0], a[0]*b[1] + a[1]*b[0], a[1]*b[1],
                a[2]*b[0] + a[0]*b[2], a[2]*b[1] + a[1]*b[2], a[2]*b[2]]
    rows = []
    for point_set in points:
        h, _ = cv2.findHomography(grid[:, :2] / grid[:, :2].max(), point_set.reshape(-1, 2) / max(size))
        if h is None:
            raise ValueError("棋盘几何退化")
        a, b = h[:, 0], h[:, 1]
        rows.extend([constraint(a, b), np.subtract(constraint(a, a), constraint(b, b))])
    singular = np.linalg.svd(rows, compute_uv=False)
    return float(singular[4] / singular[0]) if singular[0] else 0


def calibrate(manifest, folder="."):
    identity = _capture(manifest)
    size = _size(manifest["image_size"])
    board = manifest["board"]
    cols, rows = board["columns"], board["rows"]
    if any(type(n) is not int or not 3 <= n <= 64 for n in (cols, rows)):
        raise ValueError("每轴棋盘内角点数须在 3 至 64 之间")
    square = _positive(board["square_mm"], "square_mm")
    grid = np.zeros((cols * rows, 3), dtype=np.float32)
    grid[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2) * square
    groups = {"fit": [], "validation": []}
    all_points, seen, skipped = [], set(), []
    for view in manifest["views"]:
        view_id = str(view["id"])
        split = view.get("split", "fit")
        if not view_id or view_id in seen or split not in groups:
            raise ValueError("视图 ID 重复、缺失或 split 无效")
        seen.add(view_id)
        for key in identity:
            if key in view and view[key] != identity[key]:
                raise ValueError("同一次标定中存在不同设备、镜头或采集模式")
        if "image_size" in view and _size(view["image_size"]) != size:
            raise ValueError("视图分辨率与镜头档案不符")
        if view.get("path"):
            image = _image(Path(folder) / view["path"])
            if image.shape[::-1] != size:
                raise ValueError("棋盘照片分辨率不一致 " + view_id)
            ok, corners = cv2.findChessboardCornersSB(image, (cols, rows), cv2.CALIB_CB_NORMALIZE_IMAGE)
            if not ok:
                skipped.append({"id": view_id, "reason": "checkerboard_not_found"})
                continue
        else:
            corners = view["corners"]
        corners = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        if (corners.shape != (len(grid), 2) or not np.isfinite(corners).all()
                or np.any(corners < 0) or np.any(corners >= np.array(size))):
            raise ValueError("标定角点无效 " + view_id)
        if any(min(np.abs(corners - prev).max(), np.abs(corners[::-1] - prev).max()) < 0.5
               for prev in all_points):
            raise ValueError("拟合/留出视图中存在重复角点 " + view_id)
        all_points.append(corners)
        groups[split].append((view_id, corners))
    train = groups["fit"]
    if len(train) < 5:
        raise ValueError("至少需要 5 幅不同姿态、完整可见的棋盘拟合视图")
    points = [p for _, p in train]
    diversity = _pose_diversity(points, grid, size)
    if diversity < 1e-5:
        raise ValueError("棋盘姿态退化；补拍倾斜、不同方位与距离的视图")
    rms, matrix, dist, rotations, translations = cv2.calibrateCamera([grid] * len(train), points, size, None, None)
    profile = {**identity, "model": "opencv_pinhole", "image_size": list(size),
               "camera_matrix": matrix.tolist(), "distortion": dist.ravel().tolist()}
    require_profile(profile, identity, size)
    def summary(view_id, corners, rotation, translation):
        projected = cv2.projectPoints(grid, rotation, translation, matrix, dist)[0].reshape(-1, 2)
        delta = projected - corners
        return {"id": view_id, "rmse_px": float(np.sqrt(np.mean(np.sum(delta**2, axis=1))))}
    train_stats = [summary(i, p, r, t) for (i, p), r, t in zip(train, rotations, translations)]
    validation = []
    for view_id, corners in groups["validation"]:
        ok, rotation, translation = cv2.solvePnP(grid, corners, matrix, dist)
        if not ok:
            raise ValueError("留出图的位姿无法求解 " + view_id)
        validation.append(summary(view_id, corners, rotation, translation))
    return {**profile, "status": "evaluated_on_held_out_views" if validation else "fit_only",
            "board_square_mm": square, "fit_rmse_px": float(rms), "fit_views": train_stats,
            "heldout_reprojection_rmse_px": (math.sqrt(sum(v["rmse_px"]**2 for v in validation)
                                                        / len(validation)) if validation else None),
            "heldout_views": validation, "pose_constraint_ratio": diversity, "skipped_views": skipped}


def detect_markers(image, side_mm, marker_id=None, profile=None, capture=None, dictionary="DICT_4X4_50"):
    side = _positive(side_mm, "side_mm")
    if dictionary not in ("DICT_4X4_50", "DICT_5X5_100", "DICT_6X6_250"):
        raise ValueError("未知 ArUco 字典")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    calib = require_profile(profile, capture or {}, image.shape[::-1]) if profile is not None else None
    marker_dict = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    polygons, ids, _ = cv2.aruco.ArucoDetector(marker_dict, params).detectMarkers(image)
    plane = np.float32([[0,0], [side,0], [side,side], [0,side]])
    detections = []
    for polygon, number in zip(polygons, [] if ids is None else ids.ravel()):
        if marker_id is not None and int(number) != marker_id:
            continue
        raw = polygon.reshape(4, 2)
        points = cv2.undistortPoints(raw, *calib, P=calib[0]).reshape(4, 2) if calib else raw
        transform = cv2.getPerspectiveTransform(points.astype(np.float32), plane)
        detections.append({"marker_id": int(number), "dictionary": dictionary, "side_mm": side,
                           "size_basis": "user_measured_marker_black_outer_edge",
                           "raw_corners_px": raw.tolist(), "plane_transform": transform.tolist(),
                           "transform_input": "undistorted_pixels" if calib else "raw_pixels",
                           "scope": "marker_plane", "image_size": list(image.shape[::-1])})
    return {"status": "detected" if detections else "marker_not_found", "markers": detections}


def planar_distance(marker, points, profile=None, capture=None):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (2, 2) or not np.isfinite(p).all() or np.any(p < 0) or np.any(p >= marker["image_size"]):
        raise ValueError("独立测量线需要两个有效的图中端点")
    if marker["transform_input"] == "undistorted_pixels":
        if profile is None:
            raise ValueError("此标记要求对应镜头标定档案")
        mat, dist = require_profile(profile, capture or {}, marker["image_size"])
        p = cv2.undistortPoints(p, mat, dist, P=mat).reshape(2, 2)
    points_mm = cv2.perspectiveTransform(p.reshape(1,2,2), np.array(marker["plane_transform"]))[0]
    return float(np.linalg.norm(points_mm[1] - points_mm[0]))


def compare(manifest, folder="."):
    cases, seen = [], set()
    for case in manifest["cases"]:
        if case["id"] in seen:
            raise ValueError("对照样本 ID 重复")
        seen.add(case["id"])
        profile = _load_json(Path(folder) / case["profile"])
        image = _image(Path(folder) / case["image"])
        outcome = detect_markers(image, case["side_mm"], case["marker_id"], profile, case,
                                 case.get("dictionary", "DICT_4X4_50"))
        record = {"id": case["id"], **_capture(case), "status": outcome["status"]}
        if len(outcome["markers"]) == 1:
            known = _positive(case["known_distance_mm"], "known_distance_mm")
            marker = outcome["markers"][0]
            line = np.asarray(case["points"], dtype=np.float64)
            if (line.shape == (2,2) and all(min(np.linalg.norm(p-c) for c in marker["raw_corners_px"]) < 2
                                            for p in line)):
                raise ValueError("对照距离必须是独立于 ArUco 标记角点的共面线段")
            estimate = planar_distance(marker, line, profile, case)
            record.update(known_distance_mm=known, estimate_mm=estimate, signed_error_mm=estimate-known)
        elif len(outcome["markers"]) > 1:
            record["status"] = "ambiguous_marker_id"
        cases.append(record)
    summaries = []
    for key in sorted({(c["device_id"],c["lens_id"],c["capture_mode"]) for c in cases}):
        group = [c for c in cases if (c["device_id"],c["lens_id"],c["capture_mode"]) == key]
        errors = [c["signed_error_mm"] for c in group if "signed_error_mm" in c]
        summaries.append({"device_id":key[0], "lens_id":key[1], "capture_mode":key[2],
                          "attempts":len(group), "measured":len(errors),
                          "mae_mm":float(np.mean(np.abs(errors))) if errors else None})
    measured = any("signed_error_mm" in c for c in cases)
    return {"status":"measured" if measured else "no_measurements", "cases":cases, "by_capture":summaries}


def read_imu(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = set(reader.fieldnames or ())
        groups = [axes for axes in (("ax","ay","az"), ("gx","gy","gz")) if all(k in names for k in axes)]
        if not groups or "timestamp_ms" not in names:
            raise ValueError("IMU CSV 需要 timestamp_ms 和完整三轴加速度或角速度")
        keys = ["timestamp_ms"] + [key for axes in groups for key in axes]
        samples = []
        for row in reader:
            sample = {k:float(row[k]) for k in keys}
            if (not all(math.isfinite(x) for x in sample.values())
                    or (samples and sample["timestamp_ms"] <= samples[-1]["timestamp_ms"])):
                raise ValueError("IMU 时间戳须严格递增且各轴数值有限")
            samples.append(sample)
    if not samples:
        raise ValueError("IMU 日志为空")
    return samples


def video_frames(path, *, max_frames=5, min_sharpness=45, min_difference=0.07,
                 interval_ms=120, imu_path=None, offset_ms=None, tolerance_ms=20, frames_dir=None):
    if type(max_frames) is not int or not 1 <= max_frames <= 50:
        raise ValueError("max_frames 须在 1 至 50 之间")
    if not all(math.isfinite(x) and x >= 0 for x in (min_sharpness, min_difference, interval_ms, tolerance_ms)):
        raise ValueError("清晰度、多样性得分、采样间隔和对时容差均须有限且非负")
    if offset_ms is not None and not math.isfinite(offset_ms):
        raise ValueError("IMU 对时偏移无效")
    imu = read_imu(imu_path) if imu_path else []
    clock = [s["timestamp_ms"] for s in imu]
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("视频无法打开")
    candidates = []
    count = 0
    previous, sampled = None, None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            if not math.isfinite(ts) or ts < 0 or (previous is not None and ts <= previous):
                raise ValueError("解码器没有可靠的逐帧时间戳；请提供保留时间戳的视频封装")
            index = count
            count += 1
            previous = ts
            if sampled is not None and ts - sampled + 1e-6 < interval_ms:
                continue
            sampled = ts
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            w, h = gray.shape[::-1]
            scale = min(1, 480 / max(w, h))
            gray = cv2.resize(gray, (max(1,round(w*scale)),max(1,round(h*scale))), interpolation=cv2.INTER_AREA)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if sharpness < min_sharpness:
                continue
            thumb = cv2.resize(gray, (32,24), interpolation=cv2.INTER_AREA).astype(np.float32)
            thumb = ((thumb - thumb.mean()) / max(thumb.std(), 10)).clip(-3, 3)
            if len(candidates) >= 5000:
                raise ValueError("短视频候选帧过多，请截取单次采集或增大间隔")
            candidates.append((index, ts, sharpness, thumb))
    finally:
        cap.release()
    # Each time bin contributes its sharpest diverse frame; compare to all previously selected thumbnails.
    chosen = []
    if candidates:
        start, end = candidates[0][1], candidates[-1][1]
        bins = [[] for _ in range(max_frames)]
        for sample in candidates:
            index = int((sample[1]-start) / max(end-start, 1) * max_frames)
            bins[min(index, max_frames-1)].append(sample)
        for bucket in bins:
            for sample in sorted(bucket, key=lambda x: -x[2]):
                if all(float(np.abs(sample[3] - other[3]).mean()) >= min_difference for other in chosen):
                    chosen.append(sample)
                    break
    frames = []
    for index, ts, score, _ in chosen:
        out = {"frame_index":index, "video_timestamp_ms":ts, "laplacian_variance":score}
        if imu and offset_ms is not None:
            target = ts + offset_ms
            pos = bisect.bisect_left(clock, target)
            nearest = min({max(0,pos-1), min(len(clock)-1,pos)}, key=lambda i:(abs(clock[i]-target),i))
            delta = clock[nearest] - target
            out["imu_delta_ms"] = delta
            out["imu_status"] = "matched" if abs(delta) <= tolerance_ms else "out_of_tolerance"
            if out["imu_status"] == "matched":
                out["imu"] = imu[nearest]
        else:
            out["imu_status"] = "clock_offset_missing" if imu else "no_imu_log"
        frames.append(out)
    if frames_dir and frames:
        folder = Path(frames_dir)
        folder.mkdir(parents=True, exist_ok=True)
        targets = {f["frame_index"]:f for f in frames}
        cap = cv2.VideoCapture(str(path))
        try:
            for index in range(max(targets)+1):
                ok, img = cap.read()
                if not ok:
                    raise ValueError("第二次解码无法读取所选帧")
                if index in targets:
                    filename = "frame_%06d.png" % index
                    ok, encoded = cv2.imencode(".png", img)
                    if not ok:
                        raise ValueError("帧编码失败")
                    encoded.tofile(str(folder / filename))
                    targets[index]["file"] = filename
        finally:
            cap.release()
    return {"status":"frames_selected" if frames else "no_eligible_frames",
            "decoded_frames":count, "sharp_candidates":len(candidates), "selected":frames,
            "timestamp_source":"opencv_decoder_pos_msec", "imu_offset_ms":offset_ms,
            "imu_tolerance_ms":tolerance_ms, "depth_status":"unavailable_no_device_depth_stream",
            "diversity_measure":"normalized_thumbnail_mean_absolute_difference"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("calibrate", "compare"):
        p = sub.add_parser(cmd)
        p.add_argument("manifest", type=Path)
        p.add_argument("--out", type=Path)
    marker = sub.add_parser("marker")
    marker.add_argument("image", type=Path)
    marker.add_argument("--side-mm", type=float, required=True, help="实测黑色标记外边长，毫米")
    marker.add_argument("--marker-id", type=int)
    marker.add_argument("--dictionary", default="DICT_4X4_50")
    marker.add_argument("--profile", type=Path)
    for k in ("device-id","lens-id","capture-mode"):
        marker.add_argument("--" + k)
    marker.add_argument("--out", type=Path)
    video = sub.add_parser("video")
    video.add_argument("path", type=Path)
    video.add_argument("--max-frames", type=int, default=5)
    video.add_argument("--min-sharpness", type=float, default=45)
    video.add_argument("--min-difference", type=float, default=0.07)
    video.add_argument("--interval-ms", type=float, default=120)
    video.add_argument("--imu-csv", type=Path)
    video.add_argument("--offset-ms", type=float, help="IMU时钟 - 视频时钟；单位毫秒")
    video.add_argument("--tolerance-ms", type=float, default=20)
    video.add_argument("--frames-dir", type=Path)
    video.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command in ("calibrate", "compare"):
            func = calibrate if args.command == "calibrate" else compare
            result = func(_load_json(args.manifest), args.manifest.parent)
        elif args.command == "marker":
            result = detect_markers(_image(args.image), args.side_mm, args.marker_id,
                                    _load_json(args.profile) if args.profile else None, vars(args), args.dictionary)
        else:
            result = video_frames(args.path, max_frames=args.max_frames, min_sharpness=args.min_sharpness,
                                  min_difference=args.min_difference, interval_ms=args.interval_ms,
                                  imu_path=args.imu_csv, offset_ms=args.offset_ms, tolerance_ms=args.tolerance_ms,
                                  frames_dir=args.frames_dir)
        text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        else:
            print(text)
    except (ValueError, OSError, KeyError, TypeError, cv2.error) as exc:
        parser.exit(2, str(exc) + "\n")


if __name__ == "__main__":
    main()
