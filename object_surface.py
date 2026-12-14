"""Optional offline MoGe-2 selected-object point cloud. Coordinates are display units.

FRUIT_MOGE_CHECKPOINT: local official MoGe-2 ViT-S Normal model.pt.
Use importable author packages via PYTHONPATH, or give the two checkout roots in
FRUIT_MOGE_SOURCE_DIR (MoGe 74fbce054ebed49800de42d0ad0e83495065719a) and
FRUIT_MOGE_UTILS_DIR (utils3d-moge 62f09d58509485564e24d5d9f6aac9ee9ebc0c37).
The optional runtime needs the author dependencies including PyTorch and Pillow.
JPEG and polygon share the decoded raster coordinates; browsers should bake in orientation.
"""
import base64
import functools
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time


MODEL = "MoGe-2 ViT-S Normal"
METHOD = "moge2_visible_surface"
MAX_POINTS = 1500
MIN_PIXELS = 100
_inference_lock = threading.Lock()
_worker_gate = threading.Lock()


def _unavailable(code, reason):
    return {"available": False, "method": METHOD, "model": MODEL, "units": "normalized",
            "code": code, "reason": reason, "points": [], "colors": [], "point_count": 0}


def _decode_jpeg(data):
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    if not isinstance(data, bytes) or not 0 < len(data) <= 5 * 1024 * 1024:
        raise ValueError("请提供不超过 5 MiB 的 JPEG 照片。")
    try:
        with Image.open(io.BytesIO(data)) as image:
            w, h = image.size
            if image.format != "JPEG" or min(w, h) < 16 or max(w, h) > 2400 or w * h > 2400000 or max(w, h) > 12 * min(w, h):
                raise ValueError("照片需为可识别的 JPEG，建议使用拍摄页生成的原图。")
            return np.array(image.convert("RGB"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError("无法解码 JPEG 照片，请重新拍摄。") from exc


def _polygon_mask(polygon, width, height):
    import numpy as np
    from PIL import Image, ImageDraw

    if not isinstance(polygon, (list, tuple)) or not 3 <= len(polygon) <= 512:
        raise ValueError("需要同一件商品的封闭可见轮廓。")
    vertices = []
    for p in polygon:
        if not isinstance(p, (list, tuple)) or len(p) != 2 or not all(
                type(v) in (int, float) and math.isfinite(v) for v in p):
            raise ValueError("选区须使用原图中的有效像素坐标。")
        x, y = p
        if not (0 <= x <= width and 0 <= y <= height):
            raise ValueError("选区越过原图边界。")
        vertices.append((min(width - 1, round(x)), min(height - 1, round(y))))
    area = abs(sum(x1*y2 - x2*y1 for (x1,y1), (x2,y2) in zip(vertices, vertices[1:] + vertices[:1]))) / 2
    if area < MIN_PIXELS or area > .98 * width * height:
        raise ValueError("选区过小、退化或覆盖整帧，请重新勾选可见果面。")
    mask = Image.new("1", (width, height))
    ImageDraw.Draw(mask).polygon(vertices, fill=1)
    pixels = np.asarray(mask, dtype=bool)
    if pixels.mean() > .98:
        raise ValueError("选区覆盖整帧，请勾选单件商品的可见轮廓。")
    return pixels


def build_cloud(rgb, polygon_mask, points, valid_mask):
    """Intersect pixel-aligned author outputs with the single-instance contour."""
    import numpy as np

    h, w = rgb.shape[:2]
    if (rgb.shape != (h,w,3) or rgb.dtype != np.uint8 or points.shape != (h,w,3)
            or valid_mask.shape != (h,w) or polygon_mask.shape != (h,w)
            or valid_mask.dtype != bool or polygon_mask.dtype != bool):
        raise ValueError("RGB、点图和布尔掩膜的像素没有对齐。")
    instance_n = int(polygon_mask.sum())
    valid = polygon_mask & valid_mask & np.isfinite(points).all(axis=-1) & (points[..., 2] > 0)
    y, x = np.nonzero(valid)
    count = len(x)
    if count < MIN_PIXELS or count < .60 * instance_n:
        raise ValueError("选区内有效深度点太少，请移除遮挡并重拍。")
    # Inspect variation before any normalization. A planar constant-depth output
    # cannot support this fruit relief display even if every pixel passed the mask.
    xyz = points[y, x].astype(np.float64)
    lo, hi = np.percentile(xyz, [2, 98], axis=0)
    spans = hi - lo
    footprint = max(spans[:2])
    if (footprint <= 1e-8 or min(spans[:2]) < .01 * footprint or spans[2] < .002 * footprint
            or np.linalg.eigvalsh(np.cov(xyz.T))[-2] < 1e-6 * footprint**2):
        raise ValueError("预测果面缺少可分辨的空间变化，请换个视角。")
    lower, upper = xyz.min(axis=0), xyz.max(axis=0)
    extent = float(max(upper - lower))
    if extent > 20 * max(spans):
        raise ValueError("选区内深度存在极端跳变，请检查轮廓或重拍。")
    use = (np.sort(np.random.default_rng(3701).choice(count, MAX_POINTS, replace=False))
           if count > MAX_POINTS else slice(None))
    normalized = (xyz[use] - (lower + upper) / 2) / (extent / 2)
    y, x = y[use], x[use]
    return {"available": True, "method": METHOD, "model": MODEL, "units": "normalized",
            "camera_axes": "x_right_y_down_z_forward", "surface": "visible_only",
            "normalization": "isotropic_centered_longest_span_2",
            "points": np.round(normalized, 6).tolist(), "colors": rgb[y,x].tolist(),
            "pixel_xy": np.column_stack((x,y)).tolist(), "point_count": len(x),
            "visible_pixels": count, "instance_pixels": instance_n, "coverage": count / instance_n}


@functools.lru_cache(maxsize=1)
def _load_local_model(path, mtime_ns, size):
    # Called under the inference lock. Stat fields also invalidate the cached model on replacement.
    from moge_visible_geometry import CHECKPOINT_SHA, _hash
    if _hash(path) != CHECKPOINT_SHA:
        raise ValueError("本地 MoGe-2 权重与已核实版本不符。")
    for variable, subpackage in (("FRUIT_MOGE_SOURCE_DIR","moge"), ("FRUIT_MOGE_UTILS_DIR","utils3d_moge")):
        directory = os.environ.get(variable)
        if directory:
            root = Path(directory).resolve()
            if not (root / subpackage).is_dir():
                raise ImportError(variable + " 未指向作者源码根目录")
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
    import torch
    from moge.model.v2 import MoGeModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = MoGeModel.from_pretrained(path, local_files_only=True).to(device).eval()
    return torch, model, device


def surface_from_jpeg(jpeg: bytes, polygon: list, *, checkpoint=None) -> dict:
    configured = checkpoint or os.environ.get("FRUIT_MOGE_CHECKPOINT")
    if not configured or not Path(configured).is_file():
        return _unavailable("not_configured", "本机尚未配置已核实的 MoGe-2 权重。")
    if not _inference_lock.acquire(blocking=False):
        return _unavailable("busy", "本机正在生成另一个果面，请稍后重试。")
    start = time.monotonic()
    try:
        try:
            rgb = _decode_jpeg(jpeg)
            h, w = rgb.shape[:2]
            mask = _polygon_mask(polygon, w, h)
        except ValueError as exc:
            return _unavailable("invalid_input", str(exc))
        path = Path(configured).resolve()
        info = path.stat()
        try:
            torch, model, device = _load_local_model(path, info.st_mtime_ns, info.st_size)
        except ValueError as exc:
            return _unavailable("model_unavailable", str(exc))
        image = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2,0,1) / 255
        inference_start = time.monotonic()
        with torch.inference_mode():
            result = model.infer(image, num_tokens=1200, use_fp16=False, force_projection=True, apply_mask=True)
            points = result["points"].detach().cpu().numpy()
            valid = result["mask"].detach().cpu().numpy()
        inference_seconds = time.monotonic() - inference_start
        try:
            response = build_cloud(rgb, mask, points, valid)
        except ValueError as exc:
            return _unavailable("insufficient_surface", str(exc))
        response.update(device=device.type, inference_seconds=round(inference_seconds,3),
                        total_seconds=round(time.monotonic()-start,3))
        return response
    except (ImportError, OSError) as exc:
        return _unavailable("runtime_unavailable", "请检查本机 MoGe-2 作者源码、依赖和权重文件。")
    except (RuntimeError, KeyError, MemoryError, AttributeError):
        return _unavailable("inference_failed", "本机 MoGe-2 此次推理未生成有效表面。")
    finally:
        _inference_lock.release()


def preview_in_worker(jpeg, polygon):
    """Keep PyTorch DLLs separate from the Paddle OCR service process on Windows."""
    if not _worker_gate.acquire(blocking=False):
        return _unavailable("busy", "正在生成另一件物品的可见表面，请稍后重试。")
    try:
        request = {"jpeg": base64.b64encode(jpeg).decode("ascii"), "polygon": polygon}
        try:
            worker = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--stdin"],
                                    input=json.dumps(request).encode("utf-8"), capture_output=True,
                                    timeout=32, cwd=Path(__file__).resolve().parent)
            if worker.returncode or len(worker.stdout) > 512 * 1024:
                return _unavailable("worker_failed", "本机三维推理进程未返回有效结果。")
            result = json.loads(worker.stdout)
            if not isinstance(result, dict) or type(result.get("available")) is not bool:
                return _unavailable("worker_failed", "本机三维推理结果格式异常。")
            return result
        except subprocess.TimeoutExpired:
            return _unavailable("timeout", "本机生成可见点云超时，请重试。")
        except (OSError, ValueError):
            return _unavailable("worker_failed", "本机三维推理进程未返回有效结果。")
    finally:
        _worker_gate.release()


if __name__ == "__main__" and sys.argv[1:] == ["--stdin"]:
    request = json.loads(sys.stdin.buffer.read())
    result = surface_from_jpeg(base64.b64decode(request["jpeg"], validate=True), request["polygon"])
    sys.stdout.buffer.write(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8"))
