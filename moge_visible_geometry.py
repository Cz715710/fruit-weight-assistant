"""Offline MoGe-2 observed surface experiment. Input masks and reference lines are aligned to original RGB pixels."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np


CHECKPOINT_SHA = "79a16621928c2bf0ed04659218c55c01075e950507f40bb3332fb4c873d3e1dc"
SOURCE = "https://github.com/microsoft/MoGe/tree/74fbce054ebed49800de42d0ad0e83495065719a"
WEIGHTS = "https://huggingface.co/Ruicheng/moge-2-vits-normal/tree/26b477f41595707c5db6770294c0d1721e8ed4ed"


def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def _segment(spec, points, valid):
    xy = spec.get("xy")
    length = spec.get("length_mm")
    if (not isinstance(xy, list) or len(xy) != 2 or any(
            not isinstance(p, list) or len(p) != 2 or any(type(v) is not int for v in p) for p in xy)):
        raise ValueError("参照必须有两个整数像素端点 xy")
    if not isinstance(length, (float, int)) or isinstance(length, bool) or not math.isfinite(length) or length <= 0:
        raise ValueError("已知实物长度须为正毫米数")
    if not isinstance(spec.get("source"), str) or not spec["source"].strip():
        raise ValueError("需记录实物尺寸来源")
    h, w = valid.shape
    for x, y in xy:
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError("参照端点超出原图")
        patch = valid[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        if not valid[y, x] or patch.mean() < 0.6:
            raise ValueError("参照端点处缺少足够有效的可见深度")
    (x1, y1), (x2, y2) = xy
    if math.hypot(x1 - x2, y1 - y2) < 5:
        raise ValueError("参照端点像素距离太短")
    predicted = 1000 * float(np.linalg.norm(points[y1, x1] - points[y2, x2]))
    if not math.isfinite(predicted) or predicted <= 1e-3:
        raise ValueError("三维端点基线接近零")
    return {"xy": xy, "source": spec["source"], "known_mm": float(length), "raw_mm": predicted,
            "raw_residual_mm": predicted - length}


def _camera_k(camera, w, h):
    if camera.get("width") != w or camera.get("height") != h:
        raise ValueError("外部内参须与原始未裁剪 RGB 尺寸一致")
    if not camera.get("source"):
        raise ValueError("需注明外部相机内参来源")
    values = [float(camera.get(k, float("nan"))) for k in ("fx_px", "fy_px", "cx_px", "cy_px")]
    if not all(map(math.isfinite, values)) or min(values[:2]) <= 0:
        raise ValueError("传入的内参须有效")
    fx, fy, cx, cy = values
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])


def calibrate_visible(output, instance_mask, reference, checks=(), camera=None, min_coverage=0.6):
    points = np.asarray(output["points"], dtype=np.float64)
    z = np.asarray(output["depth"], dtype=np.float64)
    instance, model_mask = np.asarray(instance_mask), np.asarray(output["mask"])
    if (instance.ndim != 2 or instance.dtype != bool or model_mask.dtype != bool
            or points.shape != instance.shape + (3,) or z.shape != instance.shape or model_mask.shape != instance.shape):
        raise ValueError("实例及可见性需布尔掩膜；点图、轴深和掩膜须与原始影像逐像素对齐")
    h, w = z.shape
    valid = model_mask & np.isfinite(points).all(axis=-1) & np.isfinite(z) & (points[..., 2] > 0) & (z > 0)
    if not 0 < min_coverage <= 1 or not instance.any():
        raise ValueError("实例掩膜或覆盖门槛无效")
    accepted = instance & valid
    coverage = accepted.sum() / instance.sum()
    if not accepted.any() or coverage < min_coverage:
        raise ValueError("实例上的有效点覆盖不足")
    if not np.allclose(points[..., 2][valid], z[valid], rtol=1e-4, atol=1e-5):
        raise ValueError("深度未对应相机轴向 Z，请检查点图协议")
    k = np.asarray(output["intrinsics"], dtype=float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("无效归一化内参")
    # MoGe's normalized (u,v) use pixel centres (x+0.5)/W and (y+0.5)/H.
    pixel_k = np.array([[w, 0, -0.5], [0, h, -0.5], [0, 0, 1]]) @ k
    y, x = np.nonzero(accepted)
    xyz = points[accepted]
    projected = (xyz / xyz[:, 2:]) @ pixel_k.T
    xy = np.column_stack((x, y))
    reprojection = np.linalg.norm(projected[:, :2] - xy, axis=1)
    if np.max(reprojection) > 0.51:
        raise ValueError("点图重投影与原图不一致，须以 force_projection=True 生成")
    cam = {"source": "moge_estimated_intrinsics"}
    if camera is not None:
        supplied = _camera_k(camera, w, h)
        # v2 accepts horizontal FoV and assumes square pixels and a centred principal point.
        if (max(abs(pixel_k[0, 2] - supplied[0, 2]), abs(pixel_k[1, 2] - supplied[1, 2])) > 1.0
                or max(abs(pixel_k[i, i] / supplied[i, i] - 1) for i in (0, 1)) > 0.01):
            raise ValueError("观测内参与外部标定不一致，请先对齐镜头、畸变、裁剪和主点")
        cam = {"source": camera["source"], "supplied_intrinsics_px": supplied.tolist()}
    fit = _segment(reference, points, valid)
    scale = fit["known_mm"] / fit["raw_mm"]
    validation = []
    for c in checks:
        held = _segment(c, points, valid)
        if sorted(held["xy"]) == sorted(fit["xy"]):
            raise ValueError("检查线不能重用尺度拟合端点对")
        held["scaled_residual_mm"] = held["raw_mm"] * scale - held["known_mm"]
        validation.append(held)
    report = {"coordinate_frame": "OpenCV, x right / y down / Z forward", "depth_definition": "axial Z",
              "model_point_unit": "m", "output_unit": "mm", "width": w, "height": h,
              "intrinsics_px": pixel_k.tolist(), "camera": cam, "max_reprojection_px": float(reprojection.max()),
              "instance_pixels": int(instance.sum()), "observed_pixels": int(accepted.sum()),
              "coverage": float(coverage), "fit_reference": fit, "scale_multiplier": scale,
              "scale_checks": validation, "surface": "visible_only", "market_validated": False}
    return report, {"pixel_xy": xy.astype(np.int32), "points_mm": (xyz * 1000 * scale).astype(np.float32),
                    "valid_visible": valid, "instance_mask": instance, "invalid_instance": instance & ~valid}


def run(image_path, mask_path, reference_path, checkpoint, out, tokens=1200):
    import torch
    from PIL import Image
    from moge.model.v2 import MoGeModel

    if not checkpoint.is_file() or _hash(checkpoint) != CHECKPOINT_SHA:
        raise ValueError("请提供已核实 SHA-256 的官方 MoGe-2 ViT-S Normal 权重")
    if tokens <= 0:
        raise ValueError("令牌数须大于零")
    with Image.open(image_path) as im:
        rgb = np.array(im.convert("RGB"), dtype=np.uint8)
    with Image.open(mask_path) as im:
        mask = np.array(im.convert("L"))
    if tuple(rgb.shape[:2]) != mask.shape or not set(np.unique(mask)).issubset({0, 1, 255}):
        raise ValueError("掩膜必须与原始 RGB 完全同尺寸，仅含 0/1/255")
    spec = json.loads(reference_path.read_text(encoding="utf-8-sig"))
    if not spec.get("instance_source"):
        raise ValueError("需记录实例掩膜来源")
    h, w = mask.shape
    camera = spec.get("camera")
    fov = None if camera is None else math.degrees(2 * math.atan(w / (2 * _camera_k(camera, w, h)[0, 0])))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = MoGeModel.from_pretrained(checkpoint).to(device).eval()
    image = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1) / 255
    start = time.monotonic()
    with torch.inference_mode():
        tensors = model.infer(image, num_tokens=tokens, use_fp16=False, force_projection=True,
                              apply_mask=True, fov_x=fov)
        result = {k: tensors[k].detach().cpu().numpy() for k in ("points", "depth", "mask", "intrinsics")}
    elapsed = time.monotonic() - start
    report, maps = calibrate_visible(result, mask != 0, spec["reference"], spec.get("checks", []), camera)
    report.update(model="MoGe-2 ViT-S Normal", checkpoint_sha256=CHECKPOINT_SHA, model_source=SOURCE,
                  weights_source=WEIGHTS, device=device.type, num_tokens=tokens, inference_seconds=elapsed,
                  instance_source=spec["instance_source"], image_sha256=_hash(image_path),
                  mask_sha256=_hash(mask_path), reference_json_sha256=_hash(reference_path))
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "visible_points.npz", **maps)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Reference JSON must contain instance_source and "
        "reference {xy:[[x1,y1],[x2,y2]],length_mm,source}; optional checks[] and camera "
        "{width,height,fx_px,fy_px,cx_px,cy_px,source} refer to the undistorted, uncropped input.")
    for name in ("image", "mask", "reference", "checkpoint", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=1200)
    args = parser.parse_args()
    try:
        r = run(args.image, args.mask, args.reference, args.checkpoint, args.out, args.tokens)
        print(json.dumps({"coverage": r["coverage"], "surface": r["surface"], "scale_multiplier": r["scale_multiplier"]}))
    except (ValueError, OSError, ImportError, KeyError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
