"""Run the retained single-photo models in isolated offline CPU processes."""

from contextlib import redirect_stdout
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory


PRODUCT = Path(__file__).resolve().parent
LIAN = Path("apple-2d-benchmark/other-lian")
THREE_D = Path("apple-3d-weight")
DPF = THREE_D / "dpf"
DEPTH = THREE_D / "depth_nutrition/models/depth"
MOGE = Path("moge2_probe")
MOGE_SOURCE = MOGE / "MoGe-74fbce054ebed49800de42d0ad0e83495065719a"
MOGE_UTILS = MOGE / "utils3d-moge-62f09d58509485564e24d5d9f6aac9ee9ebc0c37"
TRIPO = THREE_D / "mesh"
WUR = Path("apple-specialist/neural")
CSIC = Path("retained-models/predict_apple_phone.py")

MODEL_FILES = {
    "csic_ridge": (CSIC, CSIC.with_name("apple-phone-2d.json")),
    "lian_dinov2": (LIAN / "run_folds.py", LIAN / "finetune_dinov2_mass.py",
                    LIAN / "dinov2_config.json", LIAN / "README.md",
                    *(LIAN / f"verified_fold{fold}.pt" for fold in range(5))),
    "dpf_nutrition": (DPF / "run_dpf.py", DPF / "weights/dpf_nutrition_food2k.pt",
                      DPF / "source/nutrition5k_pkg/models/dpf_nutrition.py",
                      DEPTH / "model.safetensors", DEPTH / "config.json", DEPTH / "preprocessor_config.json"),
    "moge2": (THREE_D / "geometry_weight.py", MOGE / "model.pt", MOGE_SOURCE / "moge/__init__.py",
              MOGE_SOURCE / "moge/model/v2.py", MOGE_UTILS / "utils3d_moge/__init__.py"),
    "triposr": (TRIPO / "run_tripoces.py", TRIPO / "prepare_input.py", TRIPO / "model.ckpt",
                TRIPO / "src/config.yaml", TRIPO / "src/dino-config.json", TRIPO / "src/tsr/system.py",
                THREE_D / "mesh_weight.py", THREE_D / "geometry_weight.py"),
    "wur_radial": (WUR / "apple_radial.py", WUR / "apple_radial_cpu.pt", THREE_D / "mesh_weight.py",
                   THREE_D / "geometry_weight.py"),
}
TIMEOUT_SECONDS = {"csic_ridge": 15, "lian_dinov2": 180, "dpf_nutrition": 180,
                   "moge2": 180, "triposr": 360, "wur_radial": 120}
BASE_PACKAGES = frozenset({"PIL", "numpy", "torch"})
GEOMETRY_PACKAGES = BASE_PACKAGES | {"cv2", "scipy"}
MODEL_PACKAGES = {
    "lian_dinov2": BASE_PACKAGES | {"torchvision", "transformers"},
    "dpf_nutrition": BASE_PACKAGES | {"torchvision", "transformers", "tqdm"},
    "moge2": GEOMETRY_PACKAGES | {"huggingface_hub"},
    "triposr": GEOMETRY_PACKAGES | {"torchvision", "transformers", "huggingface_hub", "einops",
                                    "omegaconf", "skimage", "trimesh"},
    "wur_radial": GEOMETRY_PACKAGES,
}


def _root():
    configured = os.environ.get("FRUIT_MASS_MODELS_ROOT")
    return Path(configured).expanduser().resolve() if configured else PRODUCT.parent.parent / "work"


def _python(root):
    local = root / "product-runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return local if local.is_file() else Path(sys.executable)


def _artifact_stamp(path):
    try:
        resolved = path.resolve(strict=True)
        stat = resolved.stat()
    except (OSError, RuntimeError):
        return None
    return str(path), str(resolved), stat.st_size, stat.st_mtime_ns


def _runtime_stamp(python):
    environment = python.parent.parent
    paths = (python, environment / "pyvenv.cfg", environment / "Lib/site-packages",
             *sorted((environment / "lib").glob("python*/site-packages")))
    return tuple(_artifact_stamp(path) for path in paths)


def runtime_signature():
    """Track the active local model files and runtime. Workers verify checkpoint integrity separately."""
    root = _root()
    serving_models = sorted(available_models())
    return (str(root), _runtime_stamp(_python(root)), _artifact_stamp(Path(__file__)),
            _artifact_stamp(PRODUCT / "coin_perspective.py"),
            tuple((model, tuple(_artifact_stamp(root / path) for path in MODEL_FILES[model]))
                  for model in serving_models))


def _offline_env():
    return dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                TORCH_FORCE_WEIGHTS_ONLY_LOAD="1", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                MKL_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")


def _subprocess_options():
    return {"env": _offline_env(), "capture_output": True, "encoding": "utf-8", "errors": "replace",
            "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}


@lru_cache(maxsize=4)
def _installed_packages(python, _runtime_identity):
    code = ("from importlib.util import find_spec\nimport sys\n"
            "print(' '.join(name for name in sys.argv[1:] if find_spec(name)))")
    modules = sorted(set().union(*MODEL_PACKAGES.values()))
    result = subprocess.run([str(python), "-B", "-c", code, *modules], timeout=5, **_subprocess_options())
    if result.returncode:
        raise OSError("无法检查估重模型的运行环境")
    return set(result.stdout.split())


def available_models() -> set[str]:
    """Return models with the retained local assets and a compatible runtime on disk."""
    root = _root()
    ready = {model for model, paths in MODEL_FILES.items() if all((root / path).is_file() for path in paths)}
    if "csic_ridge" in ready:
        try:
            checkpoint = json.loads((root / CSIC.with_name("apple-phone-2d.json")).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            checkpoint = None
        if not isinstance(checkpoint, dict) or checkpoint.get("status") == "controlled_benchmark_only":
            ready.remove("csic_ridge")
    simple = ready & {"csic_ridge"}
    if ready == simple:
        return ready
    try:
        python = _python(root)
        installed = _installed_packages(python, _runtime_stamp(python))
    except (OSError, subprocess.TimeoutExpired):
        return simple

    available = set(simple)
    for model in ready - simple:
        packages = installed
        if model == "lian_dinov2" and (root / LIAN / "transformers518/transformers/__init__.py").is_file():
            packages = packages | {"transformers"}
        if model == "triposr":
            vendored = root / TRIPO / "deps"
            packages = packages | {name for name in ("einops", "omegaconf", "skimage", "trimesh")
                                   if (vendored / name / "__init__.py").is_file()}
        if MODEL_PACKAGES[model] <= packages:
            available.add(model)
    return available


def _positive(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label}必须是正有限数")
    return float(value)


def predict(model_id: str, photo: Path, workdir: Path, scene: dict, *, timeout_seconds=None) -> float | dict:
    """Predict positive finite grams using the verified photo and confirmed scene geometry."""
    if model_id not in available_models():
        raise ValueError("估重模型的本地文件或运行环境不可用")
    root = _root()
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=workdir, prefix=f"{model_id}-") as temporary:
        request = json.dumps(scene, allow_nan=False)
        command = [str(_python(root)), "-B", str(Path(__file__).resolve()), model_id,
                   str(Path(photo).resolve(strict=True)), temporary, str(root)]
        timeout = TIMEOUT_SECONDS[model_id]
        if timeout_seconds is not None:
            timeout = min(timeout, timeout_seconds)
        try:
            result = subprocess.run(command, cwd=temporary, input=request, timeout=timeout,
                                    **_subprocess_options())
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("估重模型运行超时") from exc
        if result.returncode:
            errors = result.stderr.strip().splitlines()
            detail = errors[-1] if errors else "未返回结果"
            raise RuntimeError(f"估重模型运行失败（{detail[:240]}）")
        try:
            output = json.loads(result.stdout)
            grams = _positive(output["mass_g"], "模型克重")
            if model_id == "moge2" and scene.get("coin_rim") and output.get("perspective"):
                return {"mass_g": grams, "perspective": output["perspective"]}
            return grams
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("模型未返回有效的克重") from exc


def _run_cli(script, *args):
    sys.argv = [str(script), *map(str, args)]
    with redirect_stdout(io.StringIO()) as stdout:
        runpy.run_path(str(script), run_name="__main__")
    return stdout.getvalue()


def _points(value, minimum, width, height, *, allow_boundary=False):
    if not isinstance(value, list) or len(value) < minimum:
        raise ValueError("缺少原照片上的完整定位点")
    for point in value:
        if (not isinstance(point, list) or len(point) != 2
                or any(type(axis) not in (int, float) or not math.isfinite(axis) for axis in point)
                or not (0 <= point[0] <= width and 0 <= point[1] <= height)
                or (not allow_boundary and (point[0] == width or point[1] == height))):
            raise ValueError("定位点超出了原照片尺寸")
    return value


def _geometry(photo, scene, *, max_side=None):
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    width, height = image.size
    contour = _points(scene.get("contour"), 3, width, height, allow_boundary=True)
    line = _points(scene.get("reference_line"), 2, width, height)
    if len(line) != 2 or math.dist(*line) < 2:
        raise ValueError("确认的参照线需要两个分开的端点")
    length_mm = _positive(scene.get("reference_mm"), "参照长度")
    density = _positive(scene.get("density_g_ml"), "水果密度")
    if max_side and max(width, height) > max_side:
        scale = max_side / max(width, height)
        size = max(1, round(width * scale)), max(1, round(height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)

        gain = np.array(size, dtype=float) / (width, height)
        contour = (np.asarray(contour) + 0.5) * gain - 0.5
        line = (((np.asarray(line) + 0.5) * gain) - 0.5).tolist()
    mask = np.zeros((image.height, image.width), dtype=np.uint8)
    cv2.fillPoly(mask, [np.rint(np.asarray(contour) * 256).astype(np.int32)], 255, shift=8)
    pixels = cv2.countNonZero(mask)
    if not 4 <= pixels < mask.size:
        raise ValueError("果实轮廓无法生成有效掩膜")
    return image, mask, line, length_mm, density, pixels


def _predict_geometry(model, photo, workdir, scene, root):
    import cv2
    import numpy as np

    cv2.setNumThreads(1)
    sys.path.insert(0, str(root / THREE_D))
    image, mask, line, length_mm, density, pixels = _geometry(
        photo, scene, max_side=2048 if model == "moge2" else None)
    if model == "moge2":
        import geometry_weight

        geometry_weight.MOGE = root / MOGE
        geometry_weight.PRODUCT = PRODUCT
        points, intrinsics = geometry_weight.load_moge(np.asarray(image))
        reference = {"measurement_line": line, "polygon": line}
        report = geometry_weight.estimate(points, intrinsics, mask > 0, density, reference, length_mm)
        if scene.get("coin_rim") and scene["reference_line"] == line:
            from coin_perspective import calibration
            perspective = calibration(scene["contour"], scene["coin_rim"], line, length_mm,
                                      intrinsics, report["support_plane"]["normal_camera"], pixels)
            if perspective:
                return {"mass_g": report["reference_assisted"]["mass_g"], "perspective": perspective}
        return report["reference_assisted"]["mass_g"]

    from PIL import Image

    mask_path = workdir / "fruit-mask.png"
    Image.fromarray(mask).save(mask_path)
    silhouette_mm2 = pixels * (length_mm / math.dist(*line)) ** 2
    if model == "triposr":
        from mesh_weight import closed_component, projected_area, read_mesh

        sys.path.insert(0, str(root / TRIPO))
        from prepare_input import prepare_rgba
        from run_tripoces import run

        rgba_path = workdir / "fruit-rgba.png"
        prepare_rgba(photo, mask_path, rgba_path)
        run(rgba_path, workdir, resolution=128, threshold=25.0)
        vertices, faces, volume, _ = closed_component(*read_mesh(workdir / "apple_mesh.ply"))
        area, _ = projected_area(vertices, faces, axis=0)
        scale = math.sqrt(silhouette_mm2 / area)
        return volume * scale ** 3 * density / 1000

    with photo.open("rb") as source:
        photo_hash = hashlib.file_digest(source, "sha256").hexdigest()
    calibration = workdir / "scale.json"
    calibration.write_text(json.dumps({"input_photo_sha256": photo_hash,
                                       "source_reference_mm": length_mm, "source_reference_line_px": line,
                                       "silhouette_mm2_using_image_plane_scale": silhouette_mm2}), encoding="utf-8")
    sys.path.insert(0, str(root / WUR))
    from apple_radial import infer
    import torch

    torch.set_num_threads(2)
    report = infer(None, root / WUR / "apple_radial_cpu.pt", workdir, calibration, mask_path, density, 20000)
    return report["mass_g"]


def _predict_local(model, photo, workdir, scene, root):
    if model == "csic_ridge":
        major = _positive(scene.get("major_mm"), "苹果长径")
        minor = _positive(scene.get("minor_mm"), "苹果短径")
        return json.loads(_run_cli(root / CSIC, major, minor))["mass_g"]
    if model == "lian_dinov2":
        return json.loads(_run_cli(root / LIAN / "run_folds.py", photo))["mass_g"]
    if model == "dpf_nutrition":
        report = workdir / "dpf.json"
        _run_cli(root / DPF / "run_dpf.py", photo, "--output", report)
        return json.loads(report.read_text(encoding="utf-8"))["mass_g"]
    return _predict_geometry(model, photo, workdir, scene, root)


def _block_network(event, _args):
    if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("估重模型仅可离线运行")


if __name__ == "__main__":
    sys.addaudithook(_block_network)
    model, photo_arg, workdir_arg, root_arg = sys.argv[1:]
    request = json.load(sys.stdin)
    with redirect_stdout(sys.stderr):
        grams = _predict_local(model, Path(photo_arg), Path(workdir_arg), request, Path(root_arg))
    output = grams if isinstance(grams, dict) else {"mass_g": grams}
    output["mass_g"] = _positive(output["mass_g"], "模型克重")
    print(json.dumps(output, allow_nan=False))
