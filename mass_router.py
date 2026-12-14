"""Choose two eligible mass methods from pre-weighing evidence and run them locally."""

import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from itertools import combinations
from pathlib import Path

import mass_pair_models
import orders
import scene_router
import scene_router_cloud
from scene_router_cloud import select_mass_pair


POLICY_VERSION = "deepseek-pair-coin-pose-v6-2026-12-13"
IMAGE_ONLY_METHODS = frozenset({"lian_dinov2", "dpf_nutrition"})
METRIC_PAIR_CATEGORIES = frozenset({"apple"})
PAIR_TIMEOUT_S = 570
APPLE_FALLBACK_ORDER = ("csic_ridge", "dpf_nutrition", "lian_dinov2", "triposr", "moge2", "wur_radial")
# ECUSTFD 19-apple development control. Pair MAE provides a width floor.
# The calibrated 2D method's maximum observed error supplies guard padding.
# Neither statistic estimates the coverage of this order's interval.
APPLE_INTERVAL_CALIBRATION_MODELS = frozenset({"csic_ridge", "dpf_nutrition"})
APPLE_RESIDUAL_N = 19
APPLE_PAIR_MAE_G = 23.11
APPLE_MAX_ERROR_G = 73.75
METHODS = {
    "csic_ridge": ("CSIC 苹果单图 Ridge", "csic-phone-ridge-2",
                   "Calibrated major/minor axes. ECUSTFD control: MAE 32.82 g on 19 apples. "
                   "Development diameter 66.13–129.02 mm. No measured depth."),
    "lian_dinov2": ("Lian DINOv2 五折集成", "lian-nutrition5k-v1.0",
                    "Whole-image appearance regression. On ECUSTFD: MAE 59.96 g for 19 apples "
                    "and 36.72 g for 15 oranges. Scene composition affects predictions."),
    "dpf_nutrition": ("DPF-Nutrition", "dpf-food2k-609fe523",
                      "Whole-image RGB and learned relative depth. On ECUSTFD: MAE 36.92 g for 19 apples "
                      "and 70.02 g for 15 oranges. Overestimated all 150 evaluated small mandarins."),
    "moge2": ("MoGe-2 + 支承面椭球", "moge-2-vits-normal-74fbce0",
              "Uses the verified metric edge and visible depth; fills hidden volume with a support-plane "
              "ellipsoid. ECUSTFD calibrated top-view control: MAE 64.01 g for 6 apples."),
    "triposr": ("TripoSR", "triposr-5b52193",
                "Generated closed mesh, calibrated by verified silhouette area. Can express non-ellipsoidal "
                "shapes. ECUSTFD calibrated control: 5 of 6 outputs, MAE 65.21 g on the 5."),
    "wur_radial": ("WUR 苹果径向神经解码器", "wur-elstar-radial-v1",
                   "Learned approximate stem-axis shapes from six Elstar scans, scaled by verified silhouette. "
                   "Assumes a near top view from the stem side. ECUSTFD calibrated control: MAE 66.92 g on 6 apples."),
}

# These measurements come only from ECUSTFD development controls. New-source holdout
# results are recorded separately and do not rank this policy's candidates.
APPLE_PAIR_CONTROLS = (
    (("csic_ridge", "dpf_nutrition"), 19, 23.11),
    (("lian_dinov2", "dpf_nutrition"), 19, 28.57),
    (("csic_ridge", "wur_radial"), 6, 16.80),
    (("csic_ridge", "dpf_nutrition"), 6, 17.71),
    (("lian_dinov2", "wur_radial"), 6, 18.12),
    (("moge2", "wur_radial"), 6, 22.84),
    (("dpf_nutrition", "moge2"), 6, 26.37),
    (("csic_ridge", "moge2"), 6, 42.89),
    (("dpf_nutrition", "wur_radial"), 6, 45.02),
)


def _real_single_view(order):
    # A rejected side shot (or a review-only oblique shot) contributes no
    # measurements. It must not switch an unchanged first view to another model.
    return order.get("mode") == "real" and all(
        view.get("image_index") == 1 or
        (view.get("stage") in ("side", "oblique") and view.get("used") is False)
        for view in order.get("views", []))


def _geometry_interval(draft):
    center = draft.get("prediction_g")
    band = draft.get("range_g")
    if (type(center) not in (int, float) or not math.isfinite(center)
            or not 0.005 <= center <= orders.MAX_WEIGHT_G
            or not isinstance(band, (list, tuple)) or len(band) != 2
            or any(type(weight) not in (int, float) or not math.isfinite(weight) for weight in band)):
        return None
    low, high = band
    if not 0 <= low <= center <= high <= orders.MAX_WEIGHT_G or not low < high:
        return None
    return {
        "geometry_center_g": center, "geometry_range_g": [low, high],
        "allowed_bounds_g": [max(0.005, low - APPLE_MAX_ERROR_G), min(orders.MAX_WEIGHT_G, high + APPLE_MAX_ERROR_G)],
        "minimum_width_g": max(2 * APPLE_PAIR_MAE_G, min(high - low, center * 0.25)),
        "development_n": APPLE_RESIDUAL_N, "development_mae_g": APPLE_PAIR_MAE_G,
        "development_max_error_g": APPLE_MAX_ERROR_G,
    }


def _verified_coin(order, ref):
    import standard_sizes
    view = next((v for v in order.get("views", []) if v.get("image_index") == 1 and v.get("used")), {})
    choice = view.get("reference") or {}
    if (choice.get("placement") != "same_surface" or choice.get("plane")
            or choice.get("measurement_line") != ref.get("measurement_line")
            or choice.get("length_mm") != ref.get("length_mm")):
        return None
    spec = ref.get("product_spec") or {}
    if spec:
        code = spec.get("code")
        if (not str(code).startswith("cny") or spec.get("length_mm") != ref.get("length_mm")
                or spec not in standard_sizes.choices(code, choice)):
            return None
    elif (ref.get("source") != "user_measured_for_capture" or "硬币" not in ref.get("label", "")
          or not standard_sizes.choices("cny1", choice)):
        return None
    return choice.get("polygon")


def scene_input(order):
    """Return data from the stored first view. Reject states with newer view evidence."""
    if not _real_single_view(order) or order.get("status") not in ("awaiting_choice", "need_reference"):
        raise orders.Rejected(409, "请从现场订单已识别的单张首图发起双模型估重。")
    approximate = {}
    if order["status"] == "awaiting_choice":
        evidence = order.get("top_evidence") or {}
        if evidence.get("analysis_source") != "auto_model" or (order.get("draft") or {}).get("stage") != "first":
            raise orders.Rejected(409, "双模型估重需要通过质检的自动首图。")
        instances = evidence.get("instances") or []
        reference = evidence.get("reference") or {}
        if order.get("reference_policy") == "deepseek" and not orders.current_reference_input(reference):
            raise orders.Rejected(409, "请用当前参照流程确认这张照片后重新估重。")
        has_edge = (reference.get("measurement_line") and reference.get("length_mm", 0) > 0
                    and reference.get("scale_mm_per_px", 0) > 0)
        reference_state = "confirmed" if has_edge else "missing"
    else:
        history = order.get("observations") or []
        evidence = history[-1] if history else {}
        if evidence.get("stage") != "first" or evidence.get("analysis_source") != "auto_requested":
            raise orders.Rejected(409, "请先上传一张照片并自动识别果实。")
        instances = evidence.get("detected_instances") or []
        reference = {}
        reference_state = "candidates" if evidence.get("reference_options") else "missing"
        assist = evidence.get("reference_assist") or {}
        approximate = assist.get("approximate") or {}
        if approximate:
            selected = next((item for item in evidence.get("reference_options", [])
                             if item["id"] == assist.get("reference_id")), None)
            if selected:
                line, length = selected["measurement_line"], approximate["length_mm"]
                reference = {"measurement_line": line, "length_mm": length, "scale_mm_per_px": length / math.dist(*line)}
                reference_state = "approximate"

    quality = evidence.get("quality") or {}
    if not instances or any(quality.get(key) is not True for key in ("focus_ok", "exposure_ok")):
        raise orders.Rejected(422, "这张照片的果实识别或质检不足，请重拍后再运行双模型。")
    labels = {item.get("label") for item in instances}
    category = next(iter(labels)) if len(labels) == 1 else "mixed"
    if category not in {"apple", "orange", "banana", "mixed"}:
        category = "unknown"
    contours = [item.get("mask") or [] for item in instances]
    metrics = [orders.polygon_moments(contour) for contour in contours]
    if any(m["minor_diameter_px"] <= 0 for m in metrics):
        raise orders.Rejected(422, "果实轮廓缺少有效短轴，请重新采集。")
    ratios = [m["major_diameter_px"] / m["minor_diameter_px"] for m in metrics]
    circularities = [m["circularity"] for m in metrics]
    occluded_count = sum(item.get("occluded") is True for item in instances)
    regular = min(circularities) >= scene_router.MIN_ROUNDNESS and max(ratios) <= scene_router.MAX_ROUND_AXIS_RATIO
    features = {
        "category": category, "fruit_count": len(instances), "reference_state": reference_state,
        "shape": "regular" if regular else "irregular", "occluded_count": occluded_count,
        "max_axis_ratio": min(100.0, max(1.0, max(ratios))),
        "mean_circularity": min(1.0, max(0.0, sum(circularities) / len(circularities))),
    }
    scale = reference.get("scale_mm_per_px")
    draft = order.get("draft") or {}
    density = draft.get("density") or {}
    scene = {
        **features,
        "contour": contours[0] if len(contours) == 1 else None,
        "reference_line": reference.get("measurement_line"), "reference_mm": reference.get("length_mm"),
        "reference_input_version": reference.get("reference_input_version"),
        "density_g_ml": density.get("value_g_ml") or approximate.get("density_g_ml"),
        "reference_bounds_mm": approximate.get("bounds_mm"),
        "major_mm": metrics[0]["major_diameter_px"] * scale if scale and len(metrics) == 1 else None,
        "minor_mm": metrics[0]["minor_diameter_px"] * scale if scale and len(metrics) == 1 else None,
        "interval_evidence": None,
    }
    if (reference_state == "confirmed" and category == "apple" and len(contours) == 1
            and regular and not occluded_count):
        rim = _verified_coin(order, reference)
        if rim:
            scene["coin_rim"] = rim
    if (reference_state == "confirmed" and category in METRIC_PAIR_CATEGORIES and len(contours) == 1
            and not occluded_count and APPLE_INTERVAL_CALIBRATION_MODELS.issubset(candidates_for(scene))):
        scene["interval_evidence"] = _geometry_interval(draft)
    return scene


def candidates_for(scene):
    # Each retained method must describe the same complete object in the first view.
    if scene["category"] not in {"apple", "orange"} or scene["fruit_count"] != 1 or scene["occluded_count"]:
        return []
    eligible = {"lian_dinov2", "dpf_nutrition"}
    if scene["category"] in METRIC_PAIR_CATEGORIES and scene["reference_state"] in {"confirmed", "approximate"}:
        diameter = math.sqrt(scene["major_mm"] * scene["minor_mm"])
        lengths = scene.get("reference_bounds_mm") or [scene["reference_mm"]] * 2
        if (66.1265932636031 <= diameter * lengths[0] / scene["reference_mm"]
                <= diameter * lengths[1] / scene["reference_mm"] <= 129.021929307541):
            eligible.add("csic_ridge")
        eligible.add("triposr")
        if scene["shape"] == "regular":
            eligible.update(("moge2", "wur_radial"))
    installed = mass_pair_models.available_models()
    return [model for model in METHODS if model in eligible and model in installed]


def available():
    installed = mass_pair_models.available_models()
    return len(installed.intersection(METHODS)) >= 2 and bool(installed.intersection(METHODS.keys() - IMAGE_ONLY_METHODS))


def choose_pair(scene, candidates):
    cards = [{"id": key, "label": METHODS[key][0], "evidence": METHODS[key][2]} for key in candidates]
    scores = []
    if scene["category"] == "apple" and scene["reference_state"] == "confirmed" and scene["shape"] == "regular":
        scores = [{"models": list(pair), "n": count, "mae_g": error,
                   "cohort": "ECUSTFD calibrated top-view apples" if count == 19 else "nested 6-apple geometry subset"}
                  for pair, count, error in APPLE_PAIR_CONTROLS
                  if all(key in candidates for key in pair) and any(key not in IMAGE_ONLY_METHODS for key in pair)]
    return select_mass_pair(scene, cards, pair_scores=scores, interval_evidence=scene.get("interval_evidence"))


def _fallback(candidates, category, *, require_metric=False):
    # Prefer independent external mass evidence when the provider cannot return a valid pair.
    ranked = APPLE_FALLBACK_ORDER
    if category == "orange":
        ranked = ("lian_dinov2", "dpf_nutrition")
    compatible = [model for model in ranked if model in candidates]
    selected = compatible[:2]
    if require_metric and all(model in IMAGE_ONLY_METHODS for model in selected):
        selected[1] = next(model for model in compatible if model not in IMAGE_ONLY_METHODS)
    return selected


def _verified_interval(value, evidence, provider):
    if not isinstance(value, dict) or value.keys() != {"lower_g", "upper_g", "nominal_probability", "unit"}:
        return None
    low, high = value["lower_g"], value["upper_g"]
    floor, ceiling = evidence["allowed_bounds_g"]
    geometry_low, geometry_high = evidence["geometry_range_g"]
    if (value["unit"] != "g" or value["nominal_probability"] != 0.8
            or any(type(bound) not in (int, float) or not math.isfinite(bound) for bound in (low, high))
            or not floor <= low < high <= ceiling or high - low < evidence["minimum_width_g"]
            or high < geometry_low or low > geometry_high):
        return None
    return {**value, "source": provider, "calibrated": False, "evidence": evidence}


def _predict_model(key, photo, folder, scene, deadline=None):
    name, version, _ = METHODS[key]
    row = {"id": key, "label": name, "version": version, "prediction_g": None}
    uses_scale = key not in IMAGE_ONLY_METHODS
    if uses_scale and scene.get("reference_mm"):
        row["reference_mm"] = scene["reference_mm"]
    excluded = {"interval_evidence"}
    if key != "moge2":
        excluded.add("coin_rim")
    if not uses_scale:
        excluded.update({"reference_line", "reference_mm", "reference_bounds_mm", "major_mm", "minor_mm"})
    model_input = {field: value for field, value in scene.items() if field not in excluded}
    try:
        if deadline is None:
            grams = mass_pair_models.predict(key, photo, folder, model_input)
        else:
            grams = mass_pair_models.predict(key, photo, folder, model_input, timeout_seconds=deadline - time.monotonic())
        if isinstance(grams, dict) and key == "moge2" and scene.get("coin_rim"):
            row["_perspective"] = grams.get("perspective")
            grams = grams.get("mass_g")
        if type(grams) not in (int, float) or not math.isfinite(grams) or not 0.005 <= grams <= orders.MAX_WEIGHT_G:
            raise ValueError("Invalid weight")
        row["prediction_g"] = round(grams, 2)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        row["status"] = "failed"
    return row


def _retry_rank(key, accepted, require_metric):
    # Use development evidence for the retained model when there is a matching
    # pair. Prefer larger cohorts before comparing their residuals.
    controls = [(-count, error) for pair, count, error in APPLE_PAIR_CONTROLS
                if key in pair and any(model in pair for model in accepted)]
    lacks_metric = require_metric and not any(model not in IMAGE_ONLY_METHODS for model in accepted)
    return (lacks_metric and key in IMAGE_ONLY_METHODS, min(controls, default=(0, math.inf)),
            APPLE_FALLBACK_ORDER.index(key))


def _route_with_interval(selected, candidates, photo, folder, scene, interval, deadline):
    attempted = {}
    accepted = []
    remaining = [key for key in candidates if key not in selected]
    queue = list(selected)
    require_metric = scene["reference_state"] == "confirmed"
    while queue and time.monotonic() < deadline - 1:
        key = queue.pop(0)
        row = attempted[key] = _predict_model(key, photo, folder, scene, deadline)
        grams = row["prediction_g"]
        if grams is not None:
            row["within_interval"] = interval["lower_g"] <= grams <= interval["upper_g"]
            if row["within_interval"]:
                accepted.append(key)
        eligible = [pair for pair in combinations(accepted, 2)
                    if not require_metric or any(model not in IMAGE_ONLY_METHODS for model in pair)]
        if eligible:
            pair = min(eligible, key=lambda keys: abs(attempted[keys[0]]["prediction_g"] - attempted[keys[1]]["prediction_g"]))
            return [attempted[key] for key in pair], list(attempted.values())
        if not queue and remaining:
            alternate = min(remaining, key=lambda model: _retry_rank(model, accepted, require_metric))
            remaining.remove(alternate)
            queue.append(alternate)
    return [], list(attempted.values())


def _apply_coin_calibration(result):
    by_id = {r["id"]: r for r in result["models"]}
    data = by_id.get("moge2", {}).pop("_perspective", None)
    if not data or set(by_id) != {"moge2", "wur_radial"}:
        return
    corrected = {}
    for name, field in (("moge2", "depth_scale"), ("wur_radial", "shape_scale")):
        value, gain = by_id[name].get("prediction_g"), data.get(field)
        if not value or type(gain) not in (int, float) or not .65 < gain < 1.35:
            return
        grams = round(value * gain**3, 2)
        if not .005 <= grams <= orders.MAX_WEIGHT_G:
            return
        corrected[name] = grams
    for name, value in corrected.items():
        row = by_id[name]
        row["uncorrected_g"] = row["prediction_g"]
        row["prediction_g"] = value
    result["perspective"] = dict(data, method="coin_cone_v1")


def run_pair(scene, jpeg):
    deadline = time.monotonic() + PAIR_TIMEOUT_S
    candidates = candidates_for(scene)
    if scene.get("interval_evidence") and not APPLE_INTERVAL_CALIBRATION_MODELS.issubset(candidates):
        scene = dict(scene, interval_evidence=None)
    require_metric = scene["reference_state"] == "confirmed"
    result = {"source": "local", "cloud_status": "not_requested", "models": [],
              "prediction_g": None, "gap_g": None, "candidates": candidates,
              "policy_version": POLICY_VERSION,
              "reference_confirmed": scene["reference_state"] == "confirmed"}
    if scene["reference_state"] == "approximate":
        result.update(reference_bounds_mm=scene["reference_bounds_mm"], reference_mm=scene["reference_mm"])
    has_metric = any(model not in IMAGE_ONLY_METHODS for model in candidates)
    if len(candidates) < 2 or (require_metric and not has_metric):
        return dict(result, status="insufficient_candidates",
                    reason="本单的双模型组合需要两套兼容模型，并使用已确认的参照尺寸。"
                    if require_metric else "需要两套兼容模型才能合成估重。")
    advice = choose_pair(scene, candidates)
    selected = advice.get("selected") or []
    if (advice["status"] == "ok" and len(selected) == 2 and selected[0] != selected[1]
            and all(key in candidates for key in selected)
            and (not require_metric or any(key not in IMAGE_ONLY_METHODS for key in selected))):
        result.update(source=advice["provider"], cloud_model=advice.get("model"), reason=advice["reason"])
    else:
        selected = _fallback(candidates, scene["category"], require_metric=require_metric)
        result["reason"] = "按称重验证记录和参照适用条件选取两套本地模型。"
    result["cloud_status"] = advice["status"]
    result["selected"] = selected
    interval = None
    evidence = scene.get("interval_evidence")
    if evidence:
        proposed = advice.get("prediction_interval") if advice["status"] == "ok" else None
        interval = _verified_interval(proposed, evidence, advice.get("provider"))
        if interval is None:
            result["interval_status"] = "invalid" if proposed is not None else "unavailable"
    with tempfile.TemporaryDirectory(prefix="fruit-mass-pair-") as temporary:
        folder = Path(temporary)
        photo = folder / "first.jpg"
        photo.write_bytes(jpeg)
        if interval:
            # An interval already constrains the model outputs. Never change
            # one of those weights after its acceptance check.
            scene = {k: v for k, v in scene.items() if k != "coin_rim"}
            models, attempted = _route_with_interval(selected, candidates, photo, folder, scene, interval, deadline)
            result.update(prediction_interval=interval, interval_status="active", initial_selected=selected,
                          attempted_models=attempted, models=models, selected=[row["id"] for row in models])
            if not models:
                return dict(result, status="interval_unresolved", reason="本次未得到一致的双模型估重，请重拍。")
        else:
            result["models"] = [_predict_model(key, photo, folder, scene) for key in selected]
            _apply_coin_calibration(result)
    values = [row["prediction_g"] for row in result["models"]]
    if any(value is None for value in values):
        return dict(result, status="prediction_failed", reason="入选模型有运行失败，本次没有双模型均值。")
    first, second = values
    return dict(result, status="estimated", prediction_g=round(math.fsum(values) / 2, 2),
                gap_g=round(abs(first - second), 2))


def _provider_identity():
    default = "deepseek" if os.getenv("DEEPSEEK_API_KEY", "").strip() else "none"
    provider = scene_router_cloud._env("PROVIDER", default).lower()
    if provider not in scene_router_cloud._PROVIDERS:
        return provider,
    settings = scene_router_cloud._settings(provider, mass_pair=True)
    if settings is None:
        return provider, "invalid_config"
    url, key, model, timeout, _ = settings
    return provider, url, model, timeout, hashlib.sha256(key.encode("ascii")).hexdigest()


def binding(scene, image_id):
    identity = [POLICY_VERSION, scene, image_id, mass_pair_models.runtime_signature(), _provider_identity()]
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
