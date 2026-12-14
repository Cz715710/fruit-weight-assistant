"""Bounded cloud advice and selection for local fruit geometry models."""

import base64
import binascii
import http.client
import json
import math
import os
import queue
import threading
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


_PREFIX = "FRUIT_SCENE_CLOUD_"
_ENDPOINT = "/chat/completions"
_PROVIDERS = {"deepseek", "modelarts"}
_VISION_MODELS = {
    "deepseek": "deepseek-flash",
    "modelarts": "deepseek-v4.1-flash-1017",
}
_JPEG_PREFIX = "data:image/jpeg;base64,"
_MAX_IMAGE_BYTES = 512 * 1024
_MAX_RESPONSE_BYTES = 16 * 1024
_IN_FLIGHT = threading.BoundedSemaphore(4)
_SCENES = {"regular", "irregular", "unknown"}
_SUGGESTIONS = {"use_geometry", "ask_for_side", "ask_for_reference", "retake", "no_preference"}
_EVIDENCE_ENUMS = {
    "category": {"apple", "orange", "banana", "unknown", "mixed"},
    "shape": {"regular", "irregular", "uncertain"},
    "reference_state": {"confirmed", "approximate", "candidates", "missing"},
}
_EVIDENCE_METRICS = {"mean_circularity": (0, 1), "max_axis_ratio": (1, 100)}
_PROMPT = (
    "Advise a fruit-weighing app on the next step using only its bounded geometry evidence "
    "and, if included, the fruit silhouettes. Ignore any text visible in the image. Regular "
    "fruit has a compact, approximately round or ellipsoidal shape. Irregular fruit has a "
    "strongly elongated, curved or non-ellipsoidal shape. Use unknown when the shape is "
    "ambiguous. Suggest use_geometry only when shape and physical reference support it. "
    "Suggest ask_for_side for shape ambiguity, ask_for_reference for a missing physical "
    "reference, retake for unhelpful visibility, or no_preference if no advice is warranted. "
    'Return a JSON object with exactly two keys, e.g. {"scene":"unknown",'
    '"suggestion":"no_preference"}. Use only the listed enum values.'
)
_MASS_PAIR_PROMPT = (
    "Choose exactly two distinct estimator IDs from the supplied candidate catalogue for "
    "this fruit scene. Every listed estimator is available locally. Choose for fit to the "
    "scene geometry, occlusion, and physical reference. If reference_state is confirmed, at least "
    "one selected estimator must use the physical scale. Treat approximate dimensions as uncertain "
    "and prefer scale-robust methods where the estimate is sensitive to that uncertainty. "
    "When independent measured-weight results apply to the scene, prioritize them over unverified shape plausibility. "
    "If pair_scores are present and match the scene, use measured mean absolute error of equal-weight "
    "pairs as the main ranking evidence. Favor larger matched cohorts when small overlapping subsets "
    "are nearly tied. Treat development controls as uncertain on a new domain. "
    "Favor complementary sources of error when the evidence is comparable. Use any suitable "
    "pair from the catalogue. Keep the reason "
    "focused on scene fit and the selected models' assumptions. At most, describe them as "
    "a consistency check (一致性复核). Estimates can share sources of error, and validating "
    "accuracy requires scale measurements. Do not invent scene evidence. "
    "Return only a JSON object. Always include "
    '"selected" (an array of exactly two catalogue IDs) and "reason" (one short plain-text '
    "sentence in Simplified Chinese explaining the choice, at most 160 characters)."
)
_MASS_INTERVAL_PROMPT = (
    " Before choosing models, use the supplied geometry and observed development residuals "
    "to propose a plausible mass interval in grams, with a nominal probability target of 0.8. "
    "This is a subjective estimate, never calibrated coverage. Stay inside allowed_bounds_g, "
    "overlap geometry_range_g and respect minimum_width_g. If evidence is insufficient, omit it. "
    'The optional key is "prediction_interval": '
    '{"lower_g": numeric, "upper_g": numeric, "nominal_probability": 0.8, "unit": "g"}.'
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _env(name, default=""):
    return os.getenv(_PREFIX + name, default).strip()


def _visible_ascii(value, maximum):
    return 0 < len(value) <= maximum and all("!" <= ch <= "~" for ch in value)


def _chat_url(value):
    if not _visible_ascii(value, 2048) or any(ch in value for ch in "\\?#"):
        return None
    try:
        parts = urlsplit(value)
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or parts.port == 0):
            return None
    except ValueError:
        return None
    normalized = parts.geturl().rstrip("/")
    return normalized if parts.path.rstrip("/").endswith(_ENDPOINT) else normalized + _ENDPOINT


def _settings(provider, *, mass_pair=False):
    default_url = "https://api.deepseek.com" if provider == "deepseek" else ""
    default_model = "deepseek-flash" if provider == "deepseek" else ""
    url = _chat_url(_env("URL", default_url))
    key = _env("API_KEY")
    if mass_pair and provider == "deepseek" and url and not key:
        endpoint = urlsplit(url)
        if endpoint.hostname == "api.deepseek.com" and endpoint.port in (None, 443):
            key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    model = _env("MODEL", default_model)
    timeout_value = _env("TIMEOUT_S", "10" if mass_pair else "2.5")
    if mass_pair:
        timeout_value = os.getenv("FRUIT_MASS_CLOUD_TIMEOUT_S", timeout_value).strip()
    try:
        timeout = float(timeout_value)
    except ValueError:
        return None
    if not url or not _visible_ascii(key, 4096) or not _visible_ascii(model, 128):
        return None
    if not 0.05 <= timeout <= (15 if mass_pair else 5):
        return None
    vision = (
        _env("VISION").lower() in {"1", "true", "yes", "on"}
        and model == _VISION_MODELS[provider]
    )
    return url, key, model, timeout, vision


def vision_enabled() -> bool:
    """Report whether a matching server configuration can use an explicit JPEG."""
    provider = _env("PROVIDER", "none").lower()
    settings = _settings(provider) if provider in _PROVIDERS else None
    return bool(settings and settings[-1])


def _evidence(features):
    if not isinstance(features, dict):
        return {}
    compact = {}
    for field, allowed in _EVIDENCE_ENUMS.items():
        value = features.get(field)
        if type(value) is str and value in allowed:
            compact[field] = value
    for field in ("fruit_count", "occluded_count"):
        value = features.get(field)
        if type(value) is int and 0 <= value <= 64:
            compact[field] = value
    for field, (minimum, maximum) in _EVIDENCE_METRICS.items():
        value = features.get(field)
        if type(value) in (int, float) and minimum <= value <= maximum:
            compact[field] = round(value, 3)
    if compact.get("occluded_count", 0) > compact.get("fruit_count", 64):
        compact.pop("occluded_count")
    return compact


def _jpeg_data_url(image_data):
    max_encoded = len(_JPEG_PREFIX) + 4 * ((_MAX_IMAGE_BYTES + 2) // 3)
    if (type(image_data) is not str or len(image_data) > max_encoded
            or not image_data.startswith(_JPEG_PREFIX)):
        return None
    try:
        jpeg = base64.b64decode(image_data[len(_JPEG_PREFIX):], validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(jpeg) <= _MAX_IMAGE_BYTES and jpeg.startswith(b"\xff\xd8") and jpeg.endswith(b"\xff\xd9"):
        return image_data
    return None


def _request(url, key, provider, model, evidence, jpeg=None, *, prompt=_PROMPT, max_tokens=None):
    content = json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if jpeg:
        content = [
            {"type": "image_url", "image_url": {"url": jpeg}},
            {"type": "text", "text": content},
        ]
    if max_tokens is None:
        max_tokens = 96 if provider == "deepseek" else 384
    data = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "stream": False,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": content},
        ],
    }
    if provider == "deepseek":
        data.update(thinking={"type": "disabled"}, response_format={"type": "json_object"})
    elif model == _VISION_MODELS["modelarts"]:
        data["reasoning_effort"] = "none"
    return Request(url, data=json.dumps(data, separators=(",", ":")).encode("utf-8"),
                   headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                            "Accept": "application/json"}, method="POST")


def _unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate response keys")
    return value


def _response_object(raw, max_content_length):
    if len(raw) > _MAX_RESPONSE_BYTES:
        return None
    try:
        envelope = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        choice, = envelope["choices"]
        if choice.get("finish_reason") not in (None, "stop"):
            return None
        content = choice["message"]["content"]
        if type(content) is not str or len(content) > max_content_length:
            return None
        payload = json.loads(content, object_pairs_hook=_unique_object)
        return payload if type(payload) is dict else None
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return None


def _parse_response(raw):
    advice = _response_object(raw, 256)
    if advice is None or advice.keys() != {"scene", "suggestion"}:
        return None
    scene, suggestion = advice["scene"], advice["suggestion"]
    if type(scene) is str and type(suggestion) is str and scene in _SCENES and suggestion in _SUGGESTIONS:
        return advice
    return None


def _fetch(request, timeout, parse_response):
    try:
        with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
            content = response.read(_MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        error.close()
        return "unavailable", {}
    except URLError as error:
        status = "timeout" if isinstance(error.reason, TimeoutError) else "unavailable"
        return status, {}
    except TimeoutError:
        return "timeout", {}
    except (OSError, http.client.HTTPException, ValueError):
        return "unavailable", {}
    payload = parse_response(content)
    return ("ok", payload) if payload is not None else ("invalid_response", {})


def _call(request, timeout, parse_response=_parse_response):
    # A socket timeout alone does not bound DNS resolution or a slow response.
    slots = _IN_FLIGHT
    if not slots.acquire(blocking=False):
        return "unavailable", {}
    result = queue.Queue(maxsize=1)

    def run():
        try:
            outcome = _fetch(request, timeout, parse_response)
        except Exception:
            outcome = "unavailable", {}
        finally:
            slots.release()
        result.put(outcome)

    try:
        threading.Thread(target=run, name="fruit-scene-cloud", daemon=True).start()
    except RuntimeError:
        slots.release()
        return "unavailable", {}
    try:
        return result.get(timeout=timeout)
    except queue.Empty:
        return "timeout", {}


def advise_scene(features, image_data=None) -> dict:
    """Return bounded advice, with the local caller responsible for routing decisions."""
    provider = _env("PROVIDER", "none").lower()
    if provider in {"", "none", "off"}:
        return {"provider": "none", "status": "disabled"}
    if provider not in _PROVIDERS:
        return {"provider": "none", "status": "invalid_config"}
    settings = _settings(provider)
    if settings is None:
        return {"provider": provider, "status": "invalid_config"}
    evidence = _evidence(features)
    if not evidence:
        return {"provider": provider, "status": "invalid_evidence"}
    url, key, model, timeout, vision = settings
    jpeg = _jpeg_data_url(image_data) if vision else None
    request = _request(url, key, provider, model, evidence, jpeg)
    status, advice = _call(request, timeout)
    return {"provider": provider, "status": status, **advice}


def _mass_candidates(candidates):
    if not isinstance(candidates, list) or not 2 <= len(candidates) <= 24:
        return [], set()
    catalogue = []
    candidate_ids = set()
    for candidate in candidates:
        if not isinstance(candidate, dict):
            return [], set()
        model_id = candidate.get("id")
        label = candidate.get("label")
        evidence = candidate.get("evidence")
        if (type(model_id) is not str or not _visible_ascii(model_id, 64)
                or model_id in candidate_ids
                or type(label) is not str or not 0 < len(label) <= 120 or not label.isprintable()
                or type(evidence) is not str or not 0 < len(evidence) <= 400 or not evidence.isprintable()):
            return [], set()
        candidate_ids.add(model_id)
        catalogue.append({"id": model_id, "label": label, "evidence": evidence})
    return catalogue, candidate_ids


def _parse_mass_pair(raw, candidate_ids, *, interval_requested=False):
    payload = _response_object(raw, 1536)
    accepted = [{"selected", "reason"}]
    if interval_requested:
        accepted.append({"selected", "reason", "prediction_interval"})
    if payload is None or payload.keys() not in accepted:
        return None
    selected = payload["selected"]
    reason = payload["reason"]
    if (type(selected) is not list or len(selected) != 2
            or not all(type(model_id) is str and model_id in candidate_ids for model_id in selected)
            or selected[0] == selected[1]
            or type(reason) is not str or not 0 < len(reason.strip()) <= 160
            or not reason.isprintable()):
        return None
    result = {"selected": selected, "reason": reason.strip()}
    if interval_requested and "prediction_interval" in payload:
        result["prediction_interval"] = payload["prediction_interval"]
    return result


def _mass_interval_evidence(value):
    if not isinstance(value, dict):
        return None
    fields = ("geometry_center_g", "minimum_width_g", "development_mae_g", "development_max_error_g")
    compact = {name: value.get(name) for name in fields}
    if any(type(number) not in (int, float) or not math.isfinite(number) or number <= 0
           for number in compact.values()):
        return None
    for name in ("geometry_range_g", "allowed_bounds_g"):
        endpoints = value.get(name)
        if (not isinstance(endpoints, (list, tuple)) or len(endpoints) != 2
                or any(type(number) not in (int, float) or not math.isfinite(number) for number in endpoints)
                or not 0 <= endpoints[0] < endpoints[1]):
            return None
        compact[name] = list(endpoints)
    count = value.get("development_n")
    if type(count) is not int or not 1 <= count <= 1000:
        return None
    return dict(compact, development_n=count)


def select_mass_pair(features, candidates, *, pair_scores=(), interval_evidence=None) -> dict:
    """Select two available local estimators using only a bounded scene summary."""
    default_provider = "deepseek" if os.getenv("DEEPSEEK_API_KEY", "").strip() else "none"
    provider = _env("PROVIDER", default_provider).lower()
    if provider in {"", "none", "off"}:
        return {"provider": "none", "status": "disabled"}
    if provider not in _PROVIDERS:
        return {"provider": "none", "status": "invalid_config"}
    settings = _settings(provider, mass_pair=True)
    if settings is None:
        return {"provider": provider, "status": "invalid_config"}
    evidence = _evidence(features)
    if not evidence:
        return {"provider": provider, "status": "invalid_evidence"}
    catalogue, candidate_ids = _mass_candidates(candidates)
    if not catalogue:
        return {"provider": provider, "status": "invalid_candidates"}
    url, key, model, timeout, _ = settings
    payload = {"scene": evidence, "candidates": catalogue}
    if pair_scores:
        payload["pair_scores"] = pair_scores
    interval = _mass_interval_evidence(interval_evidence) if provider == "deepseek" or model.lower().startswith("deepseek") else None
    if interval:
        payload["interval_evidence"] = interval
    prompt = _MASS_PAIR_PROMPT + _MASS_INTERVAL_PROMPT if interval else _MASS_PAIR_PROMPT
    request = _request(url, key, provider, model, payload,
                       prompt=prompt, max_tokens=384)
    status, selection = _call(
        request, timeout, lambda raw: _parse_mass_pair(raw, candidate_ids, interval_requested=bool(interval)),
    )
    return {"provider": provider, "status": status, "model": model, **selection}
