"""Optional Redis cache for derived evidence only. Orders and consent live in SQL."""
import functools
import hashlib
import hmac
import json
import math
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit


_TTL = {"spec": 1800, "dialogue": 600, "vision": 300, "mass": 180}
_LIMIT = 256 * 1024
_LOCAL_KEY = os.urandom(32)
_LOCK = threading.Lock()
_COUNTS = Counter()
_retry_at = 0.0
_PRIVATE = {"image", "image_base64", "image_data", "photo", "jpeg", "crops", "token",
            "capture_token", "access_token", "api_key", "password", "authorization", "secret"}
_SENSITIVE_TEXT = re.compile(r"data:image/|\bsk-[\w-]{12,}|\bbearer\s+\S+|\b(?:rediss?|postgresql)://"
                             r"|-----BEGIN [\w ]*PRIVATE KEY-----", re.I)


def _configured():
    return bool(os.getenv("FRUIT_REDIS_URL") or os.getenv("FRUIT_REDIS_URL_FILE"))


def status():
    """Local telemetry. Does not contact Redis or disclose connection details."""
    with _LOCK:
        return {"configured": _configured(), "cooldown": time.monotonic() < _retry_at,
                "counts": dict(_COUNTS)}


def _record(event):
    with _LOCK:
        _COUNTS[event] += 1


def _failed():
    global _retry_at
    with _LOCK:
        _COUNTS["errors"] += 1
        _retry_at = time.monotonic() + 4


@functools.lru_cache(maxsize=1)
def _client(url, ca):
    import redis
    from redis.backoff import NoBackoff
    from redis.retry import Retry

    parsed = urlsplit(url)
    if (parsed.scheme not in {"redis", "rediss"} or not parsed.hostname
            or parsed.query or parsed.fragment or
            (not parsed.password and parsed.hostname not in {"127.0.0.1", "localhost", "::1"})):
        raise ValueError("Invalid Redis endpoint")
    tls = {}
    if parsed.scheme == "rediss":
        tls = dict(ssl_cert_reqs="required", ssl_check_hostname=True, ssl_ca_certs=ca or None)
    elif ca:
        raise ValueError("CA bundle requires rediss")
    return redis.Redis.from_url(url, socket_timeout=0.25, socket_connect_timeout=0.25,
                                max_connections=16, retry=Retry(NoBackoff(), 0), **tls)


def _resources():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    url, filename = os.getenv("FRUIT_REDIS_URL"), os.getenv("FRUIT_REDIS_URL_FILE")
    if filename:
        if url:
            raise ValueError("Configure one Redis endpoint")
        url = Path(filename).read_text(encoding="utf-8-sig").strip()
    secret = os.getenv("FRUIT_CACHE_KEY_FILE")
    key = Path(secret).read_bytes() if secret else _LOCAL_KEY
    if len(key) < 32:
        raise ValueError("Invalid cache encryption key")
    return (_client(url, os.getenv("FRUIT_REDIS_CA_FILE")),
            hmac.digest(key, b"fruit:index", "sha256"),
            AESGCM(hmac.digest(key, b"fruit:values", "sha256")))


def probe():
    """Explicit connectivity check for operators. No data is written."""
    if not _configured():
        return False
    try:
        return bool(_resources()[0].ping())
    except Exception:
        _failed()
        return False


def _json(data):
    return json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


@functools.lru_cache(maxsize=1)
def _revision():

    digest = hashlib.sha256()
    for name in ("dcs_cache", "reference_assistant", "reference_assistant_cloud",
                 "reference_dialogue", "standard_sizes", "vision", "mass_router", "mass_pair_models"):
        digest.update(Path(__file__).with_name(name + ".py").read_bytes())
    return digest.hexdigest()


def _safe(data):
    if isinstance(data, dict):
        return all(isinstance(k, str) and k.lower() not in _PRIVATE and _safe(v)
                   for k, v in data.items())
    if isinstance(data, (list, tuple)):
        return all(_safe(v) for v in data)
    if isinstance(data, str):
        return len(data) <= 4096 and not _SENSITIVE_TEXT.search(data)
    return data is None or isinstance(data, (int, float, bool))


class _Entry:
    def __init__(self, kind, inputs):
        self.client, index, self.cipher = _resources()
        self.kind = kind
        identity = _json([_revision(), os.getenv("FRUIT_CACHE_VERSION", ""), kind, inputs])
        tag = hmac.digest(index, identity, "sha256").hex()
        self.key = f"fruit:v1:{kind}:{tag}".encode("ascii")

    def read(self):
        try:
            blob = self.client.getrange(self.key, 0, _LIMIT)
        except Exception:
            _failed()
            return None
        if blob and len(blob) <= _LIMIT:
            try:
                plain = self.cipher.decrypt(blob[:12], blob[12:], self.key)
                created, value = json.loads(plain)
                if 0 <= time.time() - created < _TTL[self.kind] and isinstance(value, dict):
                    _record(self.kind + "_hits")
                    return value
            except Exception:
                _record(self.kind + "_invalid")
        _record(self.kind + "_misses")
        return None

    def write(self, value):
        try:
            if not _safe(value):
                return
            plain = _json([time.time(), value])
            if len(plain) + 28 > _LIMIT:
                return
            nonce = os.urandom(12)
            blob = nonce + self.cipher.encrypt(nonce, plain, self.key)
            if self.client.set(self.key, blob, ex=_TTL[self.kind]):
                _record(self.kind + "_writes")
        except Exception:
            _failed()


def _entry(kind, identity):
    if not _configured() or time.monotonic() < _retry_at:
        return None
    try:
        return _Entry(kind, identity())
    except Exception:
        _failed()
        return None


def _remember(entry, produce, valid):

    if entry:
        cached = entry.read()
        if cached is not None:
            return cached
    value = produce()
    if entry and time.monotonic() >= _retry_at and isinstance(value, dict):
        try:
            if valid(value):
                entry.write(value)
        except Exception:
            _record(entry.kind + "_skipped")
    return value


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def reference_spec(brand, model, axis, component, produce):
    entry = _entry("spec", lambda: [brand, model, axis, component])
    return _remember(entry, produce, lambda spec: _positive(spec.get("length_mm"))
                     and all(spec.get(k) for k in ("source_url", "source_title", "evidence", "retrieved_at")))


def dialogue(pending, previous, project, *, warm=False):

    token = pending.get("capture_token")
    entry = None
    if (token and pending.get("reference_input_version") and pending.get("reference_vision_signature")
            and previous.get("capture_token") == token and previous.get("guided")
            and previous.get("dialogue_id") and previous.get("selection_revision")
            and previous.get("reference_input_version") == pending.get("reference_input_version")):
        entry = _entry("dialogue", lambda: [
            pending.get("reference_vision_signature"),
            {k: v for k, v in previous.items() if k not in {"scene_choices", "_extra_options"}},
        ])
    if warm:
        if entry:
            try:
                entry.write(project(previous))
            except Exception:
                _record("dialogue_skipped")
        return
    return _remember(entry, lambda: project(previous), bool)


def mass_pair(order_id, fingerprint, produce, *, current_binding=None):

    entry = _entry("mass", lambda: [order_id, fingerprint]) if order_id and fingerprint else None

    def valid(route):
        models = route.get("models")
        if current_binding is not None and current_binding() != fingerprint:
            return False
        return (route.get("status") == "estimated" and route.get("reference_confirmed") is True
                and route.get("cloud_status") in {"ok", "disabled", "not_requested"}
                and _positive(route.get("prediction_g")) and isinstance(models, list) and len(models) == 2
                and all(isinstance(m, dict) and m.get("version") and _positive(m.get("prediction_g"))
                        for m in models))

    return _remember(entry, produce, valid)


def _vision_runtime(vision):
    settings = {k: os.getenv(k) for k in ("FRUIT_MAX_INSTANCES", "FRUIT_MAX_MASK_POINTS",
                                          "FRUIT_OVEREXPOSED_RATIO", "FRUIT_UNDEREXPOSED_RATIO",
                                          "FRUIT_DYNAMIC_RANGE_MIN")}
    files = []
    for variable in ("FRUIT_RTDETR_DIR", "FRUIT_SAM2_DIR", "FRUIT_YOLOS_DIR"):
        path = os.getenv(variable, "").strip()
        if not path and variable == "FRUIT_YOLOS_DIR":
            path = "models/fruit-yolos"
        if path:
            folder = vision.ROOT / path
            if folder.is_file():
                folder = folder.parent
            for name in ("*.safetensors", "*processor*.json"):
                for asset in sorted(folder.glob(name)):
                    stamp = asset.stat()
                    files.append((str(asset.resolve()), stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns))
    return vision.reference_runtime_signature(), settings, files


def analyze(order_id, image, width, height, body, catalog, config):
    import vision


    if not order_id or body.get("suggest_references") is not True or body.get("expanded_recognition") is True:
        return vision.analyze(image, width, height, body, catalog, config)

    def identity():
        return [order_id, hashlib.sha256(image).hexdigest(), width, height, body.get("stage"),
                body.get("species", "apple"), catalog, config, _vision_runtime(vision)]

    entry = _entry("vision", identity)
    if not entry:
        return vision.analyze(image, width, height, body, catalog, config)
    cached = entry.read()
    if cached:
        if "selection" in cached:
            raise vision.VisionRejected(422, cached["message"], persist_state="need_reference",
                                        data=cached["selection"])
        return cached["evidence"]

    def save_if_current(value):
        updated = _entry("vision", identity)
        if updated and updated.key == entry.key:
            entry.write(value)

    try:
        evidence = vision.analyze(image, width, height, body, catalog, config)
    except vision.VisionRejected as error:

        data = error.data
        if (error.status == 422 and error.persist_state == "need_reference"
                and data.get("vision_status") == "reference_selection"
                and data.get("model_version") and data.get("detected_instances")):
            save_if_current({"selection": data, "message": str(error)})
        raise
    if (isinstance(evidence, dict) and evidence.get("vision_status") == "ok"
            and evidence.get("model_version") and evidence.get("instances")):
        save_if_current({"evidence": evidence})
    return evidence
