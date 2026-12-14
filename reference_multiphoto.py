"""Combine identity clues for one selected reference. The caller binds photos to an order and capture.

The target occupies a selected region in the measurement photo. Detail images identify that object.
No physical lengths, reference lines, or geometry enter or leave this module.
"""

import hashlib
import math
import unicodedata
from functools import lru_cache

import product_specs
import reference_clues


FIELDS = {"brand": "brand_hints", "model": "model_hints", "barcode": "barcodes"}
MAX_DETAILS = 3


def _text(value):
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFKC", value).strip().split())


@lru_cache(maxsize=512)
def _catalog_variants(field, value):
    """Only local identifier searches are permitted here. No item URLs, dimensions or seller lookup."""
    result = product_specs.search({field: value})
    return frozenset((c["product_id"], c["sku"], c["brand"], c["model"])
                     for c in result["candidates"])


def _identity(field, value):
    text = _text(value)
    if not text or len(text) > 120:
        return "", ""
    if field == "barcode":
        gtin = product_specs._gtin(text)
        return gtin, gtin
    variants = _catalog_variants(field, text)
    position = {"sku": 1, "brand": 2, "model": 3}[field]
    labels = {row[position] for row in variants}
    canonical = next(iter(labels)) if len(labels) == 1 else text
    return canonical.casefold(), canonical


def _record(store, field, raw, source):
    key, value = _identity(field, raw)
    if not key:
        return
    choices = store.setdefault(field, {})
    option = choices.setdefault(key, {"value": value, "sources": []})
    if source not in option["sources"]:
        option["sources"].append(source)


def _evaluate(store):
    suggestions, conflicts = {}, []
    for field, choices in store.items():
        if len(choices) > 1:
            conflicts.append({"field": field, "reason": "multiple_values", "choices": list(choices.values())})
        elif choices:
            suggestions[field] = next(iter(choices.values()))["value"]
    known = {f: _catalog_variants(f, v) for f, v in suggestions.items()}
    known_fields = [f for f in known if known[f]]
    if len(known_fields) > 1 and not set.intersection(*(set(known[f]) for f in known_fields)):
        conflicts.append({"field": "identity", "reason": "catalog_identifiers_disagree",
                          "fields": known_fields, "values": {f: suggestions[f] for f in known_fields}})
    # Once the manufacturer identifies a barcode/SKU, an unrecognised brand or model qualifier
    # should not be silently dropped. The missing association merits human review.
    specific = any(f in known_fields for f in ("barcode", "sku"))
    unresolved = [f for f in ("brand", "model") if f in known and not known[f]]
    if specific and unresolved:
        conflicts.append({"field": "identity", "reason": "unverified_catalog_qualifier",
                          "fields": known_fields + unresolved, "values": dict(suggestions)})
    return ({} if conflicts else suggestions), conflicts


def _valid_region(polygon):
    if not isinstance(polygon, (list, tuple)) or not 3 <= len(polygon) <= 2048:
        return False
    if not all(isinstance(p, (list, tuple)) and len(p) == 2 and all(
            type(x) in (float, int) and math.isfinite(x) for x in p) for p in polygon):
        return False
    area = sum(a[0]*b[1] - b[0]*a[1] for a,b in zip(polygon, polygon[1:] + polygon[:1]))
    return math.isfinite(area) and abs(area) >= 1


def collect(target_image, target_polygon, detail_images=(), *, reader=None):
    """Read the selected target crop and up to three detail JPEG byte strings. Never persist images.

    photos records every supplied input. Repeated byte content contributes one source of evidence,
    even when a crop in the target and an uploaded copy of that entire target image could differ.
    suggested_query is empty on identity conflicts. Row-level clues remain available to the user.
    """
    if not isinstance(detail_images, (tuple, list)) or len(detail_images) > MAX_DETAILS:
        raise ValueError("每次规格查询最多接收三张细节照")
    if any(not isinstance(d, (bytes, bytearray, memoryview)) or not d for d in detail_images):
        raise ValueError("细节照片须为已解码的非空 JPEG 字节")
    if target_image is not None and not isinstance(target_image, (bytes, bytearray, memoryview)):
        raise ValueError("目标照片须为 JPEG 字节或空值")
    parse_image = reader if reader is not None else reference_clues.from_jpeg
    inputs = [("target", "target", target_image, target_polygon)]
    inputs.extend((f"detail-{i}", "detail", data, None) for i, data in enumerate(detail_images, 1))
    photos, store, seen = [], {}, {}
    for photo_id, role, data, polygon in inputs:
        sha = hashlib.sha256(data).hexdigest() if data else None
        photo = {"photo_id": photo_id, "role": role, "sha256": sha,
                 "scope": "selected_reference_region" if role == "target" else "identity_detail",
                 "ocr_status": "not_run", "brand_hints": [], "model_hints": [], "barcodes": []}
        photos.append(photo)
        if not sha:
            photo["status"] = "no_image"
            continue
        if sha in seen:
            photo.update(status="duplicate", duplicate_of=seen[sha])
            continue
        seen[sha] = photo_id
        if role == "target" and not _valid_region(polygon):
            photo["status"] = "no_target_region"
            continue
        clues = parse_image(bytes(data), polygon)
        photo["status"] = clues.get("status", "unavailable")
        photo["ocr_status"] = clues.get("ocr_status", "not_run")
        if photo["status"] != "ok":
            continue
        text_lines = clues.get("text_lines")
        if isinstance(text_lines, list):
            photo["text_lines"] = [line[:160] for line in text_lines[:12] if isinstance(line, str) and line.strip()]
        for field, name in FIELDS.items():
            values = clues.get(name, [])
            if not isinstance(values, (tuple, list)):
                continue
            for raw in values:
                if not _identity(field, raw)[0]:
                    continue
                if raw not in photo[name]:
                    photo[name].append(raw)
                _record(store, field, raw, photo_id)
    suggested, conflicts = _evaluate(store)
    candidates = {f: list(options.values()) for f, options in store.items()}
    supported = bool(suggested) and all(_catalog_variants(f, v) for f, v in suggested.items())
    statuses = {p["ocr_status"] for p in photos if p["status"] not in ("duplicate", "no_image", "no_target_region")}
    ocr_status = "ok" if "ok" in statuses else (
        next(iter(statuses)) if len(statuses) == 1 else ("mixed" if statuses else "not_run"))
    result = {"status": "conflict" if conflicts else ("ok" if suggested else "no_clues"),
              "identity_only": True, "ocr_status": ocr_status, "photos": photos,
              "catalog_consistency": "conflict" if conflicts else ("consistent" if supported else "unverified"),
              "suggested_query": suggested, "identity_evidence": candidates, "conflicts": conflicts}
    result.update({name: [c["value"] for c in candidates.get(field, [])] for field, name in FIELDS.items()})
    return result


def apply_to_query(query, clues):
    """Merge already-bound photo evidence with the entered identifiers. Never override an explicit field.

    A conflict returns the original query for display/correction only. The caller must not submit
    that query as a confirmed match. Product layers, units and measurement edges come from query only.
    """
    if not isinstance(query, dict) or not isinstance(clues, dict):
        raise ValueError("需要规格查询和同单照片线索")
    result = dict(query)
    if clues.get("status") == "conflict":
        return {"status": "conflict", "query": result, "conflicts": clues["conflicts"]}
    store, invalid = {}, []
    for field, options in clues.get("identity_evidence", {}).items():
        if field in FIELDS:
            for option in options:
                for source in option["sources"]:
                    _record(store, field, option["value"], source)
    for field, keys in (("brand", ("brand",)), ("model", ("model",)), ("barcode", ("barcode","gtin")),
                        ("sku", ("sku","part_number"))):
        for key in keys:
            if result.get(key) in (None, ""):
                continue
            value = result[key]
            if not _identity(field, value)[0]:
                reason = "invalid_entered_barcode" if field == "barcode" else "invalid_entered_identity"
                invalid.append({"field": field, "reason": reason, "source": "user"})
                continue
            _record(store, field, value, "user")
    free_text = _text(result.get("query") or result.get("q") or result.get("keyword"))
    if free_text:
        if _catalog_variants("sku", free_text):
            _record(store, "sku", free_text, "user_query")
        elif product_specs._gtin(free_text):
            _record(store, "barcode", free_text, "user_query")
        else:
            for brand, model in product_specs.identification_from_text([free_text]):
                _record(store, "brand", brand, "user_query")
                _record(store, "model", model, "user_query")
    suggested, conflicts = _evaluate(store)
    conflicts.extend(invalid)
    if conflicts:
        return {"status": "conflict", "query": result, "conflicts": conflicts}
    for field, value in suggested.items():
        filled_via_alias = (field == "barcode" and result.get("gtin")) or (field == "sku" and result.get("part_number"))
        if not result.get(field) and not filled_via_alias:
            result[field] = value
    return {"status": "ok", "query": result, "conflicts": []}
