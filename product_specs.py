"""Resolve product identities to manufacturer-published dimensions of identifiable edges."""

import hashlib
import hmac
import json
import math
import os
import re
import unicodedata
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from urllib import error, parse, request


CATALOG = Path(__file__).with_name("product_catalog.json")
UNITS = {"mm": 1, "cm": 10, "m": 1000, "in": 25.4}
EDGES = {"width", "length", "height", "depth", "diameter", "thickness"}
LAYERS = {"product", "packaging", "shipping_package"}
LAYER_ALIASES = {"body": "product", "package": "packaging", "shipping": "shipping_package",
                 "本体": "product", "商品": "product", "包装": "packaging", "外箱": "shipping_package"}
MARKET_HOSTS = {"item.taobao.com", "item.m.taobao.com", "detail.tmall.com", "detail.m.tmall.com"}
MARKET_RECORDS = OrderedDict()
MARKET_RECORDS_LOCK = Lock()


def _text(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        return ""
    return unicodedata.normalize("NFKC", str(value)).strip()


def _fold(value):
    return " ".join(_text(value).casefold().split())


def _sku(value):
    return re.sub(r"[.\s-]", "", _fold(value))


def _mentions(text, term):
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(_fold(term)) + r"(?![a-z0-9])", text))


def _complete_model_text(query, product):
    # Unknown qualifiers often designate another hardware revision, a sleeve, or a kit.
    # Only remove the identity and neutral category words before deciding it is the same model.
    aliases = [*product["models"], product["brand"], *product["brand_aliases"], *product["keywords"],
               "bluetooth", "wireless", "蓝牙", "无线", "型号"]
    rest = query
    for alias in sorted(aliases, key=len, reverse=True):
        rest = re.sub(r"(?<![a-z0-9])" + re.escape(_fold(alias)) + r"(?![a-z0-9])", " ", rest)
    return re.fullmatch(r"[\s,/()（）·_-]*", rest) is not None


def identification_from_text(lines):
    """Find supported full model strings in OCR output without truncating variants."""
    catalog, _ = _catalog()
    identified = {}
    for line in map(_fold, lines):
        for product in catalog["products"]:
            if (any(_mentions(line, model) for model in product["models"])
                    and _complete_model_text(line, product)):
                identified[product["key"]] = (product["brand"], product["model"])
    return list(identified.values())


def _gtin(value):
    code = _text(value)
    if not re.fullmatch(r"(?:[0-9]{8}|[0-9]{12,14})", code):
        return ""
    total = sum(int(digit) * (3 if i % 2 == 0 else 1) for i, digit in enumerate(code[-2::-1]))
    return code.zfill(14) if (-total) % 10 == int(code[-1]) else ""


@lru_cache(maxsize=1)
def _catalog():
    data = json.loads(CATALOG.read_text(encoding="utf-8"))
    rows = {}
    for product in data["products"]:
        source = data["sources"][product["source_id"]]
        for variant in product["variants"]:
            if variant["gtin"] and not _gtin(variant["gtin"]):
                raise ValueError("Invalid catalog GTIN: " + variant["sku"])
            for definition in product["layers"]:
                for edge, value, unit, label in definition["dimensions"]:
                    if (definition["layer"] not in LAYERS or edge not in EDGES or unit not in UNITS
                            or isinstance(value, bool) or not isinstance(value, (int, float))
                            or not math.isfinite(value) or value <= 0):
                        raise ValueError("Invalid physical dimension for " + variant["sku"])
                    spec_id = "-".join((product["key"], _sku(variant["sku"]), definition["layer"], edge))
                    if spec_id in rows:
                        raise ValueError("Duplicate dimension ID: " + spec_id)
                    rows[spec_id] = {
                        "id": spec_id, "product_id": product["key"], "name": product["name"],
                        "brand": product["brand"], "model": product["model"], "category": product["category"],
                        **variant, "item_id": "", "layer": definition["layer"], "edge": edge,
                        "edge_label": label, "length_mm": round(value * UNITS[unit], 6),
                        "source_id": product["source_id"], "source_url": source["url"],
                        "source_name": source["publisher"], "source_section": source["section"],
                        "original_value": value, "original_unit": unit, "basis": definition["basis"],
                        "checked_at": data["checked_at"], "usable": True, "requires_edge_confirmation": True
                    }
    return data, rows


def get_spec(spec_id):
    """Return a fresh copy of a manufacturer record or a recently resolved marketplace record."""
    row = _catalog()[1].get(spec_id) if isinstance(spec_id, str) else None
    if not row and isinstance(spec_id, str):
        with MARKET_RECORDS_LOCK:
            row = MARKET_RECORDS.get(spec_id)
    return dict(row) if row else None


class TaobaoSellerAdapter:
    """Official seller-authorized TOP endpoint; transport can be replaced in offline tests."""
    provider = "taobao_seller"

    def __init__(self, app_key, secret, session, opener=None):
        self.app_key, self.secret, self.session = app_key, secret, session
        self.opener = opener or request.urlopen

    @classmethod
    def configured(cls):
        values = [os.environ.get("FRUIT_TAOBAO_" + key, "") for key in ("APP_KEY", "APP_SECRET", "SESSION")]
        if os.environ.get("FRUIT_TAOBAO_ENABLED") == "1" and all(values):
            return cls(*values)
        return None

    def lookup(self, item_id, sku_id=""):
        params = {"method": "taobao.item.seller.get", "app_key": self.app_key, "session": self.session,
                  "sign_method": "hmac", "v": "2.0", "format": "json", "num_iid": item_id,
                  "fields": "num_iid,barcode,skus", "timestamp": datetime.now(
                      timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")}
        message = "".join(key + params[key] for key in sorted(params))
        params["sign"] = hmac.new(self.secret.encode(), message.encode(), hashlib.md5).hexdigest().upper()
        req = request.Request("https://eco.taobao.com/router/rest", data=parse.urlencode(params).encode())
        try:
            with self.opener(req, timeout=5) as response:
                raw = response.read(2_000_001)
            if len(raw) > 2_000_000:
                return {"status": "provider_unavailable"}
            result = json.loads(raw)
            if not isinstance(result, dict):
                return {"status": "provider_unavailable"}
            api_error = result.get("error_response")
            if isinstance(api_error, dict):
                code = str(api_error.get("code", ""))
                detail = str(api_error.get("sub_code", "")).lower()
                limited = code in {"7", "8", "9", "10", "11", "12"} or "limit" in detail or "throttl" in detail
                return {"status": "rate_limited" if limited else "provider_unavailable"}
            item = result.get("item_seller_get_response", {}).get("item", {})
            if not isinstance(item, dict) or str(item.get("num_iid", "")) != item_id:
                return {"status": "not_found"}
            variants = item.get("skus", {}).get("sku", [])
            if not isinstance(variants, list):
                return {"status": "provider_unavailable"}
            if not variants:
                variants = [{"barcode": item.get("barcode", ""), "sku_id": ""}]
            # outer_id is the seller's own ID. It is not necessarily a manufacturer's part number.
            return {"status": "ok", "variants": [
                {"gtin": _text(v.get("barcode")), "market_sku_id": _text(v.get("sku_id"))}
                for v in variants if isinstance(v, dict)
            ]}
        except error.HTTPError as exc:
            return {"status": "rate_limited" if exc.code == 429 else "provider_unavailable"}
        except (OSError, ValueError, TypeError, AttributeError):
            return {"status": "provider_unavailable"}


def _response(status, candidates=(), provider="manufacturer_catalog", **details):
    data, _ = _catalog()
    return {"status": status, "candidates": list(candidates), "provider": provider,
            "checked_at": data["checked_at"], **details}


def _market_link(url):
    parsed = parse.urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in MARKET_HOSTS or parsed.username
            or parsed.password or parsed.port not in (None, 443)
            or parsed.path not in ("/item.htm", "/item.htm/", "/item.html")):
        raise ValueError("unsupported_link")
    query = parse.parse_qs(parsed.query)
    ids = query.get("id", [])
    skus = query.get("skuId", []) + query.get("sku_id", [])
    if len(ids) != 1 or len(skus) > 1:
        raise ValueError("ambiguous_link")
    return ids[0], skus[0] if skus else ""


def _restrict(rows, layer, edge):
    return [r for r in rows if (not layer or r["layer"] == layer) and (not edge or r["edge"] == edge)]


def _market(adapter, item_id, sku_id, rows, layer, edge):
    provider = getattr(adapter, "provider", "taobao_seller") if adapter else "taobao_seller"
    if adapter is None:
        return _response("provider_unavailable", provider=provider, reason="seller_authorization_required")
    try:
        result = adapter.lookup(item_id, sku_id)
    except error.HTTPError as exc:
        return _response("rate_limited" if exc.code == 429 else "provider_unavailable", provider=provider)
    except (OSError, ValueError, TypeError):
        return _response("provider_unavailable", provider=provider)
    if not isinstance(result, dict):
        return _response("provider_unavailable", provider=provider)
    if result.get("status") != "ok":
        status = result.get("status")
        if status not in ("rate_limited", "not_found", "missing_dimensions", "provider_unavailable"):
            status = "provider_unavailable"
        return _response(status, provider=provider)
    variants = result.get("variants", [])
    if not isinstance(variants, list):
        return _response("provider_unavailable", provider=provider)
    matched, selected, unmapped = [], 0, 0
    for v in variants:
        if not isinstance(v, dict):
            continue
        variant_id = _text(v.get("market_sku_id"))
        if sku_id and variant_id != sku_id:
            continue
        selected += 1
        code = _gtin(v.get("gtin"))
        join = [r for r in rows if code and _gtin(r["gtin"]) == code]
        if not join:
            unmapped += 1
        for row in _restrict(join, layer, edge):
            ref = dict(row, catalog_spec_id=row["id"], id=f'{row["id"]}@{item_id}@{variant_id}',
                       item_id=item_id, market_sku_id=variant_id, match_strength="exact",
                       match_basis="authorized_item_sku_gtin", identity_source_id="top-seller")
            matched.append(ref)
    details = {"item_id": item_id, "variant_count": selected, "unmapped_variants": unmapped}
    if not selected:
        return _response("not_found", provider=provider, **details)
    if not matched:
        return _response("missing_dimensions", provider=provider, **details)
    # Orders persist the complete verified selection in their own snapshots. This bounded cache
    # only supports standalone get_spec for recent online options, which may share the same GTIN.
    with MARKET_RECORDS_LOCK:
        for row in matched:
            MARKET_RECORDS[row["id"]] = dict(row)
            MARKET_RECORDS.move_to_end(row["id"])
        while len(MARKET_RECORDS) > 1024:
            MARKET_RECORDS.popitem(last=False)
    return _response("choose_variant" if selected > 1 else "found", matched, provider, **details)


def search(payload, *, adapter=None):
    """Search requires identity evidence for exact matching. Category matches remain suggestions.

    adapter.lookup(item_id, sku_id) may return a status and per-variant GTINs. Only published
    manufacturer lengths from the trusted catalog are returned, including for external sellers.
    """
    if not isinstance(payload, dict):
        return _response("invalid_query")
    data, catalog_rows = _catalog()
    rows = list(catalog_rows.values())
    query = _fold(payload.get("query") or payload.get("q") or payload.get("keyword"))
    brand, model = _fold(payload.get("brand")), _fold(payload.get("model"))
    sku = _text(payload.get("sku") or payload.get("part_number"))
    raw_code = _text(payload.get("gtin") or payload.get("barcode"))
    item_id = _text(payload.get("item_id"))
    sku_id = _text(payload.get("market_sku_id") or payload.get("sku_id"))
    url = _text(payload.get("product_url") or payload.get("item_url") or payload.get("url"))
    if not url and query.startswith(("https://", "http://")):
        url, query = _text(payload.get("query") or payload.get("q") or payload.get("keyword")), ""
    category = _fold(payload.get("category") or payload.get("label") or payload.get("reference_label"))
    layer = _fold(payload.get("layer"))
    layer = LAYER_ALIASES.get(layer, layer)
    edge = _fold(payload.get("edge"))
    if ((layer and layer not in LAYERS) or (edge and edge not in EDGES)
            or max(map(len, (brand, model, sku, raw_code, category, query))) > 512 or len(url) > 2048):
        return _response("invalid_query", reason="unsupported_field_or_size")
    has_identification = bool(brand or model or sku or raw_code or item_id or url or query or category)
    if not has_identification:
        return _response("invalid_query", reason="identity_or_category_required")

    basis = []
    if url:
        source_ids = {key for key, source in data["sources"].items() if source["url"] == url}
        if source_ids:
            rows = [r for r in rows if r["source_id"] in source_ids]
            basis.append("manufacturer_source_url")
        else:
            try:
                parsed = parse.urlsplit(url)
                if parsed.scheme == "https" and parsed.netloc == "id.gs1.org":
                    code_match = re.fullmatch(r"/01/([0-9]{14})/?", parsed.path)
                    if not code_match or (raw_code and _gtin(raw_code) != _gtin(code_match[1])):
                        raise ValueError("unrecognized_gtin_link")
                    raw_code = code_match[1]
                else:
                    link_id, link_sku = _market_link(url)
                    if (item_id and item_id != link_id) or (sku_id and link_sku and sku_id != link_sku):
                        raise ValueError("conflicting_identifiers")
                    item_id, sku_id = link_id, link_sku or sku_id
            except ValueError:
                return _response("invalid_query", reason="unrecognized_or_conflicting_product_link")
    if (item_id and not re.fullmatch(r"[1-9][0-9]{0,19}", item_id)) or (
            sku_id and (not item_id or not re.fullmatch(r"[1-9][0-9]{0,19}", sku_id))):
        return _response("invalid_query", reason="invalid_market_identifier")
    records = data["products"]
    if brand:
        keys = {p["key"] for p in records if brand in [_fold(x) for x in [p["brand"], *p["brand_aliases"]]]}
        rows = [r for r in rows if r["product_id"] in keys]
    if model:
        keys = {p["key"] for p in records if model in map(_fold, p["models"])}
        rows = [r for r in rows if r["product_id"] in keys]
        basis.append("model")
    if sku:
        rows = [r for r in rows if _sku(r["sku"]) == _sku(sku)]
        basis.append("manufacturer_sku")
    if raw_code:
        gtin = _gtin(raw_code)
        if not gtin:
            return _response("invalid_query", reason="invalid_gtin_checksum_or_length")
        rows = [r for r in rows if _gtin(r["gtin"]) == gtin]
        basis.append("gtin")

    # If both a market link and a structured local identity were supplied, intersect those facts.
    if item_id:
        return _market(adapter if adapter is not None else TaobaoSellerAdapter.configured(),
                       item_id, sku_id, rows, layer, edge)

    if query:
        by_sku = [r for r in rows if _sku(r["sku"]) == _sku(query)]
        query_code = _gtin(query)
        model_keys = {p["key"] for p in records if any(_mentions(query, m) for m in p["models"])}
        if by_sku:
            rows = by_sku
            basis.append("manufacturer_sku")
        elif query.isascii() and query.isdigit():
            if len(query) in (8, 12, 13, 14) and not query_code:
                return _response("invalid_query", reason="invalid_gtin_checksum_or_length")
            rows = [r for r in rows if query_code and _gtin(r["gtin"]) == query_code]
            basis.append("gtin")
        elif model_keys:
            exact_keys = {p["key"] for p in records if p["key"] in model_keys and _complete_model_text(query,p)}
            rows = [r for r in rows if r["product_id"] in exact_keys]
            basis.append("model")
        else:
            # An unknown model/code is never shortened into a known product's model.
            if re.search(r"[a-z]+[- ]?[0-9]|[0-9][- ]?[a-z]+|[0-9]{3,}", query):
                return _response("not_found", reason="unknown_model_or_sku")
            category = " ".join((category, query)).strip()
        named_brands = {p["brand"] for p in records if any(
            _mentions(query, alias) for alias in [p["brand"], *p["brand_aliases"]])}
        if named_brands:
            rows = [r for r in rows if r["brand"] in named_brands]
    if not basis:
        if category:
            keys = {p["key"] for p in records if any(_fold(word) in category for word in p["keywords"])}
            if keys:
                rows = [r for r in rows if r["product_id"] in keys]
            elif not brand and not any(_fold(alias) == category for p in records
                                        for alias in [p["brand"], *p["brand_aliases"]]):
                rows = []
        strength, match_basis = "weak", "brand_or_category"
    else:
        strength, match_basis = "exact", "+".join(basis)
    candidates = [dict(r, match_strength=strength, match_basis=match_basis, usable=(strength == "exact"))
                  for r in _restrict(rows, layer, edge)]
    if not candidates:
        status = "missing_dimensions" if rows and (layer or edge) else "not_found"
        return _response(status)
    variants = {r["sku"] for r in candidates}
    status = "weak_match" if strength == "weak" else ("choose_variant" if len(variants) > 1 else "found")
    return _response(status, candidates)
