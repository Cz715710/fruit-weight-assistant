"""Look up a separately selected reference close-up using the eBay Browse API."""

import base64
import hashlib
import io
import json
import os
import re
import time
from threading import Lock
from urllib import error, parse, request


TOKEN_URL = "https://api.ebay.com/identity/v1/oauth2/token"
SEARCH_URL = "https://api.ebay.com/buy/browse/v1/item_summary/search_by_image?limit=5"
SCOPE = "https://api.ebay.com/oauth/api_scope"
MAX_DETAIL_BYTES = 1_000_000
MAX_RESPONSE_BYTES = 1_000_000
_lock = Lock()
_token_cache = None


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _result(status, candidates=None):
    return {"provider": "ebay_browse", "status": status, "candidates": candidates or []}


def _prepare(jpeg):
    from PIL import Image, ImageOps

    try:
        with Image.open(io.BytesIO(jpeg), formats=["JPEG"]) as photo:
            if photo.width * photo.height > 12_000_000:
                raise ValueError("image too large")
            photo.draft("RGB", (1200, 1200))
            detail = ImageOps.exif_transpose(photo).convert("RGB")
            detail.thumbnail((1200, 1200))
            detail.info.clear()
            encoded = io.BytesIO()
            detail.save(encoded, "JPEG", quality=80)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError("invalid JPEG detail") from exc
    if encoded.tell() > MAX_DETAIL_BYTES:
        raise ValueError("encoded detail too large")
    return encoded.getvalue()


def _post(opener, url, data, headers):
    req = request.Request(url, data=data, headers=headers, method="POST")
    with opener(req, timeout=6) as reply:
        raw = reply.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("response too large")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("invalid provider response")
    return value


def _token(opener, app_id, secret, cache):
    global _token_cache
    credentials = (app_id + ":" + secret).encode("utf-8")
    key = hashlib.sha256(credentials).digest()
    with _lock:
        if cache and _token_cache:
            old_key, expires, token = _token_cache
            if old_key == key and time.monotonic() < expires:
                return token
        form = parse.urlencode({"grant_type": "client_credentials", "scope": SCOPE}).encode("ascii")
        token_info = _post(opener, TOKEN_URL, form, {
            "Authorization": "Basic " + base64.b64encode(credentials).decode("ascii"),
            "Content-Type": "application/x-www-form-urlencoded",
        })
        token = token_info.get("access_token")
        if not isinstance(token, str) or not token or any(ch.isspace() for ch in token):
            raise ValueError("missing application token")
        if cache:
            lifetime = max(0, int(token_info.get("expires_in", 0)) - 60)
            _token_cache = (key, time.monotonic() + lifetime, token)
        return token


def _link(value):
    if not isinstance(value, str) or not value.startswith("https://"):
        return ""
    try:
        url = parse.urlsplit(value)
        if not re.fullmatch(r"(?:www\.)?ebay\.(?:com|ca|co\.uk|com\.au|at|be|ch|de|es|fr|ie|it|nl|pl)", url.netloc):
            return ""
        if url.path.startswith("/itm/"):
            return url.geturl()
    except ValueError:
        pass
    return ""


def search(jpeg, *, consent=False, image_role="", mime_type="image/jpeg", opener=None):
    """Return appearance-only candidates. Pass only a separate user-selected detail image.

    The caller owns the input slot and must require fresh, explicit upload consent.
    The optional opener accepts (urllib Request, timeout=...), for offline tests.
    """
    if consent is not True or image_role != "reference_detail":
        return _result("detail_consent_required")
    if os.environ.get("FRUIT_EBAY_IMAGE_ENABLED") != "1":
        return _result("disabled")
    app_id = os.environ.get("FRUIT_EBAY_APP_ID", "").strip()
    secret = os.environ.get("FRUIT_EBAY_CLIENT_SECRET", "").strip()
    marketplace = os.environ.get("FRUIT_EBAY_MARKETPLACE_ID", "EBAY_US")
    if not app_id or not secret or not re.fullmatch(r"EBAY_[A-Z]{2}", marketplace):
        return _result("not_configured")
    if mime_type != "image/jpeg" or not isinstance(jpeg, bytes) or not 0 < len(jpeg) <= MAX_DETAIL_BYTES:
        return _result("invalid_image")
    try:
        detail = _prepare(jpeg)
    except ImportError:
        return _result("decoder_unavailable")
    except ValueError:
        return _result("invalid_image")

    transport = opener or request.build_opener(_NoRedirect()).open
    try:
        token = _token(transport, app_id, secret, cache=opener is None)
        payload = json.dumps({"image": base64.b64encode(detail).decode("ascii")}).encode("utf-8")
        data = _post(transport, SEARCH_URL, payload, {
            "Authorization": "Bearer " + token,
            "Content-Type": "application/json",
            "X-EBAY-C-MARKETPLACE-ID": marketplace,
        })
        rows = data.get("itemSummaries", [])
        if not isinstance(rows, list):
            raise ValueError("invalid candidate list")
    except error.HTTPError as exc:
        return _result({401: "authorization_failed", 403: "access_denied",
                        429: "rate_limited"}.get(exc.code, "provider_error"))
    except (OSError, ValueError, TypeError):
        return _result("provider_error")

    candidates = []
    for row in rows[:5]:
        if not isinstance(row, dict):
            continue
        item_id, title = row.get("itemId"), row.get("title")
        if isinstance(item_id, str) and item_id.strip() and isinstance(title, str) and title.strip():
            candidates.append({"kind": "visual_hint", "item_id": item_id[:200],
                               "title": title[:300], "url": _link(row.get("itemWebUrl"))})
    return _result("candidates" if candidates else "no_match", candidates)
