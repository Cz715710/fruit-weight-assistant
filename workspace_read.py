"""Read-only workspace resources. No inference, secrets or model imports."""

import re
from pathlib import Path

from fruit_storage import PgSession




WEB_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".avif": "image/avif",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}
WEB_SEGMENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


POSTGRES_SUMMARY = """
        SELECT o.id, s->>'order_id' AS order_id, s->>'mode' AS mode, s->>'status' AS status,
               s->>'species' AS species,
               s->'observations'->(-1)->>'detected_species' AS detected_species,
               s->'observations'->(-1)->'fruit_selection_required' AS fruit_selection_required,
               CASE WHEN s->>'mode' = 'real' AND s->>'status' IN ('locked', 'verified')
                       AND s->>'species' = 'apple' AND s->'draft'->>'instance_count' = '1'
                       AND s->'draft'->>'stage' = 'first'
                       AND s->'locked_evidence'->'mass_route'->'perspective'->>'method' = 'coin_cone_v1'
                    THEN s->'views'->0->>'image_id' END AS repeat_photo,
               s->>'created_at' AS created_at,
               CASE WHEN s->>'status' IN ('locked', 'verified')
                      AND json_typeof(s->'prediction_g') = 'number'
                    THEN s->'prediction_g' END AS prediction_g,
               EXISTS (SELECT 1 FROM order_images i WHERE i.order_id = o.id AND i.seq = 1) AS has_photo
        FROM (SELECT id, rowid, state::json AS s FROM orders) o ORDER BY o.rowid DESC
"""

SQLITE_SUMMARY = """
        SELECT o.id,
               json_extract(o.state, '$.order_id') AS order_id,
               json_extract(o.state, '$.mode') AS mode,
               json_extract(o.state, '$.status') AS status,
               json_extract(o.state, '$.species') AS species,
               json_extract(o.state, '$.observations[#-1].detected_species') AS detected_species,
               json_extract(o.state, '$.observations[#-1].fruit_selection_required') AS fruit_selection_required,
               CASE WHEN json_extract(o.state, '$.mode') = 'real'
                       AND json_extract(o.state, '$.status') IN ('locked', 'verified')
                       AND json_extract(o.state, '$.species') = 'apple'
                       AND json_extract(o.state, '$.draft.instance_count') = 1
                       AND json_extract(o.state, '$.draft.stage') = 'first'
                       AND json_extract(o.state, '$.locked_evidence.mass_route.perspective.method') = 'coin_cone_v1'
                    THEN json_extract(o.state, '$.views[0].image_id') END AS repeat_photo,
               json_extract(o.state, '$.created_at') AS created_at,
               CASE WHEN json_extract(o.state, '$.status') IN ('locked', 'verified')
                      AND json_type(o.state, '$.prediction_g') IN ('integer', 'real')
                    THEN json_extract(o.state, '$.prediction_g') END AS prediction_g,
               EXISTS (SELECT 1 FROM order_images i WHERE i.order_id = o.id AND i.seq = 1) AS has_photo
        FROM orders o ORDER BY o.rowid DESC
"""


def order_summaries(db) -> list[dict]:
    """Project list rows in the database, without loading photos or re-running models."""
    rows = db.execute(POSTGRES_SUMMARY if isinstance(db, PgSession) else SQLITE_SUMMARY)
    columns = [column[0] for column in rows.description]
    result = []
    for row in rows:
        item = dict(zip(columns, row))
        item["has_photo"] = bool(item["has_photo"])
        if not item.get("repeat_photo"):
            item.pop("repeat_photo")
        pending = item.pop("fruit_selection_required")
        if pending and item["status"] == "need_reference":
            item["fruit_selection_required"] = True
        result.append(item)
    return result


def load_asset(root: Path, path: str) -> tuple[bytes, str]:
    """Read a decoded public path. Unknown, unsafe and missing paths look identical."""
    parts = ["order.html"] if path == "/" else path[1:].split("/")
    if not path.startswith("/") or any(
        not WEB_SEGMENT.fullmatch(name) or name.endswith(".") for name in parts
    ):
        raise FileNotFoundError(path)
    try:
        asset = root.joinpath(*parts).resolve(strict=True)
        mime = WEB_TYPES.get(asset.suffix.lower())
        if root in asset.parents and mime and asset.is_file():
            return asset.read_bytes(), mime
    except (OSError, RuntimeError) as exc:
        raise FileNotFoundError(path) from exc
    raise FileNotFoundError(path)
