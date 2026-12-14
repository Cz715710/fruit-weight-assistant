"""Run from the app container. Reports counts only and never logs connection parameters."""
import json
import secrets

import dcs_cache
import fruit_storage
import migrate_rds


def inspect():
    target = fruit_storage.configured_database(None)
    if not isinstance(target, fruit_storage.Postgres):
        raise RuntimeError("No PostgreSQL configuration")
    with fruit_storage.session(target) as conn:
        if conn.execute("SELECT 1").fetchone()[0] != 1:
            raise RuntimeError("Database probe failed")
        counts = {table: conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                  for table in migrate_rds.TABLES}
        tls = conn.execute("SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid()").fetchone()
    if not dcs_cache.probe():
        raise RuntimeError("Redis ping failed")
    hits = {}

    nonce = secrets.token_hex(16)
    for scope in ("spec", "dialogue", "vision", "mass"):
        key = dcs_cache._entry(scope, lambda: ["health-check", nonce])
        if key is None:
            raise RuntimeError("Cache unavailable")
        value = {"check": nonce}
        try:
            key.write(value)
            ttl = key.client.ttl(key.key)
            if key.read() != value or not 0 < ttl <= dcs_cache._TTL[scope]:
                raise RuntimeError("Cache integrity or TTL check failed")
            hits[scope] = ttl
        finally:
            key.client.delete(key.key)
    return {"database": "postgresql", "postgres_tls": bool(tls and tls[0]), "rows": counts,
            "cache": "redis", "readback_ttl_s": hits, "ok": True}


if __name__ == "__main__":
    try:
        checks = inspect()
    except Exception as exc:
        print(json.dumps({"ok": False, "failure": type(exc).__name__}))
        raise SystemExit(1)
    print(json.dumps(checks))
