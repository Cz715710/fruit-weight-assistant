"""Transactional storage shared by the HTTP service and the SQLite importer.

The default target remains a local path. A configured PostgreSQL target is
authoritative: errors never redirect a write to a different database.
"""

import hashlib
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


class StorageError(RuntimeError):
    """Safe to log; never include connection strings or query parameters."""


class StorageUnavailable(StorageError):
    pass


@dataclass(frozen=True)
class Postgres:
    url: str = field(repr=False)

    def __post_init__(self):
        try:
            parts = urlsplit(self.url)
            valid = (parts.scheme in ("postgresql", "postgres") and parts.hostname
                     and parts.path.strip("/") and not parts.fragment
                     and not any(ch.isspace() or ch == "\0" for ch in self.url))
        except ValueError:
            valid = False
        if not valid:
            raise StorageError("请提供有效的 PostgreSQL 连接 URI，包含主机和数据库名。")


def configured_database(local_path):
    url = os.getenv("FRUIT_DATABASE_URL", "").strip()
    secret = os.getenv("FRUIT_DATABASE_URL_FILE", "").strip()
    if not secret and not url:
        return local_path
    if secret and url:
        raise StorageError("数据库连接 URI 和密钥文件只能设置一项。")
    if secret:
        try:
            url = Path(secret).read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError):
            raise StorageError("无法读取数据库连接密钥文件。") from None
    return Postgres(url)


class PgSession:
    """Translate only parameter markers in the application's static SQL."""

    def __init__(self, conn):
        self.conn = conn

    def execute(self, query, values=None):
        if values is None:
            return self.conn.execute(query)
        return self.conn.execute(query.replace("?", "%s"), values)

    def commit(self):
        self.conn.commit()

    def rollback(self):
        self.conn.rollback()


@contextmanager
def session(target):
    if not isinstance(target, Postgres):
        with closing(sqlite3.connect(str(target), timeout=15)) as db, db:
            yield db
        return
    try:
        import psycopg
    except ImportError:
        raise StorageError("启用 PostgreSQL 需要安装 psycopg[binary]。") from None
    try:
        settings = psycopg.conninfo.conninfo_to_dict(target.url)
        if settings.get("host") not in ("127.0.0.1", "::1", "localhost"):
            settings.setdefault("sslmode", "verify-full")


        settings.update(connect_timeout=5, application_name="fruit-review")
        with psycopg.connect(autocommit=True, **settings) as conn:
            yield PgSession(conn)
    except psycopg.Error as exc:

        if isinstance(exc, (psycopg.OperationalError, psycopg.InterfaceError)):
            raise StorageUnavailable("PostgreSQL 暂不可用或事务超时，请检查数据库连接。") from None
        raise StorageError(f"PostgreSQL 操作失败，SQLSTATE={exc.sqlstate or 'unknown'}。") from None


def begin_write(db, scope, request_id):
    if not isinstance(db, PgSession):
        db.execute("BEGIN IMMEDIATE")
        return



    db.execute("BEGIN ISOLATION LEVEL READ COMMITTED")
    db.execute("SET LOCAL lock_timeout = '15s'")
    if scope in ("create", "order-create"):
        if request_id is None:
            return
        scope = f"{scope}:{request_id}"
    key = hashlib.blake2b(scope.encode(), digest_size=8, person=b"fruit-write").digest()
    db.execute("SELECT pg_advisory_xact_lock(?)", (int.from_bytes(key, "big", signed=True),))


def create_tables(db):
    pg = isinstance(db, PgSession)


    identity = ", rowid BIGINT GENERATED ALWAYS AS IDENTITY UNIQUE" if pg else ""
    binary = "BYTEA" if pg else "BLOB"
    for table in ("tasks", "orders"):
        db.execute(f"""CREATE TABLE IF NOT EXISTS {table}(
            id TEXT PRIMARY KEY, state TEXT NOT NULL, config TEXT NOT NULL{identity})""")
    db.execute(f"""CREATE TABLE IF NOT EXISTS images(task_id TEXT NOT NULL REFERENCES tasks(id),
        seq INTEGER NOT NULL, jpeg {binary} NOT NULL, PRIMARY KEY(task_id,seq))""")
    db.execute(f"""CREATE TABLE IF NOT EXISTS order_images(order_id TEXT NOT NULL REFERENCES orders(id),
        seq INTEGER NOT NULL, jpeg {binary} NOT NULL, PRIMARY KEY(order_id,seq))""")
    db.execute(f"""CREATE TABLE IF NOT EXISTS order_documents(order_id TEXT NOT NULL REFERENCES orders(id),
        id TEXT NOT NULL, jpeg {binary} NOT NULL, meta TEXT NOT NULL, PRIMARY KEY(order_id,id))""")
    db.execute(f"""CREATE TABLE IF NOT EXISTS order_audio(order_id TEXT NOT NULL REFERENCES orders(id),
        id TEXT NOT NULL, wav {binary} NOT NULL, PRIMARY KEY(order_id,id))""")
    db.execute("""CREATE TABLE IF NOT EXISTS requests(scope TEXT NOT NULL, rid TEXT NOT NULL,
        digest TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY(scope,rid))""")


def init_db(target):
    with session(target) as db:
        if isinstance(db, PgSession):
            begin_write(db, "schema", None)
        else:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("BEGIN IMMEDIATE")
        create_tables(db)
        db.commit()
