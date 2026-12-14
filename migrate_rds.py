"""Offline SQLite → PostgreSQL copy. Default rehearsal rolls back the target."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from fruit_storage import Postgres, StorageError, begin_write, configured_database, create_tables, session




TABLES = {
    "tasks": ("rowid,id,state,config", "rowid"),
    "orders": ("rowid,id,state,config", "rowid"),
    "images": ("task_id,seq,jpeg", "task_id,seq"),
    "order_images": ("order_id,seq,jpeg", "order_id,seq"),
    "order_documents": ("order_id,id,jpeg,meta", "order_id,id"),
    "order_audio": ("order_id,id,wav", "order_id,id"),
    "requests": ("scope,rid,digest,result", "scope,rid"),
}


def _query(table, postgres):
    columns, keys = TABLES[table]

    order = ", ".join(key + (' COLLATE "C"' if postgres and key not in ("seq", "rowid") else "")
                      for key in keys.split(","))
    return f"SELECT {columns} FROM {table} ORDER BY {order}"


def _digest(rows, copy=None):
    digest = hashlib.sha256()
    count = 0
    for row in rows:
        if copy is not None:
            copy.write_row(row)
        count += 1
        for value in row:
            if isinstance(value, bytes):
                kind, data = b"B", value
            elif isinstance(value, str):
                kind, data = b"T", value.encode("utf-8")
            elif isinstance(value, int):
                kind, data = b"I", str(value).encode("ascii")
            else:
                raise StorageError("遇到本应用表结构以外的数据类型，已停止迁移。")
            digest.update(kind + len(data).to_bytes(8, "big"))
            digest.update(data)
    return {"rows": count, "sha256": digest.hexdigest()}


def _copy_table(local, remote, table, upload):
    columns, _ = TABLES[table]
    with closing(local.execute(_query(table, False))) as rows:
        if upload:


            with remote.conn.cursor() as cur, cur.copy(f"COPY {table} ({columns}) FROM STDIN") as out:
                source = _digest(rows, out)
            if table in ("tasks", "orders"):
                highest = local.execute(f"SELECT MAX(rowid) FROM {table}").fetchone()[0] or 0
                next_id = max(1, int(highest) + 1)
                remote.execute(f"ALTER TABLE {table} ALTER COLUMN rowid RESTART WITH {next_id}")
        else:
            source = _digest(rows)

    with remote.conn.cursor(name="fruit_migration_verify") as check:
        check.itersize = 4
        check.execute(_query(table, True))
        if _digest(check) != source:
            raise StorageError(f"目标表 {table} 与源数据不一致，拒绝覆盖或合并。")
    return source


def migrate(source, target, mode="rehearse"):
    if mode not in ("rehearse", "apply", "verify") or not isinstance(target, Postgres):
        raise StorageError("迁移需要独立的 PostgreSQL 目标库和有效的操作模式。")
    source = Path(source).resolve()
    if not source.is_file():
        raise StorageError("SQLite 源文件不存在。")
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as local:
        local.execute("PRAGMA trusted_schema=OFF")
        local.execute("BEGIN")
        if local.execute("PRAGMA quick_check").fetchone() != ("ok",) or local.execute(
                "PRAGMA foreign_key_check").fetchone() is not None:
            raise StorageError("SQLite 完整性或外键检查未通过。")
        with session(target) as remote:
            upload = False
            if mode == "verify":
                remote.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
            else:
                begin_write(remote, "schema", None)
                create_tables(remote)
                remote.execute("LOCK TABLE " + ", ".join(TABLES) + " IN ACCESS EXCLUSIVE MODE")

                upload = not any(remote.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
                                 for table in TABLES)
            stats = {name: _copy_table(local, remote, name, upload) for name in TABLES}
            if mode == "apply" and upload:
                remote.commit()
            else:
                remote.rollback()
            return {"mode": mode, "copied": mode == "apply" and upload,
                    "verified": True, "tables": stats}


def main():
    parser = argparse.ArgumentParser(description="停写后将 SQLite 一致快照迁至 RDS，默认演练并回滚。")
    parser.add_argument("source", type=Path, help="本机 fruit.sqlite3 文件")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--apply", dest="mode", action="store_const", const="apply", help="校验成功后提交")
    action.add_argument("--verify", dest="mode", action="store_const", const="verify", help="只读比对已有数据")
    args = parser.parse_args()
    try:
        result = migrate(args.source, configured_database(None), args.mode or "rehearse")
    except StorageError as exc:
        parser.exit(1, f"{exc}\n")
    except (OSError, sqlite3.Error, ValueError, OverflowError):
        parser.exit(1, "无法完成迁移，请检查源文件、表结构和数据格式。\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
