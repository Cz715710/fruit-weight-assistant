"""Run live cases only with FRUIT_TEST_DATABASE_URL and a disposable test DB."""

import json
import os
import tempfile
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import orders
import server
from fruit_storage import Postgres, StorageError, begin_write, configured_database, init_db, session
from migrate_rds import migrate
from workspace_read import order_summaries


class StorageConfiguration(unittest.TestCase):
    def test_explicit_targets_do_not_fall_back_or_display_credentials(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, clear=True):
            local = Path(folder) / "fruit.sqlite3"
            self.assertEqual(configured_database(local), local)
            secret = Path(folder) / "db.txt"
            os.environ["FRUIT_DATABASE_URL_FILE"] = str(secret)
            with self.assertRaises(StorageError):
                configured_database(local)
            secret.write_text("", encoding="utf-8")
            with self.assertRaises(StorageError):
                configured_database(local)
            secret.write_text("postgresql://user:example@localhost/test\n", encoding="utf-8")
            self.assertNotIn("example", repr(configured_database(local)))
            os.environ["FRUIT_DATABASE_URL"] = "postgresql://localhost/test"
            with self.assertRaises(StorageError):
                configured_database(local)
            del os.environ["FRUIT_DATABASE_URL_FILE"]
            self.assertIsInstance(configured_database(local), Postgres)
            self.assertFalse(local.exists())
            with self.assertRaises(StorageError):
                migrate(local, None, "apply")


class IsolatedSchema:
    def database_target(self):

        from psycopg import sql
        admin = Postgres(os.environ["FRUIT_TEST_DATABASE_URL"])
        schema = "fruit_test_" + uuid.uuid4().hex
        name = sql.Identifier(schema)
        with session(admin) as db:
            db.execute(sql.SQL("CREATE SCHEMA {}").format(name))

        def cleanup():
            with session(admin) as db:
                db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(name))

        self.addCleanup(cleanup)
        separator = "&" if urlsplit(admin.url).query else "?"
        target = Postgres(admin.url + separator + "options=-csearch_path%3D" + schema)
        with session(target) as db:
            self.assertEqual(db.execute("SELECT current_schema()").fetchone(), (schema,))
        return target


if os.getenv("FRUIT_TEST_DATABASE_URL"):
    if __package__:
        from . import test_server_orders as contract
    else:
        import test_server_orders as contract

    class PostgreSQLOrderTests(IsolatedSchema, contract.ServerOrderTests):
        """Run the full HTTP contract on PostgreSQL as well as SQLite."""


@unittest.skipUnless(os.getenv("FRUIT_TEST_DATABASE_URL"), "requires an isolated PostgreSQL test server")
class PostgreSQLTests(IsolatedSchema, unittest.TestCase):
    def setUp(self):
        self.target = self.database_target()

    def test_rehearse_migrate_read_back_and_refuse_divergence(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source = Path(directory.name) / "fruit.sqlite3"
        init_db(source)
        state = server.pack(dict(mode="real", status="verified", species="apple", prediction_g=50.01,
                                 truth_g=51, order_id="苹果", views=[dict(image_id="repeat")],
                                 draft=dict(instance_count=1, stage="first"),
                                 locked_evidence={"mass_route": {"perspective": {"method": "coin_cone_v1"}}}))
        later = server.pack(dict(mode="real", status="need_reference", prediction_g=100,
                                 observations=[{}, {"detected_species": "apple", "fruit_selection_required": True}]))
        data = bytes(range(256)) + b"\0\r\n"
        with session(source) as db:
            db.execute("INSERT INTO orders(rowid,id,state,config) VALUES(23,'a',?,'{}')", (later,))
            db.execute("INSERT INTO orders(rowid,id,state,config) VALUES(2,'b',?,'{}')", (state,))
            db.execute("INSERT INTO tasks(id,state,config) VALUES('t','{}','{}')")
            db.execute("INSERT INTO images VALUES('t',1,?)", (data,))
            db.execute("INSERT INTO order_images VALUES('b',1,?)", (data,))
            db.execute("INSERT INTO order_audio VALUES('b','v',?)", (data,))
            db.execute("INSERT INTO order_documents VALUES('b','d',?,'{}')", (data,))
            for rid in ("a", "B", "-12"):
                db.execute("INSERT INTO requests VALUES('order:b',?,'digest',?)", (rid, state))
            expected = order_summaries(db)
        trial = migrate(source, self.target)
        self.assertFalse(trial["copied"])
        with session(self.target) as db:
            self.assertIsNone(db.execute("SELECT to_regclass('orders')").fetchone()[0])
        completed = migrate(source, self.target, "apply")
        self.assertTrue(completed["copied"])
        self.assertEqual(completed["tables"], trial["tables"])
        self.assertTrue(migrate(source, self.target, "verify")["verified"])
        self.assertFalse(migrate(source, self.target, "apply")["copied"])
        init_db(self.target)
        with session(self.target) as db:
            self.assertEqual(order_summaries(db), expected)
            self.assertEqual(db.execute("SELECT jpeg FROM order_images").fetchone()[0], data)
            rowid, = db.execute("INSERT INTO orders(id,state,config) VALUES('c','{}','{}') RETURNING rowid").fetchone()
            self.assertEqual(rowid, 24)
        with self.assertRaises(StorageError):
            migrate(source, self.target, "apply")
        with session(self.target) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM orders").fetchone(), (3,))

    def test_last_table_failure_rolls_back_all_rows_and_identity(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source = Path(directory.name) / "fruit.sqlite3"
        init_db(source)
        init_db(self.target)
        with session(source) as db:
            db.execute("INSERT INTO orders(rowid,id,state,config) VALUES(45,'a','{}','{}')")
            db.execute("INSERT INTO requests VALUES('order:a','reject','digest','{}')")
        with session(self.target) as db:
            db.execute("ALTER TABLE requests ADD CONSTRAINT demo_guard CHECK(rid <> 'reject')")
        with self.assertRaises(StorageError):
            migrate(source, self.target, "apply")
        with session(self.target) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM orders").fetchone(), (0,))
            rowid, = db.execute("INSERT INTO orders(id,state,config) VALUES('c','{}','{}') RETURNING rowid").fetchone()
            self.assertEqual(rowid, 1)

    def test_remote_default_tls_and_redacted_error(self):
        import psycopg
        target = Postgres("postgresql://app:example@db.invalid/fruit")
        with patch.object(psycopg, "connect", side_effect=psycopg.OperationalError(target.url)) as connect:
            with self.assertRaises(StorageError) as error:
                init_db(target)
            self.assertNotIn("example", str(error.exception))
            self.assertEqual(connect.call_args.kwargs["sslmode"], "verify-full")

    def test_concurrent_replay_and_verification_history(self):
        init_db(self.target)
        ctx = orders.load_context()
        service = SimpleNamespace(order_catalog=ctx["references"], order_config=ctx["config"],
                                  order_density=ctx["density"], order_templates=ctx["templates"])

        def submit(action, oid, payload):
            with session(self.target) as db:
                result, _ = server.mutate_order(db, action, oid, payload, service)
                db.commit()
                return result

        create = dict(order_id="样本", mode="real", species="apple", request_id="same")
        with ThreadPoolExecutor(4) as pool:
            responses = list(pool.map(lambda _: submit("create", None, create), range(4)))
        current = responses[0]
        self.assertEqual(responses, [current] * 4)
        oid = current["id"]
        with self.assertRaises(server.Problem) as conflict:
            submit("create", None, dict(create, order_id="另一单"))
        self.assertEqual(conflict.exception.status, 409)
        before = server.pack(current)
        with session(self.target) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM orders").fetchone(), (1,))
            db.execute("UPDATE orders SET state=? WHERE id=?",
                       (server.pack(dict(current, status="locked", prediction_g=88.0)), oid))
        with self.assertRaises(server.Problem) as stale, session(self.target) as db:
            server.resume_order_write(db, oid, before, "order:" + oid, "outdated", "wrong-snapshot")
        self.assertEqual(stale.exception.status, 409)
        verify = dict(request_id="weighed", gross_g=100, tare_g=10, tare_measured=True,
                      verification_source="independent_scale")
        with ThreadPoolExecutor(3) as pool:
            verified = list(pool.map(lambda _: submit("verify", oid, verify), range(3)))
        self.assertEqual(verified, [verified[0]] * 3)
        corrected = submit("amend-verify", oid, dict(verify, gross_g=99, reason="秤读数更正", request_id="fixed"))
        self.assertEqual(corrected["truth_g"], 89)
        with self.assertRaises(RuntimeError), session(self.target) as db:
            begin_write(db, "order:" + oid, "abort")
            db.execute("UPDATE orders SET state='{}' WHERE id=?", (oid,))
            raise RuntimeError("rollback")
        with session(self.target) as db:
            saved = json.loads(db.execute("SELECT state FROM orders WHERE id=?", (oid,)).fetchone()[0])
            self.assertEqual(saved["verification_revisions"][0]["previous"]["truth_g"], 90)
            self.assertEqual(saved["truth_g"], 89)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM requests").fetchone(), (3,))
