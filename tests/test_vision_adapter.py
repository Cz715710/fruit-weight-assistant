import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import vision_adapter

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def env(**values):
    previous = {key: os.environ.get(key) for key in values}
    for key, value in values.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def write_model(directory, shards=("model.safetensors",), index=None):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    if index is not None:
        (path / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"layer": index}}), encoding="utf-8")
    for shard in shards:
        (path / shard).write_bytes(b"")
    return path


class ModelStatusTests(unittest.TestCase):
    def test_missing_environment_is_explicit(self):
        with env(FRUIT_RTDETR_DIR=None, FRUIT_SAM2_DIR=None):
            state = vision_adapter.model_status()
        self.assertFalse(state["models_ready"])
        self.assertFalse(state["reference_ready"])
        self.assertFalse(state["ready"])
        tasks = {item["task"] for item in state["missing_models"]}
        self.assertIn("instance_detection", tasks)
        self.assertIn("instance_segmentation", tasks)
        self.assertIn("registered_reference_detection", tasks)
        self.assertEqual(state["models"]["rtdetr"]["state"], "missing_env")
        self.assertEqual(state["models"]["sam2"]["state"], "missing_env")

    def test_local_safetensors_layout_is_ready_without_loading_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            rtdetr = write_model(Path(temp) / "rtdetr")
            sam2 = write_model(Path(temp) / "sam2")
            with env(FRUIT_RTDETR_DIR=rtdetr, FRUIT_SAM2_DIR=sam2):
                state = vision_adapter.model_status()
            self.assertTrue(state["models"]["rtdetr"]["ready"])
            self.assertTrue(state["models"]["sam2"]["ready"])
            self.assertEqual(state["models"]["rtdetr"]["weights"], ["model.safetensors"])
            self.assertTrue(state["models_ready"])
            self.assertFalse(state["reference_ready"])
            self.assertFalse(state["ready"])
            tasks = {item["task"] for item in state["missing_models"]}
            self.assertEqual(tasks, {"registered_reference_detection"})

    def test_missing_shard_is_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rtdetr"
            write_model(path, shards=(), index="model-00001-of-00002.safetensors")
            with env(FRUIT_RTDETR_DIR=path):
                state = vision_adapter.model_status()
        self.assertFalse(state["models"]["rtdetr"]["ready"])
        self.assertEqual(state["models"]["rtdetr"]["state"], "missing_shards")

    def test_no_fake_reference_template_is_installed(self):
        inventory = vision_adapter.reference_inventory()
        self.assertEqual(inventory["ready"], 0)
        self.assertEqual(inventory["state"], "template-not-registered")
        self.assertTrue(all(item["state"] == "template-not-registered"
                            for item in inventory["entries"]))


class GeometryTests(unittest.TestCase):
    def test_edges_and_area(self):
        quad = [[0.0, 0.0], [100.0, 0.0], [100.0, 50.0], [0.0, 50.0]]
        self.assertEqual(vision_adapter._edges(quad), [100.0, 50.0, 100.0, 50.0])
        self.assertAlmostEqual(vision_adapter._polygon_area(quad), 5000.0)

    def test_registered_axis_follows_template_geometry(self):
        template = {
            "quad": [[0, 0], [100, 0], [100, 50], [0, 50]],
            "length_axis": "horizontal",
        }
        self.assertTrue(vision_adapter._is_registered_horizontal(template, 1.6))
        template["length_axis"] = "vertical"
        self.assertFalse(vision_adapter._is_registered_horizontal(template, 0.625))

    def test_cli_status_is_structured_json_without_model_dirs(self):
        with env(FRUIT_RTDETR_DIR=None, FRUIT_SAM2_DIR=None):
            completed = subprocess.run(
                [sys.executable, str(ROOT / "vision_adapter.py"), "--status"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
                cwd=str(ROOT), env=dict(os.environ),
            )
        self.assertEqual(completed.returncode, 0, completed.stderr.decode("utf-8", "replace"))
        data = json.loads(completed.stdout.decode("utf-8"))
        self.assertEqual(data["status"], "ok")
        self.assertFalse(data["models_ready"])
        self.assertTrue(data["missing_models"])
        self.assertEqual(data["adapter_version"], vision_adapter.ADAPTER_VERSION)


if __name__ == "__main__":
    unittest.main()
