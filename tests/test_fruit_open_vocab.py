"""Optional real-image smoke test uses the unmodified originals below.

* Paolo Neo, public domain: https://commons.wikimedia.org/wiki/File:Strawberry_fruit.jpg
* Dusan Bicanski, public domain: https://commons.wikimedia.org/wiki/File:Pear_fruit.jpg
* Evan-Amos, CC BY-SA 3.0: https://commons.wikimedia.org/wiki/File:Banana-Single.jpg

The separate mango photo by Kingaustin07 (CC BY-SA 4.0) was wrongly classified as
apple in the initial probe: https://commons.wikimedia.org/wiki/File:A_single_a_mango_fruit.jpg
These individual photos are functional checks, not accuracy or net-weight data.
"""
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fruit_open_vocab as vocab


class OptionalFruitDetectorTests(unittest.TestCase):
    def test_optional_backend_missing_is_explicit(self):
        with patch.dict(os.environ, {"FRUIT_OPEN_VOCAB_DIR": ""}):
            with self.assertRaises(vocab.Unavailable):
                vocab.detect(None)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(vocab.Unavailable):
                vocab.detect(None, directory=directory)

    def test_keeps_only_single_labels_and_unique_bounded_regions(self):
        items = vocab._candidates({
            "text_labels": ["pear", "peach", "pear peach", "grapes", "lemon", "lemon"],
            "scores": [0.7, 0.66, 0.9, 0.51, 0.44, float("nan")],
            "boxes": [[-2, 1, 20, 20], [0, 1, 20, 20], [24, 5, 34, 15],
                      [40, 0, 70, 20], [5, 27, 13, 37], [0, 41, 8, 49]]}, 50, 50)
        self.assertEqual([i["label"] for i in items], ["pear", "grape"])
        self.assertEqual([i["instance_id"] for i in items], ["ov1", "ov2"])
        self.assertEqual(items[0]["box"][0], 0)
        self.assertEqual(items[1]["box"][2], 49)

    @unittest.skipUnless(os.getenv("FRUIT_OPEN_VOCAB_DIR") and os.getenv("FRUIT_OPEN_VOCAB_FIXTURES"),
                         "set both local model and original-photo directories to run the image smoke test")
    def test_real_public_photo_examples(self):
        import cv2
        import numpy as np
        examples = (
            ("Strawberry_fruit.jpg", "strawberry", "9baa5005b6f8885cf4729122476f40dfb57875718fdaf12ed447af6be97f7fa0"),
            ("Pear_fruit.jpg", "pear", "ee45357e221b25ea6c6647c26c400172e3f84268fe3082472ddd6d3a4c521dd7"),
            ("Banana-Single.jpg", "banana", "fe23c58652b3da3471fd86bf333aa27b45f2d9238ad03b42f4dfc795acf3954c"),
        )
        for name, label, sha in examples:
            with self.subTest(name=name):
                raw = (Path(os.environ["FRUIT_OPEN_VOCAB_FIXTURES"]) / name).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), sha)
                img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                items, _ = vocab.detect(img)
                self.assertIn(label, {i["label"] for i in items})
