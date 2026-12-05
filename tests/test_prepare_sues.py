"""Split integrity and file-safety tests with a miniature input tree."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prepare_sues import prepare, read_split


class SplitTests(unittest.TestCase):
    def test_recorded_split(self):
        split = read_split()
        self.assertEqual(len(split["train"]), 120)
        self.assertEqual(len(split["test"]), 80)
        self.assertIn("0008", split["test"])
        self.assertFalse(set(split["train"]) & set(split["test"]))

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.raw = self.root / "raw"
        for site in ["0001", "0008"]:
            sat = self.raw / "satellite-view" / site
            sat.mkdir(parents=True)
            (sat / "0.png").write_bytes(b"satellite")
            drone = self.raw / "drone_view_512" / site / "150"
            drone.mkdir(parents=True)
            for i in range(50):
                (drone / f"{i}.jpg").write_bytes(f"{site}/{i}".encode())

    def run_small(self, out, **kwargs):
        sites = {"train": ["0001"], "test": ["0008"]}
        with patch("prepare_sues.read_split", return_value=sites), patch("prepare_sues.HEIGHTS", ("150",)):
            return prepare(self.raw, out, **kwargs)

    def test_check_only(self):
        target = self.root / "new" / "test"
        self.assertEqual(self.run_small(target, check_only=True), 153)
        self.assertFalse(target.parent.exists())

    def check_layout(self, mode):
        source = self.raw / "drone_view_512/0008/150/7.jpg"
        target = self.root / mode
        self.assertEqual(self.run_small(target, mode=mode), 153)
        self.assertTrue((target / "Training/150/drone/0001/1.jpg").is_file())
        for role in ("query", "gallery"):
            folder = target / "Testing/150" / f"{role}_drone"
            self.assertFalse((folder / "0001").exists())
            image = folder / "0008/7.jpg"
            self.assertEqual(image.read_bytes(), source.read_bytes())
            self.assertEqual(image.samefile(source), mode == "hardlink")
            self.assertTrue((target / "Testing/150" / f"{role}_satellite/0008/0.png").is_file())
        with self.assertRaises(FileExistsError):
            self.run_small(target, mode=mode)

    def test_copy(self):
        self.check_layout("copy")

    def test_hardlink(self):
        try:
            os.link(self.raw / "satellite-view/0001/0.png", self.root / "probe")
        except OSError as exc:
            self.skipTest(f"Hard links unavailable in the temporary directory: {exc.strerror}")
        self.check_layout("hardlink")

    def test_bad_inputs_fail_before_writing(self):
        with self.assertRaises(ValueError):
            self.run_small(self.raw / "new")
        missing = self.raw / "drone_view_512/0008/150/42.jpg"
        missing.unlink()
        with self.assertRaises(ValueError):
            self.run_small(self.root / "out")
        self.assertFalse((self.root / "out").exists())
