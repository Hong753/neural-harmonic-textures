"""Exercise incremental evaluation publication on the actual trainer naming convention."""

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plane_review_renders import RenderInventory

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class TestEvaluationRenders(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.run = root / "office/planar-moge_all"
        self.renders = self.run / "renders"
        self.inventory = RenderInventory(self.run.parent)

    def test_live_publish_before_checkpoint_and_retention(self):
        self.assertEqual(self.inventory.list(), [])
        self.renders.mkdir(parents=True)
        path = self.renders / "val_subset_step999_0000.png"
        valid = self.renders / "train_sample_step999_0000.png"
        path.write_bytes(PNG[:-12])
        valid.write_bytes(PNG)
        (self.run / "probe.json").write_text(json.dumps({
            "validation_images": ["valcam.jpg"], "train_sample_images": ["traincam.jpg"],
            "validation_all_images": ["allcam.jpg"],
        }))
        items = self.inventory.list()
        self.assertEqual([(r["name"], r["update"]) for r in items], [("traincam.jpg", 1000)])
        # A partially written frame doesn't cause already known files to reopen on every visit.
        with patch("plane_review_renders.complete_png", side_effect=AssertionError):
            self.assertEqual(self.inventory.list(), items)
        with path.open("ab") as stream:
            stream.write(PNG[-12:])
        self.assertEqual({r["name"] for r in self.inventory.list()}, {"traincam.jpg", "valcam.jpg"})
        final = self.renders / "val_step119999_0000.png"
        final.write_bytes(PNG)
        item = self.inventory.list()[0]
        self.assertEqual((item["camera"], item["name"], item["update"], item["split"]),
                         (0, "allcam.jpg", 120000, "val"))
        self.assertEqual(self.inventory.resolve(item["id"]), final)
        final.unlink()
        with self.assertRaises(FileNotFoundError):
            self.inventory.resolve(item["id"])
        self.assertEqual(len(self.inventory.list()), 2)

    def test_surface_run_is_discoverable_alongside_prior_runs(self):
        filename = "val_subset_step999_0000.png"
        for run in ["planar-moge_all", "surface_all", "continuous"]:
            folder = self.run.parent / run / "renders"
            folder.mkdir(parents=True)
            (folder / filename).write_bytes(PNG)
        self.assertEqual([row["run"] for row in self.inventory.list()],
                         ["surface_all", "planar-moge_all", "continuous"])

    def test_scene_boundaries_and_stale_symlinks(self):
        self.renders.mkdir(parents=True)
        outside = self.run.parents[1] / "other-run"
        (outside / "renders").mkdir(parents=True)
        filename = "val_subset_step2999_0010.png"
        (outside / "renders" / filename).write_bytes(PNG)
        (self.run.parent / "sibling").symlink_to(outside, target_is_directory=True)
        (self.renders / filename).symlink_to(outside / "renders" / filename)
        (self.renders / "anything.png").write_bytes(PNG)
        self.assertEqual(self.inventory.list(), [])
        original = self.renders / "val_step2999_0000.png"
        original.write_bytes(PNG)
        [item] = self.inventory.list()
        self.renders.rename(self.run / "old-renders")
        self.renders.symlink_to(outside / "renders", target_is_directory=True)
        with self.assertRaises(FileNotFoundError):
            self.inventory.resolve(item["id"])
        self.assertEqual(self.inventory.list(), [])
