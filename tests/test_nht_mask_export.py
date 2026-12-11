"""Exercise SAM 3 prompt overlap and cached mask previews with no network or GPU."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_nht_plane_evidence as evidence


class TestMaskExport(unittest.TestCase):
    def test_all_training_views_keep_filename_split_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp)
            (scene / "images").mkdir()
            names = [f"{i:02d}.png" for i in range(19)]
            train = [name for i, name in enumerate(names) if i % 8]
            for name in train:
                Image.new("RGB", (4, 3)).save(scene / "images" / name)
            cameras = {1: (np.eye(3), (4, 3))}
            rows = [(name, 1, np.eye(4)) for name in names]
            with (patch.object(evidence, "_cameras", return_value=cameras),
                  patch.object(evidence, "_registered_images", return_value=rows)):
                full, digest = evidence.select_inputs(scene, 0)
                explicit, previous_digest = evidence.select_inputs(scene, len(train))
                subset, _ = evidence.select_inputs(scene, 3)
                with self.assertRaisesRegex(ValueError, "nonnegative"):
                    evidence.select_inputs(scene, -1)
            self.assertEqual([name for name, _, _ in full], train)
            self.assertEqual([name for name, _, _ in explicit], train)
            self.assertEqual(digest, previous_digest)
            self.assertEqual([name for name, _, _ in subset], [train[0], train[7], train[-1]])

    def test_cli_sends_published_prompt_sets_in_order(self):
        common = ["export", "--source", "scene", "--output", "cache", "--backend", "sam3"]
        published = ["wall", "floor", "door", "screen", "window", "ceiling", "table"]
        for extra, expected in [
                ([], published),
                (["--prompt-set", "planargs"], published),
                (["--prompt-set", "mushroom"], published + ["blackboard", "sofa"]),
                (["--prompt-set", "layout"], ["wall", "floor", "ceiling"]),
                (["--prompt", "tabletop", "--prompt", "drawer front"], ["tabletop", "drawer front"])]:
            with self.subTest(extra=extra), patch.object(sys, "argv", common + extra), patch.object(evidence, "export") as run:
                evidence.main()
                self.assertEqual(run.call_args.kwargs["prompts"], expected)
                self.assertEqual(run.call_args.args[4], 0)

    def test_prompt_scores_and_overlaps_keep_distinct_instances(self):
        full = torch.ones(2, 4, dtype=torch.bool)
        left, right = full.clone(), full.clone()
        left[:, 2:], right[:, :2] = False, False

        class Processor:
            def set_image(self, image):
                return {}

            def set_text_prompt(self, *, prompt, state):
                self.assert_fresh(state)
                options = {"wall": ([left, right], [.7, .9]), "floor": ([full], [.8]),
                           "ceiling": ([], [])}
                masks, scores = options[prompt]
                state["masks"] = (torch.stack(masks)[:, None] if masks else torch.zeros(0, 1, 2, 4))
                state["scores"] = torch.tensor(scores)
                return state

            def assert_fresh(self, state):
                assert not state, "previous prompt masks retained"

            def reset_all_prompts(self, state):
                state.clear()

        actual = evidence.sam3_segments(Processor(), np.zeros((2, 4, 3), np.uint8), evidence.LAYOUT_PROMPTS)
        self.assertEqual(set(actual), {"segments", "segment_prompt_ids", "segment_scores"})
        np.testing.assert_array_equal(actual["segments"], [[2, 2, 1, 1]] * 2)
        np.testing.assert_array_equal(actual["segment_prompt_ids"], [0, 1, 2])
        np.testing.assert_allclose(actual["segment_scores"], [0., .9, .8])

    def test_export_cache_and_overlays_without_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            scene, out = base / "scene", base / "cache"
            name = "sub/01.jpg"
            image_path = scene / "images" / name
            image_path.parent.mkdir(parents=True)
            Image.new("RGB", (80, 40), (23, 34, 45)).save(image_path)
            labels = np.zeros((40, 80), np.int32)
            labels[10:30, 8:78] = 1
            frame = {"segments": labels, "segment_prompt_ids": np.array([0, 1], dtype=np.int32),
                     "segment_scores": np.array([0, .9], np.float32)}
            with (patch.object(evidence, "select_inputs", return_value=([(name, image_path, np.eye(3))], "digest")),
                  patch.object(evidence, "load_sam3_backend", return_value=lambda *_: frame) as load):
                # A cache made by the original exporter remains usable with its three prompts.
                old = base / "layout"
                evidence.export(scene, old, "sam3", "facebook/sam3", 1, 1024, None, "cpu",
                                prompts=["wall", "floor", "ceiling"])
                evidence.export(scene, old, "sam3", "facebook/sam3", 1, 1024, None, "cpu",
                                prompts=evidence.PROMPT_SETS["layout"])
                with self.assertRaisesRegex(ValueError, "Different inputs or settings"):
                    evidence.export(scene, old, "sam3", "facebook/sam3", 1, 1024, None, "cpu")
                load.assert_called_once()
                load.reset_mock()
                for _ in range(2):
                    evidence.export(scene, out, "sam3", "facebook/sam3", 1, 1024, None, "cpu")
                load.assert_called_once()
                with self.assertRaisesRegex(ValueError, "Different inputs or settings"):
                    evidence.export(scene, out, "sam3", "facebook/sam3", 1, 1024, None, "cpu", prompts=["table"])
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertNotIn("depth_convention", manifest)
            self.assertEqual(manifest["prompts"], list(evidence.PLANARGS_PROMPTS))
            with np.load(out / (name + ".npz")) as result:
                np.testing.assert_array_equal(result["segments"], labels)
            for backend in ("sam3", "pixelwise-planarity"):
                manifest["backend"] = backend
                if backend == "pixelwise-planarity":
                    np.savez(out / (name + ".npz"), segments=labels, valid=labels.astype(bool))
                (out / "manifest.json").write_text(json.dumps(manifest))
                evidence.save_previews(out)
                with Image.open(out / "previews" / (name + ".jpg")) as preview:
                    self.assertEqual(preview.size, (80, 40))
                    pixels = np.asarray(preview, dtype=float)
                    self.assertGreater(np.linalg.norm(pixels[16, 16] - pixels[3, 3]), 30.)


if __name__ == "__main__":
    unittest.main()
