import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from inspect_nht_planes import count_support, describe_evidence, make_overlays, project_samples
from nht_plane_preview import save_plane_preview


class InspectPlanesTest(unittest.TestCase):
    def test_evidence_reports_old_runs_and_actual_view_votes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertIn('unknown', describe_evidence(root)[0])
            path = root / 'planar_summary.json'
            path.write_text(json.dumps({'image_evidence': []}))
            self.assertIn('LiDAR only', describe_evidence(root)[0])
            (root / 'manifest.json').write_text(json.dumps({'backend': 'moge3', 'model': 'microsoft/moge-3-vitg'}))
            path.write_text(json.dumps({'image_evidence': {'cache_dirs': [folder],
                                                           'selected_train_views': 64, 'voting_views': 0}}))
            old = describe_evidence(root)
            self.assertIn('moge3 (microsoft/moge-3-vitg)', old[0])
            self.assertIn('0/64', old[-1])
            path.write_text(json.dumps({'image_discovery': {'camera_stations': 6, 'new_planes': 3, 'extended_planes': 1},
                                        'evidence_provenance': [{'backend': 'sam3', 'directory': 'moved'}]}))
            latest = describe_evidence(root)
            self.assertIn('sam3', latest[0])
            self.assertIn('6 camera stations, 3 new planes', latest[1])

    def test_counts_include_plane_zero_empty_equations_and_unknown(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'prior.npz'
            np.savez_compressed(path, labels=np.array([0, -1, 2, 0, 2], dtype='i4'),
                                confidence=np.array([1, 0, .2, .7, 0], dtype='f2'),
                                planes=np.zeros((3, 4)))
            total, counts, strong, zero = count_support(path)
            self.assertEqual((total, zero), (5, 1))
            np.testing.assert_array_equal(counts, [2, 0, 2])
            np.testing.assert_array_equal(strong, [2, 0, 0])

    def test_foreground_unknown_occludes_labeled_background(self):
        black = np.zeros((16, 16, 3), dtype='u1')
        pts = np.array([[0, 0, 3], [0, 0, -1], [0, 0, 2]])
        colors = np.array([[255, 5, 5], [5, 255, 5], [132, 132, 132]], dtype='u1')
        K = np.array([[10, 0, 8], [0, 10, 8], [0, 0, 1]])
        result = project_samples(black, pts, colors, np.eye(4), K, (16, 16))
        np.testing.assert_array_equal(result[8, 8], [99] * 3)
        np.testing.assert_array_equal(result[1, 1], [0] * 3)

    def test_only_training_photos_project_sampled_ply(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene, run, out = root / 'scene', root / 'run', root / 'overlays'
            run.mkdir()
            model = scene / 'sparse' / '0'
            model.mkdir(parents=True)
            (scene / 'images').mkdir()
            (model / 'cameras.bin').write_bytes(struct.pack('<QiiQQ4d', 1, 1, 1, 16, 16, 10., 10., 8., 8.))
            with (model / 'images.bin').open('wb') as f:
                f.write(struct.pack('<Q', 9))
                for i in reversed(range(9)):
                    name = f'{i:03}.png'
                    f.write(struct.pack('<i7di', i + 1, 1, 0, 0, 0, 0, 0, 0, 1))
                    f.write(name.encode() + b'\x00' + struct.pack('<Q', 0))
                    Image.new('RGB', (16, 16)).save(scene / 'images' / name)
            xyz = np.array([[0, 0, 3], [1, 0, 3], [0, 1, 3], [1, 1, 3]])
            prior = dict(labels=np.arange(4, dtype='i4'), confidence=np.ones(4))
            save_plane_preview(run / 'plane_preview.ply', xyz, prior, np.eye(4))
            make_overlays(run, scene, out, 2)
            self.assertEqual(sorted(p.name for p in out.iterdir()),
                             ['001.png.plane-overlay.jpg', '007.png.plane-overlay.jpg'])
            with Image.open(next(out.iterdir())) as pair:
                self.assertEqual(pair.size, (32, 16))


if __name__ == '__main__':
    unittest.main()
