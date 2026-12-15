"""CPU tests for live preview of original Graphdeco PLY files."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nht_live_ply as ply


class GaussianPlyTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "point_cloud.ply"

    def write(self, degree=3, big=False, drop=(), add=(), bad=None):
        n, k = 5, (degree + 1) ** 2
        data = {
            "x": .1, "y": .2, "z": .3, "nx": 0., "ny": 0., "nz": 0.,
            "f_dc_0": 11., "f_dc_1": 12., "f_dc_2": 13.,
            **{f"f_rest_{j}": 100 + j for j in range(3 * (k - 1))},
            "opacity": -2., "scale_0": -1., "scale_1": -3., "scale_2": -5.,
            "rot_0": 1., "rot_1": 0., "rot_2": 0., "rot_3": 0.,
        }
        data.update(bad or {})
        names = sorted(set(data) - set(drop)) + list(add)
        fmt = "binary_big_endian" if big else "binary_little_endian"
        header = ["ply", "format " + fmt + " 1.0", "comment example", f"element vertex {n}"]
        header.extend("property float " + key for key in names)
        values = np.tile([data.get(key, 0.) for key in names], (n, 1))
        values[:, names.index("x")] += np.arange(n)
        self.path.write_bytes(("\n".join(header) + "\nend_header\n").encode() +
                              values.astype(">f4" if big else "<f4").tobytes())

    def test_stream_and_transpose(self):
        for degree in range(5):
            with self.subTest(degree=degree), patch.object(ply, "_CHUNK", 2):
                self.write(degree=degree, big=degree == 4)
                before = self.path.read_bytes()
                with patch.object(np, "fromfile", side_effect=AssertionError("discovery read weights")):
                    self.assertTrue(ply.is_gaussian_ply(self.path))
                s, coeffs, actual = ply.load_ply(self.path, device="cpu")
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(actual, degree)
                for tensor in (*s.values(), coeffs):
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertTrue(tensor.is_contiguous())
                torch.testing.assert_close(s["means"][:, 0], torch.arange(5) + .1)
                torch.testing.assert_close(s["quats"][0], torch.tensor([1., 0., 0., 0.]))
                torch.testing.assert_close(s["opacities"], torch.full((5,), -2.))
                torch.testing.assert_close(s["scales"][4], torch.tensor([-1., -3., -5.]))
                k = (degree + 1) ** 2
                self.assertEqual(tuple(coeffs.shape), (5, k, 3))
                torch.testing.assert_close(coeffs[0, 0], torch.tensor([11., 12., 13.]))
                rest = torch.arange(3 * (k - 1), dtype=torch.float32).view(3, k - 1).T + 100
                torch.testing.assert_close(coeffs[-1, 1:], rest)

    def test_skip_incomplete_or_non_gaussian(self):
        self.assertFalse(ply.is_gaussian_ply(self.path))
        self.path.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                              b"property float x\nproperty float y\nproperty float z\nend_header\n" + bytes(12))
        self.assertFalse(ply.is_gaussian_ply(self.path))
        self.write()
        self.path.write_bytes(self.path.read_bytes()[:-1])
        self.assertFalse(ply.is_gaussian_ply(self.path))
        with self.assertRaisesRegex(ValueError, "payload"):
            ply.load_ply(self.path, "cpu")
        for opts in [dict(drop=["opacity"]), dict(drop=["rot_3"]), dict(add=["x"]),
                     dict(drop=["f_rest_8"]), dict(add=["f_dc_3"]), dict(degree=5),
                     dict(drop=["f_rest_12"], add=["f_rest_90"])]:
            self.write(**opts)
            self.assertFalse(ply.is_gaussian_ply(self.path), opts)

    def test_invalid_payload(self):
        for bad in [{"x": np.nan}, {"f_rest_41": np.inf}, {"rot_0": 0.}]:
            self.write(bad=bad)
            with self.assertRaises(ValueError):
                ply.load_ply(self.path, device="cpu")


if __name__ == "__main__":
    unittest.main()
