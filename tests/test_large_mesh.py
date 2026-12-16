"""Test streaming full-mesh rendering, occlusion, and interactive proxy isolation."""

import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import view_large_mesh as viewer


def write_scene(folder, padding=0, offset=0.0):
    mesh = folder / "orange4f/nht/meshes/worldmirror_direct_adaptive_covis32/mesh.ply"
    mesh.parent.mkdir(parents=True)
    raw = folder / "raw"
    sparse = raw / "sparse/0"
    sparse.mkdir(parents=True)
    (raw / "images").mkdir()
    (sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 256, 192, 128., 128., 128., 96.))
    with (sparse / "images.bin").open("wb") as stream:
        stream.write(struct.pack("<Q", 2))
        for i in range(2):
            stream.write(struct.pack("<i7di", i+1, 1., 0., 0., 0., -offset-.2*i, offset, 0., 1))
            stream.write(f"{i}.jpg".encode() + b"\0" + struct.pack("<Q", 0))
            Image.new("RGB", (256,192), (220, 210, 130)).save(raw / f"images/{i}.jpg")
    mesh.with_name("report.json").write_text(json.dumps(dict(scene="orange4f", source_scene=str(raw),
                                                coordinate_frame="original COLMAP world")))
    with mesh.open("wb") as out:
        out.write(("ply\nformat binary_little_endian 1.0\ncomment Created by Open3D\n"
                   f"element vertex {padding+7}\nproperty double x\nproperty double y\nproperty double z\n"
                   "property double nx\nproperty double ny\nproperty double nz\n"
                   "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                   "element face 3\nproperty list uchar int vertex_indices\nend_header\n").encode())
        out.seek(padding*51, 1)
        for x, y, z in [(-.45,-.55,1),(.45,-.55,1),(0,.5,1),
                        (-2,-2,2),(2,-2,2),(2,2,2),(-2,2,2)]:
            color = (230, 42, 17) if z==1 else (33, 104, 197)
            out.write(struct.pack("<6d3B", offset+x, y-offset, z, 0., 0., -1., *color))
        # The near face is first. The back rectangle must not obscure it.
        for face in [(0,1,2), (3,4,5), (3,5,6)]:
            out.write(struct.pack("<B3i", 3, *(i+padding for i in face)))
    return mesh


class LargeMesh(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_projection_and_occlusion_beyond_four_gibibytes(self):
        mesh = write_scene(self.root, padding=84_215_100, offset=1234567.89)
        self.assertGreater(mesh.stat().st_size, 2**32)
        self.assertEqual(mesh, viewer.pick_mesh(self.root / "orange4f", None))
        info = viewer.mesh_info(mesh)
        self.assertEqual(info["stride"], 51)
        _, cams = viewer.get_cameras("orange4f", mesh, None)
        settings = SimpleNamespace(width=256, views=[0,1])
        out = self.root / "renders"
        before = viewer.source_id(mesh)
        self.assertTrue(viewer.render_stills(mesh, cams, out, settings, info).is_file())
        self.assertEqual(before, viewer.source_id(mesh))
        with Image.open(out / "camera_000000_color.png") as image:
            self.assertEqual(image.getpixel((128, 96)), (230, 42, 17))
            self.assertEqual(image.getpixel((10, 10)), (33, 104, 197))
            self.assertEqual(image.getpixel((145, 96)), (230, 42, 17))
        with Image.open(out / "camera_000001_color.png") as image:
            self.assertEqual(image.getpixel((145, 96)), (33, 104, 197))
        with Image.open(out / "camera_000000_clay.png") as image:
            self.assertGreater(image.getpixel((128, 96))[0], 100)
        with self.assertRaises(ValueError):
            viewer.camera_input(cams, [2], 256)

    def test_proxy_reuse_and_invalidation(self):
        mesh = write_scene(self.root)
        out = self.root / "out"
        p, stats = viewer.get_proxy(mesh, out, 20)
        self.assertNotEqual(p, mesh)
        self.assertEqual(stats["triangles"], 3)
        self.assertTrue(stats["has_colors"])
        with patch("nht_mesh_proxy.build_proxy", side_effect=AssertionError("No rebuild needed")):
            self.assertEqual(viewer.get_proxy(mesh, out, 20)[0], p)
        with mesh.open("r+b") as f:
            f.seek(-40, 2)
            f.write(b"\x80")
        replacement, _ = viewer.get_proxy(mesh, out, 20)
        self.assertNotEqual(p, replacement)

    def test_interactive_only_exposes_preview_copy(self):
        mesh = write_scene(self.root, offset=3.e6)
        path, stats = viewer.get_proxy(mesh, self.root / "out", 20)
        raw, cams = viewer.get_cameras("orange4f", mesh, None)
        seen = []
        class FakeRenderer:
            def __init__(self, ply, transform, scale, style, device):
                seen.append((ply, transform, style))
            def render(self, pose, K, w, h):
                self.pose = pose
                return np.full((h,w,3), 98, dtype=np.uint8)
        with patch.dict(sys.modules, {"nht_mesh_render": SimpleNamespace(MeshRenderer=FakeRenderer)}):
            tool = viewer.interactive("orange4f", raw, cams, path, stats, 0, "cuda:0")
            self.assertEqual([m["id"] for m in tool.catalog()["models"]], ["clay","color","normals"])
            _, data, _ = tool.render(dict(ids=["clay","gt"],index=0,width=256,offset=[0,0,0],
                                          yaw=0.,pitch=0.,lossless=True))
            self.assertEqual(Image.open(io.BytesIO(data)).size,(512,192))
            self.assertEqual(seen[0][0], path)
            self.assertLess(np.abs(tool.cache["clay"].pose[0,3]), .11)
            self.assertAlmostEqual(seen[0][1][0,3], -3000000.1)


if __name__ == "__main__":
    unittest.main()
