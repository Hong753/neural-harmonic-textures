"""Synthetic Open3D triangle PLY fixtures for the bounded preview builder."""

from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_mesh_proxy import build_proxy


def write_mesh(file, xyz, faces, colors=True, normal=True, coord="double"):
    header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
    header += "".join(f"property {coord} {k}\n" for k in "xyz")
    if normal:
        header += "".join(f"property {coord} n{k}\n" for k in "xyz")
    if colors:
        header += "".join(f"property uchar {k}\n" for k in ("red", "green", "blue"))
    header += f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    position = "<f8" if coord == "double" else "<f4"
    fields = [("xyz",position,3)]
    if normal:
        fields.append(("n",position,3))
    if colors:
        fields.append(("c","u1",3))
    vertices = np.zeros(len(xyz), fields)
    vertices["xyz"] = xyz
    if colors:
        vertices["c"] = [45, 143, 244]
    if normal:
        vertices["n"] = [0., 0., 1.]
    triangles = np.zeros(len(faces), [("n","u1"),("v","<i4",3)])
    triangles["n"] = 3
    triangles["v"] = faces
    with file.open("wb") as stream:
        stream.write(header.encode())
        vertices.tofile(stream)
        triangles.tofile(stream)


def read_mesh(file, stats):
    with file.open("rb") as f:
        header = []
        while True:
            line = f.readline()
            if line == b"end_header\n":
                break
            assert line
            header.append(line)
        assert f"element vertex {stats['vertices']}\n".encode() in header
        assert f"element face {stats['triangles']}\n".encode() in header
        columns = [("xyz","<f8",3)]
        if stats["has_colors"]:
            columns.append(("c","u1",3))
        points = np.fromfile(f, columns, stats["vertices"])
        faces = np.fromfile(f, [("n","u1"),("v","<i4",3)], stats["triangles"])
        assert not f.read(1)
        assert (faces["n"] == 3).all()
        return points, faces["v"]


@unittest.skipUnless(shutil.which("g++"), "C++17 compiler required")
class TestMeshProxy(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.source = self.root / "source mesh.ply"
        self.dest = self.root / "preview.ply"

    def test_both_streams_coarsen_preserving_world_and_color(self):
        n = 280
        y, x = np.indices((n, n)).reshape(2,-1)
        origin = [408978.124, -3778931.123456, 42.]
        points = np.stack((x*.005, y*.005, x*0.),1)+origin
        starts = np.flatnonzero((x<n-1) & (y<n-1))
        triangles = np.concatenate([starts[:,None]+[0,1,n+1], starts[:,None]+[n+1,n,0]])
        write_mesh(self.source, points, triangles)
        original = self.source.read_bytes()
        stats = build_proxy(self.source, self.dest, 1800)
        self.assertEqual(original, self.source.read_bytes())
        self.assertGreater(stats["triangles"], 300)
        self.assertLessEqual(stats["triangles"], 1800)
        points, faces = read_mesh(self.dest, stats)
        self.assertEqual(len(np.unique(np.sort(faces,1), axis=0)), len(faces))
        self.assertTrue(np.all(np.diff(np.sort(faces,1),axis=1)>0))
        self.assertEqual(set(faces.flat), set(range(len(points))))
        self.assertTrue((points["c"] == [45, 143, 244]).all())
        p = points["xyz"] - origin
        self.assertTrue(np.all(np.ptp(p[:,:2],axis=0)>1.28))
        self.assertTrue((p[:,2] == 0).all())
        ab = p[faces[:,1]]-p[faces[:,0]]
        ac = p[faces[:,2]]-p[faces[:,0]]
        self.assertTrue((np.cross(ab, ac)[:,2] > 0).all())
        self.assertEqual(sorted(self.root.iterdir()), [self.dest, self.source])

    def test_missing_colors_and_flat_duplicate_faces(self):
        points = [[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],[0.,1.,0.]]
        write_mesh(self.source,points,[[0,1,3],[0,1,2],[3,1,0],[0,0,1]],False,False,"float")
        stats = build_proxy(self.source,self.dest)
        self.assertFalse(stats["has_colors"])
        self.assertEqual(stats["triangles"], 1)
        p, faces = read_mesh(self.dest,stats)
        np.testing.assert_allclose(p["xyz"],np.array(points)[[0,1,3]])
        np.testing.assert_array_equal(faces, [[0,1,2]])
        with self.assertRaises(FileExistsError):
            build_proxy(self.source,self.dest)
        with self.assertRaises(FileExistsError):
            build_proxy(self.source,self.source)

    def test_invalid_data_leaves_no_output(self):
        write_mesh(self.source, [[0,0,0],[1,0,0],[0,1,0]], [[0,-1,2]])
        with self.assertRaises(RuntimeError):
            build_proxy(self.source,self.dest)
        with self.source.open("r+b") as f:
            f.truncate(f.seek(0,2)-1)
        with self.assertRaises(RuntimeError):
            build_proxy(self.source,self.dest)
        self.assertEqual(list(self.root.iterdir()), [self.source])


if __name__=="__main__":
    unittest.main()
