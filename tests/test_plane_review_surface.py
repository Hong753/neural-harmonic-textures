import json
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plane_review_surface import SurfaceReview


class SurfaceReviewTests(unittest.TestCase):
    def test_maps_can_be_read_while_targets_are_being_prepared(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene"
            root = Path(tmp) / "surface_targets"
            review = SurfaceReview(root)
            self.assertEqual(review.inventory()["items"], [])
            (root / "views").mkdir(parents=True)
            (scene / "images").mkdir(parents=True)
            name = "desk.png"
            Image.new("RGB", (6, 4), (50, 60, 70)).save(scene / "images" / name)
            camera = dict(index=1, name=name, target_size=[3,2], native_size=[6,4], K=[[2.,0.,1.5],[0.,2.,1.],[0.,0.,1.]])
            config = root / ".config.json"
            config.write_text(json.dumps(dict(version=1, source_scene=str(scene), cameras=[camera])))
            self.assertEqual(review.inventory(), {"items": [], "total": 1, "complete": False})
            shape=(2,3)
            z = np.array([[1.,1.,0.],[2.,3.,5.]],dtype=np.float32)
            normals = np.zeros((*shape,3), np.float16)
            normals[:,:,2]=-1.
            weight = np.array([[.7,1.,0.],[0.,0.,.3]],np.float16)
            planes = np.array([[1,1,0],[0,0,0]],np.int32)
            lidar = np.zeros(shape,np.float32)
            lidar[1,0]=3.
            filename = root / "views/00000001.npz"
            np.savez_compressed(filename,depth=z,weight=weight,plane_id=planes,normal=normals,lidar_depth=lidar)
            listing=review.inventory()
            self.assertFalse(listing["complete"])
            self.assertEqual([v["name"] for v in listing["items"]],[name])
            key=listing["items"][0]["id"]
            meta=json.loads(review.asset(key,"summary")[0])
            self.assertEqual((meta["valid"],meta["planar"],meta["lidar"],meta["plane_count"]),(3,2,1,1))
            def pixels(layer):
                return np.asarray(Image.open(BytesIO(review.asset(key,layer)[0])))
            self.assertTrue(np.all(pixels("confidence")[weight==0]==0))
            self.assertTrue(np.all(pixels("depth")[weight==0]==0))
            self.assertTrue(np.all(pixels("normals")[weight==0]==0))
            self.assertEqual(np.count_nonzero(pixels("lidar")),1)
            self.assertFalse(np.allclose(pixels("planes")[0,0],pixels("rgb")[0,0]))
            np.testing.assert_array_equal(pixels("planes")[1],pixels("rgb")[1])
            cloud,mime=review.asset(key,"cloud")
            self.assertIn("html",mime)
            self.assertIn(b"Accepted dense camera surface",cloud)
            self.assertIn(b'"groups":[[-1,1],[1,2]]',cloud)
            manifest = dict(json.loads(config.read_bytes()), accepted=[1])
            (root / "manifest.json").write_text(json.dumps(manifest))
            self.assertTrue(review.inventory()["complete"])
            with self.assertRaises(FileNotFoundError):
                review.asset("../arbitrary","depth")
            with self.assertRaises(FileNotFoundError):
                review.asset(key,"arbitrary")
            filename.unlink()
            self.assertEqual(review.inventory()["items"], [])
