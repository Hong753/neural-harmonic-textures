from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile, ZIP_STORED

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plane_review_checkpoints import CheckpointInventory


def torch_zip():
    # The inventory reads only the container structure, not checkpoint weights.
    stream = BytesIO()
    with ZipFile(stream, "w", ZIP_STORED) as archive:
        archive.writestr("ckpt/data.pkl", b"metadata")
        archive.writestr("ckpt/version", b"3\n")
        archive.writestr("ckpt/data/0", bytes(32))
    return stream.getvalue()


class TestCheckpointInventory(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "orange_office"
        self.store = CheckpointInventory(self.root)

    def put(self, run, name, data=None):
        path = self.root / run / "ckpts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(torch_zip() if data is None else data)
        return path

    def test_order_and_resolve_completed_checkpoints(self):
        self.assertEqual(self.store.list(), [])
        self.put("continuous", "ckpt_119999_rank0.pt")
        self.put("planar-moge_all", "ckpt_6999_rank0.pt")
        self.put("planar-moge_all", "ckpt_29999_rank0.pt")
        latest = self.put("surface_all", "ckpt_6999_rank0.pt")
        self.put("fixed", "ckpt_1999_rank0.pt")
        self.put("planar-moge_all", "ckpt_59999_rank1.pt")
        self.put("planar-moge_all", "ckpt_99999_rank0.pt.tmp")
        rows = self.store.list()
        self.assertEqual([(r["run"], r["update"]) for r in rows], [
            ("surface_all", 7000), ("planar-moge_all", 30000), ("planar-moge_all", 7000),
            ("continuous", 120000), ("fixed", 2000),
        ])
        self.assertEqual(self.store.resolve(rows[0]["id"]), latest)
        latest.unlink()
        with self.assertRaises(FileNotFoundError):
            self.store.resolve(rows[0]["id"])

    def test_in_progress_checkpoint_becomes_ready(self):
        complete = torch_zip()
        path = self.put("continuous", "ckpt_6999_rank0.pt", complete[:-22])
        self.assertEqual(self.store.list(), [])
        with path.open("ab") as writer:
            writer.write(complete[-22:])
        row, = self.store.list()
        self.assertEqual(self.store.resolve(row["id"]), path)
        path.write_bytes(b"unfinished replacement")
        self.assertEqual(self.store.list(), [])
        with self.assertRaises(FileNotFoundError):
            self.store.resolve(row["id"])

    def test_exclude_symlinks_and_foreign_archives(self):
        office = self.put("fixed", "ckpt_6999_rank0.pt")
        with ZipFile(office, "w") as archive:
            archive.writestr("other.json", "{}")
        external = self.root.parent / "orange4f/continuous/ckpts"
        external.mkdir(parents=True)
        target = external / "ckpt_6999_rank0.pt"
        target.write_bytes(torch_zip())
        (self.root / "alias").symlink_to(external.parent, target_is_directory=True)
        (self.root / "discrete").mkdir()
        (self.root / "discrete/ckpts").symlink_to(external, target_is_directory=True)
        (office.parent / "ckpt_29999_rank0.pt").symlink_to(target)
        self.assertEqual(self.store.list(), [])
        other_id = CheckpointInventory(self.root.parent / "orange4f").list()[0]["id"]
        for bad_id in (other_id, "../orange4f", str(office), [], None):
            with self.subTest(bad_id=bad_id), self.assertRaises(FileNotFoundError):
                self.store.resolve(bad_id)


if __name__ == "__main__":
    unittest.main()
