"""Discover fully written single-GPU NHT checkpoints under one scene's A100 output root."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import re
import stat
from zipfile import BadZipFile, ZipFile


# The trainer writes zero-based step indices in the filename.
CHECKPOINT_NAME = re.compile(r"ckpt_(0|[1-9][0-9]*)_rank0\.pt")
RUN_ORDER = {"surface_all": 0, "planar-moge_all": 1, "continuous": 2}


@lru_cache(maxsize=256)
def _complete_archive(path, signature):
    # torch.save appends the ZIP central directory after all tensor storages. Avoid
    # deserializing or checksumming gigabytes of weights on every dashboard poll.
    # The signature invalidates results when the writer appends or replaces a file.
    try:
        with ZipFile(path) as archive:
            names = set(archive.namelist())
        for name in names:
            prefix, separator, leaf = name.rpartition("/")
            if separator and leaf == "data.pkl" and prefix + "/version" in names:
                return any(item.startswith(prefix + "/data/") for item in names)
    except (BadZipFile, OSError, ValueError, NotImplementedError):
        pass
    return False


def _checkpoint_id(path, signature):
    return hashlib.sha256(os.fsencode(path) + repr(signature).encode("ascii")).hexdigest()


class CheckpointInventory:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def _candidates(self):
        # Only enumerate direct children of this scene. In particular, neither the
        # browser nor a symlink in an output directory can select another scene.
        for run in self.root.glob("*"):
            ckpts = run / "ckpts"
            if run.is_symlink() or ckpts.is_symlink() or not ckpts.is_dir():
                continue
            for path in ckpts.glob("ckpt_*_rank0.pt"):
                match = CHECKPOINT_NAME.fullmatch(path.name)
                if not match:
                    continue
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    signature = (info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns)
                    yield run.name, int(match[1]) + 1, path, signature

    def list(self):
        rows = [
            {"id": _checkpoint_id(path, signature), "run": run, "update": update}
            for run, update, path, signature in self._candidates()
            if _complete_archive(path, signature)
        ]
        rows.sort(key=lambda row: (RUN_ORDER.get(row["run"], len(RUN_ORDER)), row["run"], -row["update"]))
        return rows

    def resolve(self, checkpoint_id):
        if isinstance(checkpoint_id, str) and re.fullmatch(r"[a-f0-9]{64}", checkpoint_id):
            for _, _, path, signature in self._candidates():
                if _checkpoint_id(path, signature) == checkpoint_id and _complete_archive(path, signature):
                    return path
        raise FileNotFoundError("Saved checkpoint is unavailable.")
