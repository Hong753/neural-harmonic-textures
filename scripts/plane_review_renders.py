"""Discover completed evaluation PNGs written by the NHT trainer for one scene."""

import hashlib
import json
import os
from pathlib import Path
import re
from threading import Lock

from plane_review_checkpoints import RUN_ORDER

FILENAME = re.compile(r"(train_sample|val_subset|val)_step([0-9]{1,12})_([0-9]{4,12})\.png")
PNG_HEADER = b"\x89PNG\r\n\x1a\n"
PNG_END = b"\0\0\0\0IEND\xaeB\x60\x82"


def complete_png(path):
    """Pillow writes directly to the final filename and appends the IEND chunk last."""
    try:
        with path.open("rb") as stream:
            if stream.read(len(PNG_HEADER)) != PNG_HEADER:
                return False
            stream.seek(-len(PNG_END), os.SEEK_END)
            return stream.read() == PNG_END
    except OSError:
        return False


def file_version(path):
    try:
        stat = path.stat(follow_symlinks=False)
        return stat.st_ino, stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def camera_names(path):
    if path.is_symlink():
        return {}
    try:
        data = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        "train_sample": data.get("train_sample_images", []),
        "val_subset": data.get("validation_images", []),
        "val": data.get("validation_all_images", data.get("validation_images", [])),
    }


class RenderInventory:
    def __init__(self, scene_run_root):
        self.root = Path(scene_run_root)
        self.lock = Lock()
        self.folders = {}
        self.paths = {}

    def _scan(self, run, folder):
        metadata = run / "probe.json"
        version = file_version(folder), file_version(metadata)
        previous = self.folders.get(run.name)
        if (previous and version == previous[0] and all(
                file_version(path) == value for path, value in previous[1].items())):
            return previous[2]
        names = camera_names(metadata)
        items = []
        pending = {}
        # When a new evaluation starts, reuse the completed files' signatures.
        # An idle run needs just the two stats above, regardless of view count.
        completed = previous[3] if previous else {}
        fresh = {}
        try:
            for path in folder.iterdir():
                match = FILENAME.fullmatch(path.name)
                if not match or path.is_symlink() or not path.is_file():
                    continue
                signature = file_version(path)
                if not signature:
                    continue
                if signature != completed.get(path.name) and not complete_png(path):
                    pending[path] = signature
                    continue
                fresh[path.name] = signature
                split, step, ordinal = match.groups()
                camera = int(ordinal)
                label = None
                candidates = names.get(split)
                if isinstance(candidates, list) and camera < len(candidates):
                    if isinstance(candidates[camera], str):
                        label = candidates[camera]
                identifier = hashlib.sha256(os.fsencode(run.name + "/" + path.name)).hexdigest()
                items.append((identifier, path, {
                    "id": identifier, "run": run.name, "split": split,
                    "update": int(step) + 1, "camera": camera, "name": label,
                }))
        except FileNotFoundError:
            pass
        self.folders[run.name] = version, pending, items, fresh
        return items

    def list(self):
        with self.lock:
            items = []
            seen = set()
            try:
                for run in self.root.iterdir():
                    folder = run / "renders"
                    if run.is_symlink() or folder.is_symlink() or not folder.is_dir():
                        continue
                    seen.add(run.name)
                    items.extend(self._scan(run, folder))
            except FileNotFoundError:
                pass
            self.folders = {name: cache for name, cache in self.folders.items() if name in seen}
            self.paths = {key: path for key, path, _ in items}
            return sorted((record for _, _, record in items), key=lambda r: (
                RUN_ORDER.get(r["run"], len(RUN_ORDER)), r["run"],
                -r["update"], r["split"], r["camera"],
            ))

    def resolve(self, identifier):
        with self.lock:
            path = self.paths.get(identifier)
            if (path is None or path.parent.parent.is_symlink() or path.parent.is_symlink()
                    or path.is_symlink() or not path.is_file() or not complete_png(path)):
                raise FileNotFoundError("Evaluation render unavailable.")
            return path
