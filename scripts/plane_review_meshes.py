"""Read completed mesh exports for one scene's surface_all run."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import stat

UPDATE_FOLDER = re.compile(r"update_([1-9][0-9]{0,11})")
ASSETS = {"mesh.ply": "application/octet-stream", "report.json": "application/json"}
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


@contextmanager
def directory(name, parent=None):
    fd = os.open(name, DIR_FLAGS, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def regular_file(folder, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        os.close(fd)
        raise FileNotFoundError(name)
    return os.fdopen(fd, "rb")


class SceneMeshes:
    def __init__(self, scene_root):
        self.root = Path(scene_root).resolve()

    @contextmanager
    def _meshes(self):
        with directory(self.root) as root, directory("surface_all", root) as run, directory("meshes", run) as meshes:
            yield meshes

    @staticmethod
    def _report(folder, update):
        with regular_file(folder, "report.json") as stream:
            report = json.load(stream)
        if not isinstance(report, dict) or report.get("update") != update:
            raise ValueError("Mesh report does not match update")
        return report

    def list(self):
        rows = []
        try:
            with self._meshes() as meshes:
                for name in os.listdir(meshes):
                    match = UPDATE_FOLDER.fullmatch(name)
                    if not match:
                        continue
                    update = int(match[1])
                    try:
                        with directory(name, meshes) as folder, regular_file(folder, "mesh.ply") as mesh:
                            report = self._report(folder, update)
                            rows.append({"update": update, "bytes": os.fstat(mesh.fileno()).st_size,
                                         "triangles": report.get("triangles")})
                    except (OSError, ValueError):
                        continue
        except OSError:
            pass
        return sorted(rows, key=lambda row: row["update"], reverse=True)

    def open(self, update, name):
        folder_name = "update_" + update
        if not UPDATE_FOLDER.fullmatch(folder_name) or name not in ASSETS:
            raise FileNotFoundError("Mesh unavailable")
        try:
            with self._meshes() as meshes, directory(folder_name, meshes) as folder:
                self._report(folder, int(update))
                if name == "report.json":
                    with regular_file(folder, "mesh.ply"):
                        pass
                return regular_file(folder, name)
        except (OSError, ValueError) as err:
            raise FileNotFoundError("Mesh unavailable") from err
