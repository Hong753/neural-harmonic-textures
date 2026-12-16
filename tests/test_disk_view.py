"""Exercise live checkpoint discovery, camera centering and frame modes on CPU."""
import io
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_model import DiskModel
import view_disk_nht as view


def setup_scene(root):
    src = root / "capture"
    sparse = src / "sparse/0"
    sparse.mkdir(parents=True)
    (src / "images").mkdir()
    origin = 3_000_000.042
    (sparse / "cameras.bin").write_bytes(struct.pack("<QiiQQ4d", 1, 1, 1, 128, 96, 90., 90., 64., 48.))
    with (sparse / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", 2))
        for i in (1, 0):
            f.write(struct.pack("<i7di", i + 1, 1., 0., 0., 0., -origin - .04 * i, 0., 0., 1))
            f.write(f"{i}.png".encode() + b"\0" + struct.pack("<Q", 0))
            Image.new("RGB", (128, 96), (70, 100, 110)).save(src / "images" / f"{i}.png")
    verts = torch.tensor([[-.8, -.8, 2.], [.8, -.8, 2.], [0., .8, 2.]])
    model = DiskModel(verts, torch.tensor([[0, 1, 2]]), torch.full_like(verts, .4))
    return dict(center=[origin, 0., 0.], step=10, source=str(src), model=model.state_dict())


def test_live_scanning(tmp_path):
    scene = view.DiskScene("orange4f", tmp_path)
    assert not scene.scan()[0]
    checkpoint = setup_scene(tmp_path)
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"PK")
    assert not scene.scan()[0]
    torch.save(checkpoint, path)
    models, notices = scene.scan()
    assert not notices
    assert [m.kind for m in models.values()] == [k for k, _ in view.MODES]
    assert scene.cameras.names == ["0.png", "1.png"]
    first = next(iter(models.values()))
    assert np.allclose(first.transform @ scene.cameras.camtoworlds[0], np.eye(4))
    torch.save({**checkpoint, "step": 20}, tmp_path / "final.pt")
    assert [m.update for m in scene.scan()[0].values()] == [20] * 4 + [10] * 4
    torch.save({**checkpoint, "step": 20}, path)
    assert {m.path.name for m in scene.scan()[0].values()} == {"final.pt"}


def test_render_all_modes_with_photo(tmp_path, monkeypatch):
    torch.save(setup_scene(tmp_path), tmp_path / "checkpoint.pt")
    preview = view.DiskPreview(view.DiskScene("orange_office", tmp_path), gpu=0)
    loads = []

    def cpu_restore(item):
        loads.append(item.path)
        return DiskModel.restore(view._load(item.path, item.stamp)["model"], "cpu").eval()

    monkeypatch.setattr(preview, "_restore", cpu_restore)
    catalog = preview.catalog()
    assert catalog["count"] == 2
    frames = {}
    for mode in catalog["models"]:
        mime, content, headers = preview.render(dict(ids=[mode["id"], "gt"], index=0, offset=[0., 0., 0.],
                                                   yaw=0., pitch=0., width=128, lossless=True))
        frame = np.asarray(Image.open(io.BytesIO(content)))
        assert mime == "image/png" and headers["X-Camera"] == "0.png"
        assert frame.shape == (96, 256, 3)
        assert np.all(frame[:, 128:] == [70, 100, 110])
        frames[mode["kind"]] = frame[:, :128]
    assert len(loads) == 1
    assert frames["texture"].max() > 0 and frames["coverage"].max() > 0
    assert frames["clay"][48, 64].min() > 0 and frames["clay"][0, 0].max() == 0
    assert np.all(frames["normals"][48, 64] == [128, 128, 0])
    preview.release()
    assert not preview.cache
