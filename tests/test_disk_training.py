"""CPU end-to-end tests. Use a tiny grid, while exercising the real trainer."""
import json
import os
from pathlib import Path
import sys
import struct

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_disk_nht as trainer
from nht_disk_model import DiskModel
from nht_disk_refine import Evidence
from nht_disk_data import DiskData
from nht_mesh_lidar import _POINT


def test_photometric_and_geometry_fit():
    torch.manual_seed(2)
    a = trainer.arguments(["orange4f", "--steps", "60", "--warmup", "2"])
    m = DiskModel(torch.tensor([[-.6, -.5, 2.002], [.6, -.5, 2.002],
                                [-.6, .5, 2.002], [.6, .5, 2.002]]),
                  torch.tensor([[0, 1, 2], [3, 2, 1]]), torch.full((4, 3), .4))
    opt = m.optimizer()
    evidence = Evidence(m)
    h, w = 12, 16
    K = torch.tensor([[30., 0., 8.], [0., 30., 6.], [0., 0., 1.]])
    rgb = torch.full((h, w, 3), .2)
    rgb[:, w//2:, 0] = .8
    frame = dict(K=K, rgb=rgb, c2w=torch.eye(4), depth=torch.full((h, w), 2.),
                 lidar=torch.full((h, w), 2.), normal=torch.tensor([0., 0., -1.]).expand(h, w, -1),
                 plane=torch.ones((h, w), dtype=torch.long))
    original = m.vertices.detach().clone()
    for step in range(a.steps):
        terms, surface = trainer.optimize(m, opt, frame, evidence, step, a)
        if step == 0:
            initial = terms["loss"].item()
            assert m.phases.grad.norm() > 0 and torch.equal(m.vertices, original)
        if step == 3:
            assert m.vertices.grad.norm() > 0
        if step == a.freeze-1:
            frozen = m.vertices.detach().clone()
    assert torch.equal(m.vertices, frozen) and not torch.equal(m.vertices, original)
    assert terms["loss"].item() < .75 * initial
    assert surface[0].isfinite().all() and (surface[2] >= 0).all()


@pytest.mark.skipif(not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
                    reason="requires CUDA or the Triton interpreter")
def test_startup_kernels():
    trainer.check_kernels("cuda" if torch.cuda.is_available() else "cpu")


def test_prepare_missing_respects_visible_gpu_order(tmp_path, monkeypatch):
    a = trainer.arguments(["orange4f", "--root", str(tmp_path), "--prepare-missing", "--gpu", "1"])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,2")
    calls = []
    def run(command, check):
        assert check
        calls.append(command)
    monkeypatch.setattr(trainer.subprocess, "run", run)
    joint = trainer.prepare_joint(a)
    assert calls[0][-4:] == ["--grouping", "covis", "--gpu", "2"]
    assert joint == tmp_path / "orange4f/nht/priors/worldmirror_covis32"
    joint.mkdir(parents=True)
    (joint / "manifest.json").touch()
    assert trainer.prepare_joint(a) == joint and len(calls) == 1


def test_mesh_diagnostic_counts_holes_against_scan_coverage():
    measured = torch.tensor([0., 2., 2., 2., 2.])
    z = torch.tensor([2., 2.02, 2.04, 0., 1.7])
    counts = trainer.scan_counts(z, measured)
    assert trainer.scan_summary(counts) == dict(projected_returns=4, mesh_overlap=.75,
        within_3cm=.25, within_5cm=.5, mesh_in_front_over_10cm=.25)


@pytest.mark.parametrize("repair", [False, True])
def test_binary_inputs_train_resume_eval_and_export(tmp_path, repair):
    o3d = pytest.importorskip("open3d")
    from test_disk_data import capture
    source, scene, _, device = capture(tmp_path, planes=False)
    # Replace sparse sample with a regular, colored scanner plane.
    y, x = np.indices((9, 11)).reshape(2, -1)
    cloud = np.zeros(len(y), _POINT)
    cloud["id"] = np.arange(1, len(y)+1)
    cloud["xyz"] = np.stack([2_000_000. + .17 * (x-5), .17 * (y-4), y*0. + 2.], 1)
    cloud["rgb"] = [200, 45, 35]
    points = source / "sparse/0/points3D.bin"
    points.write_bytes(struct.pack("<Q", len(y)) + cloud.tobytes())
    manifest = scene / "nht/priors/worldmirror_covis32/manifest.json"
    spec = json.loads(manifest.read_bytes())
    from nht_planar_precompute import _file_hash
    spec["scan_sha256"] = _file_hash(points)
    manifest.write_text(json.dumps(spec))
    a = trainer.arguments(["orange4f", "--steps", "12", "--warmup", "2", "--refine-every", "3",
                           "--save-every", "6", "--init-faces", "220", "--max-faces", "300",
                           "--max-disks", "400", "--voxel", ".15", "--max-side", "16",
                           "--no-lpips", "--output", str(scene / "nht/run"), "--source", str(source)]
                          + (["--repair-surfaces", "--repair-views", "2"] if repair else []))
    a.output.mkdir(parents=True)
    data = DiskData(source, scene, a.output / "inputs", device, a.max_side)
    # Both held-out cameras in the loader fixture are 2000 km away.
    # Give one a view of the scan for the coverage metrics, leave one empty.
    data._poses[data.val[0], 0, 3] = 0.
    expected = trainer.run(a, data)
    assert expected["views"] == 2 and expected["stage"] == "val"
    assert (a.output / "stats/val_step11.json").is_file()
    assert (a.output / "stats/mesh_step11.json").is_file()
    assert (a.output / "renders/000006/000000.jpg").is_file()
    mesh = o3d.io.read_triangle_mesh(str(a.output / "mesh.ply"))
    assert len(mesh.triangles) == expected["triangles"] and mesh.has_vertex_colors()
    assert abs(np.mean(np.asarray(mesh.vertices), axis=0)[0] - 2_000_000.) < .5
    final = a.output / "final.pt"
    reference = torch.load(final, map_location="cpu", weights_only=True)
    with pytest.raises(FileExistsError):
        trainer.run(a, data)
    final.rename(a.output / "expected.pt")
    a.resume = True
    a.seed += 1
    with pytest.raises(ValueError, match="changed"):
        trainer.run(a, data)
    a.seed -= 1
    restored = trainer.run(a, data)
    assert restored == pytest.approx(expected)
    resumed = torch.load(final, map_location="cpu", weights_only=True)
    if repair:
        assert "spill_fraction" in restored and "front_fraction" in restored
        for key in ("scan_gap_fraction", "scan_within_3cm"):
            assert 0 <= restored[key] <= 1
        for key in ("visits", "score"):
            torch.testing.assert_close(reference["repair_queue"][key], resumed["repair_queue"][key])
    for name, tensor in reference["model"].items():
        torch.testing.assert_close(tensor, resumed["model"][name], rtol=0., atol=0.)
    assert trainer.run(a, data) == pytest.approx(expected)
