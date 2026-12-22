"""LiDAR-only structural targets with held-out poses and non-structural masks."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import joint_layout as jl
from omega_lidar import LidarData
from test_omega_lidar import capture


def evidence(tmp_path):
    data = LidarData(*capture(tmp_path), "cpu")
    root = tmp_path/"3dgs_finetuning/a100_nht_native120k/priors/planargs_all"
    _, digest = jl.select_inputs(data.source, 0)
    for folder, backend in jl._BACKENDS.items():
        directory = root/folder
        directory.mkdir(parents=True)
        spec = dict(version=1, backend=backend, source_scene=str(data.source),
                    camera_convention="opencv", test_every=8, max_side=1024, inputs_sha256=digest,
                    images=[data.names[i] for i in data.train])
        seg = np.ones((32, 48), np.int32)
        kwargs = {}
        if folder == "sam3":
            # Deliberately shuffle both prompt order and instance order.
            spec["prompts"] = ["screen", "floor", "door", "window", "wall", "table", "ceiling"]
            kwargs["segment_prompt_ids"] = np.array([0, 5, 1, 3, 4, 6, 7, 2])
            for j in range(4):
                seg[:, 8+j*3:11+j*3] = j+2
            seg[:7, 20:] = 6
            seg[25:, 20:] = 7
        else:
            seg[:, 32:34] = 0
            seg[:, 38:] = 2
        (directory/"manifest.json").write_text(json.dumps(spec))
        for name in spec["images"]:
            np.savez(directory/(name+".npz"), segments=seg, **kwargs)
    return data, root, tmp_path/"run/layout"


def test_training_masks_exclusions_and_reuse(tmp_path, monkeypatch):
    data, root, output = evidence(tmp_path)
    assert jl.resolve_root(tmp_path) == root
    layout = jl.Layout(data, root.parent, output)
    assert layout.identity == json.loads(json.dumps(layout.identity))
    assert layout.summary["accepted"] == 7
    assert all(v > 0 for v in layout.summary["pixels"].values())
    assert not (output/"views/0.npz").exists()
    with pytest.raises(ValueError, match="training-only"):
        layout.targets(0, {})
    frame = data.frame(3)
    got = layout.targets(3, frame)
    weight = got["weight"]
    mask = weight > 0
    assert mask.any() and weight.max() <= 1
    assert not mask[:, 8:20].any() and not mask[:, 37:39].any()
    assert mask[:, 32:34].any() and weight[:, 32:34].max() == pytest.approx(.55)
    assert not got["depth"][~mask].any() and not got["normal"][~mask].any()
    torch.testing.assert_close(got["depth"][mask], torch.full_like(weight[mask], 2.), atol=.001, rtol=0)
    torch.testing.assert_close(got["normal"][mask], torch.tensor([0.,0.,-1.]).expand_as(got["normal"][mask]),
                               atol=.001, rtol=0)
    y, x = mask.nonzero()[0]
    frame["lidar"][y, x] = 1.
    assert not layout.targets(3, frame)["weight"][y, x]
    monkeypatch.setattr(jl, "_build", lambda *_: pytest.fail("regenerated a completed cache"))
    assert jl.Layout(data, root, output).summary == layout.summary
    np.savez(root/"pixelwise/3.png.npz", segments=np.zeros((32, 48), np.int32))
    with pytest.raises(ValueError, match="masks changed"):
        jl.Layout(data, root, output)


def test_corner_split_and_independent_support():
    h, w = 40, 80
    K = np.array([[60, 0, w/2], [0, 60, h/2], [0, 0, 1]], np.float32)
    pose = np.eye(4, dtype=np.float32)
    camera = jl._grid(K, pose, (h,w), (h,w))
    planes = np.array([[0,0,0,0], [0,0,1,-2], [1,0,0,-.5]], np.float32)
    x = camera[-1][..., 0]
    seed = np.where(x < .25, 1, 2).astype(np.int32)
    depth = np.where(x < .25, 2., .5/x)
    seed[15:17, 14:16] = 0
    code, near = jl._candidate(np.ones_like(seed), seed, depth, camera, planes)
    assert (code[15, 14] >> 2) == 1 and (code[20, 65] >> 2) == 2
    assert not code[:, 54:56].any()
    assert not jl._verify(camera, code, near, [(K, pose, code, near)], planes).any()
    other = pose.copy()
    other[1,3] = .1
    assert not jl._verify(camera, code, near, [(K, other, code+1, near)], planes).any()
    far = np.zeros_like(near)
    assert not jl._verify(camera, code, far, [(K, other, code, far)], planes).any()
    result = jl._verify(camera, code, far, [(K, other, code, near)], planes)
    assert result[20, 30] >> 4 == 1 and result[20, 65] >> 4 == 2


def test_invalid_metadata_and_no_silent_empty(tmp_path):
    data, root, output = evidence(tmp_path)
    p = root/"sam3/manifest.json"
    spec = json.loads(p.read_text())
    p.write_text(json.dumps(dict(spec, prompts=["floor", "ceiling", "white wall"])))
    with pytest.raises(ValueError, match="prompts"):
        jl.Layout(data, root, output)
    p.write_text(json.dumps(dict(spec, images=spec["images"][:2])))
    with pytest.raises(ValueError, match="entire training split"):
        jl.Layout(data, root, output)
    p.write_text(json.dumps(spec))
    seg = np.ones((32,48), np.int32)
    np.savez(root/"sam3/1.png.npz", segments=seg)
    with pytest.raises(ValueError, match="segment_prompt_ids"):
        jl.Layout(data, root, output)
    for name in spec["images"]:
        np.savez(root/"sam3"/(name+".npz"), segments=seg, segment_prompt_ids=[0, 6])
    with pytest.raises(ValueError, match="confirmed by two"):
        jl.Layout(data, root, output)
    assert not (output/"manifest.json").exists()


def test_real_export_default_prompts_and_different_scales(tmp_path, monkeypatch):
    """Use the full-scene exporters with only the two GPU model calls mocked."""
    import prepare_nht_plane_evidence as export

    data = LidarData(*capture(tmp_path), "cpu")
    root = tmp_path/"nht/priors/planargs_all"

    def sam3(rgb, *_):
        seg = np.ones(rgb.shape[:2], np.int32)
        seg[:, 10:20] = 2
        seg[:, 20:30] = 3
        seg[:, 30:40] = 4
        return dict(segments=seg, segment_prompt_ids=np.array([0,1,2,6,7], np.int32))

    def pixelwise(rgb, *_):
        return dict(segments=np.ones(rgb.shape[:2], np.int32))

    monkeypatch.setattr(export, "load_sam3_backend", lambda *_: sam3)
    monkeypatch.setattr(export, "load_backend", lambda *_: pixelwise)
    for folder, backend in jl._BACKENDS.items():
        export.export(data.source, root/folder, backend, export.MODELS[backend], 0,
                      1024 if folder == "sam3" else 36, 1600, "cpu")
    specs, _ = jl._validated(data, jl.resolve_root(tmp_path))
    semantic, planar = jl._masks(root, specs, data.names[1], (32,48))
    assert semantic.shape == (24,36) and planar.all()
    assert list(semantic[12, [3,11,18,26]]) == [1,2,3,0]
    assert jl.Layout(data, root, tmp_path/"test/layout").summary["accepted"] == len(data.train)


class _Normals:
    def __init__(self):
        self.identity = {"model": "fake-wm"}
        self.calls = []

    def get(self, index, height, width):
        self.calls.append(index)
        n = torch.tensor([.15, 0., -.988686]).expand(height, width, 3).clone()
        n[:, 24:26] *= -1
        return n, torch.full((height, width), .8)


def test_worldmirror_cache_targets_and_foreground_veto(tmp_path):
    data, root, output = evidence(tmp_path)
    source = _Normals()
    layout = jl.Layout(data, root, output, normals=source)
    assert source.calls == data.train
    assert layout.summary["wm_mean_weight"] == pytest.approx(.8)
    assert all(v > 0 for v in layout.summary["wm_pixels"].values())
    assert sum(layout.summary["wm_hole_pixels"].values()) == 0
    frame = data.frame(3)
    targets = layout.targets(3, frame)
    mask = targets["wm_weight"] > 0
    assert torch.all(targets["wm_weight"][mask] == .8)
    assert not mask[:, 8:20].any() and not mask[:, 24:26].any()
    assert not mask[:, 32:34].any() and not mask[:, 37:39].any()
    assert not targets["wm_normal"][~mask].any()
    assert set(targets["class_id"][mask].tolist()) == {1, 2, 3}
    assert (targets["plane_id"][mask] == 1).all()
    torch.testing.assert_close(targets["wm_normal"][mask].norm(dim=-1), torch.ones_like(targets["depth"][mask]))
    # The predicted normal is tilted, but the metric plane is unchanged.
    assert targets["wm_normal"][mask][:, 0].mean() == pytest.approx(.15, abs=.004)
    assert targets["normal"][mask][:, 0].abs().max() < .001
    torch.testing.assert_close(targets["depth"][mask], torch.full_like(targets["depth"][mask], 2.))
    y, x = mask.nonzero()[0]
    frame["lidar"][y, x] = 1.
    updated = layout.targets(3, frame)
    for field in ("weight", "wm_weight", "wm_normal", "class_id", "plane_id"):
        assert not updated[field][y, x].any()
    assert jl.Layout(data, root, output, normals=source).summary == layout.summary
    assert source.calls == data.train  # train and reopen use only the verified cache
    source.identity = {"model": "different"}
    with pytest.raises(ValueError, match="changed"):
        jl.Layout(data, root, output, normals=source)
    with pytest.raises(ValueError, match="changed"):
        jl.Layout(data, root, output)


def test_large_hole_requires_brackets_and_signed_normal_consensus():
    h, w = 80, 120
    K = np.array([[100, 0, 60], [0, 100, 40], [0, 0, 1]], np.float32)
    pose = np.eye(4, dtype=np.float32)
    camera = jl._grid(K, pose, (h, w), (h, w))
    other = pose.copy()
    other[1, 3] = .1
    planes = np.array([[0, 0, 0, 0], [0, 0, 1, -2], [0, 0, 1, -2.5]], np.float32)
    semantic = np.full((h, w), 2, np.int32)
    seed = np.ones_like(semantic)
    seed[:, 30:90] = 0
    depth = (2. * seed).astype(np.float32)
    code, near = jl._candidate(semantic, seed, depth, camera, planes)
    planar = np.ones_like(semantic, bool)
    normal = torch.tensor([.2, 0., -np.sqrt(.96)]).expand(h, w, 3)
    score = torch.full((h, w), .7)

    def support(n=normal, confidence=score, mask=planar, patches=code, anchors=seed):
        return jl._normal_support(camera, planes, patches, near, mask, anchors, depth, (n, confidence))

    src = support()
    center = 40, 60
    assert not near[center]
    assert not jl._verify(camera, code, near, [(K, other, code, near)], planes)[center]

    def verify(peer_normals, peer_code=code):
        return jl._verify(camera, code, near, [(K, other, peer_code, near, peer_normals)], planes, src)

    result, confidence, holes = verify(src)
    assert result[center] >> 4 == 1 and result[center] & 3 == 2
    assert holes[center] and confidence[center]/255 == pytest.approx(.7, abs=.003)
    assert not holes[40, 15]
    # Both normals can agree with the scan but disagree with one another.
    for bad in (support(n=-normal), support(n=normal * torch.tensor([-1., 1., 1.])),
                support(confidence=score*.1), support(confidence=score*float("nan"))):
        rejected, weights, added = verify(bad)
        assert rejected[40, 15]  # keep measured geometry
        assert not rejected[center] and not weights.any() and not added.any()
    assert not verify(src, code+4)[0][center]  # parallel plane, identical orientation
    blocked = planar.copy()
    blocked[:, 75] = False
    assert not support(mask=blocked)[center][3]  # PP boundary
    parallel = code.copy()
    parallel[:, 80:] += 4
    assert not support(patches=parallel)[center][3]
    one_side = seed.copy()
    one_side[:, 90:] = 0
    assert not support(anchors=one_side)[center][3]
    occluded = depth.copy()
    occluded[35, 60] = 1.
    peer_code, _ = jl._candidate(semantic, seed, occluded, camera, planes)
    assert not verify(src, peer_code)[0][center]


def test_bracket_length_and_seams():
    code = np.full((101, 5), 6, np.int32)
    seeds = np.zeros_like(code, bool)
    seeds[[0, -1]] = True
    xyz = np.zeros((*code.shape, 3), np.float32)
    xyz[..., 1] = np.arange(101)[:, None] * .02
    assert jl._bracketed(code, seeds, xyz)[50, 2]
    assert not jl._bracketed(code, seeds, xyz * 2)[50, 2]
    code[75, 2] = 0
    assert not jl._bracketed(code, seeds, xyz)[50, 2]
