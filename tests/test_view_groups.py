"""Synthetic camera paths with high redundancy, loop closures and occluded rooms."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import nht_view_groups as vg
from prepare_worldmirror import groups


def cameras(xs, zs=None):
    result = {}
    for index, x in enumerate(xs):
        i = index + 1 + index // 7
        pose = np.eye(4)
        pose[0, 3] = x
        if zs is not None:
            pose[2, 3] = zs[index]
        result[i] = dict(name=f"{i}.jpg", size=(160, 120), c2w=pose,
                         K=np.array([[115., 0, 80], [0., 115., 60], [0., 0., 1.]]))
    return result


def wall(z=2.):
    y, x = torch.meshgrid(torch.arange(-70, 70), torch.arange(-155, 155), indexing="ij")
    return torch.stack([x.float() / 60., y.float() / 60., torch.full_like(x, z).float()], -1).reshape(-1, 3)


def validate(batch, cams, cap):
    assert sorted(t for ids, targets in batch for t in targets) == sorted(cams)
    for ids, targets in batch:
        assert len(set(ids)) == len(ids) and 2 <= len(ids) <= cap
        assert set(targets) <= set(ids) <= set(cams)
        assert all(i % 8 for i in ids)


def test_interleave_exact_global_stride_and_holdouts():
    for n, stride in [(3096, 78), (2782, 70), (3, 2)]:
        cams = cameras(np.arange(n))
        cap = 2 if n == 3 else 40
        batches = list(vg.interleave(cams, cap))
        validate(batches, cams, cap)
        assert len(batches) == stride
        assert batches[0][1] == list(cams)[::stride]


def test_occluded_room_excluded_even_with_parallel_poses():
    # Both cameras see an apparently identical wall. The second room is behind
    # the first wall. Matching by angle and distance alone connects the rooms.
    cams = cameras([-.15, .0, .15, -.15, 0., .15], [0, 0, 0, 3, 3, 3])
    overlap, useful = vg.visibility(cams, torch.cat([wall(2), wall(5)]))
    assert overlap[:3, 3:].max() == 0
    assert useful[0, 1] > .60
    batches = list(vg.covisible(cams, 32, overlap, useful))
    validate(batches, cams, 32)
    for ids, _ in batches:
        assert len(ids) == 3
        assert len({cams[k]["c2w"][2, 3] for k in ids}) == 1


def test_high_fps_revisit_beyond_nearest_128():
    # A slow traversal followed by a wider-baseline pass over the same wall.
    cams = cameras(np.r_[np.linspace(-.02, .02, 150), np.linspace(.3, .9, 30)])
    overlap, useful = vg.visibility(cams, wall())
    batches = list(vg.covisible(cams, 32, overlap, useful))
    legacy = list(groups(cams, 8))
    validate(batches, cams, 32)
    a, b = vg.audit(cams, batches, overlap, useful), vg.audit(cams, legacy, overlap, useful)
    print("Dense revisit", a, b)
    assert a["median_parallax_peers"] > b["median_parallax_peers"]
    assert a["median_train_index_gap"] > b["median_train_index_gap"]
    assert a["targets_without_parallax_peers"] == 0
    assert any(i in batch[0] for batch in batches[1:] for i in batches[0][0])


def test_plan_reused_and_isolated_views_reported():
    cams = cameras([0., .25, 200.])
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        spec = dict(grouping=vg.VERSIONS["covis"], group_size=32)
        first = vg.plan(cams, wall(), directory, spec, b"cfg", groups)
        validate(first, cams, 32)
        data = json.loads((directory / "groups.json").read_text())
        assert data["weak_context_indices"] == [3]
        assert data["audit"]["covis32"]["targets_without_shared_peers"] == 1
        with patch.object(vg, "visibility", side_effect=AssertionError("plan was recomputed")):
            assert vg.plan(cams, None, directory, spec, b"cfg", groups) == first
            with np.testing.assert_raises(ValueError):
                vg.plan(cams, None, directory, spec, b"new", groups)


def test_separate_cache_defaults_and_overrides():
    parser = argparse.ArgumentParser()
    vg.add_group_options(parser)
    parser.set_defaults(cache=None, model="worldmirror", root=Path("/data"), scene="orange4f")
    for flags, name in [([], None), (["--grouping", "local"], "worldmirror_all"),
                        (["--grouping", "covis"], "worldmirror_covis32"),
                        (["--grouping", "planargs"], "worldmirror_planargs40"),
                        (["--grouping", "covis", "--group-size", "16"], "worldmirror_covis16")]:
        args = parser.parse_args(flags)
        vg.configure_groups(args, parser)
        assert (args.cache.name if args.cache else None) == name
