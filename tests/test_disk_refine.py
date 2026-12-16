"""Topology edits on a tiny CPU mesh, including optimizer and appearance continuity."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nht_disk_model import DiskModel, transform
from nht_disk_refine import Evidence, refine


def fixture():
    # Face 0 is contradicted. Faces 1 and 2 share an edge and need geometry
    # and appearance refinement respectively. Face 3 has two faint disks.
    v = torch.tensor([[-2., 0., 2.], [-1., 0., 2.], [-2., 1., 2.],
                      [0., 0., 2.], [.4, 0., 2.1], [0., .4, 2.2], [.4, .4, 2.3],
                      [1., 0., 2.], [1.2, 0., 2.], [1., .2, 2.]])
    f = torch.tensor([[0, 1, 2], [3, 4, 5], [4, 6, 5], [7, 8, 9]])
    rgb = torch.linspace(.1, .9, v.numel()).reshape_as(v)
    state = DiskModel(v, f, rgb).state_dict()
    # Two distinct child faces inherit carriers from face 1.
    owners = torch.tensor([0, 1, 2, 3, 3, 1])
    for key in ("owner", "shape", "phases", "opacity"):
        state[key] = state[key][owners]
    state["shape"][[1, 5], :3] = torch.tensor([[.17, .36, .47], [.4, .15, .45]]).log()
    state["shape"][:, 3:5] = torch.tensor([.04, .09]).log()
    state["shape"][:, 5:] = torch.tensor([.53, -.25])  # rotation and nonzero normal offset
    state["opacity"][3:5] = torch.tensor([-5., -7.])
    model = DiskModel.restore(state, "cpu")
    ev = Evidence(model)
    for _ in range(4):
        ev.add(dict(hits=torch.full((4,), 24.), evidence=torch.full((4,), 24.),
                    geometry=torch.tensor([0., 18., 0., 0.]), texture=torch.tensor([0., 0., 3., 0.]),
                    conflict=torch.tensor([22., 0., 0., 0.])))
    gap = torch.tensor([[2., 0., 2.], [2.1, 0., 2.], [2., .1, 2.], [2.1, .1, 2.]])
    gaps = (gap, torch.tensor([[0, 1, 2], [1, 3, 2]]), torch.full_like(gap, .35))
    return model, ev, gaps


def step(model, optimizer):
    # Distinct moments per row detect accidental use of old array offsets.
    for p in model.parameters():
        if p.requires_grad:
            grad = torch.arange(1, len(p) + 1, dtype=p.dtype)
            p.grad = grad.reshape(-1, *([1] * (p.ndim - 1))).expand_as(p)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def carriers(state):
    return transform(state["vertices"][state["faces"][state["owner"]]], state["shape"])


class TestDiskRefine(unittest.TestCase):
    def setUp(self):
        rng = torch.random.get_rng_state()
        self.addCleanup(torch.random.set_rng_state, rng)
        torch.manual_seed(912)

    def test_simultaneous_edits(self):
        model, evidence, (gv, gf, gc) = fixture()
        optimizer = model.optimizer()
        step(model, optimizer)
        model.adjacency()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        params = dict(model.named_parameters())
        moments = {name: {k: v.clone() for k, v in optimizer.state[p].items()}
                   for name, p in params.items()}
        counts = refine(model, optimizer, evidence, 6, 8, gaps=(gv, gf[:1], gc))
        self.assertEqual(counts, dict(removed_faces=1, pruned_disks=2, gap_faces=1,
                                      split_faces=1, split_disks=1))
        self.assertIsNone(model.neighbors)
        self.assertEqual(len(model.faces), 6)
        self.assertEqual(len(model.owner), 7)
        self.assertTrue((model.owner.bincount(minlength=6) > 0).all())
        self.assertEqual(model.faces.unique().tolist(), list(range(len(model.vertices))))
        self.assertEqual(model.owner.tolist(), [2, 1, 3, 0, 0, 4, 5])
        # Centroid splits leave the boundary edge to face 2 unsplit.
        self.assertEqual(model.faces[0].tolist(), [1, 3, 2])
        self.assertEqual(model.faces[2:5].tolist(), [[1, 2, 7], [2, 0, 7], [0, 1, 7]])
        for key, extra in (("vertices", gv), ("reference", gv), ("colors", gc)):
            original = before[key]
            expected = torch.cat([original[3:], original[3:6].mean(0, keepdim=True), extra[:3]])
            torch.testing.assert_close(getattr(model, key), expected)

        after = model.state_dict()
        old_center, old_u, old_v = carriers(before)
        center, u, v = carriers(after)
        source = [1, 3, 5]
        for old, new in ((old_center, center), (old_u, u), (old_v, v),
                         (before["phases"], model.phases), (before["opacity"], model.opacity)):
            torch.testing.assert_close(new[:3], old[source], atol=1e-6, rtol=1e-5)

        # At the twins' new centers and tangent endpoints, recover the exact
        # phase of the parent's affine field (including the intercept shift).
        twin = model.owner == 0
        points = torch.stack([center[twin], center[twin] + u[twin], center[twin] + v[twin]], 1)
        axes = torch.stack([old_u[2], old_v[2]])
        uv = ((points - old_center[2]) @ axes.T) / axes.square().sum(-1)
        phase = before["phases"][2]
        torch.testing.assert_close(model.phases[twin], phase[0] + uv @ (phase[1:] - phase[0]))
        self.assertGreater(float((center[3] - center[4]).detach().norm()), .01)
        torch.testing.assert_close((1 - model.opacity[twin].sigmoid()).prod(),
                                   1 - before["opacity"][2].sigmoid())

        for name, p in model.named_parameters():
            if name.startswith("decoder."):
                self.assertIs(p, params[name])
                self.assertEqual(optimizer.state[p].keys(), moments[name].keys())
                continue
            self.assertNotIn(params[name], optimizer.state)
            group = next(g for g in optimizer.param_groups if g["name"] == name)
            self.assertIs(group["params"][0], p)
            state = optimizer.state[p]
            torch.testing.assert_close(state["step"], moments[name]["step"])
            for key in ("exp_avg", "exp_avg_sq"):
                expected = torch.zeros_like(p)
                if name == "vertices":
                    expected[:7] = moments[name][key][3:]
                else:
                    expected[1] = moments[name][key][3]
                torch.testing.assert_close(state[key], expected)
        step(model, optimizer)
        self.assertTrue(model.regularize().isfinite())
        restored = DiskModel.restore(model.state_dict(), "cpu")
        torch.testing.assert_close(restored.state_dict(), model.state_dict())

    def test_uniform_undercovered_surface(self):
        model, ev, _ = fixture()
        ev.values["texture"].zero_()
        ev.values["shortage"][2] = 70
        opacity = model.opacity[2].detach().clone()
        counts = refine(model, model.optimizer(), ev, 8, 10)
        self.assertEqual(counts["split_disks"], 1)
        torch.testing.assert_close(model.opacity[model.owner == 0], opacity.expand(2))

    def test_caps_and_untouched_optimizer(self):
        model, ev, gaps = fixture()
        optimizer = model.optimizer()
        model.schedule(optimizer, step=0, steps=100, warmup=10, freeze=80)
        # Removing one face and two disks frees capacity for one gap and a
        # texture split. The centroid split would exceed the face cap.
        counts = refine(model, optimizer, ev, 4, 6, gaps=gaps)
        self.assertEqual((counts["gap_faces"], counts["split_faces"], counts["split_disks"]),
                         (1, 0, 1))
        self.assertEqual((len(model.faces), len(model.owner)), (4, 6))
        self.assertFalse(model.vertices.requires_grad)
        self.assertTrue(model.shape.requires_grad)
        self.assertEqual(len(optimizer.state), 0)
        params = list(model.parameters())
        unchanged = refine(model, optimizer, Evidence(model), 4, 6, gaps=gaps)
        self.assertFalse(any(unchanged.values()))
        for old, new in zip(params, model.parameters()):
            self.assertIs(old, new)
        with self.assertRaises(ValueError):
            refine(model, optimizer, Evidence(model), 4, 5)

    def test_disks_limit_growth_before_face_limit(self):
        model, ev, gaps = fixture()
        counts = refine(model, model.optimizer(), ev, 6, 6, gaps=gaps)
        self.assertEqual((len(model.faces), len(model.owner)), (5, 6))
        self.assertEqual((counts["gap_faces"], counts["split_faces"], counts["split_disks"]),
                         (2, 0, 0))
        self.assertTrue((model.owner.bincount(minlength=5) > 0).all())


if __name__ == "__main__":
    unittest.main()
