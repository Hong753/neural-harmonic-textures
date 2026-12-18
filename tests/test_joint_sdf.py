from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import joint_sdf


class Model:
    def __init__(self, centers):
        self.xyz = torch.tensor(centers, dtype=torch.float32, requires_grad=True)
        self.selected = torch.arange(len(centers))
        self.factor = 1.
        self.site_factor = None
        self.field = torch.nn.Parameter(torch.zeros(len(centers)*9))
        self.radius = .01

    def candidate_sites(self, rows, factor):
        self.rows, self.used_factor = rows, factor
        xyz = self.xyz[rows].repeat_interleave(9, dim=0)
        return xyz, torch.full((len(xyz),), self.radius)


def inputs():
    K = torch.tensor([[100., 3., 5.5], [0., 100., 5.5], [0., 0., 1.]])
    frame = dict(K=K, c2w=torch.eye(4), lidar=torch.zeros(11, 11), scene_scale=2.)
    layout = dict(depth=torch.full((11, 11), 2.),
                  weight=torch.ones(11, 11),
                  normal=torch.tensor([0., 0., -1.]).repeat(11, 11, 1))
    return frame, layout


def test_axial_sign_tau_and_stop_gradient():
    model = Model([[0, 0, 1.99], [0, 0, 2.01], [0, 0, 2.04]])
    frame, layout = inputs()
    for x in (*layout.values(), frame["K"], frame["lidar"], frame["c2w"]):
        x.requires_grad_()
    value, count = joint_sdf.loss(model, frame, layout, 0)
    assert count == 18
    assert value.item() == pytest.approx(.45, abs=1e-5)
    value.backward()
    grad = model.field.grad.view(-1, 9)
    assert (grad[0] < 0).all() and (grad[1] > 0).all() and (grad[2] == 0).all()
    assert model.xyz.grad is None
    assert all(x.grad is None for x in (*layout.values(), frame["K"], frame["lidar"], frame["c2w"]))

    frame["scene_scale"] = 30.
    _, count = joint_sdf.loss(model, frame, layout, 0)
    assert count == 27


@pytest.mark.parametrize("case", ("mask", "edge", "corner", "jump", "lidar", "gs", "mesh", "nan",
                                  "behind", "outside", "grazing", "none"))
def test_no_leakage(case):
    model = Model([[0, 0, 1.99]])
    frame, layout = inputs()
    if case == "mask":
        layout["weight"][5, 5] = 0.
    elif case == "edge":
        layout["weight"][5, 4] = 0.
    elif case == "corner":
        layout["normal"][4, 5] = torch.tensor([1., 0., 0.])
    elif case == "jump":
        layout["depth"][5, 6] = 2.1
    elif case == "lidar":
        frame["lidar"][5, 5] = 1.8
    elif case == "gs":
        frame.update(gs_depth=torch.ones(11, 11), gs_alpha=torch.ones(11, 11))
    elif case == "mesh":
        frame.update(mesh_depth=torch.ones(11, 11))
    elif case == "nan":
        layout["depth"][5, 5] = torch.nan
    elif case == "behind":
        frame["c2w"][2, 3] = 4.
    elif case == "outside":
        frame["c2w"][0, 3] = 4.
    elif case == "grazing":
        layout["normal"][:] = torch.tensor([1., 0., 0.])
    elif case == "none":
        layout = None
    value, count = joint_sdf.loss(model, frame, layout, 0)
    assert value == 0 and count == 0
    value.backward()
    assert (model.field.grad == 0).all()


def test_tilted_subpixel_plane_and_translated_pose():
    frame, layout = inputs()
    frame["c2w"][0, 3] = 1.
    y, x = torch.meshgrid(torch.arange(11), torch.arange(11), indexing="ij")
    ry = (y - 5)/100.
    rx = (x - 5 - 3*ry)/100.
    layout["depth"] = 2./(1. - .5*rx)
    layout["normal"][:] = torch.tensor([.5, 0., -1.])/1.25**.5
    model = Model([[1.008, .004, 2.004]])
    value, count = joint_sdf.loss(model, frame, layout, 0)
    assert count == 9 and value.item() < 1e-8


def test_only_owned_corners_constrained():
    model = Model([[0., 0., 1.99]])
    frame, layout = inputs()
    layout["weight"][5, 5] = 0.
    sites, radii = model.candidate_sites(model.selected, 1.)
    sites[:8, 0] = .05  # corners project onto the wall, center onto an object
    model.candidate_sites = lambda rows, factor: (sites, radii)
    value, count = joint_sdf.loss(model, frame, layout, 0)
    assert value == 0 and count == 0


def test_round_robin_selection_and_growth_factors(monkeypatch):
    monkeypatch.setattr(joint_sdf, "_OWNERS", 2)
    model = Model([[0., 0., 1.99]]*5)
    model.selected = torch.tensor([3, 0, 4, 2, 1])
    model.site_factor = torch.arange(1., 6.)[:, None]
    frame, layout = inputs()
    for step in range(3):
        model.field.grad = None
        value, count = joint_sdf.loss(model, frame, layout, step)
        value.backward()
        assert count == 9*len(model.rows) and len(model.rows) <= 2
        assert torch.equal(model.rows, model.selected[step::3])
        assert torch.equal(model.used_factor, model.site_factor[step::3])
        active = model.field.grad.view(-1, 9).ne(0).all(-1)
        assert torch.equal(active, torch.arange(5) % 3 == step)
