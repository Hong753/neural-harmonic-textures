"""Live WM plane diagnostics. Read existing checkpoints and layout maps only."""

from collections import OrderedDict
from functools import cached_property
import json
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from joint_layout import Layout
from joint_plane_spawn import _deficit
from joint_spawn_markers import markers
from nht_disk_surface import render_surface
from omega_lidar import _project


def _rays(K, h, w):
    y = (torch.arange(h, device=K.device)[:, None] + .5 - K[1, 2])/K[1, 1]
    x = (torch.arange(w, device=K.device) + .5 - K[0, 2] - y*K[0, 1])/K[0, 0]
    return torch.stack((x, y.expand_as(x), torch.ones_like(x)), -1)


def _warp(source, pose, K, rays):
    """Transfer a verified patch to a nearby camera without extending its footprint.

    A z-buffer proposes a plane ID per pixel. A short nearest-neighbor fill
    only proposes candidates for subpixel cracks. Each analytic hit must
    project back to the same patch and class on its original training mask.
    """
    h, w = rays.shape[:2]
    if not len(source.xyz):
        return None
    d, ids = _project(source.xyz, K, pose, h, w)
    nearby, pick = F.max_pool2d(-torch.where(d > 0, d, torch.inf)[None], 3,
                               stride=1, padding=1, return_indices=True)
    ids = torch.where(d > 0, ids, ids.flatten()[pick[0]])
    src = source.target
    pixel = source.pixels[ids]
    plane = src["plane_id"].flatten()[pixel]
    label = src["class_id"].flatten()[pixel]
    rot = source.pose[:3, :3].T @ pose[:3, :3]
    normal = src["normal"].reshape(-1, 3)[pixel] @ rot
    incidence = (normal * rays).sum(-1)
    offset = (normal * ((source.xyz[ids] - pose[:3, 3]) @ pose[:3, :3])).sum(-1)
    depth = -offset / (-incidence).clamp_min(.12)
    valid = nearby[0].isfinite() & (incidence < -.12) & (depth > .01)
    cam = (rays * depth[..., None]) @ rot.T + (
        pose[:3, 3] - source.pose[:3, 3]) @ source.pose[:3, :3]
    x, y, z = cam.unbind(-1)
    u = (x*source.K[0, 0] + y*source.K[0, 1])/z.clamp_min(.01) + source.K[0, 2]
    v = y*source.K[1, 1]/z.clamp_min(.01) + source.K[1, 2]
    sh, sw = source.lidar.shape
    valid &= (z > .01) & (u >= 0) & (v >= 0) & (u < sw) & (v < sh)
    sample = (v.long().clamp(0, sh-1), u.long().clamp(0, sw-1))
    valid &= (plane == src["plane_id"][sample]) & (label == src["class_id"][sample])
    wm = src["wm_normal"][sample] @ rot
    facing = (wm * rays).sum(-1) < 0
    return dict(depth=torch.where(valid, depth, 0.), normal=normal,
                plane_id=plane * valid, class_id=label * valid,
                weight=src["weight"][sample] * valid,
                wm_weight=src["wm_weight"][sample] * valid * facing, wm_normal=wm)


def _scan(run, raw, center, config, device):
    # Only read the initialized LiDAR positions. No features or optimizer state.
    path = run / "initial.pt"
    if path.is_file() and not path.is_symlink():
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (obj.get("step") == 0 and obj.get("config") == config and
                config.get("initialization") == "all_native_points3D" and
                np.array_equal(obj["center"], center)):
            frame = obj["frame"]
            mu = obj["model"]["base_means"].to(device=device, dtype=torch.float32)
            return (((mu - mu.new_tensor(frame["shift"])) @ mu.new_tensor(frame["rotation"]))
                    / frame["scale"]).contiguous()
    # A copied run may lack initial.pt. Fall back to the original scan.
    from nht_mesh_lidar import _read_xyz
    from omega_lidar import _digest
    folder = raw / "sparse"
    if (folder / "0").is_dir():
        folder /= "0"
    path = folder / "points3D.bin"
    if _digest(path) != config["inputs"]["scan_sha256"]:
        raise ValueError("The viewer LiDAR scan differs from the WM training capture")
    xyz = _read_xyz(path, None)
    xyz -= center
    return torch.from_numpy(xyz).to(device=device, dtype=torch.float32)


class ViewPlanes(Layout):
    """Read-only access to Layout.targets, with six recently used cameras on device."""

    def __init__(self, scene, run, center, config, device):
        self.output = run / "layout"
        manifest = json.loads((self.output/"manifest.json").read_bytes())
        if manifest.get("identity") != config["layout"] or not config["layout"].get("worldmirror"):
            raise ValueError("The layout manifest does not match this WorldMirror checkpoint")
        self.use_normals = True
        self.cameras = scene.cameras
        self.train = np.array([i for i in range(scene.count) if i % 8])
        if not len(self.train) or len(self.train) != config["train_views"]:
            raise ValueError("Plane overlays require matching registered training cameras")
        self._indices = set(self.train)
        self.poses = self.cameras.camtoworlds.copy()
        self.poses[:, :3, 3] -= center
        with np.load(self.output/"planes.npz", allow_pickle=False) as f:
            self.planes = torch.as_tensor(f["planes"], device=device, dtype=torch.float32)
        self.points = _scan(run, scene.raw, center, config, device)
        self.cache = OrderedDict()

    def nearby(self, pose, K, w, h):
        """Exact training pose or up to three nearby, similarly oriented training views."""
        src = self.poses[self.train]
        dist = np.linalg.norm(src[:, :3, 3] - pose[:3, 3], axis=1)
        rotation = np.linalg.norm(src[:, :3, :3] - pose[:3, :3], axis=(1, 2))
        for i in self.train[(dist < 1.e-5) & (rotation < 1.e-5)]:
            width, height = self.cameras.sizes[i]
            expected = np.diag([w/width, h/height, 1.]) @ self.cameras.Ks[i]
            if np.allclose(expected, K, atol=1.e-4):
                return True, [int(i)]
        valid = (dist <= 4.) & (src[:, :3, 2] @ pose[:3, 2] > .4)
        order = np.argsort(dist + .8*rotation)
        return False, self.train[order[valid[order]][:3]].tolist()

    def source(self, i):
        if i in self.cache:
            self.cache.move_to_end(i)
            return self.cache[i]
        # Match joint_plane_spawn._probe even if the UI renders at a
        # different resolution during motion.
        w0, h0 = map(int, self.cameras.sizes[i])
        scale = min(1., 768 / max(w0, h0))
        w, h = max(1, round(w0*scale)), max(1, round(h0*scale))
        pose = self.planes.new_tensor(self.poses[i]).contiguous()
        K = self.planes.new_tensor(self.cameras.Ks[i]).contiguous()
        K *= K.new_tensor([w/w0, h/h0, 1.])[:, None]
        lidar, _ = _project(self.points, K, pose, h, w)
        target = self.targets(i, dict(K=K, c2w=pose, lidar=lidar))
        points = _rays(K, h, w) * target["depth"][..., None]
        pixels = (target["plane_id"].flatten() > 0).nonzero().flatten()
        xyz = points.view(-1, 3)[pixels] @ pose[:3, :3].T + pose[:3, 3]
        src = SimpleNamespace(K=K, pose=pose, lidar=lidar, target=target,
                              pixels=pixels, xyz=xyz.contiguous())
        if len(self.cache) >= 6:
            self.cache.popitem(last=False)
        self.cache[i] = src
        return src

    def project(self, pose, K, w, h, gaps):
        exact, ids = self.nearby(pose, K, w, h)
        if exact:
            src = self.source(ids[0])
            return src.K, src.pose, src.lidar, src.target
        pose = self.planes.new_tensor(pose).contiguous()
        K = self.planes.new_tensor(K).contiguous()
        scale = min(1., 768 / max(h, w))
        width, height = max(1, round(w*scale)), max(1, round(h*scale))
        K *= K.new_tensor([width/w, height/h, 1.])[:, None]
        lidar, _ = _project(self.points, K, pose, height, width)
        target = None
        if gaps and ids:
            rays = _rays(K, height, width)
            for i in ids:
                alt = _warp(self.source(i), pose, K, rays)
                if alt is None:
                    continue
                if target is None:
                    target = alt
                    continue
                # Prefer the nearest patch, then stronger evidence when
                # both cameras see the same surface.
                closer = (target["depth"] == 0) | (alt["depth"] < target["depth"] - .001)
                same = (target["depth"] - alt["depth"]).abs() <= .001
                take = (alt["depth"] > 0) & (closer | (same & (alt["wm_weight"] > target["wm_weight"])))
                for name, value in alt.items():
                    target[name] = torch.where(take if value.ndim == 2 else take[..., None],
                                               value, target[name])
        return K, pose, lidar, target


class PlaneActivity:
    """One small anchor tensor per loaded checkpoint. Layout loads on first use."""

    def __init__(self, scene, item, obj, device):
        self.scene, self.run, self.device = scene, item.run, device
        self.config = obj["config"]
        self.center = np.asarray(obj["center"], dtype=np.float64)
        self.recent = item.config["spawn"]["recent"]
        self.layout_available = item.config["layout_available"]
        self.anchors = obj["plane_anchors"].to(device=device, dtype=torch.float32, copy=True)

    @cached_property
    def planes(self):
        return ViewPlanes(self.scene, self.run, self.center, self.config, self.device)

    @torch.no_grad()
    def render(self, snapshot, kind, pose, K, w, h):
        # Preserve all NHT detail in the context image while keeping the
        # coverage criterion on the same pixel grid as the spawning probes.
        intrinsic, camera = [torch.as_tensor(v, device=self.device, dtype=torch.float32).contiguous()
                             for v in (K, pose)]
        rgb = snapshot.model.rgb(intrinsic, camera, w, h)[0].float().clamp(0., 1.)
        gaps, births = kind != "plane_births", kind != "plane_gaps"
        if not gaps and not len(self.anchors):
            return rgb
        if self.layout_available:
            k, p, lidar, target = self.planes.project(pose, K, w, h, gaps)
            ph, pw = lidar.shape
        else:
            # Birth positions are saved independently of the layout maps.
            # Project them even when inspecting a copied checkpoint alone.
            k, p, pw, ph = intrinsic, camera, w, h
            lidar = target = None
        z, alpha = snapshot.model.depth(k, p, pw, ph)
        mesh_z = None
        if len(snapshot.model.selected):
            surface = snapshot.mesh
            mesh_z = render_surface(surface.vertices, surface.faces, k, p, pw, ph)[0]
        # Suppress competing texture colors while retaining context.
        result = .46 * rgb + .27 * rgb.mean(-1, keepdim=True)

        def full(field):
            if (ph, pw) == (h, w):
                return field
            return F.interpolate(field[None, None].float(), (h, w), mode="nearest-exact")[0, 0]

        if gaps and target is not None:
            deficit = full(_deficit(target, lidar, z, alpha, mesh_z))
            strength = (deficit > 0) * (.60 + .36 * deficit.clamp(0., 1.).sqrt())
            result = torch.lerp(result, rgb.new_tensor([1., 86/255, 53/255]), strength[..., None])
        if births and len(self.anchors):
            dots = full(markers(self.anchors, self.recent, k, p, z, alpha, lidar, mesh_z))
            for layer, color in ((1, [41, 215, 221]), (2, [255, 235, 69])):
                result = torch.where((dots == layer)[..., None], rgb.new_tensor(color)/255, result)
        return result
