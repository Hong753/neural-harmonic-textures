"""Schedule and assemble repairs from *training* cameras in metric space."""
import numpy as np
import torch

from nht_disk_gaps import propose_gaps
from nht_disk_surface import render_surface


class RepairQueue:
    """Keep per-camera geometry deficits, never full images, across intervals."""

    def __init__(self, data, saved=None):
        self.ids = tuple(data.train)
        self.slot = {i: j for j, i in enumerate(self.ids)}
        self.score = torch.zeros(len(self.ids), device=data.device)
        self.visits = torch.zeros(len(self.ids), dtype=torch.long, device=data.device)
        self.poses = None
        if saved is not None:
            for key in ("score", "visits"):
                getattr(self, key).copy_(saved[key])

    def state_dict(self):
        return dict(score=self.score, visits=self.visits)

    @torch.no_grad()
    def observe(self, index, fraction):
        # The most recent observation supersedes stale pre-repair evidence.
        self.score[self.slot[index]] = fraction

    def select(self, data, count):
        if count <= 0:
            return []
        scores = self.score.cpu().numpy()
        visits = self.visits.cpu().numpy()
        ranked = np.lexsort((np.arange(len(scores)), -scores, visits))
        ranked = ranked[scores[ranked] > 0]
        if not len(ranked):
            return []
        if self.poses is None:
            self.poses = torch.stack([data.camera(i)[1] for i in self.ids]).cpu().numpy()
        # Prefer separated viewpoints over repeated video frames of the same
        # object, then reuse the remaining slots if the capture is very local.
        poses = self.poses
        excluded = np.zeros(len(scores), dtype=bool)
        selected, deferred = [], []
        for j in ranked.tolist():
            if excluded[j]:
                deferred.append(j)
                continue
            selected.append(j)
            if len(selected) == count:
                break
            nearby = np.linalg.norm(poses[:, :3, 3] - poses[j, :3, 3], axis=1) < .25
            excluded |= nearby & ((poses[:, :3, 2] @ poses[j, :3, 2]) > .97)
        selected += deferred[:count-len(selected)]
        self.score[selected] = 0
        self.visits[selected] += 1
        return [self.ids[j] for j in selected]


@torch.no_grad()
def repair_batch(data, model, queue, slots, space):
    """Recheck candidates against the *current* mesh plus this batch's inserts.

    Later cameras reproject earlier proposals, so two views of one hole do
    not independently add full overlapping layers. No RGB or alpha condition.
    """
    report = dict(repair_views=0, contributing_views=0, seam_vertices=0)
    if space < 2:
        return None, report
    ids = queue.select(data, min(slots, space // 2))
    report["repair_views"] = len(ids)
    report["repair_cameras"] = ids
    verts, faces, colors = [], [], []
    size = 0
    for j, i in enumerate(ids):
        frame = data.frame(i)
        h, w = frame["depth"].shape
        camera = frame["K"], frame["c2w"], w, h
        z, _, fid = render_surface(model.vertices, model.faces, *camera)
        if faces:
            z2, _, previous = render_surface(torch.cat(verts), torch.cat(faces), *camera)
            closer = (previous >= 0) & ((fid < 0) | (z2 < z))
            z[closer] = z2[closer]
            fid[closer] = previous[closer]  # propose_gaps only tests hit/miss
        # Bound transient storage and spread the budget across viewpoints.
        budget = min(8192, space // (len(ids) - j))
        v, f, c = propose_gaps(data, i, frame, z, fid, max_faces=budget, repair=True)
        if len(f):
            faces.append(f + size)
            verts.append(v)
            colors.append(c)
            size += len(v)
            space -= len(f)
            report["contributing_views"] += 1
        del frame, z, fid
    if not faces:
        return None, report
    from nht_disk_stitch import stitch
    v, f, c = torch.cat(verts), torch.cat(faces), torch.cat(colors)
    weld = stitch(model.vertices, model.faces, v, f)
    report["seam_vertices"] = int((weld >= 0).sum())
    return (v, f, c, weld), report
