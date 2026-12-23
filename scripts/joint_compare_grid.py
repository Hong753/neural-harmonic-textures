"""Shared frame layout for the two Orange scenes and both camera paths."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

SCENE_NAMES = {"orange4f": "Orange 4F", "orange_office": "Orange Office"}
METHODS = {
    "joint_milo_layout_128k": "No WM normals",
    "joint_milo_wm_spawn_128k": "WM normals + spawning",
    "joint_milo_lidar_pairs_128k": "WM normals + adaptive LiDAR",
}
BG, BAR, WHITE, ACCENT = "#0d151e", "#192532", "#f2f6fa", "#69e0c7"


@lru_cache(maxsize=16)
def font(size):
    for name in ("DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf", "FreeSansBold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


class PathMap:
    """Show the current novel pose in the best-fit plane of the camera track."""
    def __init__(self, poses, w, h):
        points = poses[:, :3, 3]
        centered = points - points.mean(axis=0)
        _, _, axes = np.linalg.svd(centered, full_matrices=False)
        xy = centered @ axes[:2].T
        scale = .86 * np.min(np.array([w, h]) / np.maximum(np.ptp(xy, axis=0), 1e-9))
        self.xy = (xy - (xy.max(0) + xy.min(0)) / 2) * scale + [w/2, h/2]
        self.forward = poses[:, :3, 2] @ axes[:2].T
        self.radius = max(3, round(w/80))
        self.base = Image.new("RGB", (w, h), BG)
        d = ImageDraw.Draw(self.base)
        # Use dots so a cut between camera segments never implies a traversed edge.
        r = max(1, round(w/380))
        for x, y in self.xy:
            d.ellipse((x-r, y-r, x+r, y+r), fill="#58758d")

    def frame(self, i):
        tile = self.base.copy()
        d = ImageDraw.Draw(tile)
        x, y = self.xy[i]
        v = self.forward[i]
        r = self.radius
        if np.linalg.norm(v) > .08:
            u = v / np.linalg.norm(v) * r
            side = np.array([-u[1], u[0]])
            p = self.xy[i] + 4*u
            d.polygon([(x, y), tuple(p+1.6*side), tuple(p-1.6*side)], fill="#328b81")
        d.ellipse((x-r, y-r, x+r, y+r), fill=ACCENT, outline=WHITE, width=max(1, r//5))
        return tile


class Grid:
    def __init__(self, scene, kind, poses, width, gs_step, variants):
        names = [METHODS[key] for key in variants]
        columns = 1 + len(names)
        self.w, self.h = width, 3*width//4
        self.band = max(18, round(width*3/64 if columns == 3 else width/24))
        self.title = 2*self.band
        self.size = (columns*width, self.title + 2*(self.band+self.h))
        self.frame = Image.new("RGB", self.size, BG)
        self.map = PathMap(poses, self.w, self.h) if kind == "novel" else None
        self.labels = [
            [f"3DGS  /  {gs_step:,} steps" if gs_step else "3DGS"] + ["NHT  /  " + name for name in names],
            ["Novel camera path" if self.map else "GT photograph"] +
            ["MILo  /  " + name for name in names],
        ]
        d = ImageDraw.Draw(self.frame)
        pad = max(5, width//48)
        d.text((pad, self.title/2), f"{SCENE_NAMES[scene]}    /    {kind.capitalize()} trajectory",
               anchor="lm", font=font(min(round(self.title*.46), self.size[0]//51)), fill=WHITE)
        d.text((self.size[0]-pad, self.title/2), "NHT + MILo    /    128k steps       WM = WorldMirror",
               anchor="rm", font=font(min(round(self.title*.35), self.size[0]//65)), fill=ACCENT)
        for row, labels in enumerate(self.labels):
            y = self.title + row*(self.h+self.band)
            d.rectangle((0, y, self.size[0]-1, y+self.band-1), fill=BAR)
            for col, label in enumerate(labels):
                x = col*self.w
                if col:
                    d.line((x, y+4, x, y+self.band-5), fill="#506475", width=2)
                d.text((x+self.w/2, y+self.band/2), label, anchor="mm",
                       font=font(min(round(self.band*.59), max(6, width//21))),
                       fill=WHITE if col else ACCENT)

    def tile(self, pixels):
        img = Image.fromarray(pixels)
        return ImageOps.pad(img, (self.w, self.h), Image.Resampling.LANCZOS, color=BG)

    def assemble(self, rows):
        for row, tiles in enumerate(rows):
            y = self.title + self.band + row*(self.h+self.band)
            for col, tile in enumerate(tiles):
                self.frame.paste(tile, (col*self.w, y))
        return np.asarray(self.frame)
