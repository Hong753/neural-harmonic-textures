"""Headless triangle rendering for the Orange mesh comparisons. No graphics context required."""

from pathlib import Path

import numpy as np
import warp as wp


@wp.func
def _shade(mesh: wp.uint64, attrs: wp.array(dtype=wp.vec3), origin: wp.vec3, ray: wp.vec3,
           right: wp.vec3, down: wp.vec3, forward: wp.vec3, scale: float, style: int, sample: int):
    # A miss stays dark. Do not fill geometry holes from the RGB rendering.
    hit = wp.mesh_query_ray(mesh, origin, ray, 1.0e5 * scale)
    if not hit.result:
        return wp.vec3(21.0, 29.0, 40.0)
    base = hit.face * 3
    a = attrs[wp.mesh_get_index(mesh, base)]
    b = attrs[wp.mesh_get_index(mesh, base + 1)]
    c = attrs[wp.mesh_get_index(mesh, base + 2)]
    if style == 1:
        return (a * hit.u + b * hit.v + c * (1.0 - hit.u - hit.v)) * 255.0

    # Keep sharp creases. Averaging a wall normal with its ceiling would make
    # an otherwise flat corner look curved. No vertices are displaced.
    face = wp.normalize(hit.normal)
    if wp.dot(a, face) < 0.78 or wp.dot(b, face) < 0.78 or wp.dot(c, face) < 0.78:
        n = face
    else:
        n = wp.normalize(a * hit.u + b * hit.v + c * (1.0 - hit.u - hit.v))
    if wp.dot(n, ray) > 0.0:
        n = -n
    if style == 2:
        return (wp.vec3(wp.dot(n, right), -wp.dot(n, down), -wp.dot(n, forward))
                + wp.vec3(1.0, 1.0, 1.0)) * 127.5

    # Camera-relative studio lighting and a short-range occlusion ray per subpixel.
    # Keep the illumination identical for both meshes, including the four sample directions.
    key = wp.normalize(-0.48 * right - 0.68 * down - 0.56 * forward)
    fill = wp.normalize(0.84 * right - 0.25 * down - 0.48 * forward)
    light = 0.58 * wp.max(0.0, wp.dot(n, key)) + 0.20 * wp.max(0.0, wp.dot(n, fill))
    light += 0.22 * wp.max(0.0, -wp.dot(n, ray))
    # A gentle camera-light falloff separates similarly oriented layers.
    distance = hit.t / scale
    light = light * (0.70 + 0.40 / (1.0 + 0.12 * distance * distance))
    diffuse = wp.vec3(74.0, 82.0, 96.0) + wp.vec3(198.0, 186.0, 166.0) * light
    tangent = wp.normalize(wp.cross(n, down))
    if wp.abs(wp.dot(n, down)) > 0.97:
        tangent = wp.normalize(wp.cross(n, right))
    if sample >= 2:
        tangent = wp.cross(n, tangent)
    if sample % 2 == 1:
        tangent = -tangent
    if wp.dot(face, ray) > 0.0:
        face = -face
    p = origin + ray * hit.t + face * (0.003 * scale)
    radius = 0.22 * scale
    blocker = wp.mesh_query_ray(mesh, p, wp.normalize(0.6 * face + 0.8 * tangent), radius)
    if blocker.result:
        diffuse = diffuse * (0.52 + 0.48 * blocker.t / radius)
    return diffuse


@wp.kernel(enable_backward=False)
def _trace(mesh: wp.uint64, attrs: wp.array(dtype=wp.vec3), origin: wp.vec3, right: wp.vec3,
           down: wp.vec3, forward: wp.vec3, k: wp.vec4, scale: float, style: int,
           frame: wp.array3d(dtype=wp.uint8)):
    y, x = wp.tid()
    rgb = wp.vec3(0.0, 0.0, 0.0)
    for sample in range(4):
        u = float(x) + 0.25 + 0.5 * float(sample % 2)
        v = float(y) + 0.25 + 0.5 * float(sample // 2)
        ray = wp.normalize(forward + ((u - k[2]) / k[0]) * right + ((v - k[3]) / k[1]) * down)
        rgb += _shade(mesh, attrs, origin, ray, right, down, forward, scale, style, sample)
    for i in range(3):
        frame[y, x, i] = wp.uint8(wp.clamp(rgb[i] * 0.25 + 0.5, 0.0, 255.0))


class MeshRenderer:
    """Keep one BVH per mesh and render with the same normalized OpenCV poses as NHT."""

    def __init__(self, path: Path, transform, scale, style, device):
        import open3d as o3d

        self.device = device
        self.scale = float(scale)
        self.style = {"clay": 0, "color": 1, "normals": 2}[style]
        mesh = o3d.io.read_triangle_mesh(str(path))
        if not mesh.has_triangles():
            raise ValueError(f"No triangles in {path}")
        print(f"Building {device} ray tracing index for {len(mesh.triangles):,} faces: {path}", flush=True)
        # Saved PLY vertices are in original COLMAP coordinates. Transform in float64
        # before moving to float32 on the GPU, particularly for large world offsets.
        mesh.transform(np.asarray(transform, dtype=np.float64))
        if style == "color":
            if not mesh.has_vertex_colors():
                raise ValueError(f"No vertex colors in {path}")
            data = mesh.vertex_colors
        else:
            mesh.compute_vertex_normals()
            data = mesh.vertex_normals

        def vectors(values):
            array = np.asarray(values, dtype=np.float32, order="C")
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite vertex data in {path}")
            return wp.array(array, dtype=wp.vec3, device=device)

        faces = np.asarray(mesh.triangles, dtype=np.int32).reshape(-1)
        if faces.min() < 0 or faces.max() >= len(mesh.vertices):
            raise ValueError(f"Invalid triangle indices in {path}")
        self.mesh = wp.Mesh(points=vectors(mesh.vertices), indices=wp.array(faces, dtype=wp.int32, device=device))
        self.attributes = vectors(data)
        self.frame = None

    def render(self, pose, K, width, height):
        if self.frame is None or self.frame.shape != (height, width, 3):
            self.frame = wp.empty((height, width, 3), dtype=wp.uint8, device=self.device)
        axes = [wp.vec3(*pose[:3, i]) for i in (3, 0, 1, 2)]
        k = wp.vec4(K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        wp.launch(_trace, dim=(height, width), device=self.device,
                  inputs=[self.mesh.id, self.attributes, *axes, k, self.scale, self.style, self.frame])
        return self.frame.numpy()
