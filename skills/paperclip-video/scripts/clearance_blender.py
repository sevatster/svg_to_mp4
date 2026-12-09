"""Headless evaluator. Never renders or saves the scene.

We use our own AABB candidate traversal. mathutils.BVHTree.overlap runs a
triangle-intersection callback, not a raw bounds query: padding its bounds does
not make it a distance query or a reliable fallback for coplanar surfaces.
"""

from dataclasses import dataclass
from functools import cached_property
import json
import math
from pathlib import Path
import sys
from typing import Any

CONTACT = 1e-7  # Blender units, not a penetration depth
SCREEN_AREA = 1e-12  # fraction of full camera frame area
MAX_TRIANGLES = 50_000  # per evaluated object
MAX_FRAME_TRIANGLES = 250_000
MAX_TREE_VISITS = 500_000  # per check, per pair-frame


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def lerp(a, b, t):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def norm_sq(a):
    return dot(a, a)


def edges(poly):
    return zip(poly, (*poly[1:], poly[0]))


def bounds(points):
    axes = tuple(zip(*points))
    return tuple(map(min, axes)), tuple(map(max, axes))


def box_distance_sq(a, b):
    return sum(max(lo - hi2, lo2 - hi, 0.0) ** 2 for lo, hi, lo2, hi2 in zip(*a, *b))


@dataclass
class BoxTree:
    box: tuple
    count: int
    children: tuple = ()
    items: tuple = ()

    @classmethod
    def build(cls, items):
        box = bounds(p for item_box, _ in items for p in item_box)
        if len(items) <= 4:
            return cls(box, len(items), items=tuple(items))
        axis = max(range(len(box[0])), key=lambda k: box[1][k] - box[0][k])
        ordered = sorted(items, key=lambda item: item[0][0][axis] + item[0][1][axis])
        mid = len(ordered) // 2
        return cls(
            box, len(items), (cls.build(ordered[:mid]), cls.build(ordered[mid:]))
        )


def candidates(a, b, limit_sq):
    """Yield a bounds superset; only the caller's narrow phase can flag hits."""
    stack, visits = [(a, b)], 0
    while stack:
        visits += 1
        if visits > MAX_TREE_VISITS:
            raise ValueError(
                "Geometry comparison budget exceeded; simplify the named props"
            )
        a, b = stack.pop()
        if box_distance_sq(a.box, b.box) > limit_sq:
            continue
        if a.children and (not b.children or a.count >= b.count):
            stack.extend((child, b) for child in a.children)
        elif b.children:
            stack.extend((a, child) for child in b.children)
        else:
            for box_a, pa in a.items:
                for box_b, pb in b.items:
                    if box_distance_sq(box_a, box_b) <= limit_sq:
                        yield pa, pb


def point_segment_sq(p, a, b):
    v, w = sub(b, a), sub(p, a)
    length = norm_sq(v)
    t = min(1.0, max(0.0, dot(w, v) / length)) if length else 0.0
    return norm_sq(sub(p, lerp(a, b, t)))


def segment_distance_sq(a, b, c, d):
    """Finite segment distance, including interior/interior and parallel edges."""
    u, v, w = sub(b, a), sub(d, c), sub(c, a)
    n = cross(u, v)
    length = norm_sq(n)
    if length:
        s = dot(cross(w, v), n) / length
        t = dot(cross(w, u), n) / length
        if 0 <= s <= 1 and 0 <= t <= 1:
            return dot(w, n) ** 2 / length
    return min(
        point_segment_sq(a, c, d),
        point_segment_sq(b, c, d),
        point_segment_sq(c, a, b),
        point_segment_sq(d, a, b),
    )


@dataclass
class Triangle:
    points: tuple

    @cached_property
    def sides(self):
        return tuple(edges(self.points))

    @cached_property
    def normal(self):
        a, b, c = self.points
        return cross(sub(b, a), sub(c, a))

    @cached_property
    def normal_sq(self):
        return norm_sq(self.normal)

    def inside_prism(self, p):
        # Extrude the triangle along its normal: works for projected vertices
        # without explicitly projecting them onto the triangle plane.
        return all(
            dot(cross(sub(b, a), sub(p, a)), self.normal) >= 0 for a, b in self.sides
        )


def triangle_distance_sq(a, b):
    best = math.inf
    for source, target in ((a, b), (b, a)):
        distances = [
            dot(sub(p, target.points[0]), target.normal) for p in source.points
        ]
        for i, (p, q) in enumerate(source.sides):
            h, k = distances[i], distances[(i + 1) % 3]
            if h * k < 0 and target.inside_prism(lerp(p, q, h / (h - k))):
                return 0.0  # an edge pierces the other face
            if target.inside_prism(p):
                best = min(best, h * h / target.normal_sq)
        if best == 0:
            return best
    # After excluding piercings, a closest pair is vertex/face or edge/edge.
    # These tests also cover coplanar containment and coplanar edge crossings.
    return min(best, *(segment_distance_sq(*s, *t) for s in a.sides for t in b.sides))


def physical_check(a, b, gap):
    limit = max(gap, CONTACT)
    best = math.inf
    for ta, tb in candidates(a, b, limit**2):
        best = min(best, triangle_distance_sq(ta, tb))
        if best <= CONTACT**2:
            return {"status": "intersection_or_contact", "surface_distance": 0.0}
    if best <= gap**2:
        return {"status": "low_clearance", "surface_distance": math.sqrt(best)}
    return {"status": "clear", "surface_distance": None}


def clip(poly, signed):
    """Keep the nonnegative half-space of a convex polygon."""
    result = []
    if not poly:
        return result
    a = poly[-1]
    da = signed(a)
    for b in poly:
        db = signed(b)
        if (da < 0 < db) or (db < 0 < da):
            result.append(lerp(a, b, da / (da - db)))
        if db >= 0:
            result.append(b)
        a, da = b, db
    return result


def orient(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def signed_area(poly):
    return 0.5 * sum(orient(poly[0], a, b) for a, b in zip(poly[1:], poly[2:]))


def overlap_area(a, b):
    sign = 1 if signed_area(b) > 0 else -1
    for u, v in edges(b):
        a = clip(a, lambda p: sign * orient(u, v, p))
        if len(a) < 3:
            return 0.0
    return abs(signed_area(a))


class Projector:
    def __init__(self, scene, camera):
        data = camera.data
        self.camera_name = camera.name
        if data.type not in {"ORTHO", "PERSP"} or scene.render.use_multiview:
            raise ValueError(
                "Screen check requires a single perspective or orthographic render camera"
            )
        self.view = camera.matrix_world.normalized().inverted()
        self.perspective = data.type == "PERSP"
        corners = [
            (
                v.x / (-v.z if self.perspective else 1),
                v.y / (-v.z if self.perspective else 1),
            )
            for v in data.view_frame(scene=scene)
        ]
        self.lo, self.hi = bounds(corners)
        self.near, self.far = data.clip_start, data.clip_end
        if not (
            0 < self.near < self.far
            and math.isfinite(self.far)
            and all(
                math.isfinite(l) and math.isfinite(h) and l < h
                for l, h in zip(self.lo, self.hi)
            )
        ):
            raise ValueError("Invalid camera frame or clipping range")
        render = scene.render
        self.border = (
            (
                (render.border_min_x, render.border_min_y),
                (render.border_max_x, render.border_max_y),
            )
            if render.use_border
            else ((0.0, 0.0), (1.0, 1.0))
        )

    def project(self, points, triangles):
        from mathutils import Vector  # pyright: ignore[reportMissingImports]

        local = []
        for p in points:
            x, y, z = self.view @ Vector(p)
            if not all(map(math.isfinite, (x, y, z))):
                raise ValueError("Non-finite camera-space coordinate")
            local.append((x, y, -z))
        polygons, depth_lo, depth_hi = [], math.inf, -math.inf
        for ids in triangles:
            poly = [local[i] for i in ids]
            poly = clip(poly, lambda p: p[2] - self.near)
            poly = clip(poly, lambda p: self.far - p[2])
            # Clip the camera rectangle before dividing by depth; this preserves
            # triangles that cross the image or a clipping plane with no vertex in view.
            for axis in range(2):
                lo, hi = self.lo[axis], self.hi[axis]
                width = hi - lo
                left = lo + width * self.border[0][axis]
                right = lo + width * self.border[1][axis]
                poly = clip(
                    poly, lambda p: p[axis] - left * (p[2] if self.perspective else 1)
                )
                poly = clip(
                    poly, lambda p: right * (p[2] if self.perspective else 1) - p[axis]
                )
            uv = [
                tuple(
                    (p[i] / (p[2] if self.perspective else 1) - self.lo[i])
                    / (self.hi[i] - self.lo[i])
                    for i in range(2)
                )
                for p in poly
            ]
            if len(uv) >= 3 and abs(signed_area(uv)) > SCREEN_AREA:
                polygons.append((bounds(uv), uv))
                depth_lo = min(depth_lo, *(p[2] for p in poly))
                depth_hi = max(depth_hi, *(p[2] for p in poly))
        return Projection(polygons, [depth_lo, depth_hi] if polygons else None)


@dataclass
class Projection:
    polygons: list
    depth: list | None

    @cached_property
    def box(self):
        return bounds(p for box, _ in self.polygons for p in box)

    @cached_property
    def tree(self):
        return BoxTree.build(self.polygons)


def screen_check(a, b, names, mode):
    result = {
        "status": "clear",
        "bbox_overlap_area": 0.0,
        "triangle_overlap_area": None,
        "camera_depth_ranges": [a.depth, b.depth],
        "front_object": None,
    }
    if not a.polygons or not b.polygons:
        return result
    area = math.prod(
        max(0.0, min(hi, hi2) - max(lo, lo2))
        for lo, hi, lo2, hi2 in zip(*a.box, *b.box)
    )
    result["bbox_overlap_area"] = area
    if area <= SCREEN_AREA:
        return result
    if mode == "bbox":
        result["status"] = "bbox_candidate"
    else:
        for pa, pb in candidates(a.tree, b.tree, 0):
            area = overlap_area(pa, pb)
            if area > SCREEN_AREA:
                result.update(status="potential_occlusion", triangle_overlap_area=area)
                break
        else:
            return result
    if a.depth[1] + CONTACT < b.depth[0]:
        result["front_object"] = names[0]
    elif b.depth[1] + CONTACT < a.depth[0]:
        result["front_object"] = names[1]
    return result


@dataclass
class Geometry:
    points: list
    triangles: list
    surfaces: list

    @cached_property
    def tree(self):
        return BoxTree.build([(bounds(t.points), t) for t in self.surfaces])


def evaluated_geometry(obj):
    mesh = obj.to_mesh()
    try:
        if mesh is None:
            raise ValueError(f"{obj.name!r} cannot be converted to a surface mesh")
        if (
            len(mesh.vertices) > 3 * MAX_TRIANGLES
            or len(mesh.loops) > 3 * MAX_TRIANGLES
        ):
            raise ValueError(f"{obj.name!r} exceeds the evaluated mesh size limit")
        mesh.calc_loop_triangles()
        if len(mesh.loop_triangles) > MAX_TRIANGLES:
            raise ValueError(
                f"{obj.name!r} exceeds {MAX_TRIANGLES:,} evaluated triangles"
            )
        world = obj.matrix_world
        points = [tuple(world @ v.co) for v in mesh.vertices]
        if not all(math.isfinite(x) for p in points for x in p):
            raise ValueError(f"{obj.name!r} has non-finite evaluated geometry")
        ids, surfaces = [], []
        for tri in mesh.loop_triangles:
            indices = tuple(tri.vertices)
            surface = Triangle(tuple(points[i] for i in indices))
            if surface.normal_sq:
                ids.append(indices)
                surfaces.append(surface)
        if not surfaces:
            raise ValueError(f"{obj.name!r} has no non-degenerate evaluated triangles")
        return Geometry(points, ids, surfaces)
    finally:
        obj.to_mesh_clear()


def evaluated_box(obj):
    """A conservative world-space precheck for evaluated mesh objects."""
    if obj.type != "MESH" or not len(obj.data.polygons):
        return None  # Let mesh conversion validate unsupported/empty inputs.
    from mathutils import Vector  # pyright: ignore[reportMissingImports]

    corners = [tuple(p) for p in obj.bound_box]
    if all(p == (-1, -1, -1) for p in corners):
        return None  # Blender uses this sentinel for unavailable bounds.
    world = obj.matrix_world
    transformed = [tuple(world @ Vector(p)) for p in corners]
    return (
        bounds(transformed)
        if all(math.isfinite(x) for p in transformed for x in p)
        else None
    )


PHYSICAL_FLAGS = ("intersection_or_contact", "low_clearance")
SCREEN_FLAGS = ("potential_occlusion", "bbox_candidate")


def inspect_scene(context, filepath, request, schedule):
    scene, pairs, dense = context.scene, request["pairs"], request["dense"]
    render = scene.render
    fps = render.fps / render.fps_base
    first, last, stride = scene.frame_start, scene.frame_end, scene.frame_step
    all_poses = request.get("include_unexposed", False)
    sample_stride = 1 if all_poses else stride
    jobs = schedule(pairs, first, last, stride, fps, dense, include_unexposed=all_poses)
    layer = context.view_layer
    for name in sorted({n for pair in pairs for n in pair["objects"]}):
        if layer.objects.get(name) is None:
            raise ValueError(
                f"Object {name!r} not found in active view layer {layer.name!r}"
            )

    reviewed: list[dict[str, Any]] = [dict(pair, samples=[]) for pair in pairs]
    # Most neighbors in a shot are rigid, and many never move. Limit the
    # cache to one state per object; modifiers and deforming meshes are excluded.
    static_geometry = {}
    for frame, indices in sorted(jobs.items()):
        scene.frame_set(frame)
        graph = context.evaluated_depsgraph_get()
        objects, boxes, geometry, projections, projector = {}, {}, {}, {}, None
        names = dict.fromkeys(n for i in indices for n in pairs[i]["objects"])
        triangle_count = 0
        for name in names:
            obj = graph.objects.get(name)
            if obj is None:
                raise ValueError(
                    f"Frame {frame}: {name!r} is missing from the evaluated scene"
                )
            objects[name] = obj

        def mesh(name):
            nonlocal triangle_count
            if name in geometry:
                return geometry[name]
            obj = objects[name]
            rigid = (
                obj.type == "MESH"
                and not obj.modifiers
                and obj.data.shape_keys is None
                and getattr(obj.data, "animation_data", None) is None
            )
            matrix = (
                tuple(v for row in obj.matrix_world for v in row) if rigid else None
            )
            cached = static_geometry.get(name) if matrix is not None else None
            if cached is not None and cached[0] == matrix:
                result = cached[1]
            else:
                result = evaluated_geometry(obj)
                if matrix is not None:
                    static_geometry[name] = (matrix, result)
            triangle_count += len(result.triangles)
            if triangle_count > MAX_FRAME_TRIANGLES:
                raise ValueError(
                    f"Frame {frame}: exceeds the per-frame evaluated triangle budget"
                )
            geometry[name] = result
            return result

        for i in indices:
            pair = reviewed[i]
            a, b = pair["objects"]
            sample: dict[str, Any] = dict(
                frame=frame,
                seconds=((frame - first) // sample_stride) / fps,
                physical=None,
                screen=None,
                camera=None,
            )
            try:
                if pair["physical"]:
                    for name in (a, b):
                        if name not in boxes:
                            boxes[name] = evaluated_box(objects[name])
                    gap = pair["min_clearance"]
                    if (
                        boxes[a] is not None
                        and boxes[b] is not None
                        and box_distance_sq(boxes[a], boxes[b])
                        > (max(gap, CONTACT) + CONTACT) ** 2
                    ):
                        sample["physical"] = {
                            "status": "clear",
                            "surface_distance": None,
                        }
                    else:
                        sample["physical"] = physical_check(
                            mesh(a).tree, mesh(b).tree, gap
                        )
                if pair["screen"] != "off":
                    if projector is None:
                        camera = scene.camera
                        if camera is None:
                            raise ValueError("No active scene render camera")
                        projector = Projector(scene, camera.evaluated_get(graph))
                    for n in (a, b):
                        if n not in projections:
                            geom = mesh(n)
                            projections[n] = projector.project(
                                geom.points, geom.triangles
                            )
                    sample["screen"] = screen_check(
                        projections[a], projections[b], (a, b), pair["screen"]
                    )
                    sample["camera"] = projector.camera_name
            except (RuntimeError, ValueError) as exc:
                raise ValueError(
                    f"Frame {frame}, pair {i + 1} ({a!r}, {b!r}): {exc}"
                ) from exc
            pair["samples"].append(sample)

    totals: dict[str, int] = dict.fromkeys((*PHYSICAL_FLAGS, *SCREEN_FLAGS), 0)
    for pair in reviewed:
        flags: dict[str, list[int]] = {key: [] for key in totals}
        for sample in pair["samples"]:
            for check in (sample["physical"], sample["screen"]):
                if check is not None and check["status"] in flags:
                    flags[check["status"]].append(sample["frame"])
        pair["flag_frames"] = flags
        for key, frames in flags.items():
            totals[key] += len(frames)
    return {
        "version": 1,
        "blend": filepath,
        "scene": scene.name,
        "view_layer": layer.name,
        "fps": fps,
        "render_frames": [first, last],
        "render_stride": stride,
        "include_unexposed": all_poses,
        "sample_stride": sample_stride,
        "seconds_basis": "timeline" if all_poses else "rendered_exposures",
        "dense": dense,
        "contact_tolerance": CONTACT,
        "screen_area_tolerance": SCREEN_AREA,
        "summary": {
            "pairs": len(pairs),
            "frames": len(jobs),
            "pair_frame_samples": sum(map(len, jobs.values())),
            "flag_counts": totals,
        },
        "pairs": reviewed,
        "limitations": [
            "Physical test compares mesh surfaces only; it includes touching and coplanar contact, not enclosed-volume containment or penetration depth.",
            "Camera flags are geometric diagnostics, not rendered visibility: no material/alpha, visibility switches, other occluders, blur or compositing.",
            "Geometry comes from the active view layer's viewport depsgraph, not render-only modifiers or unrealized instances; auto-execution is disabled.",
            "Only sampled integer frames are checked; frame range and FPS are those saved in the file.",
        ],
    }


def main():
    import bpy  # pyright: ignore[reportMissingImports]

    # Blender's script directory is not guaranteed to be on sys.path.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from clearance import schedule

    request, report = map(Path, sys.argv[sys.argv.index("--") + 1 :])
    data = json.loads(request.read_text(encoding="utf-8"))
    if not bpy.data.filepath or Path(bpy.data.filepath).resolve() != Path(
        data["blend"]
    ):
        raise ValueError("Blender did not load the requested .blend")
    payload = inspect_scene(bpy.context, bpy.data.filepath, data, schedule)
    with report.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
