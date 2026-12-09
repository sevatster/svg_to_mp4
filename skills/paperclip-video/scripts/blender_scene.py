"""Run inside Blender, not the host virtual environment."""

from collections import defaultdict, deque
import json
import math
from pathlib import Path
import random
import sys

import bpy
from mathutils import Euler, Vector
from mathutils.geometry import convex_hull_2d, delaunay_2d_cdt

# Blender's --python invocation does not add the script directory to sys.path.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from manifest import (
    AGX_LOOKS,
    CONTACT_DISTANCE_M,
    LIGHT_MULTIPLIERS,
    frame_at,
    shot_lens,
    shot_shutter,
    shot_finish,
)
from paperclip_mesh import (
    coalesce_caps,
    face_edges,
    remove_straight_subdivisions,
    simplify_cut_contours,
)


def rgb(hex_color):
    def linear(c):
        return c / 12.92 if c < 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return tuple(linear(v / 255) for v in bytes.fromhex(hex_color[1:]))


def aim(obj, target):
    obj.rotation_euler = (
        (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )


def print_relief_normal(tree, uv, image, strength, scale, normal):
    """Use print tone as shallow height, independently of the color shader."""
    nodes, link = tree.nodes, tree.links.new
    sample = nodes.new("ShaderNodeTexImage")
    sample.label = "Soft height sample (same print)"
    sample.image, sample.extension, sample.interpolation = image, "EXTEND", "Cubic"
    link(uv, sample.inputs["Vector"])
    tone = nodes.new("ShaderNodeRGBToBW")
    link(sample.outputs["Color"], tone.inputs["Color"])
    height = nodes.new("ShaderNodeMapRange")
    height.label = "Dark ink low · light stock high"
    height.interpolation_type = "SMOOTHSTEP"
    height.inputs["From Min"].default_value = 0.025
    height.inputs["From Max"].default_value = 0.78
    link(tone.outputs[0], height.inputs["Value"])

    # Fade bump at the transparent die line rather than embossing an alpha rim.
    interior = nodes.new("ShaderNodeMapRange")
    interior.label = "Relief strength inside the print"
    interior.interpolation_type = "SMOOTHSTEP"
    interior.inputs["From Min"].default_value = 0.85
    interior.inputs["From Max"].default_value = 0.995
    interior.inputs["To Max"].default_value = strength
    link(sample.outputs["Alpha"], interior.inputs["Value"])
    bump = nodes.new("ShaderNodeBump")
    bump.label = "Printed relief (no displacement)"
    bump.inputs["Distance"].default_value = 0.012 / scale
    link(interior.outputs["Result"], bump.inputs["Strength"])
    link(height.outputs["Result"], bump.inputs["Height"])
    if normal is not None:
        link(normal, bump.inputs["Normal"])
    return bump.outputs["Normal"]


def paper(
    name,
    color,
    texture=None,
    finish="face",
    unit_scale=0.05,
    fiber=1,
    board=0,
    print_relief=0,
):
    edge = finish != "face"
    liner = finish == "liner"
    mat = bpy.data.materials.new(name)
    tone = 1.32 if liner else 1
    mat.diffuse_color = (*(min(1, v * tone) for v in rgb(color)), 1)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.94 if edge else 0.90
    bsdf.inputs["Specular IOR Level"].default_value = 0.08 if edge else 0.045
    bsdf.inputs["Base Color"].default_value = mat.diffuse_color
    coords = nodes.new("ShaderNodeTexCoord")
    base = image = None
    if texture:
        tex = nodes.new("ShaderNodeTexImage")
        image = tex.image = bpy.data.images.load(texture, check_existing=True)
        tex.extension = "EXTEND"
        mix = nodes.new("ShaderNodeMixRGB")
        mix.inputs[1].default_value = mat.diffuse_color
        link(coords.outputs["UV"], tex.inputs["Vector"])
        link(tex.outputs["Alpha"], mix.inputs[0])
        link(tex.outputs["Color"], mix.inputs[2])
        base = mix.outputs[0]
        link(base, bsdf.inputs["Base Color"])
    # Object-space fibers stay put in motion. Their pitch and relief are in
    # physical units, independent of the manifest's unit scale or UV density.
    scale = unit_scale / 0.05
    normal = pulp = None
    layers = (
        (
            ("Paper pulp", (0.85, 1.2, 1.1), 32, 0.0028),
            (
                "Torn fibers" if edge else "Laid fibers",
                (1.1, 6.5, 1.1) if edge else (0.55, 2.4, 2.4),
                69 if edge else 100,
                0.0018 if edge else 0.0008,
            ),
        )
        if fiber
        else ()
    )
    for label, axes, pitch, relief in layers:
        stretch = nodes.new("ShaderNodeVectorMath")
        stretch.operation = "MULTIPLY"
        stretch.inputs[1].default_value = tuple(v * scale for v in axes)
        link(coords.outputs["Object"], stretch.inputs[0])
        noise = nodes.new("ShaderNodeTexNoise")
        noise.label = label
        noise.inputs["Scale"].default_value = pitch
        noise.inputs["Detail"].default_value = 1.5
        link(stretch.outputs["Vector"], noise.inputs["Vector"])
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = fiber * (0.43 if edge else 0.30)
        bump.inputs["Distance"].default_value = relief / scale
        link(noise.outputs["Fac"], bump.inputs["Height"])
        if normal is not None:
            link(normal, bump.inputs["Normal"])
        else:
            pulp = noise.outputs["Fac"]
        normal = bump.outputs["Normal"]
    board_tone = None
    if board:
        # Broad, low-contrast compressed pulp, fixed in physical stock space.
        # This supplements tooth/fibers; never displaces the cut silhouette.
        curl = nodes.new("ShaderNodeVectorMath")
        curl.operation = "MULTIPLY"
        curl.inputs[1].default_value = tuple(scale * n for n in (0.74, 1.13, 0.92))
        link(coords.outputs["Object"], curl.inputs[0])
        fleck = nodes.new("ShaderNodeTexNoise")
        fleck.label = "Pressed pulp · broad"
        fleck.inputs["Scale"].default_value = 4.8
        fleck.inputs["Detail"].default_value = 2.0
        link(curl.outputs["Vector"], fleck.inputs["Vector"])
        paper_relief = nodes.new("ShaderNodeBump")
        paper_relief.label = "Pressed board relief (fine)"
        paper_relief.inputs["Strength"].default_value = 0.29 * board
        paper_relief.inputs["Distance"].default_value = 0.004 / scale
        link(fleck.outputs["Fac"], paper_relief.inputs["Height"])
        if normal is not None:
            link(normal, paper_relief.inputs["Normal"])
        normal = paper_relief.outputs["Normal"]
        board_tone = nodes.new("ShaderNodeMapRange")
        board_tone.label = "Pressed board tone (neutral)"
        board_tone.inputs["To Min"].default_value = 1 - 0.16 * board
        board_tone.inputs["To Max"].default_value = 1 + 0.16 * board
        link(fleck.outputs["Fac"], board_tone.inputs["Value"])
    if image is not None and print_relief and not edge:
        normal = print_relief_normal(
            tree, coords.outputs["UV"], image, print_relief, scale, normal
        )
    if normal is not None:
        link(normal, bsdf.inputs["Normal"])
    if pulp is None and board_tone is None:
        return mat
    # Multiply only: no additive grain or tint over the authored ink.
    mult = nodes.new("ShaderNodeMixRGB")
    mult.blend_type = "MULTIPLY"
    mult.inputs[0].default_value = 1
    mult.inputs[1].default_value = mat.diffuse_color
    if base is not None:
        link(base, mult.inputs[1])
    if pulp is None:
        assert board_tone is not None
        link(board_tone.outputs["Result"], mult.inputs[2])
    else:
        ramp = nodes.new("ShaderNodeMapRange")
        contrast = 0.26 if edge else 0.14 if not texture else 0.07
        ramp.inputs["To Min"].default_value = 1 - contrast * fiber
        ramp.inputs["To Max"].default_value = 1 + contrast * fiber
        link(pulp, ramp.inputs["Value"])
        tone = ramp.outputs["Result"]
        if board_tone is not None:
            combine = nodes.new("ShaderNodeMath")
            combine.operation = "MULTIPLY"
            link(tone, combine.inputs[0])
            link(board_tone.outputs["Result"], combine.inputs[1])
            tone = combine.outputs[0]
        link(tone, mult.inputs[2])
    link(mult.outputs[0], bsdf.inputs["Base Color"])
    return mat


def add_paper_contact(mat, strength, distance):
    """Multiply the finished albedo by 1 - strength * (1 - AO)."""
    tree = mat.node_tree
    base = tree.nodes["Principled BSDF"].inputs["Base Color"]
    ao = tree.nodes.new("ShaderNodeAmbientOcclusion")
    ao.label = "Near-contact occlusion (Cycles)"
    ao.samples = 2
    ao.inputs["Distance"].default_value = distance
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = strength
    mix.inputs[1].default_value = base.default_value
    if base.is_linked:
        tree.links.new(base.links[0].from_socket, mix.inputs[1])
    tree.links.new(ao.outputs["AO"], mix.inputs[2])
    tree.links.new(mix.outputs[0], base)


def filled_triangles(loops):
    """Constrained Delaunay + even/odd flood across the die line (supports holes)."""
    verts, edges = [], []
    for loop in loops:
        start = len(verts)
        verts.extend(Vector((u, 1 - v)) for u, v in loop)
        edges.extend((start + i, start + (i + 1) % len(loop)) for i in range(len(loop)))
    verts, output_edges, faces, _, input_edges, _ = delaunay_2d_cdt(
        verts, edges, [], 0, 1e-7
    )
    cuts = {
        tuple(sorted(edge)) for edge, origin in zip(output_edges, input_edges) if origin
    }
    owners = defaultdict(list)
    for i, face in enumerate(faces):
        for a, b in zip(face, face[1:] + face[:1]):
            owners[tuple(sorted((a, b)))].append(i)
    neighbors = defaultdict(list)
    outside = len(faces)
    for edge, indices in owners.items():
        a = indices[0]
        b = indices[1] if len(indices) == 2 else outside
        crossing = edge in cuts
        neighbors[a].append((b, crossing))
        neighbors[b].append((a, crossing))
    parity = {outside: False}
    pending = deque([outside])
    while pending:
        a = pending.popleft()
        for b, crossing in neighbors[a]:
            value = parity[a] ^ crossing
            if b not in parity:
                parity[b] = value
                pending.append(b)
            elif parity[b] != value:
                raise ValueError("Ambiguous card outline; simplify the source mask")
    inside = []
    for i, face in enumerate(faces):
        if parity.get(i, False):
            a, b, c = (verts[v] for v in face)
            cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
            if cross:
                inside.append(tuple(face if cross > 0 else reversed(face)))
    if not inside:
        raise ValueError("The card silhouette has no filled triangles")
    return verts, inside


def cdt_matches_rim(loops, silhouette):
    """Only simplify rims that CDT neither welds, splits, nor otherwise repairs."""
    verts, caps = silhouette
    rings = [[tuple(Vector((u, 1 - v))) for u, v in loop] for loop in loops]
    points = {p for ring in rings for p in ring}
    if len(verts) != len(points) or len(points) != sum(map(len, rings)):
        return False
    coords = list(map(tuple, verts))
    if set(coords) != points:
        return False
    expected = {tuple(sorted(e)) for ring in rings for e in face_edges(ring)}
    rim = set()
    for face in caps:
        for a, b in face_edges(face):
            edge = (min(a, b), max(a, b))
            rim.symmetric_difference_update((edge,))
    return expected == {tuple(sorted((coords[a], coords[b]))) for a, b in rim}


def prepared_silhouettes(asset):
    loops = asset["cut"]
    exact = filled_triangles(loops)
    if asset.get("cut_method") != "native SVG paths":
        return exact, None
    reduced = simplify_cut_contours(loops, asset["size"])
    if reduced is loops or not cdt_matches_rim(loops, exact):
        return exact, None
    try:
        candidate = filled_triangles(reduced)
    except ValueError:
        return exact, None
    removed = sum(map(len, loops)) - sum(map(len, reduced))
    if len(exact[1]) - len(candidate[1]) != removed or not cdt_matches_rim(
        reduced, candidate
    ):
        return exact, None
    return exact, candidate


def cut_mesh(
    name,
    silhouette,
    asset_size,
    height,
    width,
    thickness,
    mats,
    print_back,
    *,
    exact_silhouette=None,
):
    verts, triangles = silhouette
    xmin, xmax = min(v.x for v in verts), max(v.x for v in verts)
    zmin, zmax = min(v.y for v in verts), max(v.y for v in verts)
    sx, sz = xmax - xmin, zmax - zmin
    width = width or height * (asset_size[0] / asset_size[1]) * sx / sz
    positions = [
        ((v.x - xmin) / sx * width - width / 2, (v.y - zmin) / sz * height)
        for v in verts
    ]
    front = remove_straight_subdivisions(verts, coalesce_caps(triangles))
    mesh = extrude_card(name, verts, positions, front, thickness, mats, print_back)
    if (front == triangles and exact_silhouette is None) or valid_cap_tessellation(
        mesh, len(front)
    ):
        return mesh
    if front != triangles:
        # A valid concave boundary can still produce a sliver/inverted triangle
        # in Blender's float tessellation. Keep the CDT on this cutout instead.
        bpy.data.meshes.remove(mesh)
        mesh = extrude_card(
            name, verts, positions, triangles, thickness, mats, print_back
        )
        if exact_silhouette is None or valid_cap_tessellation(mesh, len(triangles)):
            return mesh
    bpy.data.meshes.remove(mesh)
    return cut_mesh(
        name, exact_silhouette, asset_size, height, width, thickness, mats, print_back
    )


def valid_cap_tessellation(mesh, cap_count):
    mesh.calc_loop_triangles()
    coords = [(v.co.x, v.co.z) for v in mesh.vertices]
    for tri in mesh.loop_triangles:
        if tri.polygon_index >= 2 * cap_count:
            continue
        (ax, az), (bx, bz), (cx, cz) = (coords[i] for i in tri.vertices)
        signed = (bx - ax) * (cz - az) - (bz - az) * (cx - ax)
        if (signed if tri.polygon_index < cap_count else -signed) <= 0:
            return False
    return True


def extrude_card(name, verts, positions, front, thickness, mats, print_back):
    # CDT can leave unused vertices, as can removing a straight subdivision.
    # Keep the original positions and UV of every surviving point.
    used = sorted({i for face in front for i in face})
    remap = {old: new for new, old in enumerate(used)}
    verts = [verts[i] for i in used]
    positions = [positions[i] for i in used]
    front = [tuple(remap[i] for i in face) for face in front]
    n = len(verts)
    vertices = [
        (x, depth, z) for depth in (-thickness / 2, thickness / 2) for x, z in positions
    ]
    back = [tuple(i + n for i in reversed(face)) for face in front]
    border = set()
    for face in front:
        for edge in face_edges(face):
            a, b = edge
            if (b, a) in border:
                border.remove((b, a))
            else:
                border.add(edge)
    # Split only the existing extrusion wall: two thin liner plies wrap the
    # same silhouette (including holes) around a darker fibrous core.
    border = sorted(border)
    rim = sorted({i for edge in border for i in edge})
    rings = [{i: i for i in rim}]
    for fraction in (-0.32, 0.32):
        rings.append({i: len(vertices) + j for j, i in enumerate(rim)})
        vertices.extend(
            (positions[i][0], fraction * thickness, positions[i][1]) for i in rim
        )
    rings.append({i: i + n for i in rim})
    side = [
        (outer[b], outer[a], inner[a], inner[b])
        for outer, inner in zip(rings, rings[1:])
        for a, b in border
    ]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], front + back + side)
    mesh.update()
    for mat in mats:
        mesh.materials.append(mat)
    uv = mesh.uv_layers.new(name="Print coordinates")
    for poly in mesh.polygons:
        if poly.index < 2 * len(front):
            poly.material_index = 0 if poly.index < len(front) or print_back else 1
            for li in poly.loop_indices:
                uv.data[li].uv = verts[mesh.loops[li].vertex_index % n]
        else:
            band = (poly.index - 2 * len(front)) // len(border)
            poly.material_index = 2 if band == 1 else 3
    return mesh


def primitive(spec, mat, ink, edge):
    x, y, z = spec["dimensions"]
    if spec["kind"] == "box":
        bpy.ops.mesh.primitive_cube_add(size=1)
    else:
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.5, depth=1)
    obj = bpy.context.object
    mesh = obj.data
    for vertex in mesh.vertices:
        u, v, w = vertex.co
        vertex.co = (u * x, v * y, (w + 0.5) * z)
    mesh.update()
    mesh.materials.append(mat)
    mesh.materials.append(edge)
    if ink:
        mesh.materials.append(ink)
    uv = mesh.uv_layers.active
    for poly in mesh.polygons:
        if spec["kind"] == "box":
            top_print = z < min(x, y) * 0.15
            printed = poly.normal.z > 0.9 if top_print else poly.normal.y < -0.9
            if printed and ink:
                poly.material_index = 2
                for li in poly.loop_indices:
                    p = mesh.vertices[mesh.loops[li].vertex_index].co
                    uv.data[li].uv = (
                        p.x / x + 0.5,
                        p.y / y + 0.5 if top_print else p.z / z,
                    )
            elif top_print and abs(poly.normal.z) < 0.1:
                poly.material_index = 1
        elif abs(poly.normal.z) > 0.9:
            poly.material_index = 1
        elif ink:
            poly.material_index = 2
            values = []
            for li in poly.loop_indices:
                p = mesh.vertices[mesh.loops[li].vertex_index].co
                values.append(
                    ((math.atan2(p.y / y, p.x / x) + math.pi) / math.tau, p.z / z)
                )
            seam = max(u for u, _ in values) - min(u for u, _ in values) > 0.5
            for li, (u, v) in zip(poly.loop_indices, values):
                uv.data[li].uv = (1 if seam and u < 0.5 else u, v)
    bevel = obj.modifiers.new("Folded paper edge", "BEVEL")
    bevel.width = min(0.025, min(x, y, z) * 0.12)
    bevel.segments = 2
    return obj


def cutout_support(obj, thickness, base):
    # Find the lowest actual die-cut point, not a bounding-box corner.
    points = [
        Vector((v.co.x, v.co.z)) for v in obj.data.vertices if v.co.y < -thickness * 0.4
    ]
    hull = [points[i] for i in convex_hull_2d(points)]

    def low_point(rotation):
        x, y, z = Euler(rotation).to_matrix()[2]
        return min(p.x * x + p.y * z for p in hull) - abs(y) * thickness / 2

    rest_height = low_point(base)
    return lambda rotation: rest_height - low_point(rotation)


def place(obj, spec, fps, frames, phase):
    pos = spec["position"]
    base = tuple(map(math.radians, spec.get("rotation", [0, 0, 0])))
    obj.location, obj.rotation_euler = pos, base
    if spec.get("keyframes"):
        for key in spec["keyframes"]:
            frame = frame_at(key["t"], fps, frames)
            obj.location = key["position"]
            obj.rotation_euler = (
                tuple(map(math.radians, key["rotation"])) if "rotation" in key else base
            )
            obj.keyframe_insert(data_path="location", frame=frame)
            obj.keyframe_insert(data_path="rotation_euler", frame=frame)
        return
    sway = math.radians(spec.get("sway", 0))
    fold = spec.get("fold")
    if not (sway or fold):
        return
    poses = {1, frames}
    if sway:
        poses.update(range(1, frames, max(1, fps // 12)))
    if fold:
        t, span = fold["t"], fold.get("seconds", 0.8)
        first, end = frame_at(t, fps, frames), frame_at(t + span, fps, frames)
        poses.update(range(first, end + 1))
    else:
        first = end = 1
    support = (
        cutout_support(obj, spec.get("thickness", 0.03), base)
        if spec["kind"] == "cutout"
        else None
    )
    for frame in sorted(poses):
        bend = sway * math.sin((frame - 1) / fps * 2.6 + phase)
        if fold and frame < end:
            u = min(1, max(0, (frame - first) / max(1, end - first)))
            # Lie still until the cue, then rise, overshoot and settle into sway.
            blend = u * u * (3 - 2 * u)
            bend = bend * blend + (
                math.radians(fold.get("angle", 82))
                * math.exp(-5.8 * u)
                * math.cos(8.5 * u)
                * (1 - blend)
            )
        rotation = (base[0] + bend, base[1], base[2])
        obj.rotation_euler = rotation
        if support is not None:
            obj.location = (*pos[:2], pos[2] + support(rotation))
            obj.keyframe_insert(data_path="location", frame=frame)
        obj.keyframe_insert(data_path="rotation_euler", frame=frame)


DEFAULT_DUST = {"kind": "dust", "space": "camera", "count": 24}
CAMERA_BOUNDS = ((-0.55, -0.52, 0.72), (0.55, 0.52, 1.12))


def shot_basis(scene, lens, focal, frame):
    scene.frame_set(frame)
    matrix = lens.matrix_world
    distance = (matrix.translation - focal.matrix_world.translation).length
    if distance < 1e-4:
        return None  # Authored camera and target may cross between valid keys.
    corners = lens.data.view_frame(scene=scene)
    directions = [(p.x / -p.z, p.y / -p.z) for p in corners]
    xs, ys = zip(*directions)
    rotation = matrix.to_quaternion()
    return (
        matrix.translation,
        distance,
        rotation @ Vector((1, 0, 0)),
        rotation @ Vector((0, 1, 0)),
        rotation @ Vector((0, 0, -1)),
        max(xs) - min(xs),
        max(ys) - min(ys),
    )


def loose_paper(scene, group, rng, fps, frames, lens, focal, rig_scale):
    kind = group["kind"]
    count = group.get("count", 20)
    if not count:
        return
    camera_space = group.get("space") == "camera"
    first = frame_at(group.get("start", 0), fps, frames)
    last = frame_at(group.get("end", frames / fps), fps, frames)
    lo, hi = (
        group.get("bounds_min", CAMERA_BOUNDS[0]),
        group.get("bounds_max", CAMERA_BOUNDS[1]),
    )
    stride = max(1, fps // 4)
    poses = sorted(set(range(first, last + 1, stride)) | {last})
    bases = []
    if camera_space:
        # Emission samples the actual camera path, but flecks live in world
        # space afterwards. A dolly shows parallax rather than a HUD overlay.
        segments = min(11, last - first, count - 1)
        anchors = (
            [first + round((last - first) * i / segments) for i in range(segments + 1)]
            if segments
            else [(first + last) // 2]
        )
        bases = [
            basis
            for frame in anchors
            if (basis := shot_basis(scene, lens, focal, frame))
        ]
        if not bases:
            return
    base = group.get(
        "color", {"petal": "#d9a068", "dust": "#efcba4", "snow": "#f8eee3"}[kind]
    )
    mat = paper(f"{kind} paper flecks", base, fiber=0)
    mesh = bpy.data.meshes.new(f"{kind} fleck")
    mesh.from_pydata(
        [
            (-0.57, 0, 0),
            (0, -0.31, 0.08),
            (0.65, 0.03, 0),
            (0, 0.42, -0.1),
            (0, 0, 0.17),
        ],
        [],
        [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
    )
    mesh.materials.append(mat)
    for index in range(count):
        obj = bpy.data.objects.new(f"{kind} {index + 1}", mesh)
        scene.collection.objects.link(obj)
        if camera_space and kind == "dust":
            # Motes should not introduce pinprick shadows or bounce noise.
            obj.visible_shadow = False
            obj.visible_diffuse = False
            obj.visible_glossy = False
        origin = [rng.uniform(a, b) for a, b in zip(lo, hi)]
        phase, spin = rng.uniform(0, math.tau), rng.uniform(-1.2, 1.2)
        size = group.get(
            "size", (0.0018 if kind == "dust" else 0.006) if camera_space else 0.025
        ) * rng.uniform(0.5, 1.5)
        speed = group.get("speed", 0.028 if camera_space else 0.25) * rng.uniform(
            0.6, 1.4
        )
        drift = None
        if bases:
            eye, distance, right, up, forward, width, height = bases[index % len(bases)]
            x, y, depth = origin
            depth *= distance
            origin = eye + depth * (forward + x * width * right + y * height * up)
            span = min(width, height) * depth
            size *= span
            # Keep the finite-sized fleck clear of the stage even while spinning.
            floor = max(0.012 * rig_scale, size)
            origin.z = max(floor, origin.z)
            drift = (right, up, span, floor)
        obj.scale = (size, size, size)
        if first > 1 or last < frames:
            # Ramp inside the shot and vanish continuously between adjacent
            # frames at its boundaries; no hide_render switches mid-shutter.
            fade = min(max(0, round(0.2 * fps) - 1), (last - first) // 3)
            sizes = {first: 1.0, last: 1.0}
            if first > 1:
                sizes[first - 1] = 0
                if fade:
                    sizes[first], sizes[first + fade] = 1 / (fade + 1), 1
            if last < frames:
                sizes[last + 1] = 0
                if fade:
                    sizes[last], sizes[last - fade] = 1 / (fade + 1), 1
            for frame, weight in sorted(sizes.items()):
                obj.scale = (size * weight,) * 3
                obj.keyframe_insert(data_path="scale", frame=frame)
        for frame in poses:
            t = (frame - first) / fps
            if drift is not None:
                right, up, span, floor = drift
                # Bounded draft for all clip durations; independent phases
                # prevent a visible reset or a single uniform flock.
                travel = speed * 3 * math.tanh(t / 3)
                dx = travel + 0.022 * (math.sin(phase + 1.6 * t) - math.sin(phase))
                dy = (0.26 if kind == "dust" else -0.55) * travel
                dy += 0.012 * (math.cos(phase + 1.15 * t) - math.cos(phase))
                loc = origin + span * (right * dx + up * dy)
                loc.z = max(floor, loc.z)
                obj.location = loc
            else:
                x = (
                    origin[0]
                    + speed * t
                    + 0.12 * (math.sin(phase + 2 * t) - math.sin(phase))
                )
                y = origin[1] + 0.16 * math.sin(phase + 1.6 * t)
                z = (
                    origin[2]
                    + (0.035 if kind == "dust" else -0.40 * speed) * t
                    + 0.07 * math.cos(phase + 3 * t)
                )
                obj.location = (x, y, max(0.012, z))
            obj.rotation_euler = (
                phase + spin * t,
                0.65 * math.sin(phase + 2 * t),
                phase * 0.71 + 1.2 * t,
            )
            obj.keyframe_insert(data_path="location", frame=frame)
            obj.keyframe_insert(data_path="rotation_euler", frame=frame)


CLASSIC_RIG = (
    ("Raking key", -4.8, 3.6, 5.0, 2.3, 990, "#fff2e0"),
    ("Soft fill", 3.7, 3.8, 4.1, 5.5, 175, "#e0ebff"),
    ("Edge rim", 1.3, -4.0, 4.6, 3.5, 410, "#ffe8cf"),
)
TABLETOP_RIG = (
    ("Raking key", -7.0, 3.2, 3.2, 1.45, 2200, "#ffecd4"),
    ("Soft fill", 4.0, 4.0, 6.5, 6.8, 240, "#dbeaff"),
    ("Edge rim", 1.6, -5.5, 5.8, 5.2, 215, "#edf3ff"),
)


def stock_lighting(camera, rig_scale, settings, horizontal):
    """Return a fixed opening-pose rig and its default world strength.

    One manifest is one lighting setup: use distinct manifests (or explicit
    lights) for cuts between stages. A camera move does not drag the lights.
    """
    first = camera["keyframes"][0]
    target = Vector(first["target"])
    up = Vector((0, 0, 1))
    offset = Vector(first["position"]) - target
    front = Vector((offset.x, offset.y, 0))
    elevation = math.degrees(math.atan2(offset.z, front.length))
    u = min(1, max(0, (elevation - 28) / 22))
    rig = settings.get("rig", "auto")
    blend = {"auto": u * u * (3 - 2 * u), "classic": 0, "tabletop": 1}[rig]

    def between(a, b):
        return a + (b - a) * blend

    # At the pole there is no useful horizontal viewing direction.
    minimum = between(1e-4, offset.length * 0.01)
    front = front.normalized() if front.length > minimum else Vector((0, -1, 0))
    right = up.cross(front)

    # Match the camera's horizontal/vertical sensor fit. A wider shot needs a
    # wider light placement for coverage; scale watts by distance squared to
    # keep irradiance and source angle comparable. Cap the range for extremes.
    focal_mm = shot_lens(camera, first)
    span = offset.length * (36 if horizontal else 24) / focal_mm
    tabletop_scale = min(12 * rig_scale, max(0.75 * rig_scale, span / 6))
    scale = between(rig_scale, tabletop_scale)
    # Aim the overhead variant toward the work surface, not a tall foreground prop.
    target.z = between(target.z, 0)
    lights = []
    for role, classic, tabletop in zip(LIGHT_MULTIPLIERS, CLASSIC_RIG, TABLETOP_RIG):
        name, x, y, z, size, power, color = classic
        _, tx, ty, tz, ts, tp, tc = tabletop
        size_factor = settings.get("key_size", 1) if role == "key" else 1
        direction = (
            right * between(x, tx) + front * between(y, ty) + up * between(z, tz)
        )
        lights.append(
            dict(
                name=name,
                target=target,
                size=between(size, ts) * scale * size_factor,
                power=between(power, tp) * scale**2 * settings.get(role, 1),
                color=tuple(between(a, b) for a, b in zip(rgb(color), rgb(tc))),
                position=target + scale * direction,
            )
        )
    return lights, between(0.17, 0.085)


def optical_finish(scene, strength, dispersion=0):
    """Optional scene-linear optics; keep the regular PNG/MP4 path."""
    scene.render.use_compositing = False
    if not (strength or dispersion):
        return

    group = None
    try:
        if bpy.app.version >= (5, 0, 0):
            group = tree = bpy.data.node_groups.new(
                "Paperclip finish", "CompositorNodeTree"
            )
            tree.interface.new_socket(
                "Image", in_out="OUTPUT", socket_type="NodeSocketColor"
            )
            output = tree.nodes.new("NodeGroupOutput")
        else:
            scene.use_nodes = True
            tree = scene.node_tree
            tree.nodes.clear()
            output = tree.nodes.new("CompositorNodeComposite")

        source = tree.nodes.new("CompositorNodeRLayers")
        source.scene = scene
        pipeline = [source]
        if strength:
            glare = tree.nodes.new("CompositorNodeGlare")
            glare.label = "Subtle highlight bloom"
            menu = glare.inputs.get("Type")
            if menu is not None:
                try:
                    menu.default_value = "Bloom"
                except TypeError:
                    menu.default_value = "BLOOM"
            else:
                glare.glare_type = "BLOOM"
            glare.inputs["Threshold"].default_value = 1.0
            glare.inputs["Strength"].default_value = strength
            glare.inputs["Size"].default_value = 0.25
            pipeline.append(glare)
        if dispersion:
            lens = tree.nodes.new("CompositorNodeLensdist")
            lens.label = "Very slight edge dispersion"
            lens.inputs["Distortion"].default_value = 0
            lens.inputs["Dispersion"].default_value = dispersion
            lens.inputs["Fit"].default_value = True
            pipeline.append(lens)
        pipeline.append(output)
        for index, node in enumerate(pipeline):
            node.location = (index * 280, 0)
        for before, after in zip(pipeline, pipeline[1:]):
            tree.links.new(before.outputs["Image"], after.inputs["Image"])
        if group is not None:
            scene.compositing_node_group = group
        scene.render.use_compositing = True
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        if group is not None:
            bpy.data.node_groups.remove(group)
        print(f"Paperclip: skipping optional optical finish ({exc})", file=sys.stderr)


def assemble(job):
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    render, look = job["render"], job.get("look", {})
    settings = job["camera"]
    agx, stop, glow = shot_finish(render, look, settings)
    unit_scale = job.get("unit_scale", 0.05)
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = unit_scale
    scene.unit_settings.length_unit = "CENTIMETERS"
    rig_scale = 0.05 / unit_scale
    fps, frames = render["fps"], job["frames"]
    seed = job.get("seed", 23)
    rng = random.Random(seed)
    if render["engine"] == "cycles":
        scene.render.engine = "CYCLES"
    else:
        scene.render.engine = (
            "BLENDER_EEVEE" if bpy.app.version >= (5, 0, 0) else "BLENDER_EEVEE_NEXT"
        )
    shutter = shot_shutter(render)
    scene.render.use_motion_blur = bool(shutter and frames > 1)
    scene.render.motion_blur_shutter = shutter
    scene.render.motion_blur_position = "CENTER"
    if render["engine"] == "cycles":
        scene.cycles.samples = render["samples"]
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = render.get("noise_threshold", 0.005)
        scene.cycles.adaptive_min_samples = min(32, render["samples"])
        scene.cycles.max_bounces = 24
        scene.cycles.diffuse_bounces = 12
        scene.cycles.glossy_bounces = 12
        scene.cycles.transmission_bounces = 16
        scene.cycles.transparent_max_bounces = 24
        scene.cycles.volume_bounces = 8
        scene.cycles.sample_clamp_indirect = render.get("indirect_clamp", 8)
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        scene.cycles.denoising_prefilter = "ACCURATE"
        if hasattr(scene.cycles, "denoising_quality"):
            scene.cycles.denoising_quality = "HIGH"
        scene.cycles.use_light_tree = True
        scene.cycles.light_sampling_threshold = 0
        scene.cycles.seed = seed
        scene.cycles.use_animated_seed = False
        if job.get("device"):
            preferences = bpy.context.preferences.addons["cycles"].preferences
            preferences.compute_device_type = job["device"]
            preferences.refresh_devices()
            devices = [d for d in preferences.devices if d.type == job["device"]]
            if not devices:
                raise RuntimeError(
                    f"No {job['device']} Cycles device found; retry without --device"
                )
            for device in preferences.devices:
                device.use = device in devices
            scene.cycles.device = "GPU"
    else:
        scene.eevee.taa_render_samples = render["samples"]
    if job.get("threads"):
        scene.render.threads_mode = "FIXED"
        scene.render.threads = job["threads"]
    scene.render.fps = fps
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.resolution_x, scene.render.resolution_y = (
        render["width"],
        render["height"],
    )
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8" if job["mode"] == "preview" else "16"
    scene.render.use_persistent_data = True
    scene.render.filepath = "//frames/frame_"
    scene.view_settings.view_transform = "AgX"
    agx_look = AGX_LOOKS[agx]
    try:
        scene.view_settings.look = agx_look
    except TypeError as exc:
        print(f"Paperclip: AgX look {agx_look!r} unavailable ({exc})", file=sys.stderr)
    scene.view_settings.exposure = look.get("exposure", 0)
    optical_finish(scene, glow, render.get("lens_dispersion", 0))

    horizontal = render["width"] >= render["height"]
    if "lights" in job:
        lights = [dict(s, color=rgb(s.get("color", "#ffffff"))) for s in job["lights"]]
        world_strength = 0.17
    else:
        lights, world_strength = stock_lighting(
            job["camera"], rig_scale, look.get("lighting", {}), horizontal
        )
    scene.world = bpy.data.worlds.new("Ambient bounce")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (*rgb(look.get("world", "#b3c8de")), 1)
    bg.inputs["Strength"].default_value = look.get("world_strength", world_strength)
    ground = look.get("ground", "#b9a082")
    ground_size = look.get("ground_size", 200 * rig_scale)
    fiber = look.get("fiber_strength", 1)
    contact = look.get("contact", {})
    strength = contact.get("strength", 0) if render["engine"] == "cycles" else 0
    distance = contact.get("distance_m", CONTACT_DISTANCE_M) / unit_scale
    receivers = set(contact["receivers"]) if "receivers" in contact else None
    bpy.ops.mesh.primitive_plane_add(size=ground_size)
    bpy.context.object.name = "Paper stage"
    stage = paper(
        "Stage paper",
        ground,
        unit_scale=unit_scale,
        fiber=fiber,
        board=look.get("board_finish", 0.30),
    )
    if strength and receivers is None:
        add_paper_contact(stage, strength, distance)
    bpy.context.object.data.materials.append(stage)

    for i, spec in enumerate(lights, 1):
        light = bpy.data.lights.new(spec.get("name", f"Area {i}"), "AREA")
        light.energy, light.size, light.color = (
            spec["power"],
            spec["size"],
            spec["color"],
        )
        obj = bpy.data.objects.new(light.name, light)
        scene.collection.objects.link(obj)
        obj.location = spec["position"]
        aim(obj, spec["target"])

    if look.get("haze", 0):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 5 * rig_scale))
        obj = bpy.context.object
        obj.name = "Scattering volume"
        size = min(ground_size, 55 * rig_scale)
        obj.scale = (size, size, 12 * rig_scale)
        mat = bpy.data.materials.new("Atmospheric scatter")
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        nodes.remove(nodes.get("Principled BSDF"))
        vol = nodes.new("ShaderNodeVolumeScatter")
        vol.inputs["Density"].default_value = look["haze"]
        vol.inputs["Color"].default_value = (*rgb(look.get("haze_color", "#f3e9de")), 1)
        vol.inputs["Anisotropy"].default_value = look.get("haze_anisotropy", 0.2)
        mat.node_tree.links.new(
            vol.outputs[0], nodes.get("Material Output").inputs["Volume"]
        )
        obj.data.materials.append(mat)

    stage_assets = job["prepared_assets"]
    surfaces, outlines, meshes = {}, {}, {}

    def surface(
        color, texture=None, finish="face", receive=False, board=0, print_relief=0
    ):
        key = (color, texture, finish, receive, board, print_relief)
        if key not in surfaces:
            surfaces[key] = paper(
                f"{finish.title()} paper {color}",
                color,
                texture,
                finish,
                unit_scale,
                fiber,
                board,
                print_relief,
            )
            if receive:
                add_paper_contact(surfaces[key], strength, distance)
        return surfaces[key]

    for spec in job["objects"]:
        name, asset_id = spec["id"], spec.get("asset")
        asset = stage_assets.get(asset_id)
        color = spec.get("color", "#b99269")
        receive = bool(strength and (receivers is None or name in receivers))
        board = spec.get("board_finish", 0)
        relief = spec.get("print_relief", 0)
        stock = surface(color, receive=receive, board=board)
        edge_color = spec.get("edge_color", "#8e6440")
        edge = surface(edge_color, finish="core")
        ink = (
            surface(
                color, asset["png"], receive=receive, board=board, print_relief=relief
            )
            if asset
            else None
        )
        if spec["kind"] == "cutout":
            w, h, d = spec.get("width"), spec["height"], spec.get("thickness", 0.03)
            key = (
                asset_id,
                w,
                h,
                d,
                color,
                spec.get("edge_color"),
                spec.get("back"),
                receive,
                board,
                relief,
            )
            if key not in meshes:
                if asset_id not in outlines:
                    outlines[asset_id] = prepared_silhouettes(asset)
                exact, reduced = outlines[asset_id]
                meshes[key] = cut_mesh(
                    name,
                    reduced or exact,
                    asset["size"],
                    h,
                    w,
                    d,
                    (ink, stock, edge, surface(edge_color, finish="liner")),
                    spec.get("back") == "print",
                    exact_silhouette=exact if reduced is not None else None,
                )
            obj = bpy.data.objects.new(name, meshes[key])
            scene.collection.objects.link(obj)
            obj["paperclip_cut_method"] = asset.get(
                "cut_method", "raster alpha contour"
            )
        else:
            obj = primitive(spec, stock, ink, edge)
            obj.name = name
        place(obj, spec, fps, frames, rng.uniform(0, math.tau))

    camera = bpy.data.cameras.new("Diorama lens")
    camera.sensor_fit = "HORIZONTAL" if horizontal else "VERTICAL"
    guide = settings.get("composition_guide", "thirds")
    if guide != "none":
        setattr(camera, f"show_composition_{guide}", True)
    lens = bpy.data.objects.new(camera.name, camera)
    focal = bpy.data.objects.new("Aim and focus", None)
    scene.collection.objects.link(lens)
    scene.collection.objects.link(focal)
    scene.camera = lens
    tracking = lens.constraints.new("TRACK_TO")
    tracking.target, tracking.track_axis, tracking.up_axis = (
        focal,
        "TRACK_NEGATIVE_Z",
        "UP_Y",
    )
    if stop:
        camera.dof.use_dof = True
        camera.dof.focus_object = focal
        camera.dof.aperture_fstop = stop
        camera.dof.aperture_blades = 7
    for key in settings["keyframes"]:
        frame = frame_at(key["t"], fps, frames)
        lens.location, focal.location = key["position"], key["target"]
        camera.lens = shot_lens(settings, key)
        for obj, prop in ((lens, "location"), (focal, "location"), (camera, "lens")):
            obj.keyframe_insert(data_path=prop, frame=frame)

    for index, group in enumerate(job.get("particles", [DEFAULT_DUST])):
        # Separate streams prevent unrelated props or group counts from
        # changing this group's flecks on repeated renders.
        particle_rng = random.Random(f"paperclip:{seed}:particles:{index}")
        loose_paper(scene, group, particle_rng, fps, frames, lens, focal, rig_scale)

    scene.frame_set(1 if job["mode"] != "preview" else job["preview_frames"][0])
    return scene


def build(job, output):
    scene = assemble(job)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene.blend"))
    if job["mode"] == "preview":
        for frame in job["preview_frames"]:
            scene.frame_set(frame)
            scene.render.filepath = str(output / f"preview_{frame:04}.png")
            bpy.ops.render.render(write_still=True)
    else:
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    path = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    build(json.loads(path.read_text(encoding="utf-8")), path.parent)
