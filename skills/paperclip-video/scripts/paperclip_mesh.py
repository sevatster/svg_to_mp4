"""Indexed planar cap cleanup for conforming, counterclockwise CDT triangles."""

from collections import Counter, defaultdict
from math import hypot


def face_edges(face):
    return zip(face, face[1:] + face[:1])


def coalesce_caps(triangles, max_corners=32):
    """Remove internal diagonals without changing the filled planar region.

    Join two disks only along one opposite edge with no other shared vertex.
    Their remaining boundary is then one simple loop, even for concave caps.
    A hole, point contact or multi-edge join cannot become an n-gon. Keep
    polygons small for predictable Blender tessellation of thin features.
    """
    faces = list(triangles)
    parents = list(range(len(faces)))
    owners = defaultdict(list)
    for index, face in enumerate(faces):
        for a, b in face_edges(face):
            owners[min(a, b), max(a, b)].append((index, a, b))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    # The original edge order is stable; no set iteration determines a join.
    for uses in owners.values():
        if len(uses) != 2:
            continue
        (left, a, b), (right, c, d) = uses
        left, right = root(left), root(right)
        if left == right or (a, b) != (d, c):
            continue
        p, q = faces[left], faces[right]
        if len(p) + len(q) - 2 > max_corners or set(p).intersection(q) != {a, b}:
            continue
        # Start each remaining arc just after the removed directed edge.
        i, j = p.index(b), q.index(a)
        arc_p, arc_q = p[i:] + p[:i], q[j:] + q[:j]
        faces[left] = arc_p[:-1] + arc_q[:-1]
        parents[right] = left
        faces[right] = None
    return [face for face in faces if face is not None]


def remove_straight_subdivisions(verts, faces):
    """Drop single-cap rim vertices strictly inside an unchanged straight run."""
    uses = Counter(i for face in faces for i in face)
    result = []
    for face in faces:
        kept = []
        for j, b in enumerate(face):
            if uses[b] == 1 and len(face) > 3:
                ax, ay = verts[face[j - 1]]
                bx, by = verts[b]
                cx, cy = verts[face[(j + 1) % len(face)]]
                abx, aby = bx - ax, by - ay
                bcx, bcy = cx - bx, cy - by
                # No angular or distance tolerance: retain even shallow bends.
                if abx * bcy == aby * bcx and abx * bcx + aby * bcy > 0:
                    continue
            kept.append(b)
        result.append(tuple(kept) if len(kept) >= 3 else face)
    return result


def _bounds(points):
    xs, ys = zip(*points)
    return min(xs), min(ys), max(xs), max(ys)


def _overlap(a, b):
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


class _BoxIndex:
    """Static AABB broad phase for original edges and potential new chords."""

    def __init__(self, items):
        self.box = (
            min(box[0] for key, box in items),
            min(box[1] for key, box in items),
            max(box[2] for key, box in items),
            max(box[3] for key, box in items),
        )
        self.children = ()
        self.items = items
        if len(items) > 8:
            axis = int(self.box[3] - self.box[1] > self.box[2] - self.box[0])
            ordered = sorted(items, key=lambda item: item[1][axis] + item[1][axis + 2])
            mid = len(ordered) // 2
            self.children = (_BoxIndex(ordered[:mid]), _BoxIndex(ordered[mid:]))
            self.items = ()

    def query(self, box):
        if _overlap(self.box, box):
            for key, other in self.items:
                if _overlap(box, other):
                    yield key
            for child in self.children:
                yield from child.query(box)


def simplify_cut_contours(loops, size):
    """Conservatively simplify eligible native SVG rims, in print pixel space.

    Each replacement spans exactly two original segments, so error cannot
    accumulate. Preserve corners, extrema, small rings and crowded features.
    A padded box covers the swept triangle; even a bounding-box collision is
    enough to reject a removal. No boolean operations or coordinate snapping.
    Return the input object when nothing can safely be removed.
    """
    width, height = size
    tolerance = min(0.125, min(size) / 8192)
    clearance = max(0.25, 4 * tolerance)
    points = [(x * width, y * height) for ring in loops for x, y in ring]
    edges, candidates = [], []
    offset = 0
    for ring in loops:
        n = len(ring)
        if not n:
            continue
        indices = range(offset, offset + n)

        def idx(j):
            return offset + j % n

        limits = _bounds(points[i] for i in indices)
        for j, b in enumerate(indices):
            c = idx(j + 1)
            edges.append((b, _bounds((points[b], points[c]))))
            if n < 12 or min(limits[2] - limits[0], limits[3] - limits[1]) < 8:
                continue
            bx, by = points[b]
            if bx in limits[::2] or by in limits[1::2]:
                continue
            v, a, d = idx(j - 2), idx(j - 1), idx(j + 2)
            ax, ay = points[a]
            cx, cy = points[c]
            abx, aby, bcx, bcy = bx - ax, by - ay, cx - bx, cy - by
            legs = hypot(abx, aby) * hypot(bcx, bcy)
            # Avoid softening sharp corners, even when they occupy <1 texel.
            if legs == 0 or abx * bcx + aby * bcy < 0.985 * legs:
                continue
            dx, dy = cx - ax, cy - ay
            length = hypot(dx, dy)
            if length < clearance:
                continue
            error = abs(abx * dy - aby * dx) / length
            if error > tolerance:
                continue
            # The outward neighbors can touch the swept triangle only at its
            # endpoints: their projections must lie beyond the chord ends.
            vx, vy = points[v]
            ex, ey = points[d]
            if (vx - ax) * dx + (vy - ay) * dy >= 0:
                continue
            if (ex - cx) * dx + (ey - cy) * dy <= 0:
                continue
            x0, y0, x1, y1 = _bounds((points[a], points[b], points[c]))
            box = (x0 - clearance, y0 - clearance, x1 + clearance, y1 + clearance)
            candidates.append(
                (b, box, (v, a, b, c), d, _bounds((points[a], points[c])))
            )
        offset += n

    if not candidates:
        return loops
    original = _BoxIndex(edges)
    chords = _BoxIndex([(b, chord) for b, box, local, d, chord in candidates])
    removed, locked = set(), set()
    for b, box, local, d, _ in candidates:
        # Keep both endpoints and their outward neighbors fixed. That also
        # forbids adjacent removals and makes the bound bidirectional.
        if b in locked or any(i in removed for i in (*local, d)):
            continue
        if any(i not in local for i in original.query(box)):
            continue
        if any(i in removed for i in chords.query(box)):
            continue
        removed.add(b)
        locked.update((*local, d))
    if not removed:
        return loops
    result, offset = [], 0
    for ring in loops:
        result.append([p for j, p in enumerate(ring, offset) if j not in removed])
        offset += len(ring)
    return result
