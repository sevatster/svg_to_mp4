"""Turn filled SVG paths into mesh-ready outlines before rasterization can quantize edges."""

from io import StringIO
import math
import xml.etree.ElementTree as ET

import pathops
from svgelements import (
    Arc,
    Close,
    CubicBezier,
    Line,
    Move,
    Path,
    QuadraticBezier,
    Shape,
    SVG,
)

MAX_POINTS = 12000


def coords(point):
    p = float(point.x), float(point.y)
    if any(not math.isfinite(v) or abs(v) > 1e7 for v in p):
        raise ValueError("SVG cut has invalid or out-of-range coordinates")
    return p


def skia_shape(element):
    out = pathops.Path()
    if element.values.get("fill-rule") == "evenodd":
        out.fillType = pathops.FillType.EVEN_ODD
    source = abs(Path(element))
    if len(source) > MAX_POINTS:
        raise ValueError("SVG cut is too complex; simplify the die line")
    live = False
    for segment in source:
        if isinstance(segment, Move):
            if live:
                out.close()
            out.moveTo(*coords(segment.end))
            live = True
        elif isinstance(segment, Close):
            if live:
                out.close()
                live = False
        else:
            if not live:
                out.moveTo(*coords(segment.start))
                live = True
            if isinstance(segment, Arc):
                # Short cubic spans keep even large, rotated ellipses within the mesh tolerance.
                count = max(1, math.ceil(abs(segment.sweep) / (math.pi / 8)))
                for cubic in segment.as_cubic_curves(count):
                    out.cubicTo(
                        *coords(cubic.control1),
                        *coords(cubic.control2),
                        *coords(cubic.end),
                    )
            elif isinstance(segment, CubicBezier):
                out.cubicTo(
                    *coords(segment.control1),
                    *coords(segment.control2),
                    *coords(segment.end),
                )
            elif isinstance(segment, QuadraticBezier):
                out.quadTo(*coords(segment.control), *coords(segment.end))
            elif isinstance(segment, Line):
                out.lineTo(*coords(segment.end))
            else:
                raise ValueError("Unsupported SVG curve segment")
    if live:
        out.close()
    return pathops.simplify(out, keep_starting_points=False) if len(out) else out


def shapes(root, size, strict):
    if strict and any(
        e.tag.split("}")[-1]
        not in {
            "svg",
            "g",
            "path",
            "rect",
            "circle",
            "ellipse",
            "polygon",
            "polyline",
            "title",
            "desc",
        }
        or {"clip-path", "mask", "filter"}.intersection(e.attrib)
        for e in root.iter()
    ):
        raise ValueError(
            "cut_svg must use plain filled paths/shapes without masks or clipping effects"
        )
    svg = SVG.parse(
        StringIO(ET.tostring(root, encoding="unicode")), width=size[0], height=size[1]
    )
    result = []
    for el in svg.elements():
        if not isinstance(el, Shape) or el.values.get("visibility") in (
            "hidden",
            "collapse",
        ):
            continue
        fill = el.fill
        stroke = el.stroke
        if (
            strict
            and stroke is not None
            and stroke.value is not None
            and stroke.alpha
            and el.stroke_width
        ):
            raise ValueError("Convert strokes to filled paths in cut_svg")
        if (fill is None or fill.value is None or not fill.alpha) and not str(
            el.values.get("fill", "")
        ).startswith("url("):
            continue
        try:
            if (
                float(el.values.get("opacity", 1)) <= 0
                or float(el.values.get("fill-opacity", 1)) <= 0
            ):
                continue
        except ValueError:
            if strict:
                raise ValueError("cut_svg opacity must be a number") from None
        candidate = skia_shape(el)
        if len(candidate):
            result.append(candidate)
        if len(result) > 256:
            raise ValueError(
                "Too many SVG shapes for automatic die-line construction; supply cut_svg"
            )
    return result


def flat_enough(points, tolerance):
    (ax, ay), (bx, by) = points[0], points[-1]
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    for x, y in points[1:-1]:
        u = min(1, max(0, ((x - ax) * dx + (y - ay) * dy) / denom)) if denom else 0
        if (x - ax - u * dx) ** 2 + (y - ay - u * dy) ** 2 > tolerance**2:
            return False
    return True


def flatten_curve(points, tolerance, depth=0):
    if flat_enough(points, tolerance):
        yield points[-1]
        return
    if depth >= 16:
        raise ValueError("SVG curve exceeds mesh tessellation limits")
    left, right = [points[0]], [points[-1]]
    level = points
    while len(level) > 1:
        level = tuple(
            ((a + c) / 2, (b + d) / 2) for (a, b), (c, d) in zip(level, level[1:])
        )
        left.append(level[0])
        right.append(level[-1])
    yield from flatten_curve(tuple(left), tolerance, depth + 1)
    yield from flatten_curve(tuple(reversed(right)), tolerance, depth + 1)


def polygons(paths, size):
    if not paths:
        return []
    total = paths[0]
    for path in paths[1:]:
        total = pathops.op(
            total, path, pathops.PathOp.UNION, keep_starting_points=False
        )
    w, h = size
    viewport = pathops.Path()
    viewport.moveTo(0, 0)
    viewport.lineTo(w, 0)
    viewport.lineTo(w, h)
    viewport.lineTo(0, h)
    viewport.close()
    total = pathops.op(
        total, viewport, pathops.PathOp.INTERSECTION, keep_starting_points=False
    )
    total.convertConicsToQuads()
    tolerance = max(size) / 32768
    rings, loop, count = [], [], 0
    for verb, points in total:
        if verb == pathops.PathVerb.MOVE:
            loop = [points[0]]
        elif verb in (pathops.PathVerb.QUAD, pathops.PathVerb.CUBIC):
            loop.extend(flatten_curve((loop[-1], *points), tolerance))
        elif verb == pathops.PathVerb.LINE:
            loop.append(points[0])
        elif verb == pathops.PathVerb.CLOSE:
            loop = [p for i, p in enumerate(loop) if p != loop[i - 1]]
            if len(loop) >= 3:
                rings.append(loop)
                count += len(loop)
            loop = []
        if count + len(loop) > MAX_POINTS:
            raise ValueError(
                "SVG vector outline exceeds 12,000 mesh points; simplify the cut path"
            )
    return rings


def outlines(root, size, strict=False):
    candidates = shapes(root, size, strict)
    if candidates:
        yield polygons(candidates, size)
    if not strict and len(candidates) > 1:
        # Clipped ink/strokes may not contribute to the die line. Try dominant filled silhouettes too.
        for item in sorted(candidates, key=lambda p: abs(p.area), reverse=True)[:4]:
            yield polygons([item], size)


def path_data(loops):
    return " ".join(
        "M" + "L".join(f"{x:.7f},{y:.7f}" for x, y in loop) + "Z" for loop in loops
    )
