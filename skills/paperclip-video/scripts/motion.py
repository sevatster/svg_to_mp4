"""Pure-Python helpers for baking editable Paperclip transform keyframes."""

from math import cos, radians, sin


def pinned_pose(anchor, pivot, rotation):
    """Find the object origin that keeps a local pivot at a world-space anchor.

    Inputs are (x, y, z) triples: positions in stage units and rotation in
    Blender XYZ Euler degrees. ``pivot`` is measured from the mesh's rest
    origin (bottom center for cutouts), not its SVG canvas. Return
    ``(position, rotation)`` for an ordinary manifest transform keyframe.
    Re-evaluate at evenly spaced frames for continuous hinges; sparse
    interpolation of separate rotation and location curves can drift.
    """
    rotation = tuple(rotation)
    x, y, z = pivot
    a, b, c = map(radians, rotation)
    y, z = cos(a) * y - sin(a) * z, sin(a) * y + cos(a) * z
    x, z = cos(b) * x + sin(b) * z, -sin(b) * x + cos(b) * z
    x, y = cos(c) * x - sin(c) * y, sin(c) * x + cos(c) * y
    return tuple(p - d for p, d in zip(anchor, (x, y, z))), rotation
