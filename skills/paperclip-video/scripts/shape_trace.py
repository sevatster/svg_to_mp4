#!/usr/bin/env python3
"""
shape_trace.py - Rebuild an image from rectangles, triangles and circles
(only slightly rotated) and export every primitive as a separate SVG object.

Pipeline
  1. Target is lightly simplified (edge-preserving) and converted to CIELAB.
     An edge-weight map makes outlines matter more than flat areas.
  2. Greedy phase: repeatedly find the shape that reduces the error most.
       - seeds are taken where the error is highest
       - candidates come from flood-filled colour regions (fitted rect /
         triangles / circles) and from random shapes
       - best candidates are hill-climbed with an adaptive step
  3. Refinement passes: every shape is re-optimised in place given what is
     painted below it and which of its pixels are still visible; useless
     shapes are deleted.  Run periodically and at the end.
  4. Export SVG (one element per shape, back-to-front) + PNG preview.

Requirements: pip install numpy opencv-python
"""

import argparse
import copy
import math
import os
import sys
import time

import numpy as np
import cv2

SHIFT = 4
ONE = 1 << SHIFT
_CA = np.linspace(0, 2 * np.pi, 48, endpoint=False)
_CCOS, _CSIN = np.cos(_CA), np.sin(_CA)


def rot_pts(lx, ly, cx, cy, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.stack([cx + lx * c - ly * s, cy + lx * s + ly * c], 1).astype(np.float32)


def fixed(pts, ox=0, oy=0):
    return np.round((pts - (ox, oy)) * ONE).astype(np.int32)


# ============================================================================
# Primitives
# ============================================================================
class Shape:
    kind = "shape"
    max_rot = 8.0          # degrees, set from CLI
    min_side = 1.5

    def __init__(self, W, H):
        self.W, self.H = W, H

    def clone(self):
        return copy.copy(self)

    def size(self):
        return math.sqrt(max(1.0, cv2.contourArea(self.points())))


class BoxShape(Shape):
    """Shape defined by a (slightly rotated) box: centre, w, h, angle."""
    n_moves = 8

    def __init__(self, W, H, cx, cy, w, h, a=0.0):
        super().__init__(W, H)
        self.cx, self.cy, self.w, self.h, self.a = float(cx), float(cy), float(w), float(h), float(a)

    def angle(self):
        return self.a

    def fix(self):
        L = 1.5 * max(self.W, self.H)
        self.w = min(max(self.w, self.min_side), L)
        self.h = min(max(self.h, self.min_side), L)
        self.cx = min(max(self.cx, 0.0), float(self.W))
        self.cy = min(max(self.cy, 0.0), float(self.H))
        self.a = min(max(self.a, -self.max_rot), self.max_rot)
        return self

    def _edge(self, axis, sign, d):
        """Move one edge outward by d (local frame), keeping the opposite edge."""
        t = math.radians(self.angle())
        if axis == 0:
            ux, uy = math.cos(t), math.sin(t)
            self.w += d
        else:
            ux, uy = -math.sin(t), math.cos(t)
            self.h += d
        self.cx += sign * ux * d / 2
        self.cy += sign * uy * d / 2

    def _extra(self, rng, k, d):
        pass

    def mutate(self, rng, step):
        m = self.clone()
        k = int(rng.integers(self.n_moves))
        d = float(rng.normal()) * step
        if k < 4:
            m._edge(k // 2, 1 if k % 2 else -1, d)
        elif k == 4:
            m.cx += d
        elif k == 5:
            m.cy += d
        elif k == 6:
            f = max(0.3, 1 + d / max(m.w, m.h))
            m.w *= f
            m.h *= f
        elif k == 7:
            if self.max_rot > 0:
                m.a += math.degrees(d / max(m.w, m.h))
        else:
            m._extra(rng, k, d)
        return m.fix()

    @classmethod
    def _rand_box(cls, rng, s):
        w = s * math.exp(rng.normal(0, 0.6))
        h = s * math.exp(rng.normal(0, 0.6))
        a = float(np.clip(rng.normal(0, cls.max_rot / 3), -cls.max_rot, cls.max_rot)) \
            if cls.max_rot > 0 else 0.0
        return w, h, a


class Rect(BoxShape):
    kind = "rect"

    @classmethod
    def random(cls, rng, cx, cy, s, W, H):
        w, h, a = cls._rand_box(rng, s)
        return cls(W, H, cx, cy, w, h, a).fix()

    def points(self):
        hw, hh = self.w / 2, self.h / 2
        return rot_pts(np.array([-hw, hw, hw, -hw]), np.array([-hh, -hh, hh, hh]),
                       self.cx, self.cy, self.a)

    def svg(self, s, attrs):
        x, y = (self.cx - self.w / 2) * s, (self.cy - self.h / 2) * s
        tr = (f' transform="rotate({self.a:.2f} {self.cx*s:.1f} {self.cy*s:.1f})"'
              if abs(self.a) > 0.05 else "")
        return (f'<rect {attrs} x="{x:.1f}" y="{y:.1f}" width="{self.w*s:.1f}" '
                f'height="{self.h*s:.1f}"{tr}/>')


class Triangle(BoxShape):
    """Triangle in a box: base on one side, apex on the opposite side at
    position t (0 = right-angled left, 0.5 = isosceles, 1 = right-angled right).
    o = orientation (0 up, 1 right, 2 down, 3 left) + small tilt a."""
    kind = "triangle"
    n_moves = 10

    def __init__(self, W, H, cx, cy, w, h, a=0.0, t=0.5, o=0):
        super().__init__(W, H, cx, cy, w, h, a)
        self.t, self.o = float(t), int(o)

    def angle(self):
        return self.a + 90.0 * self.o

    def _extra(self, rng, k, d):
        if k == 8:
            self.t = min(max(self.t + d / max(self.w, 1.0), 0.0), 1.0)
        elif rng.random() < 0.5:
            self.t = float(rng.choice([0.0, 0.5, 1.0]))
        else:
            self.o = int(rng.integers(4))

    @classmethod
    def random(cls, rng, cx, cy, s, W, H):
        w, h, a = cls._rand_box(rng, s * 1.3)
        t = float(rng.choice([0.0, 0.5, 1.0, rng.uniform()]))
        return cls(W, H, cx, cy, w, h, a, t, int(rng.integers(4))).fix()

    def points(self):
        hw, hh = self.w / 2, self.h / 2
        lx = np.array([-hw + self.t * self.w, hw, -hw])
        ly = np.array([-hh, hh, hh])
        return rot_pts(lx, ly, self.cx, self.cy, self.angle())

    def svg(self, s, attrs):
        pts = " ".join(f"{x*s:.1f},{y*s:.1f}" for x, y in self.points())
        return f'<polygon {attrs} points="{pts}"/>'


class Circle(Shape):
    kind = "circle"

    def __init__(self, W, H, cx, cy, r):
        super().__init__(W, H)
        self.cx, self.cy, self.r = float(cx), float(cy), float(r)

    def fix(self):
        self.r = min(max(self.r, 1.0), float(max(self.W, self.H)))
        self.cx = min(max(self.cx, 0.0), float(self.W))
        self.cy = min(max(self.cy, 0.0), float(self.H))
        return self

    @classmethod
    def random(cls, rng, cx, cy, s, W, H):
        return cls(W, H, cx, cy, s / 2).fix()

    def mutate(self, rng, step):
        m = self.clone()
        k = int(rng.integers(4))
        d = float(rng.normal()) * step
        if k == 0:
            m.cx += d
        elif k == 1:
            m.cy += d
        elif k == 2:
            m.r += d / 2
        else:                                    # push one side outward
            ang = rng.uniform(0, 2 * np.pi)
            m.r += d / 2
            m.cx += math.cos(ang) * d / 2
            m.cy += math.sin(ang) * d / 2
        return m.fix()

    def points(self):
        return np.stack([self.cx + _CCOS * self.r, self.cy + _CSIN * self.r], 1).astype(np.float32)

    def size(self):
        return 1.77 * self.r

    def svg(self, s, attrs):
        return f'<circle {attrs} cx="{self.cx*s:.1f}" cy="{self.cy*s:.1f}" r="{self.r*s:.1f}"/>'


SHAPES = {"rect": Rect, "triangle": Triangle, "circle": Circle}


# ============================================================================
# Engine
# ============================================================================
class Engine:
    def __init__(self, lab, weight, rng, min_area, min_thick):
        self.T = np.ascontiguousarray(lab, dtype=np.float32)
        self.Wt = weight.astype(np.float32)
        self.H, self.W = self.T.shape[:2]
        self.rng = rng
        self.min_area = min_area
        self.min_thick = min_thick

        w = self.Wt
        self.S4 = np.dstack([w, w * self.T[..., 0], w * self.T[..., 1],
                             w * self.T[..., 2]]).astype(np.float32)
        tot = self.S4.reshape(-1, 4).sum(0, dtype=np.float64)
        self.bg = tot[1:] / tot[0]
        self.cur = np.empty_like(self.T)
        self.cur[:] = self.bg
        wt2 = w * (self.T ** 2).sum(2)
        err = w * ((self.cur - self.T) ** 2).sum(2)
        self.S2 = np.dstack([wt2, err]).astype(np.float32)

    def total_error(self, S2=None):
        S2 = self.S2 if S2 is None else S2
        return float(S2[..., 1].sum(dtype=np.float64))

    def _raster(self, pts):
        x0 = max(int(math.floor(pts[:, 0].min())), 0)
        y0 = max(int(math.floor(pts[:, 1].min())), 0)
        x1 = min(int(math.ceil(pts[:, 0].max())) + 1, self.W)
        y1 = min(int(math.ceil(pts[:, 1].max())) + 1, self.H)
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [fixed(pts, x0, y0)], 1, cv2.LINE_8, SHIFT)
        return mask, x0, y0, x1, y1

    def evaluate(self, shape, S2=None, vis=None):
        """(error reduction, optimal Lab colour) or None."""
        S2 = self.S2 if S2 is None else S2
        pts = shape.points()
        area = cv2.contourArea(pts)
        if area < self.min_area:
            return None
        perim = cv2.arcLength(pts, True)
        if perim <= 0 or 2 * area / perim < self.min_thick:
            return None
        r = self._raster(pts)
        if r is None:
            return None
        mask, x0, y0, x1, y1 = r
        if vis is not None:
            mask = cv2.bitwise_and(mask, vis[y0:y1, x0:x1])
        n = cv2.countNonZero(mask)
        if n == 0 or (vis is None and n < self.min_area * 0.5):
            return None
        s4 = np.array(cv2.mean(self.S4[y0:y1, x0:x1], mask)) * n
        s2 = np.array(cv2.mean(S2[y0:y1, x0:x1], mask)[:2]) * n
        if s4[0] <= 0:
            return None
        c = s4[1:4] / s4[0]
        new_err = s2[0] - float(c @ s4[1:4])
        return s2[1] - new_err, c

    def paint(self, shape, color, canvas, S2):
        r = self._raster(shape.points())
        if r is None:
            return
        mask, x0, y0, x1, y1 = r
        crop = canvas[y0:y1, x0:x1]
        crop[mask.astype(bool)] = color
        diff = crop - self.T[y0:y1, x0:x1]
        S2[y0:y1, x0:x1, 1] = self.Wt[y0:y1, x0:x1] * (diff ** 2).sum(2)

    def seeds(self, k):
        ks = max(3, int(min(self.W, self.H) / 20) | 1)
        b = cv2.blur(np.ascontiguousarray(self.S2[..., 1]), (ks, ks)).ravel().astype(np.float64)
        b = np.maximum(b, 0)
        s = b.sum()
        idx = (self.rng.choice(b.size, k, p=b / s) if s > 0
               else self.rng.integers(0, b.size, k))
        return idx % self.W, idx // self.W

    def region_candidates(self, x, y, kinds):
        """Flood-fill similar colour from (x, y), fit primitives to the region."""
        H, W = self.H, self.W
        tol = float(self.rng.choice([3, 5, 8, 12, 18, 26]))
        ff = np.zeros((H + 2, W + 2), np.uint8)
        flags = 4 | cv2.FLOODFILL_FIXED_RANGE | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
        cv2.floodFill(self.T, ff, (int(x), int(y)), (0, 0, 0),
                      (tol, tol, tol), (tol, tol, tol), flags)
        reg = ff[1:-1, 1:-1]
        bx, by, bw, bh = cv2.boundingRect(reg)
        if bw == 0 or bh == 0:
            return []
        sub = np.ascontiguousarray(reg[by:by + bh, bx:bx + bw])
        mo = cv2.moments(sub, True)
        m00 = mo["m00"]
        if m00 < self.min_area:
            return []
        cx, cy = bx + mo["m10"] / m00 + 0.5, by + mo["m01"] / m00 + 0.5
        mu20, mu02, mu11 = mo["mu20"] / m00, mo["mu02"] / m00, mo["mu11"] / m00
        theta = 0.5 * math.degrees(math.atan2(2 * mu11, mu20 - mu02))
        theta = ((theta + 45) % 90) - 45
        theta = min(max(theta, -Shape.max_rot), Shape.max_rot)
        t = math.radians(theta)
        c, s = math.cos(t), math.sin(t)
        vu = c * c * mu20 + 2 * c * s * mu11 + s * s * mu02
        vv = s * s * mu20 - 2 * c * s * mu11 + c * c * mu02
        w, h = math.sqrt(12 * max(vu, 0.1)), math.sqrt(12 * max(vv, 0.1))

        out = []
        if Rect in kinds:
            out.append(Rect(W, H, cx, cy, w, h, theta).fix())
        if Triangle in kinds:
            for o in range(4):
                tw, th = (w, h) if o % 2 == 0 else (h, w)
                tt = float(self.rng.choice([0.0, 0.5, 1.0]))
                out.append(Triangle(W, H, cx, cy, tw * 1.3, th * 1.3, theta, tt, o).fix())
        if Circle in kinds:
            dt = cv2.distanceTransform(np.pad(sub, 1), cv2.DIST_L2, 3)
            _, mv, _, ml = cv2.minMaxLoc(dt)
            out.append(Circle(W, H, bx + ml[0] - 0.5, by + ml[1] - 0.5, mv + 0.5).fix())
            out.append(Circle(W, H, cx, cy, math.sqrt(m00 / math.pi)).fix())
        return out


# ============================================================================
# Optimisation
# ============================================================================
def climb(ev, shape, gain, color, rng, iters, patience, step0, max_step, min_step=0.2):
    step, fails = step0, 0
    for _ in range(iters):
        cand = shape.mutate(rng, step)
        r = ev(cand)
        if r is not None and r[0] > gain:
            shape, gain, color = cand, r[0], r[1]
            fails = 0
            step = min(step * 1.3, max_step)
        else:
            fails += 1
            if fails >= patience:
                step *= 0.5
                fails = 0
                if step < min_step:
                    break
    return gain, shape, color


def find_shape(eng, kinds, rng, cfg, smin, smax):
    n_reg, n_rand = cfg["region"], cfg["random"]
    xs, ys = eng.seeds(n_reg + n_rand)
    kset = set(kinds)
    cands = []

    for i in range(n_reg):
        for sh in eng.region_candidates(xs[i], ys[i], kset):
            r = eng.evaluate(sh)
            if r is not None and r[0] > 0:
                cands.append((r[0], sh, r[1]))

    lo, hi = math.log(smin), math.log(max(smax, smin * 1.01))
    for i in range(n_reg, n_reg + n_rand):
        cls = kinds[int(rng.integers(len(kinds)))]
        s = math.exp(rng.uniform(lo, hi))
        sh = cls.random(rng, xs[i] + rng.uniform(-0.5, 0.5),
                        ys[i] + rng.uniform(-0.5, 0.5), s, eng.W, eng.H)
        r = eng.evaluate(sh)
        if r is not None and r[0] > 0:
            cands.append((r[0], sh, r[1]))

    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])

    # best of every kind + overall best, for diversity
    chosen, seen = [], set()
    for c in cands:
        if c[1].kind not in seen:
            chosen.append(c)
            seen.add(c[1].kind)
    for c in cands:
        if len(chosen) >= max(cfg["refine"], len(seen)):
            break
        if c not in chosen:
            chosen.append(c)

    max_step = 0.25 * max(eng.W, eng.H)
    best = None
    for gain, sh, col in chosen:
        res = climb(eng.evaluate, sh, gain, col, rng, cfg["iters"], cfg["patience"],
                    max(1.0, 0.2 * sh.size()), max_step)
        if best is None or res[0] > best[0]:
            best = res
    return best


def refine_pass(eng, shapes, rng, cfg):
    """Re-optimise every shape given what is below it and what stays visible."""
    H, W = eng.H, eng.W
    top = np.full((H, W), -1, np.int32)
    for k, (sh, _) in enumerate(shapes):
        cv2.fillPoly(top, [fixed(sh.points())], int(k), cv2.LINE_8, SHIFT)

    canvas = np.empty_like(eng.T)
    canvas[:] = eng.bg
    S2 = eng.S2.copy()
    S2[..., 1] = eng.Wt * ((canvas - eng.T) ** 2).sum(2)

    out, removed = [], 0
    max_step = 0.1 * max(W, H)
    for i, (sh, _) in enumerate(shapes):
        vis = (top <= i).astype(np.uint8)
        ev = lambda s, S2=S2, vis=vis: eng.evaluate(s, S2, vis)
        r = ev(sh)
        if r is None:
            removed += 1
            continue
        gain, sh2, col2 = climb(ev, sh, r[0], r[1], rng, cfg["refine_iters"],
                                cfg["patience"], max(0.5, 0.08 * sh.size()), max_step)
        if gain <= 0:
            removed += 1
            continue
        eng.paint(sh2, col2, canvas, S2)
        out.append((sh2, col2))

    eng.cur, eng.S2 = canvas, S2
    return out, removed


# ============================================================================
# IO
# ============================================================================
def load_rgb(path):
    data = np.fromfile(path, np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"Error: cannot read '{path}'")
    if img.dtype == np.uint16:
        img = (img / 257).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        a = img[:, :, 3:4].astype(np.float32) / 255
        img = (img[:, :, :3].astype(np.float32) * a + 255 * (1 - a)).astype(np.uint8)
    return cv2.cvtColor(np.ascontiguousarray(img[:, :, :3]), cv2.COLOR_BGR2RGB)


def to_lab(rgb_u8):
    return cv2.cvtColor(rgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def lab_to_rgb(c):
    a = np.array(c, np.float32).reshape(1, 1, 3)
    return np.clip(cv2.cvtColor(a, cv2.COLOR_Lab2RGB)[0, 0] * 255, 0, 255)


def hexcol(rgb):
    r, g, b = (int(round(v)) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def edge_weight_map(lab, strength):
    L = lab[..., 0]
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    g = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 1.0)
    g = np.clip(g / (np.percentile(g, 95) + 1e-6), 0, 1)
    return 1.0 + strength * g


def write_svg(path, shapes, bg_rgb, W0, H0, s):
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<svg xmlns="http://www.w3.org/2000/svg" '
           f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
           f'width="{W0}" height="{H0}" viewBox="0 0 {W0} {H0}">',
           f'  <rect id="background" x="0" y="0" width="{W0}" height="{H0}" fill="{hexcol(bg_rgb)}"/>',
           '  <g id="shapes" inkscape:groupmode="layer" inkscape:label="shapes">']
    for i, (sh, rgb) in enumerate(shapes, 1):
        out.append("    " + sh.svg(s, f'id="{sh.kind}_{i:04d}" fill="{hexcol(rgb)}"'))
    out += ["  </g>", "</svg>"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def write_preview(path, shapes, bg_rgb, W0, H0, s):
    img = np.empty((H0, W0, 3), np.uint8)
    img[:] = np.round(bg_rgb)
    for sh, rgb in shapes:
        cv2.fillPoly(img, [fixed(sh.points() * s)], tuple(int(round(v)) for v in rgb),
                     cv2.LINE_AA, SHIFT)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    if ok:
        buf.tofile(path)


# ============================================================================
# Main
# ============================================================================
PRESETS = {
    "low":    dict(work=320, max_shapes=400,  min_area=0.0012, stop=2e-4, sp=6, sr=18,
                   region=16, random=60,  refine=3, iters=300, refine_iters=120,
                   refine_every=150, final_passes=2),
    "medium": dict(work=420, max_shapes=1000, min_area=0.0004, stop=5e-5, sp=4, sr=12,
                   region=20, random=80,  refine=3, iters=400, refine_iters=150,
                   refine_every=250, final_passes=2),
    "high":   dict(work=512, max_shapes=2000, min_area=0.00012, stop=1.2e-5, sp=3, sr=8,
                   region=24, random=100, refine=4, iters=500, refine_iters=150,
                   refine_every=300, final_passes=3),
}


def main():
    ap = argparse.ArgumentParser(description="Rebuild an image from rects/triangles/circles -> SVG")
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--detail", choices=PRESETS, default="high")
    ap.add_argument("--shapes", default="rect,triangle,circle",
                    help="comma list of rect,triangle,circle (repeat a name to favour it)")
    ap.add_argument("--max-rot", type=float, default=8.0, help="max tilt in degrees (0 = none)")
    ap.add_argument("--edge-weight", type=float, default=2.0,
                    help="extra importance of edges (0 = plain colour error)")
    for name, typ in [("max-shapes", int), ("min-area", float), ("stop", float),
                      ("work", int), ("sp", int), ("sr", int), ("region", int),
                      ("random", int), ("refine", int), ("iters", int),
                      ("refine-iters", int), ("refine-every", int), ("final-passes", int)]:
        ap.add_argument("--" + name, type=typ)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--min-thick", type=float, default=0.8)
    ap.add_argument("--time-limit", type=float, default=0,
                    help="seconds for the greedy phase (0 = unlimited)")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.detail])
    for key in list(cfg):
        v = getattr(args, key, None)
        if v is not None:
            cfg[key] = v
    cfg["patience"] = args.patience

    try:
        kinds = [SHAPES[n.strip()] for n in args.shapes.split(",") if n.strip()]
    except KeyError as e:
        sys.exit(f"Unknown shape {e}; use: {', '.join(SHAPES)}")
    Shape.max_rot = max(0.0, args.max_rot)

    out_svg = args.output or os.path.splitext(args.input)[0] + "_shapes.svg"
    rng = np.random.default_rng(args.seed)

    rgb = load_rgb(args.input)
    H0, W0 = rgb.shape[:2]
    sc = min(1.0, cfg["work"] / max(H0, W0))
    W, H = max(1, round(W0 * sc)), max(1, round(H0 * sc))
    small = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA) if sc < 1 else rgb.copy()
    scale = W0 / W

    if cfg["sp"] > 0 and cfg["sr"] > 0:
        small = cv2.pyrMeanShiftFiltering(small, cfg["sp"], cfg["sr"], maxLevel=1)
    lab = to_lab(small)
    weight = edge_weight_map(lab, args.edge_weight)

    min_area = max(4.0, cfg["min_area"] * W * H)
    eng = Engine(lab, weight, rng, min_area, args.min_thick)
    e0 = eng.total_error()
    stop_gain = e0 * cfg["stop"]
    smin, smax = max(3.0, math.sqrt(min_area) * 1.5), float(max(W, H))

    print(f"Working at {W}x{H}, up to {cfg['max_shapes']} shapes "
          f"({', '.join(k.kind for k in dict.fromkeys(kinds))}), max tilt {Shape.max_rot}°")
    shapes, misses, t0 = [], 0, time.time()
    next_refine = cfg["refine_every"]

    while len(shapes) < cfg["max_shapes"]:
        if args.time_limit and time.time() - t0 > args.time_limit:
            print("Time limit reached.")
            break
        res = find_shape(eng, kinds, rng, cfg, smin, smax)
        if res is None or res[0] < stop_gain:
            misses += 1
            if misses >= 5:
                print("No more shapes worth adding.")
                break
            continue
        misses = 0
        eng.paint(res[1], res[2], eng.cur, eng.S2)
        shapes.append((res[1], res[2]))

        if len(shapes) % 25 == 0:
            print(f"  {len(shapes):5d} shapes  error {100*eng.total_error()/e0:6.2f}%  "
                  f"{time.time()-t0:7.1f}s")
        if cfg["refine_every"] and len(shapes) >= next_refine:
            shapes, rem = refine_pass(eng, shapes, rng, cfg)
            print(f"  refine: {len(shapes)} shapes (-{rem})  "
                  f"error {100*eng.total_error()/e0:6.2f}%")
            next_refine = len(shapes) + cfg["refine_every"]

    for p in range(cfg["final_passes"]):
        shapes, rem = refine_pass(eng, shapes, rng, cfg)
        print(f"Final refine {p+1}/{cfg['final_passes']}: {len(shapes)} shapes (-{rem})  "
              f"error {100*eng.total_error()/e0:6.2f}%")

    bg_rgb = lab_to_rgb(eng.bg)
    shapes_rgb = [(sh, lab_to_rgb(c)) for sh, c in shapes]
    write_svg(out_svg, shapes_rgb, bg_rgb, W0, H0, scale)
    print(f"Saved {out_svg}  ({len(shapes)} shapes, {time.time()-t0:.0f}s)")
    if not args.no_preview:
        prev = os.path.splitext(out_svg)[0] + "_preview.png"
        write_preview(prev, shapes_rgb, bg_rgb, W0, H0, scale)
        print(f"Preview {prev}")


if __name__ == "__main__":
    main()