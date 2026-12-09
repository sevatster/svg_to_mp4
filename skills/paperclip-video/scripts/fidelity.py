"""Pixel-space SVG review: separate silhouette, opacity, color and local detail."""

import json

from PIL import Image, ImageChops, ImageDraw

SCORE_WEIGHTS = {
    "silhouette_loss": 0.35,
    "alpha_error": 0.25,
    "foreground_rgb_error": 0.30,
    "foreground_detail_error": 0.10,
}
BASELINE_TOLERANCE = {
    "silhouette_loss": 0.002,
    "alpha_error": 0.002,
    "foreground_rgb_error": 0.005,
}
_ALPHA_128 = [0] * 128 + [255] * 128
_BOOST = [min(255, 3 * level) for level in range(256)]


def _mass(channel):
    return sum(level * count for level, count in enumerate(channel.histogram()))


def _weighted_mass(channel, weight):
    # A mask interpolates against zero, rounding rather than truncating 8-bit values.
    return _mass(Image.composite(channel, Image.new("L", channel.size), weight))


def _detail_error(ref_rgb, cand_rgb, overlap):
    """Compare signed RGB gradients, including isoluminant markings and false edges."""
    width, height = overlap.size
    error = activity = coverage = 0
    for dx, dy in ((1, 0), (0, 1)):
        if width <= dx or height <= dy:
            continue
        start = (0, 0, width - dx, height - dy)
        end = (dx, dy, width, height)
        weight = ImageChops.darker(overlap.crop(start), overlap.crop(end))
        coverage += 3 * _mass(weight) / 255
        zero = Image.new("L", weight.size, 128)
        for left, right in zip(ref_rgb, cand_rgb):
            # Encode signed differences around 128 to fit Pillow's 8-bit channels.
            u, v = (
                ImageChops.subtract(channel.crop(end), channel.crop(start), 2, 128)
                for channel in (left, right)
            )
            error += _weighted_mass(ImageChops.difference(u, v), weight)
            activity += sum(
                _weighted_mass(ImageChops.difference(g, zero), weight) for g in (u, v)
            )
    # A small per-pixel floor avoids overvaluing single-level quantization noise.
    return min(1.0, error / max(1, activity, coverage))


def _channels(reference, candidate):
    if reference.size != candidate.size:
        raise ValueError("Fidelity metrics require two aligned images of the same size")
    return reference.convert("RGBA").split(), candidate.convert("RGBA").split()


def measure(reference, candidate):
    """Measure aligned images without letting empty canvas or hidden RGB dilute error."""
    ref, cand = _channels(reference, candidate)
    a, b = ref[3], cand[3]
    ref_mask, cand_mask = (channel.point(_ALPHA_128) for channel in (a, b))
    missing = ImageChops.subtract(ref_mask, cand_mask).histogram()[255]
    extra = ImageChops.subtract(cand_mask, ref_mask).histogram()[255]
    intersection = ImageChops.darker(ref_mask, cand_mask).histogram()[255]
    union = intersection + missing + extra
    alpha_union = _mass(ImageChops.lighter(a, b))
    overlap = ImageChops.darker(a, b)
    overlap_mass = _mass(overlap)
    rgb_error = detail = None
    if overlap_mass:
        rgb_error = sum(
            _weighted_mass(ImageChops.difference(u, v), overlap)
            for u, v in zip(ref[:3], cand[:3])
        ) / (3 * overlap_mass)
        detail = _detail_error(ref[:3], cand[:3], overlap)
    return {
        "silhouette_iou": intersection / union if union else 1.0,
        "missing_silhouette_pixels": missing,
        "extra_silhouette_pixels": extra,
        "alpha_error": _mass(ImageChops.difference(a, b)) / alpha_union
        if alpha_union
        else 0.0,
        "overlapping_alpha_pixels": overlap_mass / 255,
        "foreground_rgb_error": rgb_error,
        "foreground_detail_error": detail,
    }


def losses(metrics):
    result = {
        "silhouette_loss": 1 - metrics["silhouette_iou"],
        "alpha_error": metrics["alpha_error"],
    }
    for key in ("foreground_rgb_error", "foreground_detail_error"):
        value = metrics[key]
        # No shared visible ink means the match cannot earn color/detail credit.
        # Two empty images, however, are identical.
        result[key] = float(metrics["alpha_error"] > 0) if value is None else value
    return result


def score(metrics):
    values = losses(metrics)
    return sum(values[key] * weight for key, weight in SCORE_WEIGHTS.items())


def baseline_regressions(baseline, candidate):
    old, new = losses(baseline), losses(candidate)
    return [
        key
        for key, tolerance in BASELINE_TOLERANCE.items()
        if new[key] > old[key] + tolerance
    ]


def difference_image(reference, candidate):
    """Black = match; red = missing alpha; blue = extra alpha; green = ink error."""
    ref, cand = _channels(reference, candidate)
    a, b = ref[3], cand[3]
    ink = ImageChops.difference(
        Image.merge("RGB", ref[:3]), Image.merge("RGB", cand[:3])
    )
    r, g, blue = ink.split()
    ink = ImageChops.lighter(ImageChops.lighter(r, g), blue)
    ink = ImageChops.multiply(ink, ImageChops.darker(a, b))
    return Image.merge(
        "RGB",
        (
            ImageChops.subtract(a, b).point(_BOOST),
            ink.point(_BOOST),
            ImageChops.subtract(b, a).point(_BOOST),
        ),
    )


def side_by_side(reference, candidate):
    width, height = reference.size
    gutter, heading = 12, 24
    sheet = Image.new("RGB", (2 * width + gutter, height + heading), "#272727")
    checker = Image.new("RGBA", reference.size, "#e4e4e4")
    draw = ImageDraw.Draw(checker)
    for y in range(0, height, 12):
        for x in range((y // 12 % 2) * 12, width, 24):
            draw.rectangle((x, y, x + 11, y + 11), fill="#bfbfbf")
    labels = ImageDraw.Draw(sheet)
    for x, label, picture in (
        (0, "Reference", reference),
        (width + gutter, "SVG", candidate),
    ):
        labels.text((x + 2, 5), label, fill="white")
        sheet.paste(Image.alpha_composite(checker, picture), (x, heading))
    return sheet


def compare_files(svg, reference, out, pixels=1024):
    """Render local files into the reference canvas and write a fresh review directory."""
    from art import load_raster, load_svg, rasterize, svg_dimensions

    if type(pixels) is not int or not 32 <= pixels <= 2048:
        raise ValueError("--pixels must be 32–2048")
    if out.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing comparison directory: {out}"
        )
    if svg.suffix.lower() != ".svg":
        raise ValueError("Candidate must be a local .svg file")
    root = load_svg(svg)
    sw, sh = svg_dimensions(root)
    if reference.suffix.lower() == ".svg":
        ref_root = load_svg(reference)
        rw, rh = svg_dimensions(ref_root)
        ref = rasterize(ref_root, pixels)
    else:
        ref = load_raster(reference)
        rw, rh = ref.size
        scale = pixels / max(rw, rh)
        ref = ref.resize(
            tuple(max(1, round(v * scale)) for v in (rw, rh)), Image.Resampling.LANCZOS
        )
    # Fit by document canvas, never by the visible bounding box: placement, scale,
    # and clipped or missing artwork must remain differences, not be optimized away.
    cw, ch = ref.size
    sx, sy = sw / max(sw, sh), sh / max(sw, sh)
    native_fit = max(1, round(sx * pixels)), max(1, round(sy * pixels))
    # A raster made from this very SVG may already have a rounded short edge.
    # Do not shrink the long edge if the candidate naturally fits those pixels.
    if native_fit[0] <= cw and native_fit[1] <= ch:
        candidate_pixels = pixels
    else:
        rx, ry = rw / max(rw, rh), rh / max(rw, rh)
        candidate_pixels = max(1, min(pixels, round(pixels * min(rx / sx, ry / sy))))
    rendered = rasterize(root, candidate_pixels)
    # Independent renderer rounding can exceed the fit by one pixel; contain it.
    rendered.thumbnail(ref.size, Image.Resampling.LANCZOS)
    offset = ((cw - rendered.width) // 2, (ch - rendered.height) // 2)
    cand = Image.new("RGBA", ref.size)
    cand.paste(rendered, offset)
    metrics = measure(ref, cand)
    warnings = []
    if abs((sw / sh) / (rw / rh) - 1) > 0.01:
        warnings.append(
            "Canvas aspect ratios differ; SVG was centered and fit without stretching. Use matched canvases for a direct comparison."
        )
    if not metrics["overlapping_alpha_pixels"]:
        warnings.append(
            "No overlapping visible ink; RGB and detail errors are unavailable."
        )
    artifacts = {
        "reference": "reference.png",
        "candidate": "candidate.png",
        "side_by_side": "side-by-side.png",
        "diff": "diff.png",
    }
    report = {
        "schema_version": 1,
        "reference": {"path": str(reference), "input_size": [rw, rh]},
        "candidate": {
            "path": str(svg),
            "input_size": [sw, sh],
            "rendered_size": list(rendered.size),
            "offset": list(offset),
        },
        "canvas_size": list(ref.size),
        "alignment": "reference canvas, centered aspect-preserving SVG fit; no foreground registration",
        "metrics": metrics,
        "score": score(metrics),
        "score_weights": SCORE_WEIGHTS,
        "diff_legend": "3x gain: red missing alpha, blue extra alpha, green overlapping ink error; black match",
        "artifacts": artifacts,
        "warnings": warnings,
    }
    out.mkdir(parents=True, exist_ok=False)
    ref.save(out / artifacts["reference"])
    cand.save(out / artifacts["candidate"])
    side_by_side(ref, cand).save(out / artifacts["side_by_side"])
    difference_image(ref, cand).save(out / artifacts["diff"])
    (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
