"""Stage-two screen-layout QA for an annotated reference and actual candidate still.

Version 1 sidecar (UTF-8 JSON; this example uses illustrative Castle anchors):

    {
      "version": 1,
      "anchors": {
        "castle.keep": {"reference": [0.38, 0.20, 0.58, 0.60],
                        "candidate": [0.40, 0.19, 0.60, 0.59], "zone": "ridge"},
        "castle.gate": {"reference": [0.45, 0.60, 0.53, 0.72],
                        "candidate": [0.47, 0.61, 0.55, 0.73]}
      },
      "zones": {"ridge": [0.30, 0.10, 0.70, 0.64]},
      "frame_sizes": {"reference": [1280, 720], "candidate": [1920, 1080]},
      "edge_margin": 0.02
    }

Only version and a nonempty anchors object are required. Each anchor needs at
least one of reference/candidate; omit candidate for a missing reference subject
and omit reference for an extra candidate subject. Do not use null. Match the
same subject instance by exact, case-sensitive ID before measuring; do not pair
nearest boxes or label a different object as the expected subject. The report's
missing/extras are relative to these labels, not to an automatic inventory.
Anchor and zone IDs use 1–64 ASCII letters, digits, dots, underscores or hyphens,
starting with a letter or digit. Unknown fields and duplicate keys are errors.

All rectangles are [left, top, right, bottom] continuous image-edge coordinates,
in [0, 1] with strictly positive width and height. Divide horizontal pixel-edge
coordinates by the full image width and vertical ones by its full height, with
origin at upper left and y down. Annotate visible extents consistently on the
exact two stills supplied, after EXIF orientation. Optional frame_sizes asserts
both full displayed raster dimensions as positive integer [width, height]
pairs; it checks dimensions, not image identity. An anchor's optional zone
names a candidate-screen rectangle that should contain its entire candidate
box (boundary contact is allowed). Optional edge_margin is a number in [0, .5],
default .02; warn for any box edge that close to the corresponding frame edge.

Report v1: matched, missing and extras are sorted ID lists. Each record under
anchors has a status (matched/missing/extra). Its available frame observations
have bbox, center [x, y] and size [width, height]. Only matched anchors have
signed center_delta and size_delta (candidate minus reference). For every
lexically ordered matched pair [a, b], relative_placement compares the center
vector b minus a on each frame and reports its signed delta (candidate vector
minus reference vector). This cancels common translation, not zoom.
Assigned zones have a zone_check with status inside, outside or not_evaluated
(no candidate box); evaluated checks list positive overflow amounts by side.
Warnings have code near_edge (distances by side), out_of_zone (overflow by
side), no_matched_anchors or aspect_ratio_mismatch. Frame metadata records
input_size and proof_size separately.

All deltas are fractions of each native frame's width/height; none are pixel
distances or world measurements.
Changing the crop, projection or aspect can change these measurements. The
proof downsizes large frames for display only; nothing is registered, cropped,
or stretched to align subjects. This is diagnostic QA, not likeness detection,
a terrain/occlusion test or an automatic pass/fail threshold on residuals.
"""

from itertools import combinations
import json
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageOps


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_SIDES = ("left", "top", "right", "bottom")
_FRAMES = ("reference", "candidate")
_COLORS = {"matched": "#66efff", "missing": "#ff8e9b", "extra": "#ffcb6d"}
_ZONE = "#a6eb83"
_PROOF_LIMIT = 1024


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate layout sidecar key: {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON number in layout sidecar: {value}")


def _fields(value, name, required=(), optional=()):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    missing = set(required) - value.keys()
    unknown = value.keys() - set(required) - set(optional)
    if missing:
        raise ValueError(f"{name} missing fields: {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{name} has unknown fields: {', '.join(sorted(unknown))}")


def _check_id(value, name):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{name}: invalid ID {value!r}")


def _fraction(value, maximum=1):
    # The bounded comparisons also exclude infinities and NaN, without casting ints.
    return type(value) in (int, float) and 0 <= value <= maximum


def _check_box(value, name):
    if (
        not isinstance(value, list)
        or len(value) != 4
        or not all(_fraction(v) for v in value)
        or not (value[0] < value[2] and value[1] < value[3])
    ):
        raise ValueError(
            f"{name} must be [left, top, right, bottom] in [0, 1] with positive size"
        )


def _read_sidecar(path):
    spec = json.loads(
        path.read_text(encoding="utf-8-sig"),
        object_pairs_hook=_unique_object,
        parse_constant=_invalid_constant,
    )
    _fields(
        spec,
        "layout sidecar",
        ("version", "anchors"),
        ("zones", "frame_sizes", "edge_margin"),
    )
    if type(spec["version"]) is not int or spec["version"] != 1:
        raise ValueError("Layout sidecar version must be 1")
    zones = spec.get("zones", {})
    if not isinstance(zones, dict):
        raise ValueError("zones must be an object")
    for name, box in zones.items():
        _check_id(name, "zones")
        _check_box(box, f"zones.{name}")
    anchors = spec["anchors"]
    if not isinstance(anchors, dict) or not anchors:
        raise ValueError("anchors must be a nonempty object")
    for name, anchor in anchors.items():
        _check_id(name, "anchors")
        label = f"anchors.{name}"
        _fields(anchor, label, optional=(*_FRAMES, "zone"))
        if not anchor.keys() & set(_FRAMES):
            raise ValueError(f"{label} needs a reference or candidate box")
        for frame in _FRAMES:
            if frame in anchor:
                _check_box(anchor[frame], f"{label}.{frame}")
        if "zone" in anchor:
            zone = anchor["zone"]
            _check_id(zone, f"{label}.zone")
            if zone not in zones:
                raise ValueError(f"{label}.zone refers to unknown zone {zone!r}")
    if "frame_sizes" in spec:
        sizes = spec["frame_sizes"]
        _fields(sizes, "frame_sizes", _FRAMES)
        for frame, size in sizes.items():
            if (
                not isinstance(size, list)
                or len(size) != 2
                or not all(type(v) is int and v > 0 for v in size)
            ):
                raise ValueError(
                    f"frame_sizes.{frame} must be positive integer [width, height]"
                )
    if not _fraction(spec.get("edge_margin", 0.02), 0.5):
        raise ValueError("edge_margin must be in [0, 0.5]")
    return spec


def _load_frame(path, name):
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"{name} must be a single raster frame: {path}")
            ImageOps.exif_transpose(image, in_place=True)
            size = list(image.size)
            # Shrink the proof only, in RGBA so palette/alpha images filter correctly.
            proof = image.convert("RGBA")
            proof.thumbnail((_PROOF_LIMIT, _PROOF_LIMIT), Image.Resampling.LANCZOS)
            return size, proof
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot load {name} raster frame {path}: {exc}") from exc


def _observation(box):
    left, top, right, bottom = box
    return {
        "bbox": box,
        "center": [(left + right) / 2, (top + bottom) / 2],
        "size": [right - left, bottom - top],
    }


def _minus(a, b):
    return [x - y for x, y in zip(a, b)]


def _measure(spec):
    margin = spec.get("edge_margin", 0.02)
    zones = spec.get("zones", {})
    records, matched, missing, extras, warnings = {}, [], [], [], []
    for name, anchor in sorted(spec["anchors"].items()):
        record = {
            frame: _observation(anchor[frame]) for frame in _FRAMES if frame in anchor
        }
        if "reference" not in record:
            record["status"] = "extra"
            extras.append(name)
        elif "candidate" not in record:
            record["status"] = "missing"
            missing.append(name)
        else:
            record["status"] = "matched"
            matched.append(name)
            for key in ("center", "size"):
                record[f"{key}_delta"] = _minus(
                    record["candidate"][key], record["reference"][key]
                )
        for frame in _FRAMES:
            if frame not in anchor:
                continue
            left, top, right, bottom = anchor[frame]
            distances = (left, top, 1 - right, 1 - bottom)
            # Compare to the corresponding boundary to avoid subtraction roundoff
            # at exact right/bottom thresholds (e.g. 1 - .98 > .02).
            near = (
                left <= margin,
                top <= margin,
                right >= 1 - margin,
                bottom >= 1 - margin,
            )
            if any(near):
                warnings.append(
                    {
                        "code": "near_edge",
                        "anchor": name,
                        "frame": frame,
                        "distances": {
                            side: d
                            for side, d, flag in zip(_SIDES, distances, near)
                            if flag
                        },
                    }
                )
        if "zone" in anchor:
            zone = anchor["zone"]
            check = record["zone_check"] = {"zone": zone, "status": "not_evaluated"}
            if "candidate" in anchor:
                l, t, r, b = anchor["candidate"]
                zl, zt, zr, zb = zones[zone]
                overflow = {
                    side: d
                    for side, d in zip(_SIDES, (zl - l, zt - t, r - zr, b - zb))
                    if d > 0
                }
                check.update(
                    status="outside" if overflow else "inside", overflow=overflow
                )
                if overflow:
                    warnings.append(
                        {
                            "code": "out_of_zone",
                            "anchor": name,
                            "frame": "candidate",
                            "zone": zone,
                            "overflow": overflow,
                        }
                    )
        records[name] = record

    relative = []
    for a, b in combinations(matched, 2):
        ref, cand = (
            _minus(records[b][frame]["center"], records[a][frame]["center"])
            for frame in _FRAMES
        )
        relative.append(
            {
                "anchors": [a, b],
                "reference_vector": ref,
                "candidate_vector": cand,
                "delta": _minus(cand, ref),
            }
        )
    if not matched:
        warnings.append({"code": "no_matched_anchors"})
    return {
        "anchors": records,
        "matched": matched,
        "missing": missing,
        "extras": extras,
        "relative_placement": relative,
        "zones": zones,
        "edge_margin": margin,
        "warnings": warnings,
    }


def _pixel(value, dimension):
    return min(dimension - 1, int(value * dimension))


def _mark(draw, size, box, label, color, center=None):
    w, h = size
    l, t, r, b = (_pixel(v, dim) for v, dim in zip(box, (w, h, w, h)))
    draw.rectangle((l, t, r, b), outline=color)
    if center is not None:
        x, y = (_pixel(v, dim) for v, dim in zip(center, size))
        draw.line((x - 4, y, x + 4, y), fill=color)
        draw.line((x, y - 4, x, y + 4), fill=color)
    _, _, label_width, _ = draw.textbbox((0, 0), label)
    draw.text(
        (max(0, min(l + 2, w - label_width - 2)), max(0, t - 14)),
        label,
        fill=color,
        stroke_width=1,
        stroke_fill="#15191f",
    )


def _proof(frames, report):
    padding, gutter, heading = 8, 12, 52
    columns = [max(235, pic.width) for pic in frames]
    sheet = Image.new(
        "RGB",
        (
            sum(columns) + gutter + 2 * padding,
            max(pic.height for pic in frames) + heading + padding,
        ),
        "#242a32",
    )
    draw = ImageDraw.Draw(sheet)
    x = padding
    for frame, width, pic in zip(_FRAMES, columns, frames):
        image = Image.new("RGB", pic.size, "#15191f")
        image.paste(pic, mask=pic.getchannel("A"))
        marks = ImageDraw.Draw(image)
        if frame == "candidate":
            for name, box in sorted(report["zones"].items()):
                _mark(marks, pic.size, box, f"Zone: {name}", _ZONE)
        for name, anchor in report["anchors"].items():
            if frame in anchor:
                obs = anchor[frame]
                _mark(
                    marks,
                    pic.size,
                    obs["bbox"],
                    name,
                    _COLORS[anchor["status"]],
                    obs["center"],
                )
        w, h = report[frame]["input_size"]
        draw.text((x, 6), f"{frame.title()} | {w} x {h} native", fill="white")
        draw.text((x, 25), "Matched", fill=_COLORS["matched"])
        if frame == "reference":
            draw.text((x + 64, 25), "Missing in candidate", fill=_COLORS["missing"])
        else:
            draw.text((x + 64, 25), "Extra", fill=_COLORS["extra"])
            draw.text((x + 108, 25), "Zone", fill=_ZONE)
        sheet.paste(image, (x, heading))
        x += width + gutter
    return sheet


def compare_layout(reference, candidate, annotations, out):
    """Read two local raster stills and the sidecar above; write fresh QA artifacts.

    Returns the same dict written to report.json alongside side-by-side.png.
    Valid comparisons with warnings or missing/extra subjects still produce
    both artifacts. Invalid inputs raise before creating the output directory.
    """
    reference, candidate, annotations, out = map(
        Path, (reference, candidate, annotations, out)
    )
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing layout directory: {out}")
    spec = _read_sidecar(annotations)
    report = {
        "schema_version": 1,
        "annotations": str(annotations),
        "coordinate_space": "normalized native frame edges; x right, y down; no registration or reframing",
        "artifacts": {"side_by_side": "side-by-side.png"},
        **_measure(spec),
    }
    proofs = []
    for frame, path in zip(_FRAMES, (reference, candidate)):
        size, proof = _load_frame(path, frame)
        if "frame_sizes" in spec and spec["frame_sizes"][frame] != size:
            raise ValueError(
                f"frame_sizes.{frame} expected {spec['frame_sizes'][frame]}, got {size} for {path}"
            )
        report[frame] = {
            "path": str(path),
            "input_size": size,
            "proof_size": list(proof.size),
        }
        proofs.append(proof)
    rw, rh = report["reference"]["input_size"]
    cw, ch = report["candidate"]["input_size"]
    if rw * ch != cw * rh:
        report["warnings"].append(
            {
                "code": "aspect_ratio_mismatch",
                "detail": "Different frame shapes; residuals are screen fractions, not pixel or world geometry.",
            }
        )

    proof = _proof(proofs, report)
    out.mkdir(parents=True, exist_ok=False)
    proof.save(out / report["artifacts"]["side_by_side"])
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
