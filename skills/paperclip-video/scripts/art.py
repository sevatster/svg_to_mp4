"""Prepare self-contained vector prints, ink PNGs and aligned die-line geometry."""

from io import BytesIO
import math
import re
import xml.etree.ElementTree as ET

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps
from pathops import PathOpsError
import resvg_py
import vtracer

import fidelity
from outline import contours
from vector_cut import outlines, path_data

SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
SVG_TAGS = set(
    "svg g defs symbol use path rect circle ellipse line polygon polyline linearGradient radialGradient stop clipPath mask pattern title desc".split()
)
LOCAL_REF = r"#[\w.:-]+"
URL = re.compile(r"url\(\s*['\"]?(#[\w.:-]+)['\"]?\s*\)", re.I)
ART_LIMIT = 24 * 1024 * 1024
SVG_LIMIT = 4 * 1024 * 1024
ALPHA_CUTOFF = [0] * 128 + [255] * 128
TRACE_ROUNDS = ("baseline", "refinement", "verification")
TRACE_PROFILES = ("auto", *TRACE_ROUNDS)


def local_name(name):
    return name.split("}")[-1]


def safe_svg(text):
    if re.search(r"<!\s*(DOCTYPE|ENTITY)|<\?xml-stylesheet", text, re.I):
        raise ValueError("SVG must not contain DTDs, entities or external stylesheets")
    root = ET.fromstring(text)
    if root.tag != f"{{{SVG}}}svg":
        raise ValueError("SVG needs a root in the SVG namespace")
    for element in root.iter():
        tag = local_name(element.tag)
        if not element.tag.startswith(f"{{{SVG}}}") or tag not in SVG_TAGS:
            raise ValueError(
                f"Unsupported SVG element <{tag}>; export plain SVG with text outlined, or use PNG"
            )
        for key, value in element.attrib.items():
            attr = local_name(key).lower()
            if attr.startswith("on") or attr in {"src", "base"}:
                raise ValueError(f"Unsupported SVG attribute: {attr}")
            if attr == "href" and not re.fullmatch(LOCAL_REF, value):
                raise ValueError("SVG references must stay inside the document")
            check = URL.sub("", value)
            if re.search(r"url\s*\(|@|\\", check, re.I):
                raise ValueError(
                    "SVG CSS must not contain external references, at-rules or escapes"
                )
    return root


def svg_dimensions(root: ET.Element) -> tuple[float, float]:
    def px(key: str) -> float | None:
        text = root.get(key, "")
        match = re.fullmatch(r"\s*([0-9.]+)(px|pt|pc|mm|cm|in)?\s*", text)
        if not match:
            return None
        return (
            float(match[1])
            * {
                None: 1,
                "px": 1,
                "pt": 96 / 72,
                "pc": 16,
                "mm": 96 / 25.4,
                "cm": 96 / 2.54,
                "in": 96,
            }[match[2]]
        )

    view = root.get("viewBox")
    if view:
        box = [float(v) for v in re.split(r"[\s,]+", view.strip())]
        if len(box) != 4 or not all(map(math.isfinite, box)) or min(box[2:]) <= 0:
            raise ValueError("Invalid SVG viewBox")
        width, height = px("width"), px("height")
        if width is None and height is None:
            width, height = box[2:]
        elif width is None and height is not None:
            width = height * box[2] / box[3]
        elif height is None and width is not None:
            height = width * box[3] / box[2]
    else:
        width, height = px("width"), px("height")
        if width is None or height is None:
            raise ValueError("SVG requires a viewBox or explicit width and height")
        root.set("viewBox", f"0 0 {width} {height}")
    if (
        width is None
        or height is None
        or not all(math.isfinite(v) and v > 0 for v in (width, height))
        or max(width, height) / min(width, height) > 100
    ):
        raise ValueError("Invalid or extremely thin SVG dimensions")
    return width, height


def rasterize(root, pixels):
    width, height = svg_dimensions(root)
    edge = max(width, height)
    root.set("width", str(max(1, round((width / edge) * pixels))))
    root.set("height", str(max(1, round((height / edge) * pixels))))
    text = ET.tostring(root, encoding="unicode")
    png = resvg_py.svg_to_bytes(svg_string=text)
    with Image.open(BytesIO(png)) as image:
        return image.convert("RGBA")


def load_raster(path):
    if path.stat().st_size > ART_LIMIT:
        raise ValueError(f"{path.name} exceeds the 24 MiB source limit")
    with Image.open(path, formats=("PNG", "JPEG", "WEBP", "BMP", "TIFF")) as image:
        if image.width * image.height > 30_000_000:
            raise ValueError(f"{path.name} exceeds 30 megapixels; downsample first")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"{path.name} must be a still image")
        return ImageOps.exif_transpose(image).convert("RGBA")


def flat_mask(image, rgb, tolerance):
    if tolerance < 0 or tolerance > 100:
        raise ValueError("background tolerance must be 0–100")
    # Pad with background so the flood reaches all four edges, not enclosed details.
    diff = ImageChops.difference(
        image.convert("RGB"), Image.new("RGB", image.size, rgb)
    )
    r, g, b = diff.split()
    match = ImageChops.lighter(ImageChops.lighter(r, g), b).point(
        lambda v: 255 if v <= tolerance else 0
    )
    match = ImageOps.expand(match, border=1, fill=255)
    ImageDraw.floodfill(match, (0, 0), 128)
    match = match.crop((1, 1, image.width + 1, image.height + 1))
    return ImageChops.multiply(
        image.getchannel("A"), match.point(lambda v: 0 if v == 128 else 255)
    )


def die_line(alpha, resolution):
    # Keep a small transparent margin in the print; the resulting geometry can be opaque.
    aspect = alpha.width / alpha.height
    w, h = (
        max(3, round(resolution * min(1, aspect))),
        max(3, round(resolution * min(1, 1 / aspect))),
    )
    mask = alpha.resize((w, h), Image.Resampling.LANCZOS)
    loops = contours(mask.tobytes(), w, h)
    if not loops:
        raise ValueError(
            "No cuttable silhouette; increase cut_resolution or use bolder artwork"
        )
    if sum(map(len, loops)) > 12000:
        raise ValueError(
            "Silhouette too noisy; simplify the mask or reduce cut_resolution"
        )
    return loops


def trace_settings(detail, profile):
    precision, difference, speckle, length = {
        "fine": (7, 10, 3, 3.5),
        "ink": (5, 22, 7, 4.5),
        "poster": (4, 32, 10, 5.0),
    }[detail]
    if profile == "refinement":
        precision, difference, speckle, length = (
            min(8, precision + 1),
            max(5, difference - 6),
            max(1, speckle // 2),
            length - 0.5,
        )
    elif profile == "verification":
        precision, difference, speckle, length = (
            min(8, precision + 1),
            max(4, difference - 9),
            max(0, speckle // 4),
            length - 1,
        )
    elif profile != "baseline":
        raise ValueError(f"Unknown trace round: {profile}")
    return {
        "mode": "polygon" if profile == "verification" else "spline",
        "hierarchical": "stacked",
        "color_precision": precision,
        "layer_difference": difference,
        "filter_speckle": speckle,
        "length_threshold": length,
    }


def trace(image, loops, detail, *, profile="baseline"):
    # VTracer clusters inks; an independent even-odd vector die line preserves holes
    # and prevents its color stacking from restoring the removed background.
    coverage = image.getchannel("A").point(ALPHA_CUTOFF)
    rgb = Image.new("RGBA", image.size)
    rgb.paste(image, mask=coverage)
    rgb.putalpha(coverage)
    cfg = vtracer.Config(**trace_settings(detail, profile))
    ink = safe_svg(cfg.convert_pixels(rgb.tobytes(), image.width, image.height))
    ns = f"{{{SVG}}}"
    paths = [child for child in ink if child.tag == ns + "path"]
    if not paths:
        raise ValueError(
            "Trace produced no ink paths; use a higher-detail source or another preset"
        )
    root = ET.Element(
        ns + "svg",
        width=str(image.width),
        height=str(image.height),
        viewBox=f"0 0 {image.width} {image.height}",
    )
    defs = ET.SubElement(root, ns + "defs")
    clip = ET.SubElement(defs, ns + "clipPath", id="paper-cut")
    path = " ".join(
        "M "
        + " L ".join(f"{x * image.width:.4f},{y * image.height:.4f}" for x, y in loop)
        + " Z"
        for loop in loops
    )
    ET.SubElement(clip, ns + "path", {"d": path, "clip-rule": "evenodd"})
    group = ET.SubElement(root, ns + "g", {"clip-path": "url(#paper-cut)"})
    # Small curve undershoots at the silhouette show warm backing, not black fringes.
    ET.SubElement(group, ns + "rect", width="100%", height="100%", fill="#aa825c")
    group.extend(paths)
    return root, len(paths)


def trace_with_fidelity(image, loops, detail, profile="auto", contour_resolution=None):
    """Rank real SVG renders on the exact prepared source canvas, baseline first."""
    if profile not in TRACE_PROFILES:
        raise ValueError(f"Unknown trace profile: {profile}")
    candidates = TRACE_ROUNDS if profile == "auto" else (profile,)
    baseline = None
    best = None
    rounds = []
    for name in candidates:
        record = {"round": name, "settings": trace_settings(detail, name)}
        rounds.append(record)
        candidate_loops = loops
        resolution = contour_resolution
        try:
            if name == "verification" and contour_resolution is not None:
                higher = min(
                    768,
                    max(
                        contour_resolution, min(2 * contour_resolution, max(image.size))
                    ),
                )
                if higher > contour_resolution:
                    try:
                        candidate_loops = die_line(image.getchannel("A"), higher)
                        resolution = higher
                    except ValueError as exc:
                        record["contour_note"] = f"Kept baseline contour: {exc}"
            record["contour_resolution"] = resolution
            root, paths = trace(image, candidate_loops, detail, profile=name)
            rendered = rasterize(root, max(image.size))
            if not rendered.getchannel("A").getbbox():
                raise ValueError("Trace rendered with no visible ink")
            metrics = fidelity.measure(image, rendered)
        except (ValueError, OSError, RuntimeError, ET.ParseError) as exc:
            if profile != "auto":
                raise
            record["error"] = str(exc)
            continue
        if name == "baseline":
            baseline = metrics
        regressions = (
            fidelity.baseline_regressions(baseline, metrics)
            if baseline is not None
            else []
        )
        score = fidelity.score(metrics)
        record.update(
            metrics=metrics,
            score=score,
            ink_paths=paths,
            baseline_regressions=regressions,
        )
        # Stable ties keep the earlier round, favoring the original presentation.
        if not regressions and (best is None or score < best[0]):
            best = score, name, root, rendered, paths, candidate_loops
    if best is None:
        errors = "; ".join(f"{row['round']}: {row['error']}" for row in rounds)
        raise ValueError(f"No usable raster trace ({errors})")
    _, selected, root, rendered, paths, chosen_loops = best
    return (
        root,
        rendered,
        paths,
        chosen_loops,
        {
            "schema_version": 1,
            "profile": profile,
            "detail": detail,
            "selected_round": selected,
            "canvas_size": list(image.size),
            "score_weights": fidelity.SCORE_WEIGHTS,
            "baseline_tolerance": fidelity.BASELINE_TOLERANCE,
            "rounds": rounds,
        },
    )


def load_svg(path):
    if path.stat().st_size > SVG_LIMIT:
        raise ValueError("Source SVG exceeds 4 MiB; simplify it first")
    return safe_svg(path.read_text(encoding="utf-8-sig"))


def cut_document(loops, size):
    w, h = size
    root = ET.Element(
        f"{{{SVG}}}svg", {"width": str(w), "height": str(h), "viewBox": f"0 0 {w} {h}"}
    )
    ET.SubElement(
        root, f"{{{SVG}}}path", {"d": path_data(loops), "fill-rule": "evenodd"}
    )
    return root


def preferred_vector(root, image):
    """Accept vector geometry only if it accounts for the visible silhouette."""
    reference = image.getchannel("A").point(ALPHA_CUTOFF)
    area = reference.histogram()[255]
    w, h = image.size
    try:
        for rings in outlines(root, image.size):
            if not rings:
                continue
            candidate = (
                rasterize(cut_document(rings, (w, h)), max(w, h))
                .getchannel("A")
                .point(ALPHA_CUTOFF)
            )
            difference = ImageChops.difference(candidate, reference).histogram()[255]
            # Allow antialias rounding at an edge, not a missing hole or an extra shape.
            if difference <= max(5, 0.004 * area):
                gap = ImageChops.subtract(
                    reference, candidate.filter(ImageFilter.MaxFilter(3))
                ).histogram()[255]
                excess = ImageChops.subtract(
                    candidate, reference.filter(ImageFilter.MaxFilter(3))
                ).histogram()[255]
                if gap + excess <= max(2, 0.0002 * area):
                    return rings
    except (ValueError, PathOpsError, ArithmeticError, AttributeError, TypeError):
        pass  # Unsupported appearance: fall back to the rendered alpha, recorded in assets.json.
    return None


def supplied_vector(path, image):
    root = load_svg(path)
    w, h = svg_dimensions(root)
    iw, ih = image.size
    if abs(w / h - iw / ih) / (w / h) > max(0.01, 1 / min(iw, ih)):
        raise ValueError("cut_svg must have the same aspect ratio as its print canvas")
    root.set("width", str(iw))
    root.set("height", str(ih))
    try:
        rings = next(outlines(root, image.size, strict=True), [])
    except (PathOpsError, ArithmeticError, AttributeError, TypeError) as exc:
        raise ValueError(f"Could not build explicit SVG die line: {exc}") from exc
    if not rings:
        raise ValueError("cut_svg has no usable filled geometry")
    return rings


def prepare_asset(spec, dest, *, trace_profile="auto"):
    source = spec["source"]
    native = source.suffix.lower() == ".svg"
    pixels = spec.get("pixels", 1024)
    cut_resolution = spec.get("cut_resolution", 256)
    mode = spec.get("background", "alpha")
    if native:
        root = load_svg(source)
        image = rasterize(root, pixels)
    else:
        root = None
        image = load_raster(source)
        if "mask" in spec:
            with Image.open(spec["mask"], formats=("PNG",)) as mask:
                if mask.size != image.size or getattr(mask, "n_frames", 1) != 1:
                    raise ValueError(
                        "Mask must be a still PNG matching the oriented source dimensions"
                    )
                image.putalpha(
                    ImageChops.multiply(image.getchannel("A"), mask.convert("L"))
                )
        if "crop" in spec:
            x, y, w, h = spec["crop"]
            if x + w > image.width or y + h > image.height:
                raise ValueError("Crop is outside the oriented image")
            image = image.crop((x, y, x + w, y + h))
        image.thumbnail((pixels, pixels), Image.Resampling.LANCZOS)

    if mode == "flat":
        color = spec.get("background_color", "#ffffff").lstrip("#")
        image.putalpha(
            flat_mask(image, tuple(bytes.fromhex(color)), spec.get("tolerance", 32))
        )
    if mode == "opaque":
        sheet = Image.new("RGBA", image.size, "#f4e5cc")
        image = Image.alpha_composite(sheet, image)
    cut_method, rings = "raster alpha contour", None
    if "cut_svg" in spec:
        rings = supplied_vector(spec["cut_svg"], image)
        cut_method = "explicit SVG die line"
        if not native:
            mask = rasterize(
                cut_document(rings, image.size), max(image.size)
            ).getchannel("A")
            image.putalpha(ImageChops.multiply(image.getchannel("A"), mask))
    elif (
        root is not None
        and mode != "opaque"
        and (rings := preferred_vector(root, image))
    ):
        cut_method = "native SVG paths"
    alpha = image.getchannel("A")
    if mode != "opaque" and not rings and not any(alpha.histogram()[:128]):
        raise ValueError(
            "Image has no transparent cutout. Supply a grayscale PNG mask, use flat background removal, "
            "or opt in to background='opaque' for a rectangular print"
        )
    if rings:
        xx, yy = zip(*(p for ring in rings for p in ring))
        box = (
            max(0, math.floor(min(xx))),
            max(0, math.floor(min(yy))),
            min(image.width, math.ceil(max(xx))),
            min(image.height, math.ceil(max(yy))),
        )
    else:
        box = alpha.point(ALPHA_CUTOFF).getbbox()
    if box is None or min(box[2] - box[0], box[3] - box[1]) < 3:
        raise ValueError("No usable foreground after background removal")
    source_w, source_h = image.size
    image = ImageOps.expand(image.crop(box), border=3, fill=(0, 0, 0, 0))
    if rings:
        loops = [
            [
                ((x - box[0] + 3) / image.width, (y - box[1] + 3) / image.height)
                for x, y in ring
            ]
            for ring in rings
        ]
    elif mode == "opaque":
        cut_method = "rectangular print"
        x, y = 3 / image.width, 3 / image.height
        loops = [[(x, y), (1 - x, y), (1 - x, 1 - y), (x, 1 - y)]]
    else:
        loops = die_line(image.getchannel("A"), cut_resolution)
    path_count, trace_report = None, None
    if root is not None:
        ns = f"{{{SVG}}}"
        ws, hs = str(image.width), str(image.height)
        wrapper = ET.Element(
            ns + "svg",
            {
                "width": ws,
                "height": hs,
                "viewBox": f"{box[0] - 3} {box[1] - 3} {ws} {hs}",
            },
        )
        if mode == "opaque":
            ET.SubElement(
                wrapper,
                ns + "rect",
                {"width": str(source_w), "height": str(source_h), "fill": "#f4e5cc"},
            )
        root.set("x", "0")
        root.set("y", "0")
        wrapper.append(root)
        root = wrapper
        print_png = image
    else:
        root, print_png, path_count, loops, trace_report = trace_with_fidelity(
            image,
            loops,
            spec.get("detail", "ink"),
            trace_profile,
            cut_resolution if cut_method == "raster alpha contour" else None,
        )
    dest.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(
        dest / "print.svg", encoding="utf-8", xml_declaration=True
    )
    print_png.save(dest / "print.png")
    if trace_report is not None:
        image.save(dest / "trace-reference.png")
        trace_report["reference"] = "trace-reference.png"
    ET.ElementTree(
        cut_document(
            [
                [(x * print_png.width, y * print_png.height) for x, y in ring]
                for ring in loops
            ],
            print_png.size,
        )
    ).write(dest / "cut.svg", encoding="utf-8", xml_declaration=True)
    return {
        "png": str(dest / "print.png"),
        "size": print_png.size,
        "cut": loops,
        "cut_method": cut_method,
        "method": "native SVG" if native else "VTracer color + vector die line",
        "ink_paths": path_count,
        **({"trace_fidelity": trace_report} if trace_report is not None else {}),
    }
