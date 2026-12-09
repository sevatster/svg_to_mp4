"""Host runner for a read-only review of named prop pairs in a local .blend.

Sidecar: {"version": 1, "pairs": [{"objects": ["Cape", "Door"],
"frames": [1, 24], "step": 2, "min_clearance": 0.002,
"physical": true, "screen": "triangles", "note": "Check the swing"}]}.
Exactly one inclusive interval: frames (Blender numbers) or seconds (from the
first frame, nearest eligible frame, half up). By default samples follow the
saved exposure stride; --include-unexposed uses every integer timeline frame
and timeline seconds. step counts eligible frames and defaults to 1; the last
eligible frame of the interval is included. --dense forces step 1.
min_clearance is in Blender units (default 0, check contact only). physical
defaults to true. screen defaults to triangles; alternatives: bbox or off.
Omit intended attachments or disable the relevant check and record why in note.

Writes report.json to a new directory. Start with summary.flag_counts and each
pair's flag_frames. A null surface_distance means no hit within the requested
search distance; zero means contact within tolerance. Screen areas are fractions
of the full camera frame. triangle_overlap_area is one overlapping polygon pair,
not total occluded area. front_object is only set for separated depth ranges.
Review flags are diagnostics and do not change the successful command exit code.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
MAX_BYTES = 64 * 1024
MAX_PAIRS = 32
MAX_SAMPLES = 10_000


def add_command(commands):
    cmd = commands.add_parser(
        "clearance",
        help="Check physical and camera overlap in a packed local .blend",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    cmd.add_argument("blend", type=Path)
    cmd.add_argument("pairs", type=Path, help="Reviewed pair sidecar (JSON)")
    cmd.add_argument("--out", type=Path, required=True, help="New report directory")
    cmd.add_argument(
        "--dense",
        action="store_true",
        help="Ignore pair step; check every eligible frame in each interval",
    )
    cmd.add_argument(
        "--include-unexposed",
        action="store_true",
        help="Check the integer timeline, ignoring the saved render stride",
    )
    cmd.add_argument("--blender", help="Override Blender executable")


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _number(value, low, high):
    return type(value) in (int, float) and low <= value <= high


def read_pairs(path):
    if not path.is_file():
        raise ValueError(f"Expected a local pair sidecar file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Pair sidecar exceeds 64 KiB")
    try:
        data = json.loads(
            raw.decode("utf-8-sig"),
            object_pairs_hook=_unique,
            parse_constant=_invalid_constant,
        )
    except RecursionError as exc:
        raise ValueError("Pair sidecar is nested too deeply") from exc
    if (
        not isinstance(data, dict)
        or data.keys() != {"version", "pairs"}
        or type(data["version"]) is not int
        or data["version"] != 1
    ):
        raise ValueError('Expected a sidecar with exactly "version": 1 and "pairs"')
    pairs = data["pairs"]
    if not isinstance(pairs, list) or not 1 <= len(pairs) <= MAX_PAIRS:
        raise ValueError(f"Expected 1–{MAX_PAIRS} reviewed pairs")
    seen = set()
    allowed = {
        "objects",
        "frames",
        "seconds",
        "step",
        "min_clearance",
        "physical",
        "screen",
        "note",
    }
    result = []
    for i, pair in enumerate(pairs, 1):
        label = f"Pair {i}"
        if not isinstance(pair, dict) or pair.keys() - allowed:
            raise ValueError(f"{label}: expected a pair object with known fields only")
        names = pair.get("objects")
        if (
            not isinstance(names, list)
            or len(names) != 2
            or not all(
                isinstance(n, str)
                and n.strip()
                and len(n) <= 255
                and "\0" not in n
                and not any(0xD800 <= ord(c) <= 0xDFFF for c in n)
                for n in names
            )
            or names[0] == names[1]
        ):
            raise ValueError(
                f"{label}: objects must be two distinct Blender object names"
            )
        units = pair.keys() & {"frames", "seconds"}
        if len(units) != 1:
            raise ValueError(f"{label}: provide exactly one of frames or seconds")
        unit = units.pop()
        interval = pair[unit]
        valid = (
            (lambda x: type(x) is int and -1_048_574 <= x <= 1_048_574)
            if unit == "frames"
            else (lambda x: _number(x, 0, 1_000_000_000))
        )
        if (
            not isinstance(interval, list)
            or len(interval) != 2
            or not all(map(valid, interval))
            or interval[0] > interval[1]
        ):
            raise ValueError(
                f"{label}: {unit} must be a finite, ascending [start, end] interval"
            )
        key = (tuple(sorted(names)), unit, *interval)
        if key in seen:
            raise ValueError(f"{label}: duplicate object pair and interval")
        seen.add(key)
        step, gap = pair.get("step", 1), pair.get("min_clearance", 0)
        if type(step) is not int or not 1 <= step <= MAX_SAMPLES:
            raise ValueError(f"{label}: step must be an integer in 1–{MAX_SAMPLES}")
        if not _number(gap, 0, 1_000):
            raise ValueError(f"{label}: min_clearance must be in 0–1000 Blender units")
        physical, screen = pair.get("physical", True), pair.get("screen", "triangles")
        if type(physical) is not bool or screen not in ("triangles", "bbox", "off"):
            raise ValueError(
                f"{label}: expected boolean physical and triangles, bbox or off for screen"
            )
        if not physical and (screen == "off" or gap != 0):
            raise ValueError(
                f"{label}: need an enabled check; min_clearance requires physical"
            )
        note = pair.get("note", "")
        if not isinstance(note, str) or len(note) > 500:
            raise ValueError(
                f"{label}: note must be a string of at most 500 characters"
            )
        result.append(
            dict(
                objects=names,
                **{unit: interval},
                step=step,
                min_clearance=gap,
                physical=physical,
                screen=screen,
                note=note,
            )
        )
    return result


def schedule(pairs, first, last, stride, fps, dense=False, *, include_unexposed=False):
    """Resolve intervals to eligible exposures or timeline poses, within budget."""
    if first > last or stride < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid scene render range or FPS")
    if include_unexposed:
        stride = 1
    last_index = (last - first) // stride
    total, jobs = 0, {}
    for i, pair in enumerate(pairs):
        if "frames" in pair:
            low, high = pair["frames"]
            if (
                low < first
                or high > last
                or any((f - first) % stride for f in (low, high))
            ):
                raise ValueError(
                    f"Pair {i + 1}: endpoints must be eligible frames ({first}–{last}, stride {stride})"
                )
            start, end = (low - first) // stride, (high - first) // stride
        else:
            low, high = pair["seconds"]
            # Seconds are playback time: one output image per 1/fps, even with frame_step.
            if high > (last_index + 1) / fps:
                raise ValueError(
                    f"Pair {i + 1}: seconds exceed the rendered clip duration"
                )
            start, end = (
                min(last_index, math.floor(t * fps + 0.5)) for t in (low, high)
            )
        step = 1 if dense else pair["step"]
        count, remainder = divmod(end - start, step)
        total += count + 1 + bool(remainder)
        if total > MAX_SAMPLES:
            raise ValueError(
                f"Review exceeds {MAX_SAMPLES:,} pair-frame samples; shorten intervals or increase step"
            )
        for index in range(start, end + 1, step):
            jobs.setdefault(first + index * stride, []).append(i)
        if remainder:
            jobs.setdefault(first + end * stride, []).append(i)
    return jobs


def run_review(args, blender):
    blend, out = args.blend.resolve(), args.out.absolute()
    if blend.suffix.lower() != ".blend" or not blend.is_file():
        raise ValueError(f"Expected an existing local .blend: {blend}")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {out}")
    pairs = read_pairs(args.pairs.resolve())
    with tempfile.TemporaryDirectory(prefix="paperclip-clearance-") as directory:
        request, report = (
            Path(directory) / name for name in ("request.json", "report.json")
        )
        request.write_text(
            json.dumps(
                {
                    "blend": str(blend),
                    "pairs": pairs,
                    "dense": args.dense,
                    "include_unexposed": args.include_unexposed,
                }
            ),
            encoding="utf-8",
        )
        try:
            result = subprocess.run(
                [
                    blender,
                    "--background",
                    "--factory-startup",
                    "--disable-autoexec",
                    str(blend),
                    "--python-exit-code",
                    "2",
                    "--python",
                    str(HERE / "clearance_blender.py"),
                    "--",
                    str(request),
                    str(report),
                ],
                capture_output=True,
                timeout=300,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError(
                "Clearance review exceeded 300 seconds; use shorter intervals or simpler meshes"
            ) from exc
        if result.returncode or not report.is_file():
            detail = (
                b"\n".join((result.stdout, result.stderr))
                .decode("utf-8", "replace")
                .strip()[-2500:]
            )
            raise ValueError(
                f"Blender did not complete the clearance report (exit {result.returncode}): {detail}"
            )
        out.mkdir(parents=True, exist_ok=False)
        dest = out / "report.json"
        with dest.open("xb") as output:
            output.write(report.read_bytes())
    return dest
