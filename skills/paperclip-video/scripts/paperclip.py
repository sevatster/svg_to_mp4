#!/usr/bin/env python3
"""Paperclip Video command line: discover, prepare, compare, check layout, preview, render and verify."""

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import clearance
import manifest
import projects
from sound import make_audio

HERE = Path(__file__).resolve().parent


def executable(name, override=None):
    if override:
        path = shutil.which(override) or (
            override if Path(override).is_file() else None
        )
        if not path:
            raise ValueError(f"{name} executable not found: {override}")
        return str(Path(path).resolve())
    if path := shutil.which(name):
        return str(Path(path).resolve())
    if name == "blender":
        matches = []
        for root in {
            os.environ.get("ProgramFiles", "C:/Program Files"),
            os.environ.get("ProgramW6432", "C:/Program Files"),
        }:
            matches.extend(
                (Path(root) / "Blender Foundation").glob("Blender */blender.exe")
            )
        app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
        if matches:
            return str(
                max(
                    matches,
                    key=lambda p: tuple(
                        int(x)
                        for x in p.parent.name.split()[-1].split(".")
                        if x.isdigit()
                    ),
                )
            )
        if app.is_file():
            return str(app)
    raise ValueError(f"{name} not found; install it or pass --{name}")


def run(command):
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise ValueError(
            f"{Path(command[0]).name} exited with status {result.returncode}"
        )


def capture(command):
    result = subprocess.run(command, check=False, capture_output=True)
    if result.returncode:
        detail = result.stderr.decode("utf-8", "replace")[-1500:].strip()
        raise ValueError(
            f"{Path(command[0]).name} exited with status {result.returncode}: {detail}"
        )
    return result.stdout.decode("utf-8", "replace")


def dump(dest, data):
    dest.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )


def doctor(args):
    problems = []
    for tool in ("blender", "ffmpeg", "ffprobe"):
        try:
            path = executable(tool, getattr(args, tool))
            flag = "--version" if tool == "blender" else "-version"
            version = capture([path, flag]).splitlines()[0]
            print(f"{tool}: {version} ({path})")
            if tool == "ffmpeg":
                encoders = capture([path, "-hide_banner", "-encoders"])
                for encoder in ("libx264", "aac"):
                    if not any(
                        line.split()[1:2] == [encoder] for line in encoders.splitlines()
                    ):
                        problems.append(f"FFmpeg is missing the {encoder} encoder")
        except (ValueError, OSError) as exc:
            problems.append(str(exc))
    for package in ("Pillow", "resvg-py", "vtracer", "svgelements", "skia-pathops"):
        try:
            print(f"{package}: {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            problems.append(
                f"{package} missing; install {HERE.parent / 'requirements.txt'}"
            )
    if problems:
        raise ValueError("; ".join(problems))


def assets(data, dest, trace_profile="auto"):
    from art import prepare_asset

    prepared, credits = {}, {}
    for name, asset in data.get("assets", {}).items():
        try:
            built = prepare_asset(
                asset, dest / "assets" / name, trace_profile=trace_profile
            )
        except (ValueError, OSError, ET.ParseError) as exc:
            raise ValueError(f"Asset {name} ({asset['source'].name}): {exc}") from exc
        prepared[name] = built
        origin = asset["source"].with_suffix(asset["source"].suffix + ".source.json")
        credits[name] = {"file": asset["source"].name, "method": built["method"]}
        if "credit" in asset:
            credits[name]["credit"] = asset["credit"]
        if origin.is_file():
            record = json.loads(origin.read_text(encoding="utf-8"))
            for k in ("title", "source_url", "creator", "license", "license_url"):
                if k in record:
                    credits[name][k] = record[k]
    dump(
        dest / "credits.json",
        {
            "images": credits,
            "audio": [
                dict(
                    file=t["source"].name,
                    **({"credit": t["credit"]} if "credit" in t else {}),
                )
                for t in data.get("audio", {}).get("tracks", [])
            ],
        },
    )
    dump(
        dest / "assets.json",
        {
            k: {**v, "png": str(Path(v["png"]).relative_to(dest))}
            for k, v in prepared.items()
        },
    )
    return prepared


def probe(ffprobe, video, job=None, audio=None):
    info = json.loads(
        capture(
            [
                ffprobe,
                "-v",
                "error",
                "-count_frames",
                "-show_streams",
                "-show_format",
                "-of",
                "json",
                str(video),
            ]
        )
    )
    streams = info.get("streams", [])
    pictures = [s for s in streams if s["codec_type"] == "video"]
    sounds = [s for s in streams if s["codec_type"] == "audio"]
    if (
        len(pictures) != 1
        or len(sounds) > 1
        or pictures[0].get("codec_name") != "h264"
        or "mp4" not in info.get("format", {}).get("format_name", "").split(",")
    ):
        raise ValueError(
            "Expected a single H.264 video and at most one audio stream in an MP4"
        )
    v = pictures[0]
    if v.get("pix_fmt") != "yuv420p" or int(v.get("nb_read_frames", 0)) < 1:
        raise ValueError("Expected decodable yuv420p video frames")
    if sounds and (
        sounds[0].get("codec_name"),
        sounds[0].get("sample_rate"),
        sounds[0].get("channels"),
    ) != ("aac", "48000", 2):
        raise ValueError("Expected 48 kHz stereo AAC audio")
    if job:
        render = job["render"]
        expected = (
            render["width"],
            render["height"],
            job["frames"],
            f"{render['fps']}/1",
        )
        actual = (
            v["width"],
            v["height"],
            int(v["nb_read_frames"]),
            v["avg_frame_rate"],
        )
        duration = job["frames"] / render["fps"]
        if (
            actual != expected
            or abs(float(v["duration"]) - duration) > 0.001
            or bool(sounds) != audio
        ):
            raise ValueError(
                f"Output verification failed: expected {expected} and audio={audio}, got {actual} and audio={bool(sounds)}"
            )
        if sounds and abs(float(sounds[0]["duration"]) - duration) > 0.05:
            raise ValueError(
                "Output verification failed: audio and video durations differ"
            )
    return info


def encode(job, dest, ffmpeg, ffprobe):
    folder = dest / "frames"
    frames = job["frames"]
    if missing := [
        f for f in range(1, frames + 1) if not (folder / f"frame_{f:04d}.png").is_file()
    ]:
        raise ValueError(
            f"Missing Blender frames: {missing[:12]} ({len(missing)} total); video was not encoded"
        )
    final, temp = dest / "clip.mp4", dest / "clip.encoding.mp4"
    if final.exists():
        raise FileExistsError(f"Refusing to overwrite {final}")
    wav = dest / "mix.wav"
    has_audio = make_audio(job, wav, ffmpeg)
    fps = job["render"]["fps"]
    filters = []
    if strength := job["render"]["vignette"]:
        filters.append(f"vignette=angle={strength}")
    filters.append("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
    audio_input = ["-i", str(wav)] if has_audio else []
    audio_flags = (
        ["-map", "1:a:0", "-c:a", "aac", "-b:a", "192k"] if has_audio else ["-an"]
    )
    # Use the frame directory as cwd: '%' in a user-supplied directory is not an image2 pattern.
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "warning",
            "-y",
            "-framerate",
            str(fps),
            "-start_number",
            "1",
            "-i",
            "frame_%04d.png",
            *audio_input,
            "-map",
            "0:v:0",
            *audio_flags,
            "-vf",
            ",".join(filters),
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-t",
            f"{frames / fps:.9f}",
            "-movflags",
            "+faststart",
            "-color_primaries",
            "bt709",
            "-colorspace",
            "bt709",
            "-color_trc",
            "iec61966-2-1",
            "-color_range",
            "tv",
            str(temp),
        ],
        cwd=folder,
        check=False,
    )
    if result.returncode:
        raise ValueError(
            f"FFmpeg exited with status {result.returncode}; Blender frames remain in {folder}"
        )
    info = probe(ffprobe, temp, job, has_audio)
    info["format"]["filename"] = final.name
    temp.replace(final)
    dump(dest / "probe.json", info)
    return final


MAX_CAMERA_BEAT_FRAMES = 32


def camera_beat_frames(camera, fps, count):
    """Preview both sides of adjacent keys and integer midpoints of longer moves."""
    keys = sorted(
        {
            1,
            count,
            *(manifest.frame_at(k["t"], fps, count) for k in camera["keyframes"]),
        }
    )
    samples = sorted(
        {*keys, *((a + b) // 2 for a, b in zip(keys, keys[1:]) if b - a > 1)}
    )
    if len(samples) > MAX_CAMERA_BEAT_FRAMES:
        raise ValueError(
            f"--camera-beats selects {len(samples)} frames (limit {MAX_CAMERA_BEAT_FRAMES}); "
            "use --at for focused shot intervals"
        )
    return samples


def launch(args):
    source = args.scene.resolve()
    if args.command == "encode":
        out = args.out.resolve()
        existing = json.loads((out / "job.json").read_text(encoding="utf-8"))
        # Resume against the frozen settings, even if the source artwork was moved.
        if (
            not isinstance(existing, dict)
            or existing.get("mode") != "render"
            or existing.get("manifest_source") != str(source)
        ):
            raise ValueError(
                "Output must be an existing full render job for the same manifest path"
            )
        print(
            encode(
                existing,
                out,
                executable("ffmpeg", args.ffmpeg),
                executable("ffprobe", args.ffprobe),
            )
        )
        return
    data, count = manifest.read(source)
    data["frames"] = count
    if args.command == "validate":
        print(
            f"Valid scene: {count} frames at {data['render']['fps']} fps; {len(data['objects'])} objects"
        )
        return
    out = args.out.resolve()
    trace_profile = getattr(args, "trace_profile", None)
    if trace_profile is not None:
        from art import TRACE_PROFILES

        if trace_profile not in TRACE_PROFILES:
            raise ValueError(
                f"--trace-profile must be one of: {', '.join(TRACE_PROFILES)}"
            )
    blender = ffmpeg = ffprobe = None
    if args.command != "prepare":
        blender = executable("blender", args.blender)
        if args.device and data["render"]["engine"] != "cycles":
            raise ValueError("--device is only available with Cycles")
        if args.threads is not None and not 1 <= args.threads <= 1024:
            raise ValueError("--threads must be 1–1024")
        data["threads"], data["device"] = args.threads, args.device
    if args.command == "render":
        ffmpeg, ffprobe = (
            executable("ffmpeg", args.ffmpeg),
            executable("ffprobe", args.ffprobe),
        )
    if args.command == "preview":
        if args.scale is not None:
            if not 0.1 <= args.scale <= 1:
                raise ValueError("--scale must be 0.1–1")
            scale = max(
                args.scale, 64 / min(data["render"]["width"], data["render"]["height"])
            )
            for key in ("width", "height"):
                data["render"][key] = max(
                    64, 2 * round(data["render"][key] * scale / 2)
                )
        if args.samples is not None:
            data["render"]["samples"] = manifest.num(
                args.samples, "--samples", 1, 1024, True
            )
        fps = data["render"]["fps"]
        if args.camera_beats:
            data["preview_frames"] = camera_beat_frames(data["camera"], fps, count)
        else:
            at = (
                args.at
                if args.at is not None
                else [0, (count - 1) / (2 * fps), (count - 1) / fps]
            )
            if any(not math.isfinite(t) or not 0 <= t <= count / fps for t in at):
                raise ValueError("Preview times must be within the clip")
            data["preview_frames"] = sorted(
                {manifest.frame_at(t, fps, count) for t in at}
            )
    out.mkdir(parents=True, exist_ok=False)
    data["prepared_assets"] = assets(data, out, trace_profile or "auto")
    if args.command == "prepare":
        print(out)
        return
    data["mode"], data["manifest_source"] = args.command, str(source)
    dump(out / "job.json", data)
    (out / "frames").mkdir()
    assert blender is not None
    run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "2",
            "--python",
            str(HERE / "blender_scene.py"),
            "--",
            str(out / "job.json"),
        ]
    )
    if args.command == "render":
        assert ffmpeg is not None and ffprobe is not None
        print(encode(data, out, ffmpeg, ffprobe))
    else:
        for frame in data["preview_frames"]:
            path = out / f"preview_{frame:04}.png"
            if not path.is_file():
                raise ValueError(f"Blender did not produce {path}")
            print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser(
        "init", help="Create a new named project without overwriting prior projects"
    )
    init.add_argument("title")
    tools = commands.add_parser(
        "tools", help="List tested reusable helpers stored in this workspace"
    )
    tools.add_argument("--query", default="")
    tool_add = commands.add_parser(
        "tool-add",
        help="Register a reviewed standalone Python helper without running it",
    )
    tool_add.add_argument("name")
    tool_add.add_argument("script", type=Path)
    tool_add.add_argument("--description", required=True)
    tool_add.add_argument("--usage", required=True)
    tool_add.add_argument("--verified-by", required=True)
    for command in (init, tools, tool_add):
        command.add_argument(
            "--root",
            type=Path,
            default=Path.cwd(),
            help="Workspace directory (default: current directory)",
        )
    commands.add_parser(
        "doctor", help="Report local runtime and video encoder availability"
    )
    search = commands.add_parser(
        "search",
        help="List Commons candidates and optionally save a thumbnail contact sheet",
    )
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=12)
    search.add_argument(
        "--preview-dir",
        type=Path,
        help="New directory for a numbered thumbnail contact sheet",
    )
    download = commands.add_parser(
        "download",
        help="Download an approved Commons File: title and save its provenance",
    )
    download.add_argument("title")
    download.add_argument("--out", required=True, type=Path)
    verify = commands.add_parser("verify", help="Probe an existing H.264/AAC MP4")
    verify.add_argument("video", type=Path)
    verify.add_argument("--ffprobe")
    compare = commands.add_parser(
        "compare", help="Compare a local SVG with a local raster or SVG reference"
    )
    compare.add_argument("svg", type=Path, help="Authored or traced SVG to review")
    compare.add_argument("reference", type=Path, help="Local raster or SVG reference")
    compare.add_argument(
        "--out", type=Path, required=True, help="New comparison directory"
    )
    compare.add_argument(
        "--pixels",
        type=int,
        default=1024,
        help="Reference canvas long edge (32–2048; default: 1024)",
    )
    layout = commands.add_parser(
        "layout", help="Check annotated shot layout against a reference still"
    )
    layout.add_argument("reference", type=Path, help="Local reference raster still")
    layout.add_argument("candidate", type=Path, help="Actual candidate raster frame")
    layout.add_argument(
        "annotations", type=Path, help="Paired JSON sidecar (schema in layout.py)"
    )
    layout.add_argument(
        "--out", type=Path, required=True, help="New layout review directory"
    )
    clearance.add_command(commands)
    for name in ("validate", "prepare", "preview", "render", "encode"):
        cmd = commands.add_parser(name)
        cmd.add_argument("scene", type=Path)
        if name != "validate":
            cmd.add_argument("--out", required=True, type=Path)
        if name in {"prepare", "preview", "render"}:
            cmd.add_argument(
                "--trace-profile",
                metavar="PROFILE",
                help="Raster trace: auto (default), baseline (legacy), refinement, or verification",
            )
        if name in {"preview", "render"}:
            cmd.add_argument("--blender")
            cmd.add_argument(
                "--device", choices=["CUDA", "OPTIX", "HIP", "ONEAPI", "METAL"]
            )
            cmd.add_argument("--threads", type=int)
        if name == "preview":
            times = cmd.add_mutually_exclusive_group()
            times.add_argument("--at", type=float, nargs="+")
            times.add_argument(
                "--camera-beats",
                action="store_true",
                help="Review the camera keys, motion midpoints, and clip boundaries (up to 32 frames)",
            )
            cmd.add_argument("--samples", type=int, default=12)
            cmd.add_argument("--scale", type=float, default=0.5)
        if name in {"encode", "render"}:
            cmd.add_argument("--ffmpeg")
            cmd.add_argument("--ffprobe")
    for tool in ("blender", "ffmpeg", "ffprobe"):
        commands.choices["doctor"].add_argument(f"--{tool}")
    args = parser.parse_args()
    try:
        if args.command == "init":
            print(projects.new_project(args.title, args.root))
        elif args.command == "tools":
            print(json.dumps(projects.list_tools(args.root, args.query), indent=2))
        elif args.command == "tool-add":
            record = projects.add_tool(
                args.root,
                args.name,
                args.script,
                args.description,
                args.usage,
                args.verified_by,
            )
            print(json.dumps(record, indent=2))
        elif args.command in {"search", "download"}:
            from sources import download, search

            output = (
                search(args.query, args.limit, args.preview_dir)
                if args.command == "search"
                else download(args.title, args.out)
            )
            # ASCII escape makes JSON portable even on redirected Windows consoles.
            print(json.dumps(output, indent=2))
        elif args.command == "doctor":
            doctor(args)
        elif args.command == "compare":
            from fidelity import compare_files

            out = args.out.resolve()
            compare_files(
                args.svg.resolve(), args.reference.resolve(), out, args.pixels
            )
            print(out / "report.json")
        elif args.command == "layout":
            from layout import compare_layout

            out = args.out.resolve()
            compare_layout(
                args.reference.resolve(),
                args.candidate.resolve(),
                args.annotations.resolve(),
                out,
            )
            print(out / "report.json")
        elif args.command == "verify":
            print(
                json.dumps(
                    probe(executable("ffprobe", args.ffprobe), args.video.resolve()),
                    indent=2,
                )
            )
        elif args.command == "clearance":
            print(clearance.run_review(args, executable("blender", args.blender)))
        else:
            launch(args)
    except (OSError, ValueError, ET.ParseError, ImportError) as exc:
        print(f"Paperclip Video: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
