"""Strict, path-aware validation for the agent-authored scene manifest."""

import json
import math
from pathlib import Path
import re


ID = re.compile(r"[a-z][a-z0-9_-]{0,63}")
COLOR = re.compile(r"#[0-9a-fA-F]{6}")
LIGHT_MULTIPLIERS = ("key", "fill", "rim")
CONTACT_DISTANCE_M = 0.025
LENS_PROFILES = {"diorama": 47, "environment": 32, "portrait": 85}
AGX_LOOKS = {
    "neutral": "None",
    "medium_high_contrast": "AgX - Medium High Contrast",
    "punchy": "AgX - Punchy",
}
LOOK_PROFILES = {
    "cinematic": ("medium_high_contrast", 2.4, 0.025),
    "neutral": ("neutral", 2.8, 0.0),
}


def require(condition, label, expected):
    if not condition:
        raise ValueError(f"{label}: {expected}")


def fields(value, label, keys, required=""):
    require(isinstance(value, dict), label, "expected an object")
    unknown, missing = (
        set(value) - set(keys.split()),
        set(required.split()) - set(value),
    )
    require(not unknown, label, f"unknown fields: {', '.join(sorted(unknown))}")
    require(not missing, label, f"missing fields: {', '.join(sorted(missing))}")


def num(value, label, lo, hi, integer=False):
    require(
        type(value) is int or (not integer and type(value) is float),
        label,
        "expected an integer" if integer else "expected a number",
    )
    require(lo <= value <= hi, label, f"expected a finite value in [{lo}, {hi}]")
    return value


def vec(value, label, lo: float = -1000, hi: float = 1000, length=3, integer=False):
    require(
        isinstance(value, list) and len(value) == length,
        label,
        f"expected {length} numbers",
    )
    return [num(v, label, lo, hi, integer) for v in value]


def string(value, label, limit=1024):
    require(
        isinstance(value, str)
        and 0 < len(value.strip()) <= limit
        and "\x00" not in value,
        label,
        f"expected nonempty text up to {limit} characters",
    )


def color(value, label):
    require(
        isinstance(value, str) and COLOR.fullmatch(value), label, "expected #RRGGBB"
    )


def choice(value, options, label):
    require(value in options.split(), label, f"choose one of: {options}")


def file_path(value, label, base):
    string(value, label, 4096)
    path = (base / value).resolve()
    require(path.is_file(), label, f"file not found: {path}")
    return path


def ordered_keys(keys, label, fps, frames, first_zero=True):
    require(
        isinstance(keys, list) and 1 <= len(keys) <= 128,
        label,
        "expected 1–128 keyframes",
    )
    previous = 0
    for index, key in enumerate(keys):
        require(isinstance(key, dict) and "t" in key, label, "each keyframe needs t")
        t = num(key["t"], f"{label}[{index}].t", 0, frames / fps)
        frame = frame_at(t, fps, frames)
        require(
            frame > previous and (index > 0 or not first_zero or t == 0),
            label,
            "keyframes must occupy distinct, ascending frames and start at t=0",
        )
        previous = frame


def frame_at(seconds, fps, frames):
    return min(frames, math.floor(seconds * fps + 0.5) + 1)


def shot_lens(camera, key):
    if "lens" in key:
        return key["lens"]
    if "lens" in camera:
        return camera["lens"]
    return LENS_PROFILES[camera.get("lens_profile", "diorama")]


def shot_finish(render, look, camera):
    """Resolve selective look defaults without changing the authored scene."""
    agx, aperture, glow = LOOK_PROFILES[look.get("profile", "cinematic")]
    return (
        look.get("agx_look", agx),
        camera.get("f_stop", aperture),
        render.get("highlight_glow", glow),
    )


def shot_shutter(render):
    if "shutter" in render:
        return render["shutter"]
    if render["engine"] == "eevee":
        return 0
    # Keep shorter exposures per frame for deliberately low-FPS animation.
    return 0.50 if render["fps"] >= 24 else 0.35


def read(path):
    if path.stat().st_size > 1_000_000:
        raise ValueError("Scene manifest exceeds 1 MB")
    data = json.loads(
        path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object
    )
    return validate(data, path.parent)


def unique_object(items):
    obj = dict(items)
    require(len(obj) == len(items), "JSON", "duplicate object keys are not allowed")
    return obj


def validate(data, base):
    fields(
        data,
        "scene",
        "version title brief seed unit_scale render look camera assets objects lights particles audio",
        "version camera objects",
    )
    num(data["version"], "version", 1, 1, True)
    for key in ("title", "brief"):
        if key in data:
            string(data[key], key, 3000)
    num(data.get("seed", 23), "seed", 0, 2**31 - 1, True)
    unit_scale = num(data.setdefault("unit_scale", 0.05), "unit_scale", 0.001, 1)

    render = data.setdefault("render", {})
    fields(
        render,
        "render",
        "canvas width height fps seconds samples engine vignette noise_threshold shutter indirect_clamp highlight_glow lens_dispersion",
    )
    # Keep the legacy framing contract unless widescreen is requested.
    canvas = render.get("canvas", "hd")
    choice(canvas, "hd widescreen", "render.canvas")
    height = 800 if canvas == "widescreen" else 1080
    for key, default in (("width", 1920), ("height", height)):
        val = num(render.setdefault(key, default), f"render.{key}", 64, 4096, True)
        require(val % 2 == 0, f"render.{key}", "must be even for H.264 yuv420p")
    fps = num(render.setdefault("fps", 24), "render.fps", 1, 60, True)
    seconds = num(render.setdefault("seconds", 6), "render.seconds", 1 / fps, 120)
    frames = math.floor(seconds * fps + 0.5)
    num(render.setdefault("samples", 256), "render.samples", 1, 4096, True)
    num(
        render.setdefault("noise_threshold", 0.005),
        "render.noise_threshold",
        0.001,
        0.5,
    )
    choice(render.setdefault("engine", "cycles"), "cycles eevee", "render.engine")
    num(render.setdefault("vignette", 0.20), "render.vignette", 0, 0.7)
    if "shutter" in render:
        num(render["shutter"], "render.shutter", 0, 1)
    if "indirect_clamp" in render:
        num(render["indirect_clamp"], "render.indirect_clamp", 0, 100)
    if "highlight_glow" in render:
        num(render["highlight_glow"], "render.highlight_glow", 0, 0.25)
    if "lens_dispersion" in render:
        num(render["lens_dispersion"], "render.lens_dispersion", 0, 0.01)

    look = data.get("look", {})
    fields(
        look,
        "look",
        "profile ground ground_size world world_strength exposure agx_look haze haze_color haze_anisotropy fiber_strength board_finish lighting contact",
    )
    choice(look.get("profile", "cinematic"), " ".join(LOOK_PROFILES), "look.profile")
    choice(look.get("agx_look", "neutral"), " ".join(AGX_LOOKS), "look.agx_look")
    for key in ("ground", "world", "haze_color"):
        if key in look:
            color(look[key], f"look.{key}")
    for key, lo, hi in (
        ("ground_size", 2, 5000),
        ("world_strength", 0, 10),
        ("exposure", -6, 6),
        ("haze", 0, 0.1),
        ("haze_anisotropy", -1, 1),
        ("fiber_strength", 0, 2),
        ("board_finish", 0, 1),
    ):
        if key in look:
            num(look[key], f"look.{key}", lo, hi)

    if "lighting" in look:
        # Stock rig for this clip. An explicit lights array (even []) takes precedence.
        lighting = look["lighting"]
        fields(lighting, "look.lighting", "rig key fill rim key_size")
        choice(
            lighting.get("rig", "auto"), "auto classic tabletop", "look.lighting.rig"
        )
        for key in LIGHT_MULTIPLIERS:
            if key in lighting:
                num(lighting[key], f"look.lighting.{key}", 0, 4)
        if "key_size" in lighting:
            num(lighting["key_size"], "look.lighting.key_size", 0.25, 4)
    if "contact" in look:
        # Opt-in Cycles material enhancement; distance is in physical meters.
        contact = look["contact"]
        fields(contact, "look.contact", "strength distance_m receivers")
        num(contact.get("strength", 0), "look.contact.strength", 0, 0.3)
        num(
            contact.get("distance_m", CONTACT_DISTANCE_M),
            "look.contact.distance_m",
            0.001,
            0.2,
        )

    camera = data["camera"]
    fields(
        camera,
        "camera",
        "keyframes lens lens_profile f_stop composition_guide",
        "keyframes",
    )
    choice(
        camera.get("lens_profile", "diorama"),
        " ".join(LENS_PROFILES),
        "camera.lens_profile",
    )
    choice(
        camera.get("composition_guide", "thirds"),
        "none thirds center golden",
        "camera.composition_guide",
    )
    if "lens" in camera:
        num(camera["lens"], "camera.lens", 15, 150)
    num(camera.get("f_stop", 2.8), "camera.f_stop", 0, 32)
    ordered_keys(camera["keyframes"], "camera.keyframes", fps, frames)
    for key in camera["keyframes"]:
        fields(key, "camera keyframe", "t position target lens", "t position target")
        position, target = (
            vec(key["position"], "camera.position"),
            vec(key["target"], "camera.target"),
        )
        require(
            math.dist(position, target) >= 0.05,
            "camera",
            "position and target must differ",
        )
        if "lens" in key:
            num(key["lens"], "camera keyframe lens", 15, 150)

    assets = data.get("assets", {})
    require(
        isinstance(assets, dict) and len(assets) <= 64,
        "assets",
        "expected up to 64 named assets",
    )
    for name, asset in assets.items():
        require(
            ID.fullmatch(name),
            "asset id",
            "use lowercase letters, digits, _ and -; start with a letter",
        )
        fields(
            asset,
            f"assets.{name}",
            "source mask crop cut_svg background background_color tolerance detail pixels cut_resolution credit",
            "source",
        )
        asset["source"] = file_path(asset["source"], f"assets.{name}.source", base)
        if asset["source"].suffix.lower() == ".svg":
            require(
                not {
                    "crop",
                    "mask",
                    "background_color",
                    "tolerance",
                    "detail",
                }.intersection(asset)
                and asset.get("background", "alpha") in ("alpha", "opaque"),
                f"assets.{name}",
                "crop/mask/flat-background/trace details are raster-only; edit the SVG or supply a PNG",
            )
        if "mask" in asset:
            asset["mask"] = file_path(asset["mask"], f"assets.{name}.mask", base)
        if "cut_svg" in asset:
            asset["cut_svg"] = file_path(
                asset["cut_svg"], f"assets.{name}.cut_svg", base
            )
            require(
                asset["cut_svg"].suffix.lower() == ".svg",
                f"assets.{name}.cut_svg",
                "expected an SVG file",
            )
        if "crop" in asset:
            crop = vec(asset["crop"], f"assets.{name}.crop", 0, 30000, 4, True)
            require(
                min(crop[2:]) >= 3,
                "crop",
                "width and height must be at least three pixels",
            )
        if "credit" in asset:
            string(asset["credit"], f"assets.{name}.credit", 3000)
        if "background_color" in asset:
            color(asset["background_color"], "background_color")
        choice(asset.get("background", "alpha"), "alpha flat opaque", "background")
        choice(asset.get("detail", "ink"), "fine ink poster", "detail")
        num(asset.get("pixels", 1024), "pixels", 128, 2048, True)
        num(asset.get("cut_resolution", 256), "cut_resolution", 32, 768, True)
        num(asset.get("tolerance", 32), "tolerance", 0, 100, True)

    objects = data["objects"]
    require(
        isinstance(objects, list) and 1 <= len(objects) <= 350,
        "objects",
        "expected 1–350 objects",
    )
    names = set()
    for index, obj in enumerate(objects):
        label = f"objects[{index}]"
        fields(
            obj,
            label,
            "id kind asset position rotation height width thickness dimensions color edge_color back fold sway keyframes board_finish print_relief",
            "id kind position",
        )
        name = obj["id"]
        require(
            isinstance(name, str) and ID.fullmatch(name) and name not in names,
            f"{label}.id",
            "expected a unique lowercase id",
        )
        names.add(name)
        choice(obj["kind"], "cutout box cylinder", f"{label}.kind")
        vec(obj["position"], f"{label}.position")
        vec(obj.get("rotation", [0, 0, 0]), f"{label}.rotation", -720, 720)
        if "board_finish" in obj:
            num(obj["board_finish"], f"{label}.board_finish", 0, 1)
        if "print_relief" in obj:
            relief = num(obj["print_relief"], f"{label}.print_relief", 0, 1)
            require(
                not relief or "asset" in obj,
                f"{label}.print_relief",
                "requires a printed asset",
            )
        for key in ("color", "edge_color"):
            if key in obj:
                color(obj[key], f"{label}.{key}")
        if "asset" in obj:
            require(
                isinstance(obj["asset"], str) and obj["asset"] in assets,
                f"{label}.asset",
                "must name an asset",
            )
        if obj["kind"] == "cutout":
            require(
                "asset" in obj and "dimensions" not in obj,
                label,
                "cutout requires an asset, not dimensions",
            )
            num(
                obj.setdefault("height", 0.12 / unit_scale),
                f"{label}.height",
                0.001,
                1000,
            )
            num(obj.get("width", 1), f"{label}.width", 0.01, 100)
            num(
                obj.setdefault("thickness", 0.0015 / unit_scale),
                f"{label}.thickness",
                0.0001,
                10,
            )
            choice(obj.get("back", "kraft"), "kraft print", f"{label}.back")
        else:
            require(
                "dimensions" in obj
                and not {"width", "height", "thickness", "back", "fold"}.intersection(
                    obj
                ),
                label,
                "box/cylinder requires dimensions; cutout-only fields are not applicable",
            )
            vec(obj["dimensions"], f"{label}.dimensions", 0.001, 300)
        if "fold" in obj:
            fold = obj["fold"]
            fields(fold, f"{label}.fold", "t seconds angle foley", "t")
            t = num(fold["t"], f"{label}.fold.t", 0, (frames - 1) / fps)
            span = num(fold.get("seconds", 0.8), f"{label}.fold.seconds", 1 / fps, 8)
            require(
                t + span <= frames / fps,
                f"{label}.fold",
                "fold must finish inside the clip",
            )
            require(
                frame_at(t, fps, frames) < frame_at(t + span, fps, frames),
                f"{label}.fold",
                "fold start and finish must occupy different rendered frames",
            )
            num(fold.get("angle", 82), f"{label}.fold.angle", 1, 88)
            require(
                type(fold.get("foley", True)) is bool,
                f"{label}.fold.foley",
                "expected true/false",
            )
            require(
                not any(obj.get("rotation", [0, 0, 0])[:2]) and "keyframes" not in obj,
                label,
                "fold requires upright rest rotation (yaw only) and cannot be combined with transform keyframes",
            )
        if "sway" in obj:
            num(obj["sway"], f"{label}.sway", 0, 15)
            require(
                "keyframes" not in obj,
                label,
                "use sway or explicit keyframes, not both",
            )
        if "keyframes" in obj:
            ordered_keys(obj["keyframes"], f"{label}.keyframes", fps, frames)
            for key in obj["keyframes"]:
                fields(key, f"{label} keyframe", "t position rotation", "t position")
                vec(key["position"], f"{label} keyframe position")
                if "rotation" in key:
                    vec(key["rotation"], f"{label} keyframe rotation", -720, 720)

    receivers = look.get("contact", {}).get("receivers", None)
    if "receivers" in look.get("contact", {}):
        require(
            isinstance(receivers, list)
            and len(receivers) <= len(names)
            and all(isinstance(name, str) and name in names for name in receivers)
            and len(set(receivers)) == len(receivers),
            "look.contact.receivers",
            "expected a list of unique scene object IDs",
        )

    if "lights" in data:
        lights = data["lights"]
        require(
            isinstance(lights, list) and len(lights) <= 16,
            "lights",
            "expected an array of up to 16 area lights",
        )
        for light in lights:
            fields(
                light,
                "light",
                "position target color power size",
                "position target power size",
            )
            p, t = (
                vec(light["position"], "light.position"),
                vec(light["target"], "light.target"),
            )
            require(math.dist(p, t) >= 0.05, "light", "position and target must differ")
            color(light.get("color", "#ffffff"), "light.color")
            num(light["power"], "light.power", 0, 100000)
            num(light["size"], "light.size", 0.01, 100)

    particles = data.get("particles", [])
    require(
        isinstance(particles, list) and len(particles) <= 6,
        "particles",
        "expected up to six particle groups",
    )
    for i, group in enumerate(particles):
        label = f"particles[{i}]"
        fields(
            group,
            label,
            "kind count bounds_min bounds_max size speed color space start end",
            "kind",
        )
        space = group.get("space", "world")
        choice(space, "world camera", f"{label}.space")
        bounded = "bounds_min" in group and "bounds_max" in group
        require(
            bounded
            or (space == "camera" and not {"bounds_min", "bounds_max"} & group.keys()),
            label,
            "world space requires both bounds; camera space accepts both or neither",
        )
        choice(group["kind"], "dust petal snow", "particle kind")
        num(group.get("count", 20), "particle count", 0, 120, True)
        num(
            group.get("size", 0.025),
            "particle size",
            0.0001 if space == "camera" else 0.001,
            0.5,
        )
        num(group.get("speed", 0.25), "particle speed", 0, 8)
        if bounded:
            limit = 4 if space == "camera" else 1000
            a = vec(group["bounds_min"], f"{label}.bounds_min", -limit, limit)
            b = vec(group["bounds_max"], f"{label}.bounds_max", -limit, limit)
            require(
                all(x < y for x, y in zip(a, b)),
                label,
                "max must exceed min on every axis",
            )
            if space == "camera":
                require(
                    a[2] >= 0.05,
                    label,
                    "camera depth must be a positive fraction of focus distance (at least 0.05)",
                )
        if "start" in group or "end" in group:
            start = num(group.get("start", 0), f"{label}.start", 0, (frames - 1) / fps)
            end = num(group.get("end", frames / fps), f"{label}.end", 0, frames / fps)
            require(start < end, label, "start must precede end")
        if "color" in group:
            color(group["color"], "particle color")

    audio = data.get("audio", {})
    fields(audio, "audio", "mute score tempo ambience events tracks")
    require(type(audio.get("mute", False)) is bool, "audio.mute", "expected true/false")
    choice(audio.get("score", "gentle"), "gentle wonder dusk none", "audio.score")
    choice(audio.get("ambience", "none"), "wind coast rain none", "audio.ambience")
    num(audio.get("tempo", 72), "tempo", 36, 160)
    events = audio.get("events", [])
    require(
        isinstance(events, list) and len(events) <= 300,
        "audio.events",
        "expected up to 300 events",
    )
    for event in events:
        fields(event, "audio event", "t kind gain pan", "t kind")
        choice(event["kind"], "flap tap rustle chime", "audio event kind")
        num(event["t"], "audio event t", 0, (frames - 0.5) / fps)
        num(event.get("gain", 1), "audio event gain", 0, 2)
        num(event.get("pan", 0), "audio event pan", -1, 1)
    tracks = audio.get("tracks", [])
    require(
        isinstance(tracks, list) and len(tracks) <= 12,
        "audio.tracks",
        "expected up to 12 local tracks",
    )
    for track in tracks:
        fields(track, "audio track", "source role t gain_db loop credit", "source role")
        track["source"] = file_path(track["source"], "audio track source", base)
        choice(track["role"], "music ambience sfx", "audio track role")
        num(track.get("t", 0), "audio track t", 0, (frames - 0.5) / fps)
        num(track.get("gain_db", -12), "audio track gain", -60, 6)
        require(
            type(track.get("loop", False)) is bool,
            "audio track loop",
            "expected true/false",
        )
        if "credit" in track:
            string(track["credit"], "audio track credit", 3000)
    return data, frames
