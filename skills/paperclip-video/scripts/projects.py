"""Collision-safe project roots and a workspace-local catalog of tested helpers."""

from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

MAX_TOOL_BYTES = 256 * 1024
RESERVED = {"con", "prn", "aux", "nul", "clock"} | {
    f"{p}{i}" for p in ("com", "lpt") for i in range(10)
}
TOOL_ID = re.compile(r"[a-z][a-z0-9-]{0,55}")


def clean_text(value, label, limit):
    if not value.strip() or len(value) > limit or "\x00" in value:
        raise ValueError(f"{label} must be nonempty and at most {limit} characters")
    return value.strip()


def slugify(title):
    slug = re.sub(
        r"[^a-z0-9]+",
        "-",
        unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower(),
    )
    slug = slug.strip("-")[:64].rstrip("-") or "paperclip-project"
    return f"paperclip-{slug}" if slug in RESERVED else slug


def write_json(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, ensure_ascii=False)
        out.write("\n")


def new_project(title, root):
    title = clean_text(title, "project title", 200)
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Project root must be an existing directory")
    stem = slugify(title)
    for sequence in range(1, 10000):
        suffix = "" if sequence == 1 else f"-{sequence:02d}"
        path = root / (stem[: 64 - len(suffix)].rstrip("-") + suffix)
        try:
            path.mkdir()  # Atomic reservation; files, folders and symlinks all count as taken.
        except FileExistsError:
            continue
        (path / "sources").mkdir()
        write_json(
            path / "project.json",
            {
                "title": title,
                "project": path.name,
                "scene": "scene.json",
                "brief": "brief.md",
            },
        )
        (path / "brief.md").write_text(
            f"# {' '.join(title.split())}\n\n", encoding="utf-8"
        )
        return path
    raise ValueError("Could not reserve a project name; choose a different title")


def catalog(root):
    root = Path(root).resolve(strict=True)
    path = root / ".paperclip-video" / "tools"
    if not root.is_dir() or any(
        p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction())
        for p in (path, path.parent)
    ):
        raise ValueError("Tool catalog must be a real directory inside the workspace")
    return path


def add_tool(root, name, script, description, usage, verified_by):
    if not TOOL_ID.fullmatch(name) or name in RESERVED:
        raise ValueError("Tool name must be a lowercase slug starting with a letter")
    script = Path(script).resolve(strict=True)
    description = clean_text(description, "description", 500)
    usage = clean_text(usage, "usage", 1000)
    verified_by = clean_text(verified_by, "verification record", 1000)
    if (
        script.suffix.lower() != ".py"
        or not script.is_file()
        or script.stat().st_size > MAX_TOOL_BYTES
    ):
        raise ValueError("Register a standalone .py file up to 256 KiB")
    body = script.read_bytes()
    if not body.strip():
        raise ValueError("Helper script is empty")
    try:
        compile(
            body, str(script), "exec"
        )  # Parse only; never import/execute a registered helper here.
    except SyntaxError as exc:
        raise ValueError(
            f"Helper does not compile: {exc.msg} (line {exc.lineno})"
        ) from exc
    folder = catalog(root) / name
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "tool.py").open("xb") as out:
        out.write(body)
    record = {
        "name": name,
        "description": description,
        "usage": usage,
        "verified_by": verified_by,
        "sha256": sha256(body).hexdigest(),
    }
    write_json(folder / "tool.json", record)
    return {**record, "path": str(folder / "tool.py")}


def list_tools(root, query=""):
    path = catalog(root)
    if not path.exists():
        return []
    results = []
    for folder in sorted(path.iterdir()):
        if (
            not (TOOL_ID.fullmatch(folder.name) and folder.is_dir())
            or folder.resolve().parent != path
        ):
            continue
        meta, script = folder / "tool.json", folder / "tool.py"
        if not meta.is_file() or meta.is_symlink() or meta.stat().st_size > 16 * 1024:
            continue
        try:
            record = json.loads(meta.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        keys = ("name", "description", "usage", "verified_by", "sha256")
        if (
            not isinstance(record, dict)
            or any(not isinstance(record.get(k), str) for k in keys)
            or record["name"] != folder.name
        ):
            continue
        words = query.casefold().split()
        text = " ".join(record[k] for k in ("name", "description", "usage")).casefold()
        if any(word not in text for word in words):
            continue
        ready = (
            script.is_file()
            and not script.is_symlink()
            and script.stat().st_size <= MAX_TOOL_BYTES
            and sha256(script.read_bytes()).hexdigest() == record["sha256"]
        )
        results.append(
            {
                **{k: record[k] for k in keys},
                "path": str(script),
                "status": "registered" if ready else "changed-or-missing",
            }
        )
    return results
