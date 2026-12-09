"""Wikimedia Commons candidate discovery and explicit, provenance-first download."""

from html import unescape
from io import BytesIO
from pathlib import Path
import json
import re
import time
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image, ImageDraw, ImageFont

from art import ART_LIMIT, SVG_LIMIT, load_raster, safe_svg

API = "https://commons.wikimedia.org/w/api.php"
MIMES = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
    "image/svg+xml": ".svg",
}
UA = "PaperclipVideo/1.0 (Agent Skills; interactive Wikimedia Commons image search)"


def allowed(url, hosts):
    if not isinstance(url, str):
        return False
    try:
        u = urlsplit(url)
        return (
            u.scheme == "https"
            and u.hostname in hosts
            and u.port in {None, 443}
            and not (u.username or u.password)
        )
    except ValueError:
        return False


def fetch(url, hosts, limit, accept="*/*") -> bytes:
    class HostRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            if not allowed(newurl, hosts):
                raise ValueError("Unexpected download redirect")
            return super().redirect_request(req, fp, code, msg, headers, newurl)

    if not allowed(url, hosts):
        raise ValueError(
            "Unexpected source host; acquire the approved image as a local file instead"
        )
    opener = build_opener(HostRedirect())
    request = Request(url, headers={"User-Agent": UA, "Accept": accept})
    for attempt in range(2):
        try:
            with opener.open(request, timeout=18) as response:
                data = response.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("Source exceeds the download size limit")
                return bytes(data)
        except HTTPError as exc:
            if exc.code not in {429, 502, 503, 504} or attempt:
                raise
            if exc.headers.get("Retry-After") and exc.headers["Retry-After"] not in {
                "0",
                "1",
                "2",
            }:
                raise
            time.sleep(2)
    raise RuntimeError("Download retry loop ended unexpectedly")


def plain(text):
    return " ".join(unescape(re.sub(r"<[^>]*>", " ", text)).split())


def api_query(query):
    params = dict(
        action="query",
        prop="imageinfo",
        iiprop="url|mime|size|extmetadata",
        iiurlwidth="640",
        iiextmetadatafilter="LicenseShortName|LicenseUrl|Artist|Restrictions|Attribution|Copyrighted",
        format="json",
        formatversion="2",
        **query,
    )
    result = json.loads(
        fetch(
            f"{API}?{urlencode(params)}",
            {"commons.wikimedia.org"},
            2_000_000,
            "application/json",
        )
    )
    if "error" in result:
        raise ValueError(
            f"Commons API: {result['error'].get('info', 'unknown API error')}"
        )
    return result.get("query", {}).get("pages", [])


def candidate(page):
    info = (page.get("imageinfo") or [{}])[0]
    if info.get("mime") not in MIMES:
        return None
    meta = info.get("extmetadata", {})

    def value(key):
        return plain(meta.get(key, {}).get("value", ""))

    license_name = value("LicenseShortName")
    allowed_license = bool(
        re.fullmatch(
            r"(?:Public domain|CC0(?: 1\.0)?|CC BY [1-4]\.0(?: [A-Z]{2})?)",
            license_name,
            re.I,
        )
    )
    restrictions = value("Restrictions")
    license_url = value("LicenseUrl")
    if license_name.upper().startswith("CC BY") and not license_url:
        allowed_license = False
    return {
        "title": page["title"],
        "source_url": info.get("descriptionurl"),
        "preview_url": info.get("thumburl"),
        "download_url": info.get("url"),
        "mime": info["mime"],
        "width": info.get("width"),
        "height": info.get("height"),
        "license": license_name or "unknown",
        "license_url": license_url,
        "creator": value("Attribution") or value("Artist"),
        "restrictions": restrictions,
        "eligible": allowed_license and not restrictions,
        "search_rank": page.get("index", 0),
    }


def search(query, limit, preview_dir=None):
    if not query.strip() or len(query) > 300 or not 1 <= limit <= 30:
        raise ValueError(
            "Use a nonempty query up to 300 characters and a limit of 1–30"
        )
    pages = api_query(
        dict(generator="search", gsrnamespace=6, gsrsearch=query, gsrlimit=limit)
    )
    found = [entry for page in pages if (entry := candidate(page)) is not None]
    ordered = sorted(
        found, key=lambda entry: (not entry["eligible"], entry["search_rank"])
    )
    if preview_dir is not None:
        save_previews(ordered, Path(preview_dir).resolve())
    return ordered


def save_previews(candidates, dest):
    """Save a numbered visual shortlist; never treat review thumbnails as print assets."""
    dest.mkdir(parents=True, exist_ok=False)
    selected = [
        (i, entry)
        for i, entry in enumerate(candidates, 1)
        if entry.get("eligible") and entry.get("preview_url")
    ][:8]
    if selected:
        tile_w, tile_h, cols = 310, 258, min(3, len(selected))
        rows = (len(selected) + cols - 1) // cols
        sheet = Image.new("RGB", (tile_w * cols, tile_h * rows), "#1e2529")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=15)
        for tile, (index, entry) in enumerate(selected):
            x, y = (tile % cols) * tile_w, (tile // cols) * tile_h
            try:
                data = fetch(
                    entry["preview_url"],
                    {"thumb.wikimedia.org", "upload.wikimedia.org"},
                    3_000_000,
                    "image/png,image/jpeg,image/webp",
                )
                with Image.open(BytesIO(data), formats=("PNG", "JPEG", "WEBP")) as src:
                    if (
                        src.width * src.height > 4_000_000
                        or getattr(src, "n_frames", 1) != 1
                    ):
                        raise ValueError("Preview is too large or not a still")
                    im = src.convert("RGBA")
                preview = dest / f"{index:02}.png"
                im.save(preview)
                entry["local_preview"] = str(preview)
                im.thumbnail((tile_w - 20, 198), Image.Resampling.LANCZOS)
                sheet.paste(
                    im, (x + (tile_w - im.width) // 2, y + (208 - im.height) // 2), im
                )
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                entry["preview_error"] = str(exc)
                draw.text(
                    (x + 12, y + 98),
                    "Preview unavailable; see source page",
                    fill="#e3bd89",
                    font=font,
                )
            title = entry["title"].removeprefix("File:")
            text = f"{index:02}  {title}"
            suffix = ""
            while draw.textlength(text + suffix, font=font) > tile_w - 22:
                text, suffix = text[:-1], "…"
            draw.text((x + 12, y + 215), text + suffix, fill="#f0e3cf", font=font)
            draw.text((x + 12, y + 235), entry["license"], fill="#a8c4bf", font=font)
        sheet.save(dest / "contact-sheet.png")
    (dest / "candidates.json").write_text(
        json.dumps(candidates, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def download(title, dest):
    if not title.startswith("File:") or "|" in title or len(title) > 300:
        raise ValueError("Use a single exact Commons title starting with File:")
    pages = api_query(dict(titles=title, redirects=1))
    entry = candidate(pages[0]) if pages else None
    if not entry or not entry["eligible"]:
        raise ValueError(
            "Asset not found or not eligible for automatic download (CC0, PD or CC BY, no flagged restrictions)"
        )
    suffix = MIMES[entry["mime"]]
    if dest.suffix.lower() != suffix and not (
        suffix == ".jpg" and dest.suffix.lower() == ".jpeg"
    ):
        raise ValueError(f"Output extension must match the file type: {suffix}")
    sidecar = dest.with_suffix(dest.suffix + ".source.json")
    if dest.exists() or sidecar.exists():
        raise FileExistsError(f"Refusing to overwrite {dest} or its source record")
    data = fetch(
        entry["download_url"],
        {"upload.wikimedia.org"},
        SVG_LIMIT if suffix == ".svg" else ART_LIMIT,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as out:
        out.write(data)
    try:
        if suffix == ".svg":
            safe_svg(data.decode("utf-8-sig"))
        else:
            load_raster(dest)
        entry["file"] = Path(dest).name
        with sidecar.open("x", encoding="utf-8") as out:
            json.dump(entry, out, ensure_ascii=False, indent=2)
    except Exception:
        dest.unlink()
        raise
    return entry
