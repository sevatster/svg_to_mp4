# Paperclip Video

An installable agent skill for turning a brief into a Blender-rendered MP4 that looks like a photographed paper diorama. The agent interprets the brief and selects artwork; the bundled Python pipeline traces and prepares prints, generates a packed Blender project, and renders, mixes and verifies the video.

## Install and invoke

1. Copy the entire [`skills/paperclip-video/`](skills/paperclip-video/) directory into your agent's skills directory, keeping its name. For example, use `.claude/skills/` for a Claude Code project or `.agents/skills/` for a Codex project. Reload the agent if it already started. You can also point an agent directly to `skills/paperclip-video/SKILL.md`.
2. Install Python 3.10+, Blender 4.5+ (tested on 5.3.1), and FFmpeg with `libx264`, `aac` and `ffprobe`. Activate a virtual environment and install the dependencies:

   ```sh
   python -m pip install -r skills/paperclip-video/requirements.txt
   python skills/paperclip-video/scripts/paperclip.py doctor
   ```

3. Ask the agent:

   > Use paperclip-video to render an 8-second vertical MP4 of a red fox in a snowy birch grove at sunrise. Keep the fox's white tail tip and black legs recognizable. Use soft paper rustle and sparse piano. Show me fox references before choosing.

No API key is needed. Wikimedia Commons image search uses the internet; supplied or original art works offline. The skill searches per-entity queries rather than sending the full brief, and it can save numbered thumbnail contact sheets for reference review. Clean SVGs and transparent PNGs work best for cutouts; complex photographs may need a manually prepared foreground mask.

New prompts get their own folder in the current directory. For example, `paperclip.py init "Paper Cape"` returns `paper-cape`, then `paper-cape-02` on a repeat. The skill checks a [workspace toolbox](skills/paperclip-video/references/workspace.md) before writing new utilities and registers reusable helpers after testing them. It does not execute registered code automatically.

Hero figures prefer vector-defined boundaries and **1–2 mm** cardstock at **5–20 cm** scale. Paperclip tries three raster trace profiles and reports silhouette, transparency, color and detail differences. Use `paperclip.py compare candidate.svg reference.png --out art-review` for a side-by-side and color-coded diff; visually review each hero against the reference before rendering.

Then compare **where** those subjects sit in the shot with `paperclip.py layout reference.png candidate.png anchors.json --out layout-review`. It checks matched screen anchors and zones separately from SVG fidelity. Use a plan-view/geometry check too for support and clearance. The [layout and motion guide](skills/paperclip-video/references/layout-motion.md) covers physically attached moving parts and scene-appropriate secondary motion.

For moving neighbors, use `paperclip.py clearance scene.blend pairs.json --out clearance-review --dense --include-unexposed`. It reports physical intersections or near misses and possible camera overlap as separate checks on the same poses. Inspect the output frames for intended layering and printed marks. A selective `board_finish` adds gentle pressed-stock tone and bump to large paper faces without roughening every print.

The mesh builder removes redundant planar faces and safely simplifies small contour bends without changing the print texture. Final renders default to **1080p/24 fps Cycles**, AgX Medium High Contrast, f/2.4 and subtle highlight glow, with no lens dispersion. Use `look.profile: neutral` for the previous finish. The [scene guide](skills/paperclip-video/references/scene.md) covers alternate framing, lenses, lighting, and `preview --camera-beats` for evaluating reveals across a move.

## Run the bundled demo

```sh
python skills/paperclip-video/scripts/make_demo.py work/paper-cape
python skills/paperclip-video/scripts/paperclip.py preview work/paper-cape/scene.json --out work/cape-preview
python skills/paperclip-video/scripts/paperclip.py render work/paper-cape/scene.json --out work/cape-render
```

Use new directory names on reruns. On Windows, if the virtual environment isn't activated, replace `python` with `.venv/Scripts/python.exe` (Git Bash) or `.\.venv\Scripts\python.exe` (PowerShell). The CLI discovers typical Windows Blender installations or accepts `--blender` with the full executable path.

The output includes `clip.mp4`, a packed `scene.blend`, SVGs and their PNG textures, lossless frames, credits, and verification metadata. See the [scene reference](skills/paperclip-video/references/scene.md) for authoring and [research notes](skills/paperclip-video/references/research.md) for design tradeoffs.

## Tests

```sh
python -m unittest discover -s tests -v
```

The unit suite needs only the Python requirements. The integration test runs when Blender, FFmpeg and ffprobe are available and renders short, low-sample clips in landscape and portrait.
