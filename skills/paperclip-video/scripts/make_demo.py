"""Copy the bundled diorama and create a raster source so the demo exercises tracing."""

import argparse
from pathlib import Path
import shutil

from art import rasterize, safe_svg


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path, help="New directory for the demo project")
    dest = args.parse_args().output.resolve()
    demo = Path(__file__).resolve().parent.parent / "assets" / "demo"
    if dest.is_relative_to(demo):
        args.error("output must be outside the bundled demo folder")
    shutil.copytree(demo, dest)
    svg = safe_svg((dest / "sailboat.svg").read_text(encoding="utf-8"))
    rasterize(svg, 820).save(dest / "sailboat.png")
    print(dest / "scene.json")


if __name__ == "__main__":
    main()
