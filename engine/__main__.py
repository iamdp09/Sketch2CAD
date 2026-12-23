"""Command line:

    python -m engine sketch.png --width "3'6\\"" --height "2'" --out result.dxf
        [--mode stretch|width|height] [--tolerance 1/16] [--no-regularize]
        [--json result.json] [--overlay overlay.png]
"""

import argparse
import json
import sys

from . import EngineError, convert
from .dxf import write_dxf
from .overlay import render
from .units import parse_length


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m engine",
                                 description="Convert a line sketch (PNG/JPG) to DXF at real-world size.")
    ap.add_argument("image")
    ap.add_argument("--width", help="e.g. 3'6\" or 42 (bare number = inches)")
    ap.add_argument("--height", help="e.g. 2' or 24")
    ap.add_argument("--mode", choices=["stretch", "width", "height"],
                    help="stretch: match both; width/height: keep proportions (default: "
                         "stretch if both are given, otherwise the one given)")
    ap.add_argument("--tolerance", help="fitting tolerance, e.g. 1/16 (inches)")
    ap.add_argument("--no-regularize", action="store_true",
                    help="do not snap lines to horizontal/vertical or merge radii")
    ap.add_argument("--out", required=True, help="output DXF path")
    ap.add_argument("--json", help="also write the geometry JSON here")
    ap.add_argument("--overlay", help="also write an overlay PNG here")
    a = ap.parse_args(argv)

    def length(name, text):
        if text is None:
            return None
        try:
            return parse_length(text)
        except ValueError as e:
            ap.exit(2, f"error: invalid --{name}: {e}\n")

    width = length("width", a.width)
    height = length("height", a.height)
    tol = length("tolerance", a.tolerance)
    mode = a.mode or ("stretch" if width and height else "width" if width else "height")

    try:
        geom = convert(a.image, width_in=width, height_in=height, mode=mode,
                       tolerance=tol, regularize=not a.no_regularize)
        write_dxf(geom, a.out)
    except EngineError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if a.json:
        with open(a.json, "w") as f:
            json.dump(geom, f, indent=1)
    if a.overlay:
        render(a.image, geom, a.overlay)

    r = geom["report"]
    print(f"wrote {a.out}")
    print(f"size        {r['width']:.4f} x {r['height']:.4f} in  ({r['sizeText']})")
    print(f"entities    {r['counts']}")
    print(f"tolerance   {r['tolerance']:.4f} in")
    print(f"max dev     {r['maxDeviation']:.4f} in  "
          f"(incl. junction pixels: {r['maxDeviationIncludingJunctions']:.4f} in)")
    print(f"open ends   {r['openEnds']}")
    for w in r["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
