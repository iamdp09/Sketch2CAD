"""Run the engine on every synthetic test sketch and every image in samples/,
write overlay PNGs, DXFs and geometry JSON to output/overlays/, and print a table.

    .venv/bin/python tools/make_overlays.py

Images in samples/ have no known real size, so they are converted with
keep-proportions by width at SAMPLE_WIDTH inches. Put a file named
<image>.size next to an image (e.g. containing: 12' x 8'6") to use a real size.
"""

import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

import stress  # noqa: E402
import synth  # noqa: E402
from engine import EngineError, convert  # noqa: E402
from engine.dxf import write_dxf  # noqa: E402
from engine.overlay import render  # noqa: E402
from engine.units import parse_length  # noqa: E402

SAMPLE_WIDTH = 120.0  # 10'
OUT = ROOT / "output" / "overlays"
EXPECT = {}


def jobs():
    syn = ROOT / "output" / "synthetic"
    for gen in synth.ALL:
        sk = gen(syn)
        yield sk.name, sk.path, dict(width_in=sk.width_in, height_in=sk.height_in, mode="stretch")
    for gen in stress.ALL:
        name, path, kw, expect = gen(ROOT / "output" / "stress")
        EXPECT[f"stress:{name}"] = expect
        yield f"stress:{name}", path, kw
    samples = ROOT / "samples"
    if samples.is_dir():
        for p in sorted(samples.iterdir()):
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            size = p.with_suffix(p.suffix + ".size")
            if size.exists():
                w, h = [parse_length(s) for s in size.read_text().lower().split("x")]
                yield f"sample:{p.stem}", p, dict(width_in=w, height_in=h, mode="stretch")
            else:
                yield f"sample:{p.stem}", p, dict(width_in=SAMPLE_WIDTH, mode="width")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path, kw in jobs():
        stem = name.replace(":", "_")
        try:
            g = convert(path, **kw)
        except EngineError as e:
            rows.append((name, f"ERROR: {e}"))
            continue
        except Exception:
            rows.append((name, "CRASH: " + traceback.format_exc().splitlines()[-1]))
            continue
        write_dxf(g, OUT / f"{stem}.dxf")
        (OUT / f"{stem}.json").write_text(json.dumps(g, indent=1))
        render(path, g, OUT / f"{stem}.png")
        r = g["report"]
        target = f"{kw.get('width_in', 0):.3f} x {kw.get('height_in') or 0:.3f}"
        rows.append((name, r, target))

    print(f"{'image':28} {'counts':38} {'size (in)':22} {'requested':20} "
          f"{'maxdev':>7} {'tol':>7} {'dev@jn':>7} {'open':>4}")
    for row in rows:
        if len(row) == 2:
            print(f"{row[0]:28} {row[1]}")
            continue
        name, r, target = row
        c = ", ".join(f"{k} {v}" for k, v in r["counts"].items())
        print(f"{name:28} {c:38} {r['width']:9.3f} x {r['height']:9.3f}  {target:20} "
              f"{r['maxDeviation']:7.4f} {r['tolerance']:7.4f} "
              f"{r['maxDeviationIncludingJunctions']:7.4f} {r['openEnds']:4d}")
        if name in EXPECT:
            print(f"{'':28} good result would be: {EXPECT[name]}")
        for w in r["warnings"]:
            print(f"{'':28} warning: {w}")
    print(f"\noverlays in {OUT}")


if __name__ == "__main__":
    main()
