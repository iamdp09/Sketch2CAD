import { describe, expect, it } from "vitest";
import { apply, arcPath, bsplineToBeziers, deBoor, entityPath, type Matrix } from "./geometry";
import type { XY } from "./types";
import { formatLength, parseLength } from "./units";

// inches -> image px: 10 px per inch, Y flipped, image 200 px tall
const M: Matrix = [10, 0, 0, -10, 5, 200];

function bezier(P: XY[], t: number): XY {
  let pts = P;
  while (pts.length > 1) {
    pts = pts.slice(1).map((q, i) => [(1 - t) * pts[i][0] + t * q[0], (1 - t) * pts[i][1] + t * q[1]] as XY);
  }
  return pts[0];
}

/** Parse "A rx ry rot large sweep x y" commands of a path. */
function arcs(d: string) {
  return [...d.matchAll(/A ([-\d.]+) ([-\d.]+) 0 (\d) (\d) ([-\d.]+) ([-\d.]+)/g)].map((m) => ({
    rx: +m[1], ry: +m[2], large: +m[3], sweep: +m[4], x: +m[5], y: +m[6],
  }));
}

describe("arcs (CAD Y up -> SVG Y down)", () => {
  it("a quarter arc from 0 to 90 degrees runs from the right point up to the top point", () => {
    const d = arcPath(M, [10, 10], 5, 0, 90);
    // start (15,10) in -> (155, 100); end (10,15) -> (105, 50): up on screen
    expect(d.startsWith("M 155.000 100.000")).toBe(true);
    const a = arcs(d);
    expect(a).toHaveLength(1);
    expect([a[0].x, a[0].y]).toEqual([105, 50]);
    // Y is flipped, so CAD counter-clockwise is SVG's negative-angle direction: sweep 0
    expect(a[0].sweep).toBe(0);
    expect(a[0].large).toBe(0);
  });

  it("an arc from 350 to 10 degrees is short (crosses 0), not the long way round", () => {
    const a = arcs(arcPath(M, [0, 0], 1, 350, 10));
    expect(a).toHaveLength(1);
  });

  it("an arc from 10 to 350 degrees is the long way round, in 90-degree pieces", () => {
    const a = arcs(arcPath(M, [0, 0], 1, 10, 350));
    expect(a).toHaveLength(4);
    expect(a.every((x) => x.large === 0 && x.sweep === 0)).toBe(true);
  });

  it("in stretch mode a circle becomes an axis-aligned ellipse", () => {
    const S: Matrix = [10, 0, 0, -20, 0, 100];
    const a = arcs(entityPath(S, { id: "c", type: "circle", layer: "0", center: [5, 2], radius: 1 }));
    expect(a[0].rx).toBe(10);
    expect(a[0].ry).toBe(20);
  });

  it("a mirror-free matrix keeps sweep 1 (orientation follows the determinant)", () => {
    const a = arcs(arcPath([1, 0, 0, 1, 0, 0], [0, 0], 1, 0, 90));
    expect(a[0].sweep).toBe(1);
  });
});

describe("splines are drawn from their real control points and knots", () => {
  const ctrl: XY[] = [[0, 0], [1, 3], [3, 4], [5, 1], [6, 2], [8, 0], [9, 5]];
  const knots = [0, 0, 0, 0, 0.2, 0.45, 0.7, 1, 1, 1, 1];

  it("cubic Bezier segments match de Boor evaluation exactly", () => {
    const segs = bsplineToBeziers(3, ctrl, knots)!;
    expect(segs).toHaveLength(4);
    const spans = [[0, 0.2], [0.2, 0.45], [0.45, 0.7], [0.7, 1]];
    segs.forEach((s, i) => {
      for (let t = 0; t <= 1; t += 0.1) {
        const u = Math.min(spans[i][0] + t * (spans[i][1] - spans[i][0]), 1 - 1e-12);
        const a = bezier(s, t);
        const b = deBoor(3, ctrl, knots, u);
        expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeLessThan(1e-9);
      }
    });
  });

  it("quadratic splines too", () => {
    const c2: XY[] = [[0, 0], [2, 3], [4, -1], [6, 2]];
    const k2 = [0, 0, 0, 0.4, 1, 1, 1];
    const segs = bsplineToBeziers(2, c2, k2)!;
    expect(segs).toHaveLength(2);
    const a = bezier(segs[1], 0.5);
    const b = deBoor(2, c2, k2, 0.7);
    expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeLessThan(1e-9);
  });

  it("the SVG path starts and ends at the transformed end control points", () => {
    const d = entityPath(M, { id: "s", type: "spline", layer: "0", degree: 3, controlPoints: ctrl, knots });
    const nums = d.match(/-?\d+\.\d+/g)!.map(Number);
    expect(nums.slice(0, 2)).toEqual(apply(M, ctrl[0]));
    expect(nums.slice(-2)).toEqual(apply(M, ctrl[ctrl.length - 1]));
    expect(d.match(/C/g)).toHaveLength(4);
  });
});

describe("feet and inches (same rules as the engine)", () => {
  it.each([
    [`5'6"`, 66], [`5' 6 1/2"`, 66.5], [`66"`, 66], [`5.5'`, 66], [`42`, 42], [`3'-6"`, 42],
    [`6 1/2`, 6.5], [`1/2"`, 0.5], [`5\u2032 6\u2033`, 66],
  ])("%s = %d in", (s, v) => expect(parseLength(s)).toBeCloseTo(v, 9));
  it.each([``, `abc`, `0`, `-5`, `5'6'`, `1/0`, `6.5 1/2`, `5"6`])("rejects %s", (s) =>
    expect(parseLength(s)).toBeNull());
  it("formats", () => {
    expect(formatLength(42)).toBe(`3'-6"`);
    expect(formatLength(6.5)).toBe(`6 1/2"`);
    expect(formatLength(38.0315)).toBe(`3'-2 1/16"`);
  });
});
