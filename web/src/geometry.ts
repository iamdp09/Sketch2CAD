// Geometry JSON (inches, Y up) -> SVG path data in image coordinates (pixels from
// the image's top-left corner, Y down), using the engine's report.pixelTransform.svgMatrix.
// Points are transformed here rather than with an SVG transform so arcs can be
// drawn exactly (a circle becomes an axis-aligned ellipse in stretch mode) and
// strokes keep a constant on-screen width.
import type { Entity, XY } from "./types";

export type Matrix = [number, number, number, number, number, number];

export function apply(m: Matrix, p: XY): XY {
  return [m[0] * p[0] + m[2] * p[1] + m[4], m[1] * p[0] + m[3] * p[1] + m[5]];
}

const f = (v: number) => (Math.abs(v) < 1e-9 ? "0" : v.toFixed(3));
const pt = (p: XY) => `${f(p[0])} ${f(p[1])}`;

/** Point on a CAD arc/circle at angle a (degrees, counter-clockwise from +X). */
function onCircle(c: XY, r: number, a: number): XY {
  const t = (a * Math.PI) / 180;
  return [c[0] + r * Math.cos(t), c[1] + r * Math.sin(t)];
}

/**
 * CAD arcs run counter-clockwise from startAngle to endAngle (Y up). The image has
 * Y down, so the mapping flips orientation; the SVG sweep flag follows the sign of
 * the matrix determinant. The arc is drawn as pieces of at most 90 degrees, so the
 * large-arc flag is always 0 and never ambiguous.
 */
export function arcPath(m: Matrix, c: XY, r: number, a0: number, a1: number, move = true): string {
  let sweep = (((a1 - a0) % 360) + 360) % 360;
  if (sweep < 1e-9) sweep = 360;
  const n = Math.max(1, Math.ceil(sweep / 90 - 1e-9));
  const rx = r * Math.hypot(m[0], m[1]);
  const ry = r * Math.hypot(m[2], m[3]);
  const flag = m[0] * m[3] - m[1] * m[2] > 0 ? 1 : 0;
  let d = move ? `M ${pt(apply(m, onCircle(c, r, a0)))}` : "";
  for (let k = 1; k <= n; k++) {
    const p = apply(m, onCircle(c, r, a0 + (sweep * k) / n));
    d += ` A ${f(rx)} ${f(ry)} 0 0 ${flag} ${pt(p)}`;
  }
  return d;
}

// ---------- B-splines ----------

/** Insert knot u once (Boehm). Returns new knots and control points. */
function insertKnot(p: number, U: number[], P: XY[], u: number): [number[], XY[]] {
  let k = -1;
  for (let i = 0; i < U.length - 1; i++) if (U[i] <= u && u < U[i + 1]) k = i;
  if (k < 0) throw new Error("knot outside the spline");
  const Q: XY[] = [];
  for (let i = 0; i <= P.length; i++) {
    if (i <= k - p) Q.push(P[i]);
    else if (i > k) Q.push(P[i - 1]);
    else {
      const a = (u - U[i]) / (U[i + p] - U[i]);
      Q.push([(1 - a) * P[i - 1][0] + a * P[i][0], (1 - a) * P[i - 1][1] + a * P[i][1]]);
    }
  }
  return [[...U.slice(0, k + 1), u, ...U.slice(k + 1)], Q];
}

const mult = (U: number[], u: number) => U.filter((x) => Math.abs(x - u) < 1e-12).length;

/**
 * Exact conversion of a clamped B-spline (degree p, control points, knots) into
 * Bezier segments of the same degree, by inserting every interior knot until it
 * has multiplicity p. Each segment is p + 1 control points. Returns null if the
 * spline is not clamped (the caller then draws it from de Boor evaluation).
 */
export function bsplineToBeziers(p: number, ctrl: XY[], knots: number[]): XY[][] | null {
  if (knots.length !== ctrl.length + p + 1) throw new Error("knot count does not match");
  const a = knots[0];
  const b = knots[knots.length - 1];
  if (mult(knots, a) !== p + 1 || mult(knots, b) !== p + 1) return null;
  let U = knots.slice();
  let P = ctrl.map((q) => [q[0], q[1]] as XY);
  const inner = [...new Set(U.filter((x) => x > a + 1e-12 && x < b - 1e-12))];
  for (const u of inner) while (mult(U, u) < p) [U, P] = insertKnot(p, U, P, u);
  const segs: XY[][] = [];
  for (let k = p; k < U.length - p - 1; k++) {
    if (U[k + 1] - U[k] > 1e-12) segs.push(P.slice(k - p, k + 1));
  }
  return segs;
}

/** de Boor evaluation, used for degrees above 3 and in tests. */
export function deBoor(p: number, ctrl: XY[], U: number[], u: number): XY {
  const n = ctrl.length - 1;
  let k = p;
  while (k < n && !(U[k] <= u && u < U[k + 1])) k++;
  const d = ctrl.slice(k - p, k + 1).map((q) => [q[0], q[1]] as XY);
  for (let r = 1; r <= p; r++) {
    for (let j = p; j >= r; j--) {
      const i = j + k - p;
      const den = U[i + p - r + 1] - U[i];
      const a = den === 0 ? 0 : (u - U[i]) / den;
      d[j] = [(1 - a) * d[j - 1][0] + a * d[j][0], (1 - a) * d[j - 1][1] + a * d[j][1]];
    }
  }
  return d[p];
}

function splinePath(m: Matrix, p: number, ctrl: XY[], knots: number[]): string {
  const bez = p >= 1 && p <= 3 ? bsplineToBeziers(p, ctrl, knots) : null;
  if (bez && bez.length) {
    const segs = bez.map((s) => s.map((q) => apply(m, q)));
    const cmd = p === 1 ? "L" : p === 2 ? "Q" : "C";
    let d = `M ${pt(segs[0][0])}`;
    for (const s of segs) d += ` ${cmd} ${s.slice(1).map(pt).join(" ")}`;
    return d;
  }
  // higher degree or unclamped: dense polyline from the exact curve
  const a = knots[p];
  const b = knots[knots.length - p - 1];
  const n = 50 * ctrl.length;
  let d = "";
  for (let i = 0; i <= n; i++) {
    const u = i === n ? b - 1e-12 : a + ((b - a) * i) / n;
    d += `${i ? " L" : "M"} ${pt(apply(m, deBoor(p, ctrl, knots, u)))}`;
  }
  return d;
}

/** SVG path data for one entity, in image coordinates. */
export function entityPath(m: Matrix, e: Entity): string {
  switch (e.type) {
    case "line":
      return `M ${pt(apply(m, e.start))} L ${pt(apply(m, e.end))}`;
    case "arc":
      return arcPath(m, e.center, e.radius, e.startAngle, e.endAngle);
    case "circle":
      return arcPath(m, e.center, e.radius, 0, 360) + " Z";
    case "spline":
      return splinePath(m, e.degree, e.controlPoints, e.knots);
  }
}
