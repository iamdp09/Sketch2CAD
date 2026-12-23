// Feet-and-inches parsing, the same rules as engine/units.py (the API parses
// again; this copy is only for live feedback while typing).
// Accepted: 5'6"  5' 6 1/2"  66"  5.5'  5'-6"  6 1/2  1/2"  and a bare number (inches).

const NUM = /^(?:\d+(?:\.\d*)?|\.\d+)$/;
const INCHES = /^(?:(\d+(?:\.\d*)?|\.\d+))?\s*(?:(\d+)\/(\d+))?$/;

function normalize(text: string): string {
  let s = text.trim();
  for (const ch of "\u2032\u2019\u2018`") s = s.split(ch).join("'");
  for (const ch of "\u2033\u201d\u201c") s = s.split(ch).join('"');
  return s.split("''").join('"');
}

function inchesPart(part: string): number | null {
  part = part.trim();
  if (part.includes('"')) {
    if (!part.endsWith('"')) return null;
    part = part.slice(0, -1).trim();
  }
  const m = INCHES.exec(part);
  if (!part || !m || (m[1] === undefined && m[2] === undefined)) return null;
  if (m[1] !== undefined && m[2] !== undefined) {
    if (!/\d\s+\d+\//.test(part) || m[1].includes(".")) return null;
  }
  let value = Number(m[1] ?? 0);
  if (m[2] !== undefined) {
    const den = Number(m[3]);
    if (den === 0) return null;
    value += Number(m[2]) / den;
  }
  return value;
}

/** Inches, or null if the text is not a valid positive length. */
export function parseLength(text: string): number | null {
  const s = normalize(text);
  if (!s || s.split("'").length > 2 || s.split('"').length > 2) return null;
  let feet = 0;
  let inches = 0;
  if (s.includes("'")) {
    const i = s.indexOf("'");
    const feetPart = s.slice(0, i).trim();
    let rest = s.slice(i + 1).trim();
    if (!NUM.test(feetPart)) return null;
    feet = Number(feetPart);
    if (rest.startsWith("-")) {
      rest = rest.slice(1).trim();
      if (!rest) return null;
    }
    if (rest) {
      const v = inchesPart(rest);
      if (v === null) return null;
      inches = v;
    }
  } else {
    const v = inchesPart(s);
    if (v === null) return null;
    inches = v;
  }
  const total = feet * 12 + inches;
  return Number.isFinite(total) && total > 0 ? total : null;
}

function gcd(a: number, b: number): number {
  return b ? gcd(b, a % b) : a;
}

/** 42 -> 3'-6", 6.5 -> 6 1/2" (nearest 1/16). */
export function formatLength(inches: number): string {
  const sixteenths = Math.round(inches * 16);
  const feet = Math.floor(sixteenths / 192);
  const rem = sixteenths - feet * 192;
  const whole = Math.floor(rem / 16);
  const frac = rem % 16;
  let inch = `${whole}`;
  if (frac) {
    const g = gcd(frac, 16);
    inch = whole ? `${whole} ${frac / g}/${16 / g}` : `${frac / g}/${16 / g}`;
  }
  return feet ? `${feet}'-${inch}"` : `${inch}"`;
}

/** 1/16 -> "1/16\"", 0.0938 -> "3/32\"" (nearest 1/64), for tolerances. */
export function formatSmall(inches: number): string {
  const n = Math.round(inches * 64);
  if (n === 0) return `${inches.toFixed(4)}"`;
  if (Math.abs(n / 64 - inches) > 1e-4) return `${inches.toFixed(3)}"`;
  const g = gcd(n, 64);
  return n % 64 === 0 ? `${n / 64}"` : `${n / g}/${64 / g}"`;
}
