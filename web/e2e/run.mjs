// End-to-end test in a real browser (the installed Google Chrome, driven by Playwright).
// Needs the API on :8000 and the web app on :5173 (see README in the final report).
//   node e2e/run.mjs            -> runs every check, writes screenshots to e2e/screenshots/
import { chromium } from "playwright";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "../..");
const URL = process.env.WEB_URL ?? "http://localhost:5173";
const SHOTS = path.join(HERE, "screenshots");
const OUT = path.join(HERE, "out");
fs.mkdirSync(SHOTS, { recursive: true });
fs.mkdirSync(OUT, { recursive: true });

const results = [];
function check(name, ok, info = "") {
  results.push({ name, ok, info });
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${info ? `  (${info})` : ""}`);
}

/**
 * Alignment, measured in the page: every drawn path is sampled with
 * getPointAtLength (the real rendered geometry, in the SVG's image coordinates)
 * and each sample is looked up in the sketch's own pixels. A sample is on the
 * ink if a dark pixel lies within `slack` pixels. Also returns the drawing's
 * bounding box in image pixels and the image's rendered box vs the drawing's.
 */
async function alignment(page, slack) {
  return page.evaluate(async (slack) => {
    const svg = document.querySelector('[data-testid="viewer"]');
    const img = svg.querySelector("image");
    const el = new Image();
    el.src = img.getAttribute("href");
    await el.decode();
    const c = document.createElement("canvas");
    c.width = el.naturalWidth;
    c.height = el.naturalHeight;
    const ctx = c.getContext("2d");
    ctx.drawImage(el, 0, 0);
    const data = ctx.getImageData(0, 0, c.width, c.height).data;
    const dark = (x, y) => {
      if (x < 0 || y < 0 || x >= c.width || y >= c.height) return false;
      const i = (y * c.width + x) * 4;
      return 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2] < 128;
    };
    const near = (px, py) => {
      const x0 = Math.floor(px), y0 = Math.floor(py), r = Math.ceil(slack);
      for (let dy = -r; dy <= r; dy++)
        for (let dx = -r; dx <= r; dx++) {
          // pixel (x, y) covers [x, x+1] x [y, y+1]; distance from the point to that square
          const x = x0 + dx, y = y0 + dy;
          const ddx = Math.max(x - px, 0, px - (x + 1));
          const ddy = Math.max(y - py, 0, py - (y + 1));
          if (Math.hypot(ddx, ddy) <= slack && dark(x, y)) return true;
        }
      return false;
    };
    let n = 0, on = 0;
    const off = [];
    let bx0 = Infinity, by0 = Infinity, bx1 = -Infinity, by1 = -Infinity;
    for (const p of svg.querySelectorAll("path[data-entity]")) {
      const L = p.getTotalLength();
      const k = Math.max(2, Math.ceil(L / 1.5));
      for (let i = 0; i <= k; i++) {
        const q = p.getPointAtLength((L * i) / k);
        n++;
        bx0 = Math.min(bx0, q.x); by0 = Math.min(by0, q.y); bx1 = Math.max(bx1, q.x); by1 = Math.max(by1, q.y);
        if (near(q.x, q.y)) on++;
        else off.push([+q.x.toFixed(1), +q.y.toFixed(1), p.dataset.type]);
      }
    }
    // the image and the drawing share one SVG coordinate system: check the image
    // element really spans the image pixels 1:1
    const imgBox = [img.x.baseVal.value, img.y.baseVal.value, img.width.baseVal.value, img.height.baseVal.value];
    return { n, on, frac: on / n, off: off.slice(0, 8), bbox: [bx0, by0, bx1, by1], imgBox, natural: [c.width, c.height] };
  }, slack);
}

/** Zoom the viewer so image rectangle [x0,y0,x1,y1] fills it (via wheel events at the right spot). */
async function zoomTo(page, x0, y0, x1, y1) {
  await page.click('button[title="Fit to screen"]');
  for (let i = 0; i < 40; i++) {
    const st = await page.evaluate(([x0, y0, x1, y1]) => {
      const svg = document.querySelector('[data-testid="viewer"]');
      const m = svg.getScreenCTM();
      const p = new DOMPoint((x0 + x1) / 2, (y0 + y1) / 2).matrixTransform(m);
      const r = svg.getBoundingClientRect();
      const wScreen = (x1 - x0) * m.a;
      return { cx: p.x, cy: p.y, ratio: Math.max(wScreen / r.width, ((y1 - y0) * m.d) / r.height), r: [r.x, r.y, r.width, r.height] };
    }, [x0, y0, x1, y1]);
    if (st.ratio > 0.8) break;
    const [rx, ry, rw, rh] = st.r;
    const cx = Math.min(Math.max(st.cx, rx + 5), rx + rw - 5);
    const cy = Math.min(Math.max(st.cy, ry + 5), ry + rh - 5);
    await page.mouse.move(cx, cy);
    await page.mouse.wheel(0, -150);
    await page.waitForTimeout(30);
  }
  // centre the target by dragging
  const st = await page.evaluate(([x0, y0, x1, y1]) => {
    const svg = document.querySelector('[data-testid="viewer"]');
    const p = new DOMPoint((x0 + x1) / 2, (y0 + y1) / 2).matrixTransform(svg.getScreenCTM());
    const r = svg.getBoundingClientRect();
    return { cx: p.x, cy: p.y, mx: r.x + r.width / 2, my: r.y + r.height / 2 };
  }, [x0, y0, x1, y1]);
  await page.mouse.move(st.mx, st.my);
  await page.mouse.down();
  await page.mouse.move(st.mx - (st.cx - st.mx) / 2, st.my - (st.cy - st.my) / 2, { steps: 5 });
  await page.mouse.move(2 * st.mx - st.cx, 2 * st.my - st.cy, { steps: 5 });
  await page.mouse.up();
}

async function uploadAndSize(page, file, width, height, mode = "stretch") {
  await page.goto(URL);
  await page.setInputFiles('[data-testid="file-input"]', file);
  await page.waitForSelector('[data-testid="upload-info"]', { timeout: 60_000 });
  await page.click("text=Next: set the size");
  if (mode !== "stretch") await page.check(`input[name="mode"] >> nth=${mode === "width" ? 1 : 2}`);
  if (width) await page.fill("#len-Width\\ \\(X\\)", width);
  if (height) await page.fill("#len-Height\\ \\(Y\\)", height);
}

async function convertAndWait(page) {
  const t0 = Date.now();
  await page.click('[data-testid="convert"]');
  await page.waitForSelector('[data-testid="summary"]', { timeout: 180_000 });
  await page.waitForSelector('[data-testid="progress"]', { state: "detached", timeout: 180_000 });
  return (Date.now() - t0) / 1000;
}

function pyCheck(file, kind) {
  const code = kind === "dxf"
    ? `import ezdxf,sys,json
d=ezdxf.readfile(sys.argv[1]); a=d.audit()
c={}
for e in d.modelspace(): c[e.dxftype()]=c.get(e.dxftype(),0)+1
print(json.dumps({"errors":len(a.errors),"counts":c,"insunits":d.header.get("$INSUNITS")}))`
    : null;
  if (kind === "dxf") return JSON.parse(execFileSync(path.join(ROOT, ".venv/bin/python"), ["-c", code, file]).toString());
  const dll = path.join(ROOT, "dwg-export/bin/Release/net10.0/dwg-export.dll");
  const out = JSON.parse(execFileSync("dotnet", [dll, "read", file]).toString());
  return out;
}

const browser = await chromium.launch({ channel: "chrome", headless: true });
const ctx = await browser.newContext({ viewport: { width: 1500, height: 1000 }, deviceScaleFactor: 1, acceptDownloads: true });
const page = await ctx.newPage();
const consoleErrors = [];
// the bad-upload checks (400/415/422) and the simulated DWG failure (500) are on purpose; the browser logs those
page.on("console", (m) => m.type() === "error" && !/status of (400|415|422|500)/.test(m.text()) && consoleErrors.push(m.text()));
page.on("pageerror", (e) => consoleErrors.push(String(e)));

try {
  // ---------- bad inputs ----------
  await page.goto(URL);
  check("beta note shown", (await page.textContent('[data-testid="beta-note"]')).includes("Beta: small gaps and fine details may need fixing in AutoCAD."));
  const txt = path.join(OUT, "notes.txt");
  fs.writeFileSync(txt, "hello");
  await page.setInputFiles('[data-testid="file-input"]', txt);
  check("text file rejected with a clear error", (await page.textContent('[role="alert"]')).includes("PNG or JPG"));
  const fakePng = path.join(OUT, "fake.png");
  fs.writeFileSync(fakePng, "not really a png");
  await page.setInputFiles('[data-testid="file-input"]', fakePng);
  await page.waitForFunction(() => document.querySelector('[role="alert"]')?.textContent?.includes("PNG or JPG"));
  check("corrupt PNG rejected by the server", true, await page.textContent('[role="alert"]'));
  const blank = path.join(OUT, "blank.png");
  execFileSync(path.join(ROOT, ".venv/bin/python"), ["-c", "import cv2,numpy as np,sys; cv2.imwrite(sys.argv[1], np.full((300,400),255,np.uint8))", blank]);
  await page.setInputFiles('[data-testid="file-input"]', blank);
  await page.waitForFunction(() => document.querySelector('[role="alert"]')?.textContent?.includes("blank"), null, { timeout: 30_000 });
  check("blank image rejected", true, await page.textContent('[role="alert"]'));

  // ---------- horse at 42 x 38 ----------
  const horse = path.join(ROOT, "samples/image.png");
  await uploadAndSize(page, horse, `42`, `3'2"`);
  await page.screenshot({ path: path.join(SHOTS, "horse_1_size.png") });
  check("resulting size shown", (await page.textContent('[data-testid="resulting-size"]')).includes(`3'-6" × 3'-2"`));
  const warn = await page.$('[data-testid="ratio-warning"]');
  check("proportion warning shown (42 x 38 vs sketch)", !!warn, warn ? (await warn.textContent()).slice(0, 60) : "");
  await page.fill("#len-Width\\ \\(X\\)", "abc");
  check("invalid width explained", (await page.textContent("body")).includes("Not a length"));
  check("convert disabled for invalid size", await page.isDisabled('[data-testid="convert"]'));
  await page.fill("#len-Width\\ \\(X\\)", `3' 6"`);

  // double click: the second click must not start a second conversion
  let posts = 0;
  page.on("request", (r) => r.method() === "POST" && r.url().includes("/convert") && posts++);
  const t0 = Date.now();
  await page.dblclick('[data-testid="convert"]');
  await page.waitForSelector('[data-testid="progress"]');
  await page.waitForTimeout(3200);
  const elapsed = await page.textContent('[data-testid="elapsed"]');
  await page.screenshot({ path: path.join(SHOTS, "horse_2_progress.png") });
  check("progress shows elapsed time", +elapsed >= 2, `${elapsed} s after ~3 s`);
  await page.waitForSelector('[data-testid="summary"]', { timeout: 180_000 });
  const secs = (Date.now() - t0) / 1000;
  check("double click started one conversion", posts === 1, `${posts} POST /convert, ${secs.toFixed(1)} s`);
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(SHOTS, "horse_3_result.png") });

  const size = await page.textContent('[data-testid="final-size"]');
  check("final size 3'-6\" × 3'-2\"", size.includes(`3'-6" × 3'-2"`), size);
  const acc = await page.textContent('[data-testid="accuracy"]');
  const gaps0 = await page.textContent('[data-testid="gaps"]');
  check("summary: accuracy and gaps", ["Good", "Fair", "Poor"].includes(acc), `accuracy ${acc}, gaps ${gaps0}`);

  const al = await alignment(page, 1.5);
  check("horse: drawing lies on the sketch's ink", al.frac > 0.99,
    `${(al.frac * 100).toFixed(2)}% of ${al.n} samples within 1.5 px of ink; image ${al.imgBox} natural ${al.natural}; first off: ${JSON.stringify(al.off.slice(0, 3))}`);

  // zoomed crops: tail, eye area, dotted band; line width stays constant
  for (const [name, box] of [["horse_4_zoom_head", [1050, 280, 1350, 520]], ["horse_5_zoom_band", [880, 480, 1120, 680]], ["horse_6_zoom_tail", [0, 1050, 300, 1250]]]) {
    await zoomTo(page, ...box);
    await page.waitForTimeout(200);
    await page.locator('[data-testid="viewer"]').screenshot({ path: path.join(SHOTS, `${name}.png`) });
  }
  const sw = await page.evaluate(() => {
    const p = document.querySelector("path[data-entity]");
    return [getComputedStyle(p).vectorEffect, p.getAttribute("stroke-width")];
  });
  check("line width constant when zooming (non-scaling-stroke)", sw[0] === "non-scaling-stroke", sw.join(" "));

  // opacity / show-hide
  await page.click('button[title="Fit to screen"]');
  await page.fill('input[aria-label="Sketch opacity"]', "0.2");
  check("opacity slider changes the sketch", (await page.getAttribute('[data-testid="viewer"] image', "opacity")) === "0.2");
  await page.uncheck("text=Drawing >> input");
  check("hide drawing", (await page.$$("path[data-entity]")).length === 0);
  await page.check("text=Drawing >> input");
  await page.uncheck("text=Sketch >> input");
  check("hide sketch", (await page.$('[data-testid="viewer"] image')) === null);
  await page.check("text=Sketch >> input");
  await page.fill('input[aria-label="Sketch opacity"]', "0.5");

  // select + delete + undo/redo
  const total = (await page.$$("path[data-entity]")).length;
  await zoomTo(page, 1050, 280, 1350, 520);
  const target = await page.evaluate(() => {
    const svg = document.querySelector('[data-testid="viewer"]');
    const r = svg.getBoundingClientRect();
    const paths = [...svg.querySelectorAll("path[data-entity]")];
    for (const p of paths) {
      const L = p.getTotalLength();
      if (L < 30) continue;
      const q = p.getPointAtLength(L / 2).matrixTransform(p.getScreenCTM());
      if (q.x > r.x + 50 && q.x < r.right - 50 && q.y > r.y + 50 && q.y < r.bottom - 50) {
        const hit = document.elementFromPoint(q.x, q.y);
        if (hit?.getAttribute("data-id") === p.dataset.entity) return { id: p.dataset.entity, x: q.x, y: q.y };
      }
    }
    return null;
  });
  check("found a shape to click", !!target, JSON.stringify(target));
  await page.mouse.click(target.x, target.y);
  const selText = await page.textContent('[data-testid="selection"]');
  check("click selects the shape", selText.includes(target.id), selText);
  await page.locator('[data-testid="viewer"]').screenshot({ path: path.join(SHOTS, "horse_7_selected.png") });
  await page.keyboard.press("Delete");
  check("Delete removes it", (await page.$$("path[data-entity]")).length === total - 1);
  await page.keyboard.press("Control+z");
  check("undo restores it", (await page.$$("path[data-entity]")).length === total);
  await page.keyboard.press("Control+Shift+z");
  check("redo removes it again", (await page.$$("path[data-entity]")).length === total - 1);
  // the deletion is saved in the background; the gap count updates when it is
  await page.waitForFunction(() => /^\d+$/.test(document.querySelector('[data-testid="gaps"]')?.textContent ?? ""), null, { timeout: 60_000 });

  // gaps highlight
  await page.check('[data-testid="show-gaps"]');
  await page.waitForTimeout(300);
  const nGaps = (await page.$$('[data-testid="open-end"]')).length;
  const gapsText = await page.textContent('[data-testid="gaps"]');
  check("highlight gaps draws one ring per open end", nGaps === +gapsText, `${nGaps} rings, summary says ${gapsText}`);
  await page.click('button[title="Fit to screen"]');
  await page.locator('[data-testid="viewer"]').screenshot({ path: path.join(SHOTS, "horse_8_gaps.png") });
  // gap rings must sit on ends of drawn shapes (checks the second matrix after re-anchoring)
  const gapAlign = await page.evaluate(() => {
    const svg = document.querySelector('[data-testid="viewer"]');
    const ends = [];
    for (const p of svg.querySelectorAll("path[data-entity]")) {
      const L = p.getTotalLength();
      ends.push(p.getPointAtLength(0), p.getPointAtLength(L));
    }
    let worst = 0;
    for (const c of svg.querySelectorAll('[data-testid="open-end"]')) {
      const x = c.cx.baseVal.value, y = c.cy.baseVal.value;
      worst = Math.max(worst, Math.min(...ends.map((q) => Math.hypot(q.x - x, q.y - y))));
    }
    return worst;
  });
  check("gap rings sit on shape ends after a deletion", nGaps > 0 && gapAlign < 0.05, `worst ${gapAlign.toFixed(4)} px`);
  await page.uncheck('[data-testid="show-gaps"]');
  await page.click("summary");
  await page.screenshot({ path: path.join(SHOTS, "horse_9_details.png") });

  // downloads (deletion saved first)
  for (const fmt of ["dxf", "dwg"]) {
    const [dl] = await Promise.all([page.waitForEvent("download", { timeout: 60_000 }), page.click(`[data-testid="download-${fmt}"]`)]);
    const file = path.join(OUT, `horse.${fmt}`);
    await dl.saveAs(file);
    const info = pyCheck(file, fmt);
    const n = fmt === "dxf" ? Object.values(info.counts).reduce((a, b) => a + b, 0) : info.entities.length;
    check(`download ${fmt.toUpperCase()} has the deletion`, n === total - 1 && (fmt === "dwg" || info.errors === 0),
      `${n} entities (drawn ${total - 1})${fmt === "dxf" ? `, audit errors ${info.errors}, $INSUNITS ${info.insunits}` : ""}; saved ${file}`);
  }

  // DWG failure keeps DXF: make the server's DWG answer fail
  await page.route("**/download?format=dwg", (r) => r.fulfill({ status: 500, contentType: "application/json", body: JSON.stringify({ detail: "DWG export failed: test failure. The DXF download still works." }) }));
  await page.click('[data-testid="download-dwg"]');
  await page.waitForSelector('[data-testid="dwg-error"]');
  check("DWG failure shows an error", true, await page.textContent('[data-testid="dwg-error"]'));
  const [dl2] = await Promise.all([page.waitForEvent("download"), page.click('[data-testid="download-dxf"]')]);
  check("DXF still downloads after a DWG failure", !!(await dl2.path()));
  await page.unroute("**/download?format=dwg");

  // convert again with a smoother setting: warns about the deletion
  await page.fill('[data-testid="smoothness"]', "3");
  await page.click('[data-testid="convert-again"]');
  check("convert again warns that deletions are discarded", (await page.textContent("body")).includes("discard 1 deletion"));
  await page.click("text=Discard and convert");
  await page.waitForSelector('[data-testid="progress"]');
  await page.waitForSelector('[data-testid="progress"]', { state: "detached", timeout: 180_000 });
  const tolText = await page.textContent("text=Tolerance:");
  const total2 = (await page.$$("path[data-entity]")).length;
  check("converted again at 1/8\"", tolText.includes(`1/8"`) || (await page.textContent('[data-testid="details"]')).includes(`1/8"`),
    `${total2} shapes now (was ${total})`);
  await page.screenshot({ path: path.join(SHOTS, "horse_10_smoother.png") });

  // ---------- rectangle with large blank margins ----------
  const margins = path.join(HERE, "inputs/margins.png");
  await uploadAndSize(page, margins, `3'`, `2'`);
  await convertAndWait(page);
  await page.waitForTimeout(300);
  await page.screenshot({ path: path.join(SHOTS, "margins_1_result.png") });
  const mSize = await page.textContent('[data-testid="final-size"]');
  check("margins: size 3' × 2'", mSize.includes(`3'-0" × 2'-0"`), mSize);
  const am = await alignment(page, 1.5);
  check("margins: drawing lies on the ink", am.frac > 0.99, `${(am.frac * 100).toFixed(2)}% of ${am.n}; drawing bbox in image px ${am.bbox.map((v) => v.toFixed(1))}`);
  // the rectangle centreline is (1500,300)-(1800,500) in pixel centres = (1500.5,300.5)-(1800.5,500.5) in image coords
  const exp = [1500.5, 300.5, 1800.5, 500.5];
  const errM = Math.max(...am.bbox.map((v, i) => Math.abs(v - exp[i])));
  check("margins: rectangle drawn where it is in the image", errM < 1.0, `max corner error ${errM.toFixed(2)} px`);
  await zoomTo(page, 1470, 270, 1830, 530);
  await page.locator('[data-testid="viewer"]').screenshot({ path: path.join(SHOTS, "margins_2_zoom.png") });
  await zoomTo(page, 1780, 280, 1820, 320);
  await page.locator('[data-testid="viewer"]').screenshot({ path: path.join(SHOTS, "margins_3_corner.png") });

  // ---------- keep proportions + arcs and splines ----------
  for (const [name, w, h, mode] of [["arch", null, `40"`, "height"], ["freeform", `5'`, null, "width"], ["door_plan", `30'`, `23' 4"`, "stretch"]]) {
    await uploadAndSize(page, path.join(HERE, `inputs/${name}.png`), w, h, mode);
    await convertAndWait(page);
    await page.waitForTimeout(300);
    const a = await alignment(page, 1.5);
    const types = await page.evaluate(() => [...new Set([...document.querySelectorAll("path[data-entity]")].map((p) => p.dataset.type))]);
    check(`${name} (${mode}): on the ink`, a.frac > 0.99, `${(a.frac * 100).toFixed(2)}% of ${a.n}; types ${types}; size ${await page.textContent('[data-testid="final-size"]')}`);
    await page.locator('[data-testid="viewer"]').screenshot({ path: path.join(SHOTS, `${name}.png`) });
  }
  // stretch the arch 20% wider: arcs become ellipses on screen and must still follow the sketch... no:
  // the sketch is stretched the same way only in CAD space; the overlay stays in image space, so it must still match.
  await uploadAndSize(page, path.join(HERE, "inputs/arch.png"), `48"`, `40"`, "stretch");
  await convertAndWait(page);
  const as = await alignment(page, 1.5);
  check("arch stretched 50% wider: overlay still on the ink", as.frac > 0.99, `${(as.frac * 100).toFixed(2)}%; size ${await page.textContent('[data-testid="final-size"]')}`);
  await page.locator('[data-testid="viewer"]').screenshot({ path: path.join(SHOTS, "arch_stretched.png") });

  check("no errors in the browser console", consoleErrors.length === 0, consoleErrors.slice(0, 3).join(" | "));
} catch (e) {
  check("run finished", false, String(e).slice(0, 400));
  await page.screenshot({ path: path.join(SHOTS, "failure.png") });
} finally {
  await browser.close();
}
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} checks passed`);
process.exit(failed.length ? 1 : 0);
