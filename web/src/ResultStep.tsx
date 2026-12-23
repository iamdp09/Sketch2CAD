import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, download, imageUrl, saveKept } from "./api";
import type { Matrix } from "./geometry";
import type { Geometry } from "./types";
import { formatLength, formatSmall } from "./units";
import Viewer, { COLORS } from "./Viewer";

export const TOLERANCES = [1 / 32, 1 / 16, 3 / 32, 1 / 8, 3 / 16, 1 / 4, 3 / 8, 1 / 2, 3 / 4, 1];

export function accuracy(ratio: number): { label: "Good" | "Fair" | "Poor"; text: string; cls: string } {
  if (ratio <= 1) return { label: "Good", text: "the drawing follows the sketch within the smoothness setting", cls: "text-green-700 bg-green-50" };
  if (ratio <= 2) return { label: "Fair", text: "some shapes stray a little past the smoothness setting", cls: "text-amber-800 bg-amber-50" };
  return { label: "Poor", text: "some shapes stray well past the smoothness setting; check the drawing closely", cls: "text-red-700 bg-red-50" };
}

interface Props {
  geometry: Geometry; // as converted (all entities)
  busy: boolean; // a conversion is running
  onConvertAgain: (tolerance: number | null, regularize: boolean) => void;
  onBack: () => void;
}

const keyOf = (s: Set<string>) => [...s].sort().join(",");

export default function ResultStep({ geometry, busy, onConvertAgain, onBack }: Props) {
  const jobId = geometry.jobId;
  const rep0 = geometry.report;
  const [deleted, setDeleted] = useState<Set<string>>(new Set());
  const [undo, setUndo] = useState<string[][]>([]);
  const [redo, setRedo] = useState<string[][]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [showSketch, setShowSketch] = useState(true);
  const [showDrawing, setShowDrawing] = useState(true);
  const [opacity, setOpacity] = useState(0.5);
  const [showGaps, setShowGaps] = useState(false);
  const [saved, setSaved] = useState<Geometry>(geometry); // latest geometry stored on the server
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [dl, setDl] = useState<{ dxf: string | null; dwg: string | null }>({ dxf: null, dwg: null });
  const [dlBusy, setDlBusy] = useState<"dxf" | "dwg" | null>(null);
  const nearest = TOLERANCES.reduce((b, t, i) => (Math.abs(t - rep0.tolerance) < Math.abs(TOLERANCES[b] - rep0.tolerance) ? i : b), 0);
  const [tolIdx, setTolIdx] = useState(nearest);
  const [tolAuto, setTolAuto] = useState(true);
  const [regularize, setRegularize] = useState(rep0.regularize);
  const [confirmDiscard, setConfirmDiscard] = useState(false);

  // ---- saving deletions: one request at a time, always the latest state ----
  const savedKey = useRef("");
  const chain = useRef<Promise<void>>(Promise.resolve());
  const latest = useRef(deleted);
  latest.current = deleted;

  const save = useCallback((): Promise<void> => {
    chain.current = chain.current.then(async () => {
      const want = latest.current;
      const key = keyOf(want);
      if (key === savedKey.current) return;
      setSaving(true);
      try {
        const g = await saveKept(jobId, geometry.entities.filter((e) => !want.has(e.id)).map((e) => e.id));
        savedKey.current = key;
        setSaved(g);
        setSaveError(null);
      } catch (e) {
        setSaveError((e as Error).message);
        throw e;
      } finally {
        setSaving(false);
      }
    });
    return chain.current.catch(() => {
      chain.current = Promise.resolve();
      throw new ApiError("Your deletions could not be saved.");
    });
  }, [jobId, geometry.entities]);

  useEffect(() => {
    if (keyOf(deleted) === savedKey.current) return;
    const t = setTimeout(() => save().catch(() => {}), 400);
    return () => clearTimeout(t);
  }, [deleted, save]);

  // ---- editing ----
  const remove = useCallback(
    (id: string) => {
      if (deleted.has(id)) return;
      setDeleted(new Set([...deleted, id]));
      setUndo([...undo, [id]]);
      setRedo([]);
      setSelected(null);
    },
    [deleted, undo],
  );
  const doUndo = useCallback(() => {
    const last = undo[undo.length - 1];
    if (!last) return;
    const next = new Set(deleted);
    last.forEach((id) => next.delete(id));
    setDeleted(next);
    setUndo(undo.slice(0, -1));
    setRedo([...redo, last]);
    setSelected(last[0]);
  }, [undo, redo, deleted]);
  const doRedo = useCallback(() => {
    const last = redo[redo.length - 1];
    if (!last) return;
    setDeleted(new Set([...deleted, ...last]));
    setRedo(redo.slice(0, -1));
    setUndo([...undo, last]);
    setSelected(null);
  }, [undo, redo, deleted]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (busy || t.tagName === "INPUT" || t.tagName === "TEXTAREA") return;
      const mod = e.metaKey || e.ctrlKey;
      if ((e.key === "Delete" || e.key === "Backspace") && selected) {
        e.preventDefault();
        remove(selected);
      } else if (mod && e.key.toLowerCase() === "z" && !e.shiftKey) {
        e.preventDefault();
        doUndo();
      } else if (mod && ((e.key.toLowerCase() === "z" && e.shiftKey) || e.key.toLowerCase() === "y")) {
        e.preventDefault();
        doRedo();
      } else if (e.key === "Escape") {
        setSelected(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busy, selected, remove, doUndo, doRedo]);

  // ---- downloads ----
  async function get(format: "dxf" | "dwg") {
    if (dlBusy) return;
    setDlBusy(format);
    setDl((d) => ({ ...d, [format]: null }));
    try {
      await save(); // deletions must be on the server before exporting
      await download(jobId, format);
    } catch (e) {
      const msg = (e as Error).message;
      setDl((d) => ({ ...d, [format]: msg }));
    } finally {
      setDlBusy(null);
    }
  }

  const rep = saved.report;
  const acc = accuracy(rep.deviationRatio);
  const selEntity = geometry.entities.find((e) => e.id === selected);
  const dirty = keyOf(deleted) !== savedKey.current;
  const tolValue = TOLERANCES[tolIdx];

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_340px]">
      <div className="flex h-[75vh] min-h-[480px] flex-col gap-2">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={showSketch} onChange={(e) => setShowSketch(e.target.checked)} /> Sketch
          </label>
          <label className="flex items-center gap-2">
            Opacity
            <input type="range" min={0} max={1} step={0.05} value={opacity} disabled={!showSketch}
              onChange={(e) => setOpacity(+e.target.value)} aria-label="Sketch opacity" />
          </label>
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={showDrawing} onChange={(e) => setShowDrawing(e.target.checked)} /> Drawing
          </label>
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={showGaps} onChange={(e) => setShowGaps(e.target.checked)} data-testid="show-gaps" /> Highlight gaps
          </label>
          <span className="ml-auto flex gap-1">
            <button type="button" className="btn-tool px-2" onClick={doUndo} disabled={!undo.length || busy} title="Undo (Ctrl/Cmd+Z)">Undo</button>
            <button type="button" className="btn-tool px-2" onClick={doRedo} disabled={!redo.length || busy} title="Redo (Ctrl/Cmd+Shift+Z)">Redo</button>
            <button type="button" className="btn-tool px-2" onClick={() => selected && remove(selected)} disabled={!selected || busy}
              title="Delete the selected shape (Delete key)">Delete</button>
          </span>
        </div>
        <div className="min-h-0 flex-1">
          <Viewer
            imageUrl={imageUrl(jobId)}
            imageWidth={rep0.imageWidth}
            imageHeight={rep0.imageHeight}
            entities={geometry.entities}
            matrix={rep0.pixelTransform.svgMatrix as Matrix}
            deleted={deleted}
            selected={selected}
            onSelect={setSelected}
            showSketch={showSketch}
            showDrawing={showDrawing}
            sketchOpacity={opacity}
            openEnds={showGaps && !dirty ? rep.openEndPoints : null}
            openEndsMatrix={rep.pixelTransform.svgMatrix as Matrix}
          />
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
          {(["line", "arc", "circle", "spline"] as const).map((t) => (
            <span key={t} className="flex items-center gap-1">
              <span className="inline-block h-0.5 w-4" style={{ background: COLORS[t] }} /> {t}s
            </span>
          ))}
          <span className="flex items-center gap-1"><span className="inline-block h-2.5 w-2.5 rounded-full border-2 border-red-600" /> gap (open end)</span>
          <span className="ml-auto" data-testid="selection">
            {selEntity ? `Selected: ${selEntity.type} ${selEntity.id} · press Delete to remove` : deleted.size ? `${deleted.size} shape${deleted.size > 1 ? "s" : ""} deleted` : ""}
            {saving ? " · saving…" : ""}
          </span>
        </div>
      </div>

      <aside className="space-y-4">
        <div className="card space-y-3" data-testid="summary">
          <h2 className="text-lg font-semibold">Result</h2>
          <dl className="space-y-2 text-sm">
            <div className="flex justify-between gap-2">
              <dt className="text-slate-600">Size</dt>
              <dd className="text-right font-medium" data-testid="final-size">
                {formatLength(rep.width)} × {formatLength(rep.height)}
                <div className="text-xs font-normal text-slate-500">{+rep.width.toFixed(3)} × {+rep.height.toFixed(3)} in</div>
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-slate-600">Accuracy</dt>
              <dd className={`rounded px-2 font-medium ${acc.cls}`} data-testid="accuracy">{acc.label}</dd>
            </div>
            <p className="text-xs text-slate-500">{acc.text}.</p>
            <div className="flex justify-between gap-2">
              <dt className="text-slate-600">Small gaps</dt>
              <dd className="font-medium" data-testid="gaps">{dirty ? "…" : rep.openEnds}</dd>
            </div>
          </dl>
          {rep.warnings.length > 0 && (
            <ul className="space-y-1 rounded-md bg-amber-50 px-3 py-2 text-xs text-amber-800">
              {rep.warnings.map((w) => <li key={w}>{w}</li>)}
            </ul>
          )}
          <details className="text-sm">
            <summary className="cursor-pointer text-slate-600">Details</summary>
            <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs" data-testid="details">
              <dt className="text-slate-500">Tolerance</dt><dd>{formatSmall(rep.tolerance)} ({rep.tolerance.toFixed(4)} in)</dd>
              <dt className="text-slate-500">Max deviation</dt><dd>{rep.maxDeviation.toFixed(4)} in</dd>
              <dt className="text-slate-500">Deviation / tolerance</dt><dd>{rep.deviationRatio.toFixed(2)}</dd>
              <dt className="text-slate-500">Incl. junctions</dt><dd>{rep.maxDeviationIncludingJunctions.toFixed(4)} in</dd>
              <dt className="text-slate-500">Entities</dt>
              <dd>{Object.entries(rep.counts).map(([k, v]) => `${v} ${k}${v > 1 ? "s" : ""}`).join(", ") || "none"}</dd>
              <dt className="text-slate-500">Deleted</dt><dd>{rep.deletedIds?.length ?? 0}</dd>
              <dt className="text-slate-500">Open ends</dt><dd>{rep.openEnds}</dd>
              <dt className="text-slate-500">Sizing</dt><dd>{rep.mode}{rep.regularize ? ", straightened" : ""}</dd>
              <dt className="text-slate-500">Stroke width</dt><dd>{rep.strokeWidthPx.toFixed(1)} px{rep.upscale > 1 ? ` (upscaled ×${rep.upscale})` : ""}</dd>
              <dt className="text-slate-500">Image</dt><dd>{rep.imageWidth} × {rep.imageHeight} px</dd>
            </dl>
          </details>
        </div>

        <div className="card space-y-3">
          <h3 className="font-semibold">Download</h3>
          {saveError && <p role="alert" className="rounded-md bg-red-50 px-3 py-2 text-xs text-red-700">Saving deletions failed: {saveError}</p>}
          <div className="flex gap-2">
            <button type="button" className="btn-primary flex-1" disabled={busy || dlBusy !== null} onClick={() => get("dwg")} data-testid="download-dwg">
              {dlBusy === "dwg" ? "Preparing…" : "Download DWG"}
            </button>
            <button type="button" className="btn-secondary flex-1" disabled={busy || dlBusy !== null} onClick={() => get("dxf")} data-testid="download-dxf">
              {dlBusy === "dxf" ? "Preparing…" : "Download DXF"}
            </button>
          </div>
          {dl.dwg && (
            <p role="alert" className="rounded-md bg-red-50 px-3 py-2 text-xs text-red-700" data-testid="dwg-error">
              {dl.dwg} You can still download the DXF.
            </p>
          )}
          {dl.dxf && <p role="alert" className="rounded-md bg-red-50 px-3 py-2 text-xs text-red-700">{dl.dxf}</p>}
          <p className="text-xs text-slate-500">DWG: AutoCAD 2004 format. Units: inches, at 1:1.</p>
        </div>

        <div className="card space-y-3">
          <h3 className="font-semibold">Smoothness</h3>
          <input type="range" className="w-full" min={0} max={TOLERANCES.length - 1} step={1} value={tolIdx} disabled={busy}
            aria-label="Smoothness" data-testid="smoothness"
            onChange={(e) => { setTolIdx(+e.target.value); setTolAuto(false); setConfirmDiscard(false); }} />
          <div className="flex justify-between text-xs text-slate-500"><span>More detail</span><span>Smoother</span></div>
          <p className="text-sm">
            Tolerance: <strong>{tolAuto ? formatSmall(rep0.tolerance) : formatSmall(tolValue)}</strong>
            {tolAuto ? <span className="text-slate-500"> (automatic)</span> : (
              <button type="button" className="ml-2 text-xs text-blue-700 underline" onClick={() => { setTolAuto(true); setTolIdx(nearest); }}>use automatic</button>
            )}
          </p>
          <label className="flex items-center gap-2 text-sm">
            <input type="checkbox" checked={regularize} disabled={busy} onChange={(e) => setRegularize(e.target.checked)} />
            Straighten lines (snap to horizontal/vertical)
          </label>
          {deleted.size > 0 && !confirmDiscard && (
            <p className="text-xs text-amber-800">Converting again discards your {deleted.size} deletion{deleted.size > 1 ? "s" : ""}.</p>
          )}
          {confirmDiscard ? (
            <div className="space-y-2 rounded-md bg-amber-50 p-3 text-sm text-amber-900" role="alert">
              <p>Convert again and discard {deleted.size} deletion{deleted.size > 1 ? "s" : ""}?</p>
              <div className="flex gap-2">
                <button type="button" className="btn-primary" disabled={busy}
                  onClick={() => { setConfirmDiscard(false); onConvertAgain(tolAuto ? null : tolValue, regularize); }}>Discard and convert</button>
                <button type="button" className="btn-secondary" onClick={() => setConfirmDiscard(false)}>Cancel</button>
              </div>
            </div>
          ) : (
            <button type="button" className="btn-primary w-full" disabled={busy} data-testid="convert-again"
              onClick={() => (deleted.size > 0 ? setConfirmDiscard(true) : onConvertAgain(tolAuto ? null : tolValue, regularize))}>
              Convert again
            </button>
          )}
          <button type="button" className="text-sm text-blue-700 underline" onClick={onBack} disabled={busy}>Change the size</button>
        </div>
      </aside>
    </div>
  );
}
