import type { Job, Mode } from "./types";
import { formatLength, parseLength } from "./units";

export interface SizeState {
  width: string;
  height: string;
  mode: Mode;
}

/** The size the drawing will get, or null if the entries are not complete. */
export function resultingSize(s: SizeState, ratio: number | null): { w: number; h: number } | null {
  const w = parseLength(s.width);
  const h = parseLength(s.height);
  if (s.mode === "stretch") return w && h ? { w, h } : null;
  if (!ratio) return null;
  if (s.mode === "width") return w ? { w, h: w / ratio } : null;
  return h ? { w: h * ratio, h } : null;
}

/** Percentage by which the entered proportions differ from the sketch (stretch mode). */
export function ratioDiff(s: SizeState, ratio: number | null): number | null {
  const w = parseLength(s.width);
  const h = parseLength(s.height);
  if (!w || !h || !ratio) return null;
  return Math.abs(w / h / ratio - 1);
}

interface Props {
  job: Job;
  size: SizeState;
  onChange: (s: SizeState) => void;
}

function LengthField(props: { label: string; value: string; onChange: (v: string) => void; disabled: boolean; computed?: number }) {
  const parsed = parseLength(props.value);
  const id = `len-${props.label}`;
  return (
    <div className="space-y-1">
      <label htmlFor={id} className="text-sm font-medium">
        {props.label}
      </label>
      <input
        id={id}
        className="field disabled:bg-slate-100 disabled:text-slate-500"
        value={props.disabled && props.computed ? formatLength(props.computed) : props.value}
        disabled={props.disabled}
        placeholder={`e.g. 3'6" or 42`}
        onChange={(e) => props.onChange(e.target.value)}
        aria-invalid={!props.disabled && props.value !== "" && parsed === null}
      />
      <p className="h-4 text-xs text-slate-500">
        {props.disabled
          ? "set by the proportions of the sketch"
          : props.value === ""
            ? ""
            : parsed === null
              ? <span className="text-red-600">Not a length. Try 5'6", 5' 6 1/2", 66" or 5.5'.</span>
              : `= ${formatLength(parsed)} (${+parsed.toFixed(4)} in)`}
      </p>
    </div>
  );
}

export default function SizeStep({ job, size, onChange }: Props) {
  const ratio = job.sketchRatio;
  const result = resultingSize(size, ratio);
  const diff = size.mode === "stretch" ? ratioDiff(size, ratio) : null;
  const modes: { value: Mode; label: string; hint: string }[] = [
    { value: "stretch", label: "Stretch", hint: "match width and height exactly" },
    { value: "width", label: "Keep proportions: match width", hint: "height follows the sketch" },
    { value: "height", label: "Keep proportions: match height", hint: "width follows the sketch" },
  ];
  return (
    <div className="space-y-4">
      <fieldset className="space-y-2">
        <legend className="text-sm font-medium">Sizing</legend>
        {modes.map((m) => (
          <label key={m.value} className="flex cursor-pointer items-start gap-2 text-sm">
            <input
              type="radio"
              name="mode"
              className="mt-0.5"
              checked={size.mode === m.value}
              onChange={() => onChange({ ...size, mode: m.value })}
            />
            <span>
              {m.label} <span className="text-slate-500">({m.hint})</span>
            </span>
          </label>
        ))}
      </fieldset>
      <div className="grid grid-cols-2 gap-4">
        <LengthField label="Width (X)" value={size.width} disabled={size.mode === "height"}
          computed={result?.w} onChange={(v) => onChange({ ...size, width: v })} />
        <LengthField label="Height (Y)" value={size.height} disabled={size.mode === "width"}
          computed={result?.h} onChange={(v) => onChange({ ...size, height: v })} />
      </div>
      <p className="text-xs text-slate-500">Feet and inches: 5'6", 5' 6 1/2", 66" or 5.5'. A plain number means inches.</p>
      <div className="rounded-md bg-slate-100 px-3 py-2 text-sm" data-testid="resulting-size">
        {result ? (
          <>
            Drawing size: <strong>{formatLength(result.w)} × {formatLength(result.h)}</strong>{" "}
            <span className="text-slate-500">({+result.w.toFixed(3)} × {+result.h.toFixed(3)} in)</span>
          </>
        ) : (
          <span className="text-slate-500">Enter the size to see the drawing size.</span>
        )}
      </div>
      {diff !== null && diff > 0.02 && ratio && (
        <p role="alert" className="rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-800" data-testid="ratio-warning">
          These proportions differ from the sketch by {(diff * 100).toFixed(1)}% (sketch {ratio.toFixed(3)} : 1,
          entered {(parseLength(size.width)! / parseLength(size.height)!).toFixed(3)} : 1). The drawing will be
          stretched {parseLength(size.width)! / parseLength(size.height)! > ratio ? "wider" : "taller"} than the sketch.
          Use "Keep proportions" if that is not what you want.
        </p>
      )}
    </div>
  );
}
