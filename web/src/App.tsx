import { useEffect, useRef, useState } from "react";
import { convert } from "./api";
import ResultStep from "./ResultStep";
import SizeStep, { resultingSize, type SizeState } from "./SizeStep";
import type { Geometry, Job } from "./types";
import UploadStep from "./UploadStep";

type Step = 1 | 2 | 3;

function Steps({ step, can, go }: { step: Step; can: (s: Step) => boolean; go: (s: Step) => void }) {
  const names = ["Upload", "Size", "Result"];
  return (
    <ol className="flex gap-2 text-sm">
      {names.map((n, i) => {
        const s = (i + 1) as Step;
        const active = s === step;
        return (
          <li key={n}>
            <button
              type="button"
              disabled={!can(s)}
              onClick={() => go(s)}
              className={`rounded-full px-3 py-1 ${active ? "bg-blue-600 text-white" : can(s) ? "bg-white text-slate-700 hover:bg-slate-100" : "bg-white text-slate-400"} border border-slate-200`}
            >
              {s}. {n}
            </button>
          </li>
        );
      })}
    </ol>
  );
}

function Progress({ seconds }: { seconds: number }) {
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/30" role="status" aria-live="polite" data-testid="progress">
      <div className="card w-80 space-y-3 text-center">
        <p className="font-medium">Converting your sketch…</p>
        <div className="h-1.5 overflow-hidden rounded bg-slate-200">
          <div className="h-full w-1/3 animate-[slide_1.2s_ease-in-out_infinite] rounded bg-blue-600" />
        </div>
        <p className="text-sm text-slate-600">
          <span data-testid="elapsed">{seconds}</span> s elapsed
        </p>
        <p className="text-xs text-slate-500">Detailed drawings can take 20 seconds or more.</p>
      </div>
    </div>
  );
}

export default function App() {
  const [step, setStep] = useState<Step>(1);
  const [job, setJob] = useState<Job | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [size, setSize] = useState<SizeState>({ width: "", height: "", mode: "stretch" });
  const [geometry, setGeometry] = useState<Geometry | null>(null);
  const [busy, setBusy] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [runs, setRuns] = useState(0); // a new result screen (and edit history) per conversion
  const running = useRef(false);
  const settings = useRef<{ tolerance: number | null; regularize: boolean }>({ tolerance: null, regularize: true });

  useEffect(() => {
    if (!busy) return;
    const t0 = Date.now();
    setSeconds(0);
    const t = setInterval(() => setSeconds(Math.floor((Date.now() - t0) / 1000)), 250);
    return () => clearInterval(t);
  }, [busy]);

  async function run(tolerance: number | null, regularize: boolean) {
    if (!job || running.current) return; // ignore double clicks
    running.current = true;
    setBusy(true);
    setError(null);
    try {
      const g = await convert(job.jobId, {
        width: size.mode === "height" ? null : size.width,
        height: size.mode === "width" ? null : size.height,
        mode: size.mode,
        tolerance,
        regularize,
      });
      settings.current = { tolerance, regularize };
      setGeometry(g);
      setRuns((n) => n + 1);
      setStep(3);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      running.current = false;
      setBusy(false);
    }
  }

  const ready = job !== null && resultingSize(size, job.sketchRatio) !== null;
  const can = (s: Step) => !busy && (s === 1 || (s === 2 && job !== null) || (s === 3 && geometry !== null));

  return (
    <div className="mx-auto max-w-7xl space-y-4 p-4 sm:p-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Sketch2CAD</h1>
          <p className="text-sm text-slate-600">Turn a clean line sketch into a CAD drawing at real size.</p>
        </div>
        <Steps step={step} can={can} go={setStep} />
      </header>
      <p className="rounded-md border border-amber-200 bg-amber-50 px-3 py-2 text-sm text-amber-900" data-testid="beta-note">
        Beta: small gaps and fine details may need fixing in AutoCAD.
      </p>

      {step === 1 && (
        <UploadStep
          job={job}
          previewUrl={preview}
          onUploaded={(j, url) => {
            if (preview) URL.revokeObjectURL(preview);
            setJob(j);
            setPreview(url);
            setGeometry(null);
          }}
          onNext={() => setStep(2)}
        />
      )}

      {step === 2 && job && (
        <div className="card max-w-2xl space-y-4">
          <h2 className="text-lg font-semibold">2. Set the real size</h2>
          {preview && <img src={preview} alt="Sketch" className="max-h-48 rounded border border-slate-200 object-contain" />}
          <SizeStep job={job} size={size} onChange={setSize} />
          {error && <p role="alert" className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700" data-testid="convert-error">{error}</p>}
          <div className="flex gap-2">
            <button type="button" className="btn-secondary" onClick={() => setStep(1)} disabled={busy}>Back</button>
            <button type="button" className="btn-primary" disabled={!ready || busy} data-testid="convert"
              onClick={() => run(settings.current.tolerance, settings.current.regularize)}>
              {busy ? "Converting…" : geometry ? "Convert again" : "Convert"}
            </button>
          </div>
          {geometry && <p className="text-xs text-slate-500">Converting again replaces the current result and its deletions.</p>}
        </div>
      )}

      {step === 3 && geometry && (
        <>
          {error && <p role="alert" className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700" data-testid="convert-error">{error}</p>}
          <ResultStep key={runs}
            geometry={geometry} busy={busy} onConvertAgain={run} onBack={() => setStep(2)} />
        </>
      )}

      {busy && <Progress seconds={seconds} />}
    </div>
  );
}
