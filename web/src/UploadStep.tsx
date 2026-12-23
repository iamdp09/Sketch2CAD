import { useRef, useState } from "react";
import { uploadSketch } from "./api";
import type { Job } from "./types";

const MAX_BYTES = 15 * 1024 * 1024;

interface Props {
  job: Job | null;
  previewUrl: string | null;
  onUploaded: (job: Job, previewUrl: string) => void;
  onNext: () => void;
}

export default function UploadStep({ job, previewUrl, onUploaded, onNext }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [over, setOver] = useState(false);
  const [name, setName] = useState<string | null>(null);

  async function take(file: File | undefined) {
    if (!file || busy) return;
    setError(null);
    if (!/\.(png|jpe?g)$/i.test(file.name) && !/^image\/(png|jpeg)$/.test(file.type)) {
      setError("Choose a PNG or JPG image.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setError(`The file is ${(file.size / 1048576).toFixed(1)} MB. The limit is 15 MB.`);
      return;
    }
    if (file.size === 0) {
      setError("The file is empty.");
      return;
    }
    setBusy(true);
    setName(file.name);
    try {
      const j = await uploadSketch(file);
      onUploaded(j, URL.createObjectURL(file));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  }

  return (
    <div className="card space-y-4">
      <h2 className="text-lg font-semibold">1. Upload your sketch</h2>
      <p className="text-sm text-slate-600">
        A PNG or JPG with dark lines on a light background, up to 15 MB.
      </p>
      <div
        data-testid="dropzone"
        role="button"
        tabIndex={0}
        onClick={() => input.current?.click()}
        onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setOver(false);
          take(e.dataTransfer.files[0]);
        }}
        className={`flex min-h-40 cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-6 text-center transition ${
          over ? "border-blue-500 bg-blue-50" : "border-slate-300 hover:border-slate-400 hover:bg-slate-50"
        }`}
      >
        {busy ? (
          <p className="text-sm text-slate-600">Checking {name}…</p>
        ) : (
          <>
            <p className="font-medium">Drop a sketch here</p>
            <p className="text-sm text-slate-500">or click to choose a file</p>
          </>
        )}
        <input
          ref={input}
          type="file"
          accept="image/png,image/jpeg,.png,.jpg,.jpeg"
          className="hidden"
          data-testid="file-input"
          onChange={(e) => take(e.target.files?.[0])}
        />
      </div>
      {error && (
        <p role="alert" className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">
          {error}
        </p>
      )}
      {job && previewUrl && !busy && (
        <div className="space-y-3">
          <img src={previewUrl} alt="Uploaded sketch" className="max-h-80 rounded border border-slate-200 bg-white object-contain" />
          <p className="text-sm text-slate-600" data-testid="upload-info">
            {job.imageWidth} × {job.imageHeight} px
            {job.sketchRatio ? ` · drawing proportions ${job.sketchRatio.toFixed(3)} : 1 (width : height)` : ""}
          </p>
          <button type="button" className="btn-primary" onClick={onNext}>
            Next: set the size
          </button>
        </div>
      )}
    </div>
  );
}
