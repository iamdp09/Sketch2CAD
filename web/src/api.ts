import type { Geometry, Job, Mode } from "./types";

export class ApiError extends Error {}

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, init);
  } catch {
    throw new ApiError("Cannot reach the Sketch2CAD server. Check that the API is running.");
  }
  if (!res.ok) throw new ApiError(await errorText(res));
  return (await res.json()) as T;
}

async function errorText(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail) && body.detail[0]?.msg) return body.detail[0].msg;
  } catch {
    /* not JSON */
  }
  if (res.status === 504) return "The server took too long to answer.";
  return `The server answered with an error (${res.status}).`;
}

export function uploadSketch(file: File): Promise<Job> {
  const form = new FormData();
  form.append("file", file);
  return call<Job>("/api/jobs", { method: "POST", body: form });
}

export const imageUrl = (jobId: string) => `/api/jobs/${jobId}/image`;

export interface ConvertSettings {
  width: string | null;
  height: string | null;
  mode: Mode;
  tolerance: number | null;
  regularize: boolean;
}

export function convert(jobId: string, s: ConvertSettings): Promise<Geometry> {
  return call<Geometry>(`/api/jobs/${jobId}/convert`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(s),
  });
}

/** Save the drawing with only these entities (the API selects them from the last conversion). */
export function saveKept(jobId: string, keepIds: string[]): Promise<Geometry> {
  return call<Geometry>(`/api/jobs/${jobId}/geometry`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ entities: keepIds.map((id) => ({ id })) }),
  });
}

/** Fetch the export and hand it to the browser as a download. */
export async function download(jobId: string, format: "dxf" | "dwg"): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`/api/jobs/${jobId}/download?format=${format}`);
  } catch {
    throw new ApiError("Cannot reach the Sketch2CAD server. Check that the API is running.");
  }
  if (!res.ok) throw new ApiError(await errorText(res));
  const blob = await res.blob();
  const m = /filename="?([^";]+)"?/.exec(res.headers.get("Content-Disposition") ?? "");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = m?.[1] ?? `sketch2cad.${format}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}
