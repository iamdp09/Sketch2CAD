"""Sketch2CAD HTTP API. All geometry work happens in the engine; this module only
handles files, jobs, validation of requests and running the engine safely.

Start:  .venv/bin/uvicorn api.main:app --reload
Docs:   http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Path, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from engine.units import parse_length

from . import dwg, jobs, worker
from .settings import MAX_UPLOAD_BYTES, settings


@asynccontextmanager
async def lifespan(app):
    settings.jobs_dir.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="Sketch2CAD API",
    version="0.1.0",
    description=(
        "Convert a clean line sketch (PNG/JPG) into CAD geometry at real-world size.\n\n"
        "Flow: **POST /api/jobs** (upload) → **POST /api/jobs/{id}/convert** → optionally "
        "**PUT /api/jobs/{id}/geometry** (after deleting entities) → "
        "**GET /api/jobs/{id}/download?format=dxf|dwg**.\n\n"
        "Lengths accept feet and inches: `5'6\"`, `5' 6 1/2\"`, `66\"`, `5.5'`; a bare "
        "number means inches."),
    lifespan=lifespan,
)

JobId = Path(..., description="Job id returned by POST /api/jobs")


# ---------- helpers ----------

def _job(job_id: str):
    try:
        return jobs.job_dir(job_id)
    except jobs.JobNotFound:
        raise HTTPException(404, f"Job {job_id!r} was not found.")


async def _engine(fn, **kwargs):
    try:
        return await worker.run(fn, kwargs, settings.timeout, settings.max_workers)
    except worker.WorkerEngineError as e:
        raise HTTPException(422, str(e))
    except worker.WorkerTimeout:
        raise HTTPException(504, f"Processing took longer than {settings.timeout:g} seconds and "
                                 "was stopped. Try a smaller image or a larger tolerance.")
    except worker.WorkerCrash as e:
        raise HTTPException(500, f"Processing failed unexpectedly: {e}")


def _length(name, value):
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)       # the engine rejects zero, negative and non-finite values
    try:
        return parse_length(value)
    except ValueError as e:
        raise HTTPException(422, f"{name}: {e}")


def _geometry(d):
    g = jobs.read_json(d / "geometry.json")
    if g is None:
        raise HTTPException(409, "This job has not been converted yet. Call /convert first.")
    return g


# ---------- models ----------

class ConvertRequest(BaseModel):
    width: str | float | None = Field(
        None, description="Real-world width (X). Feet/inches text or a number of inches.",
        examples=["3'6\""])
    height: str | float | None = Field(
        None, description="Real-world height (Y). Feet/inches text or a number of inches.",
        examples=["3'2\""])
    mode: Literal["stretch", "width", "height"] | None = Field(
        None, description="stretch: match width and height exactly. width / height: keep "
                          "proportions and match only that one. Default: stretch when both "
                          "are given, otherwise the one given.")
    tolerance: str | float | None = Field(
        None, description="Fitting tolerance (smoothness). Default: the larger of 1/16\" "
                          "and 1.5 pixels.", examples=["1/16\""])
    regularize: bool = Field(True, description="Snap lines within 1° of horizontal/vertical "
                                               "and merge radii within tolerance.")


class EntityRef(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str


class GeometryUpdate(BaseModel):
    """The geometry as returned by /convert, minus the entities the user deleted.

    Only the entity ids are used: the server keeps its own copy of each entity, so
    this endpoint deletes entities but cannot move or add them."""
    model_config = ConfigDict(extra="allow")
    entities: list[EntityRef]


# ---------- routes ----------

@app.get("/api/health")
async def health():
    return {"status": "ok", "dwgExport": bool(settings.dwg_cmd)}


@app.post("/api/jobs", status_code=201, summary="Upload a sketch")
async def create_job(file: UploadFile = File(..., description="PNG or JPG, at most 15 MB")):
    """Store the image under a generated name and return the job id and the sketch's
    width/height ratio (from its centerlines)."""
    data = bytearray()
    while chunk := await file.read(1024 * 1024):
        data += chunk
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "The file is larger than 15 MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    ext = jobs.sniff_image(bytes(data))
    if ext is None:
        raise HTTPException(415, "Upload a PNG or JPG image.")

    job_id, d = jobs.new_job(bytes(data), ext)
    try:
        info = await _engine("analyze", image_path=str(d / f"input.{ext}"))
    except BaseException:
        jobs.remove(d)
        raise
    meta = {"jobId": job_id, "format": ext, "bytes": len(data), **info}
    jobs.write_json(d / "meta.json", meta)
    return meta


@app.get("/api/jobs/{job_id}", summary="Job info")
async def get_job(job_id: str = JobId):
    d = _job(job_id)
    meta = jobs.read_json(d / "meta.json")
    return {**meta, "converted": (d / "geometry.json").exists()}


@app.get("/api/jobs/{job_id}/image", summary="The uploaded image")
async def get_image(job_id: str = JobId):
    p = jobs.input_path(_job(job_id))
    return FileResponse(p, media_type="image/png" if p.suffix == ".png" else "image/jpeg")


@app.post("/api/jobs/{job_id}/convert", summary="Convert to geometry")
async def convert(req: ConvertRequest, job_id: str = JobId):
    """Run the engine and return the geometry JSON (units, width, height, entities,
    report). `report.deviationRatio` is maxDeviation / tolerance (≤ 1 means within
    tolerance). Converting again replaces earlier geometry and edits."""
    d = _job(job_id)
    width = _length("width", req.width)
    height = _length("height", req.height)
    tolerance = _length("tolerance", req.tolerance)
    mode = req.mode or ("stretch" if width is not None and height is not None
                        else "height" if height is not None else "width")
    async with jobs.lock(job_id):
        geom = await _engine("convert", image_path=str(jobs.input_path(d)), width_in=width,
                             height_in=height, mode=mode, tolerance=tolerance,
                             regularize=req.regularize)
        jobs.write_json(d / "converted.json", geom)
        jobs.write_json(d / "geometry.json", geom)
        jobs.clear_exports(d)
    return {"jobId": job_id, **geom}


@app.get("/api/jobs/{job_id}/geometry", summary="Current geometry")
async def get_geometry(job_id: str = JobId):
    return {"jobId": job_id, **_geometry(_job(job_id))}


@app.put("/api/jobs/{job_id}/geometry", summary="Save after deleting entities")
async def put_geometry(body: GeometryUpdate, job_id: str = JobId):
    """Keep only the entities listed in `entities` (by id), chosen from the geometry
    of the last conversion, so an entity deleted in an earlier save can be restored
    (undo). Size, counts and open ends are recomputed and the drawing stays
    anchored at (0,0)."""
    d = _job(job_id)
    async with jobs.lock(job_id):
        _geometry(d)
        current = jobs.read_json(d / "converted.json") or _geometry(d)
        geom = await _engine("keep_entities", geom=current,
                             keep_ids=[e.id for e in body.entities])
        jobs.write_json(d / "geometry.json", geom)
        jobs.clear_exports(d)
    return {"jobId": job_id, **geom}


@app.get("/api/jobs/{job_id}/download", summary="Download DXF or DWG")
async def download(job_id: str = JobId,
                   format: Literal["dxf", "dwg"] = Query(..., description="dxf or dwg")):
    d = _job(job_id)
    async with jobs.lock(job_id):
        geom = _geometry(d)
        out = d / f"result.{format}"
        if not out.exists():
            if format == "dxf":
                await _engine("write_dxf", geom=geom, path=str(out))
            else:
                try:
                    await dwg.export(d / "geometry.json", out)
                except dwg.DwgUnavailable as e:
                    raise HTTPException(503, f"DWG export is not available: {e}. "
                                             "The DXF download still works.")
                except dwg.DwgFailed as e:
                    raise HTTPException(500, f"DWG export failed: {e}. "
                                             "The DXF download still works.")
    media = "image/vnd.dxf" if format == "dxf" else "image/vnd.dwg"
    return FileResponse(out, media_type=media, filename=f"sketch2cad-{job_id[:8]}.{format}")
