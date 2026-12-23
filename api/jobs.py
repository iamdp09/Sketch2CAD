"""Job storage: one folder per job under the jobs directory. No database.

jobs/<32 hex id>/
    input.png | input.jpg   the upload, under a generated name
    meta.json               upload info and the detected sketch ratio
    geometry.json           the current geometry (after convert and edits)
    result.dxf / result.dwg exports, rebuilt whenever the geometry changes
"""

import asyncio
import json
import os
import re
import shutil
import uuid
from pathlib import Path

from .settings import settings

_ID = re.compile(r"^[0-9a-f]{32}$")
_locks: dict = {}

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"


class JobNotFound(Exception):
    pass


def sniff_image(data: bytes) -> str | None:
    """Return 'png' or 'jpg' from the file's first bytes; None for anything else."""
    if data.startswith(PNG_MAGIC):
        return "png"
    if data.startswith(JPEG_MAGIC):
        return "jpg"
    return None


def new_job(data: bytes, ext: str) -> tuple[str, Path]:
    job_id = uuid.uuid4().hex
    d = settings.jobs_dir / job_id
    d.mkdir(parents=True)
    (d / f"input.{ext}").write_bytes(data)
    return job_id, d


def job_dir(job_id: str) -> Path:
    if not _ID.match(job_id or ""):
        raise JobNotFound(job_id)
    d = settings.jobs_dir / job_id
    if not (d / "meta.json").is_file():
        raise JobNotFound(job_id)
    return d


def remove(d: Path):
    shutil.rmtree(d, ignore_errors=True)


def input_path(d: Path) -> Path:
    for ext in ("png", "jpg"):
        p = d / f"input.{ext}"
        if p.exists():
            return p
    raise JobNotFound(d.name)


def read_json(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def write_json(p: Path, obj):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, p)


def clear_exports(d: Path):
    for name in ("result.dxf", "result.dwg"):
        (d / name).unlink(missing_ok=True)


def lock(job_id: str) -> asyncio.Lock:
    """Serialise changes to one job (one lock per event loop and job)."""
    return _locks.setdefault((asyncio.get_running_loop(), job_id), asyncio.Lock())
