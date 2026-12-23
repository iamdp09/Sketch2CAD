"""DWG export through the .NET dwg-export tool (ACadSharp), run as a subprocess."""

import asyncio
import os
from pathlib import Path

from .settings import settings

DWG_MAGIC = b"AC1018"  # AutoCAD 2004


class DwgUnavailable(Exception):
    pass


class DwgFailed(Exception):
    pass


async def export(geometry_json: Path, out: Path):
    cmd = list(settings.dwg_cmd)
    if not cmd:
        raise DwgUnavailable("the dwg-export tool is not built or configured on this server")
    tmp = out.with_name(out.name + ".part")
    tmp.unlink(missing_ok=True)
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd, "write", str(geometry_json), str(tmp),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    except FileNotFoundError:
        raise DwgUnavailable(f"cannot run {cmd[0]!r}")
    try:
        _, err = await asyncio.wait_for(proc.communicate(), settings.dwg_timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        tmp.unlink(missing_ok=True)
        raise DwgFailed(f"stopped after {settings.dwg_timeout:g} s")
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        msg = err.decode(errors="replace").strip().splitlines()
        raise DwgFailed(msg[-1] if msg else f"exit code {proc.returncode}")
    # a real DWG starts with its version string; never pass anything else off as DWG
    with open(tmp, "rb") as f:
        head = f.read(6) if tmp.exists() else b""
    if head != DWG_MAGIC:
        tmp.unlink(missing_ok=True)
        raise DwgFailed("the tool did not produce an AutoCAD 2004 DWG file")
    os.replace(tmp, out)
    return out
