"""Run engine calls in a separate process, so they never block the server and
can be stopped when they take too long.

Each call starts `python -m api.worker`, sends {"fn", "kwargs"} as JSON on stdin
and reads one JSON object from stdout:
    {"ok": result} | {"engine_error": message} | {"error": message}
"""

import asyncio
import json
import sys

from .settings import ROOT

FUNCTIONS = {
    "analyze": ("engine", "analyze"),
    "convert": ("engine", "convert"),
    "keep_entities": ("engine.edit", "keep_entities"),
    "write_dxf": ("engine.dxf", "write_dxf"),
}


class WorkerTimeout(Exception):
    pass


class WorkerEngineError(Exception):
    """The engine rejected the input; the message is meant for the user."""


class WorkerCrash(Exception):
    pass


_slots: dict = {}


def _semaphore(n):
    """One limiter per event loop (tests start several loops)."""
    loop = asyncio.get_running_loop()
    if loop not in _slots:
        _slots[loop] = asyncio.Semaphore(n)
    return _slots[loop]


async def run(fn: str, kwargs: dict, timeout: float, max_workers: int = 2):
    if fn not in FUNCTIONS:
        raise ValueError(fn)
    payload = json.dumps({"fn": fn, "kwargs": kwargs}).encode()
    async with _semaphore(max_workers):
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "api.worker", cwd=str(ROOT),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(proc.communicate(payload), timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            proc.kill()
            await proc.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise WorkerTimeout(f"stopped after {timeout:g} s")
    try:
        msg = json.loads(out.decode() or "null")
    except json.JSONDecodeError:
        msg = None
    if not isinstance(msg, dict):
        tail = err.decode(errors="replace").strip().splitlines()[-1:] or ["no output"]
        raise WorkerCrash(f"worker exited with code {proc.returncode}: {tail[0]}")
    if "engine_error" in msg:
        raise WorkerEngineError(msg["engine_error"])
    if "error" in msg:
        raise WorkerCrash(msg["error"])
    return msg["ok"]


def _main():
    req = json.loads(sys.stdin.read())
    import importlib

    from engine import EngineError

    mod, name = FUNCTIONS[req["fn"]]
    fn = getattr(importlib.import_module(mod), name)
    try:
        result = fn(**req["kwargs"])
        if req["fn"] == "write_dxf":
            result = str(result)
        out = {"ok": result}
    except EngineError as e:
        out = {"engine_error": str(e)}
    except Exception as e:  # report, do not hide, unexpected failures
        out = {"error": f"{type(e).__name__}: {e}"}
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()


if __name__ == "__main__":
    _main()
