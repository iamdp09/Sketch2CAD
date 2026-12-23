"""API tests: the full flow with the horse sample, DWG failure handling, bad
uploads, invalid sizes, unknown job ids, timeouts and non-blocking behaviour."""

import asyncio
import io
import json
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import cv2
import ezdxf
import httpx
import numpy as np
import pytest
from ezdxf import bbox
from fastapi.testclient import TestClient

import synth
from api import main
from api.settings import settings
from test_dwg_spike import extents as geom_extents

ROOT = Path(__file__).resolve().parents[1]
HORSE = ROOT / "samples" / "image.png"
TOOL_DLL = ROOT / "dwg-export" / "bin" / "Release" / "net10.0" / "dwg-export.dll"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    monkeypatch.setattr(settings, "jobs_dir", jobs_dir)
    monkeypatch.setattr(settings, "timeout", 120.0)
    monkeypatch.setattr(settings, "dwg_cmd", ["dotnet", str(TOOL_DLL)])
    return jobs_dir


@pytest.fixture(scope="module", autouse=True)
def built_tool():
    subprocess.run(["dotnet", "build", "-c", "Release", "--nologo", "-v", "q"],
                   cwd=ROOT / "dwg-export", check=True, capture_output=True)


@pytest.fixture
def client():
    with TestClient(main.app) as c:
        yield c


def upload(client, path, name="sketch.png"):
    with open(path, "rb") as f:
        return client.post("/api/jobs", files={"file": (name, f, "image/png")})


def png_bytes(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@pytest.fixture
def rect_job(client, tmp_path):
    sk = synth.rectangle(tmp_path)
    r = upload(client, sk.path)
    assert r.status_code == 201, r.text
    return r.json()["jobId"]


# ---------- full flow with the horse ----------

@pytest.mark.skipif(not HORSE.exists(), reason="samples/image.png (the horse) is missing")
def test_horse_full_flow(client, tmp_path, isolated):
    # upload
    r = upload(client, HORSE, name="my horse drawing.png")
    assert r.status_code == 201, r.text
    job = r.json()
    job_id = job["jobId"]
    assert job["sketchRatio"] == pytest.approx(1.057, abs=0.01)
    files = sorted(p.name for p in (isolated / job_id).iterdir())
    assert files == ["input.png", "meta.json"]          # generated name, not the user's

    # convert at 42" x 38"
    r = client.post(f"/api/jobs/{job_id}/convert",
                    json={"width": "3'6\"", "height": "38", "mode": "stretch"})
    assert r.status_code == 200, r.text
    g = r.json()
    rep = g["report"]
    assert g["units"] == "in"
    assert abs(g["width"] - 42) <= rep["tolerance"]
    assert abs(g["height"] - 38) <= rep["tolerance"]
    assert rep["deviationRatio"] == pytest.approx(rep["maxDeviation"] / rep["tolerance"])
    assert any("ratio" in w for w in rep["warnings"])   # 42/38 vs 1.057 is 4.5% off
    for key in ("maxDeviation", "openEnds", "counts", "tolerance", "pixelTransform"):
        assert key in rep
    n = len(g["entities"])
    assert sum(rep["counts"].values()) == n
    assert client.get(f"/api/jobs/{job_id}/geometry").json()["entities"] == g["entities"]

    # delete one entity (a circle: an eye of the saddle cloth pattern)
    victim = next(e for e in g["entities"] if e["type"] == "circle")
    keep = [e for e in g["entities"] if e["id"] != victim["id"]]
    r = client.put(f"/api/jobs/{job_id}/geometry", json={**g, "entities": keep})
    assert r.status_code == 200, r.text
    g2 = r.json()
    assert len(g2["entities"]) == n - 1
    assert victim["id"] not in {e["id"] for e in g2["entities"]}
    assert g2["report"]["counts"]["circle"] == rep["counts"]["circle"] - 1
    assert g2["report"]["deletedIds"] == [victim["id"]]
    counts = g2["report"]["counts"]

    # download DXF and check it
    r = client.get(f"/api/jobs/{job_id}/download", params={"format": "dxf"})
    assert r.status_code == 200, r.text
    assert f'filename="sketch2cad-{job_id[:8]}.dxf"' in r.headers["content-disposition"]
    dxf_path = tmp_path / "horse.dxf"
    dxf_path.write_bytes(r.content)
    doc = ezdxf.readfile(dxf_path)
    assert doc.dxfversion == "AC1024"
    assert doc.header["$INSUNITS"] == 1 and doc.header["$LUNITS"] == 4
    auditor = doc.audit()
    assert not auditor.has_errors
    dxf_counts = {}
    for e in doc.modelspace():
        dxf_counts[e.dxftype().lower()] = dxf_counts.get(e.dxftype().lower(), 0) + 1
    assert dxf_counts == counts
    ext = bbox.extents(doc.modelspace(), fast=False)
    assert ext.extmin.x == pytest.approx(0, abs=0.01) and ext.extmin.y == pytest.approx(0, abs=0.01)
    assert ext.extmax.x == pytest.approx(g2["width"], abs=0.01)
    assert ext.extmax.y == pytest.approx(g2["height"], abs=0.01)

    # download DWG and check it reads back through ACadSharp
    r = client.get(f"/api/jobs/{job_id}/download", params={"format": "dwg"})
    assert r.status_code == 200, r.text
    assert r.content[:6] == b"AC1018"
    dwg_path = tmp_path / "horse.dwg"
    dwg_path.write_bytes(r.content)
    back = subprocess.run(["dotnet", str(TOOL_DLL), "read", str(dwg_path)],
                          capture_output=True, text=True)
    assert back.returncode == 0, back.stderr
    back = json.loads(back.stdout)
    assert back["version"] == "AC1018"
    assert back["insunits"] == 1 and back["lunits"] == 4
    assert back["counts"] == counts
    assert geom_extents(back["entities"]) == pytest.approx((0, 0, g2["width"], g2["height"]),
                                                           abs=1e-3)


# ---------- DWG failures must not break DXF ----------

def _convert_rect(client, job_id):
    r = client.post(f"/api/jobs/{job_id}/convert", json={"width": 48, "height": 30})
    assert r.status_code == 200, r.text
    return r.json()


def test_dwg_tool_fails_dxf_still_works(client, rect_job, monkeypatch, isolated):
    _convert_rect(client, rect_job)
    monkeypatch.setattr(settings, "dwg_cmd", [sys.executable, "-c", "import sys; sys.exit('boom')"])
    r = client.get(f"/api/jobs/{rect_job}/download", params={"format": "dwg"})
    assert r.status_code == 500
    assert "DWG export failed" in r.json()["detail"]
    assert "DXF download still works" in r.json()["detail"]
    assert not (isolated / rect_job / "result.dwg").exists()
    r = client.get(f"/api/jobs/{rect_job}/download", params={"format": "dxf"})
    assert r.status_code == 200
    assert r.content.startswith(b"  0\nSECTION") or b"SECTION" in r.content[:40]


def test_dwg_tool_missing(client, rect_job, monkeypatch):
    _convert_rect(client, rect_job)
    monkeypatch.setattr(settings, "dwg_cmd", [])
    r = client.get(f"/api/jobs/{rect_job}/download", params={"format": "dwg"})
    assert r.status_code == 503
    assert "not available" in r.json()["detail"]
    assert client.get(f"/api/jobs/{rect_job}/download", params={"format": "dxf"}).status_code == 200


def test_dwg_tool_writes_junk_is_rejected(client, rect_job, monkeypatch, isolated):
    # a tool that "succeeds" but writes something that is not a DWG (e.g. a DXF)
    _convert_rect(client, rect_job)
    monkeypatch.setattr(settings, "dwg_cmd",
                        ["sh", "-c", 'printf "  0\\nSECTION\\n" > "$3"', "sh"])
    r = client.get(f"/api/jobs/{rect_job}/download", params={"format": "dwg"})
    assert r.status_code == 500
    assert "did not produce" in r.json()["detail"]
    assert not any(p.suffix in (".dwg", ".part") for p in (isolated / rect_job).iterdir())


def test_exports_rebuilt_after_edit(client, rect_job):
    _convert_rect(client, rect_job)
    a = client.get(f"/api/jobs/{rect_job}/download", params={"format": "dxf"}).content
    g = client.get(f"/api/jobs/{rect_job}/geometry").json()
    client.put(f"/api/jobs/{rect_job}/geometry", json={"entities": g["entities"][:3]})
    b = client.get(f"/api/jobs/{rect_job}/download", params={"format": "dxf"}).content
    assert a != b
    assert b.count(b"\nLINE\n") == 3


# ---------- bad uploads ----------

def _post_bytes(client, data, name="x.png", ctype="image/png"):
    return client.post("/api/jobs", files={"file": (name, io.BytesIO(data), ctype)})


def test_upload_not_an_image(client, isolated):
    r = _post_bytes(client, b"hello, this is text pretending to be a png")
    assert r.status_code == 415
    assert "PNG or JPG" in r.json()["detail"]
    assert list(isolated.iterdir()) == []


def test_upload_empty(client):
    r = _post_bytes(client, b"")
    assert r.status_code == 400


def test_upload_too_large(client, isolated):
    r = _post_bytes(client, b"\x89PNG\r\n\x1a\n" + b"\0" * (15 * 1024 * 1024))
    assert r.status_code == 413
    assert "15 MB" in r.json()["detail"]
    assert list(isolated.iterdir()) == []


def test_upload_corrupt_png(client, isolated):
    r = _post_bytes(client, b"\x89PNG\r\n\x1a\n" + b"garbage" * 100)
    assert r.status_code == 422
    assert "Could not read" in r.json()["detail"]
    assert list(isolated.iterdir()) == []        # failed uploads leave nothing behind


def test_upload_blank(client, tmp_path, isolated):
    r = upload(client, synth.blank(tmp_path))
    assert r.status_code == 422
    assert "blank" in r.json()["detail"]
    assert list(isolated.iterdir()) == []


def test_upload_photo(client, tmp_path):
    r = upload(client, synth.photo_like(tmp_path))
    assert r.status_code == 422
    assert "photo" in r.json()["detail"]


def test_upload_jpeg_accepted(client, tmp_path):
    img = cv2.imread(str(synth.rectangle(tmp_path).path))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    r = _post_bytes(client, buf.tobytes(), name="scan.jpg", ctype="image/jpeg")
    assert r.status_code == 201, r.text
    assert r.json()["format"] == "jpg"


def test_upload_missing_file_field(client):
    assert client.post("/api/jobs").status_code == 422


# ---------- invalid sizes and settings ----------

@pytest.mark.parametrize("body,needle", [
    ({"width": "abc", "height": 30}, "width"),
    ({"width": 48, "height": "5'6'"}, "height"),
    ({"width": 0, "height": 30}, "Width"),
    ({"width": -5, "height": 30}, "Width"),
    ({"width": 48, "mode": "stretch"}, "both"),
    ({"height": 30, "mode": "width"}, "width"),
    ({"width": 48, "height": 30, "tolerance": "-1"}, "tolerance"),
    ({"width": 48, "height": 30, "tolerance": 0}, "Tolerance"),
    ({}, "width"),
])
def test_invalid_sizes(client, rect_job, body, needle):
    r = client.post(f"/api/jobs/{rect_job}/convert", json=body)
    assert r.status_code == 422, r.text
    assert needle.lower() in json.dumps(r.json()).lower()


def test_invalid_mode(client, rect_job):
    r = client.post(f"/api/jobs/{rect_job}/convert",
                    json={"width": 48, "height": 30, "mode": "diagonal"})
    assert r.status_code == 422


def test_all_settings_reach_the_engine(client, rect_job):
    r = client.post(f"/api/jobs/{rect_job}/convert",
                    json={"width": "8'", "mode": "width", "tolerance": "1/4\"",
                          "regularize": False})
    assert r.status_code == 200, r.text
    rep = r.json()["report"]
    assert rep["mode"] == "width" and rep["regularize"] is False
    assert rep["tolerance"] == 0.25
    assert abs(r.json()["width"] - 96) <= 0.25
    assert abs(r.json()["height"] - 60) <= 0.25


def test_put_rejects_unknown_or_empty(client, rect_job):
    _convert_rect(client, rect_job)
    r = client.put(f"/api/jobs/{rect_job}/geometry", json={"entities": [{"id": "e999"}]})
    assert r.status_code == 422 and "Unknown entity" in r.json()["detail"]
    r = client.put(f"/api/jobs/{rect_job}/geometry", json={"entities": []})
    assert r.status_code == 422


def test_not_converted_yet(client, rect_job):
    assert client.get(f"/api/jobs/{rect_job}/download", params={"format": "dxf"}).status_code == 409
    assert client.put(f"/api/jobs/{rect_job}/geometry", json={"entities": []}).status_code == 409
    assert client.get(f"/api/jobs/{rect_job}/geometry").status_code == 409


def test_bad_download_format(client, rect_job):
    _convert_rect(client, rect_job)
    assert client.get(f"/api/jobs/{rect_job}/download", params={"format": "pdf"}).status_code == 422
    assert client.get(f"/api/jobs/{rect_job}/download").status_code == 422


# ---------- unknown job ids ----------

@pytest.mark.parametrize("job_id", [uuid.uuid4().hex, "nope", "..", "%2e%2e%2fetc", "A" * 32])
def test_unknown_job(client, job_id):
    calls = [
        client.get(f"/api/jobs/{job_id}"),
        client.get(f"/api/jobs/{job_id}/image"),
        client.post(f"/api/jobs/{job_id}/convert", json={"width": 10, "height": 10}),
        client.get(f"/api/jobs/{job_id}/geometry"),
        client.put(f"/api/jobs/{job_id}/geometry", json={"entities": [{"id": "e1"}]}),
        client.get(f"/api/jobs/{job_id}/download", params={"format": "dxf"}),
    ]
    for r in calls:
        assert r.status_code == 404, (r.request.url, r.status_code, r.text)


# ---------- timeouts and concurrency ----------

def test_conversion_timeout(client, rect_job, monkeypatch):
    monkeypatch.setattr(settings, "timeout", 0.05)
    r = client.post(f"/api/jobs/{rect_job}/convert", json={"width": 48, "height": 30})
    assert r.status_code == 504
    assert "stopped" in r.json()["detail"]


@pytest.mark.skipif(not HORSE.exists(), reason="samples/image.png (the horse) is missing")
@pytest.mark.anyio
async def test_conversion_does_not_block_other_requests():
    transport = httpx.ASGITransport(app=main.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t", timeout=120) as c:
        r = await c.post("/api/jobs", files={"file": ("h.png", HORSE.read_bytes(), "image/png")})
        job_id = r.json()["jobId"]
        conv = asyncio.create_task(c.post(f"/api/jobs/{job_id}/convert",
                                          json={"width": 42, "height": 38}))
        await asyncio.sleep(0.5)                 # conversion is now running
        t = time.perf_counter()
        h = await c.get("/api/health")
        elapsed = time.perf_counter() - t
        assert h.status_code == 200
        assert not conv.done()                   # still converting...
        assert elapsed < 0.5                     # ...but the server answered at once
        r = await conv
        assert r.status_code == 200


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ---------- real server and /docs ----------

def test_real_server_docs(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {"SKETCH2CAD_JOBS_DIR": str(tmp_path / "jobs"), "PATH": "/usr/bin:/bin"}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--port", str(port)],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            try:
                r = httpx.get(f"http://127.0.0.1:{port}/docs", timeout=1)
                break
            except httpx.TransportError:
                time.sleep(0.1)
        else:
            pytest.fail("server did not start")
        assert r.status_code == 200 and "swagger" in r.text.lower()
        spec = httpx.get(f"http://127.0.0.1:{port}/openapi.json").json()
        assert {"/api/jobs", "/api/jobs/{job_id}/convert", "/api/jobs/{job_id}/geometry",
                "/api/jobs/{job_id}/download"} <= set(spec["paths"])
    finally:
        proc.terminate()
        proc.wait(10)


# ---------- undo after a save ----------

def test_put_can_restore_deleted_entities(client, rect_job):
    """A save selects from the last conversion, so the web app's undo still works
    after deletions were saved for a download."""
    g = _convert_rect(client, rect_job)
    ids = [e["id"] for e in g["entities"]]
    r = client.put(f"/api/jobs/{rect_job}/geometry", json={"entities": [{"id": i} for i in ids[1:]]})
    assert r.status_code == 200 and len(r.json()["entities"]) == len(ids) - 1
    r = client.put(f"/api/jobs/{rect_job}/geometry", json={"entities": [{"id": i} for i in ids]})
    assert r.status_code == 200, r.text
    g2 = r.json()
    assert [e["id"] for e in g2["entities"]] == ids
    assert g2["report"].get("deletedIds", []) == []
    assert g2["entities"] == g["entities"]
    assert g2["report"]["pixelTransform"] == g["report"]["pixelTransform"]
