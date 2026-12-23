"""Server settings, read from environment variables at start-up.

SKETCH2CAD_JOBS_DIR         where job folders are stored (default: ./jobs)
SKETCH2CAD_TIMEOUT          seconds before a conversion is stopped (default: 120)
SKETCH2CAD_MAX_WORKERS      conversions that may run at the same time (default: 2)
SKETCH2CAD_DWG_EXPORT       command that runs the dwg-export tool, e.g.
                            "dotnet /app/dwg-export/dwg-export.dll"
                            (default: the Release build in ./dwg-export, if built)
SKETCH2CAD_DWG_TIMEOUT      seconds before DWG export is stopped (default: 60)
"""

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def _default_dwg_cmd():
    dll = ROOT / "dwg-export" / "bin" / "Release" / "net10.0" / "dwg-export.dll"
    return ["dotnet", str(dll)] if dll.exists() else []


@dataclass
class Settings:
    jobs_dir: Path = field(default_factory=lambda: Path(os.environ.get(
        "SKETCH2CAD_JOBS_DIR", ROOT / "jobs")).resolve())
    timeout: float = float(os.environ.get("SKETCH2CAD_TIMEOUT", 120))
    max_workers: int = int(os.environ.get("SKETCH2CAD_MAX_WORKERS", 2))
    dwg_cmd: list = field(default_factory=lambda: shlex.split(os.environ["SKETCH2CAD_DWG_EXPORT"])
                          if os.environ.get("SKETCH2CAD_DWG_EXPORT") else _default_dwg_cmd())
    dwg_timeout: float = float(os.environ.get("SKETCH2CAD_DWG_TIMEOUT", 60))


settings = Settings()
