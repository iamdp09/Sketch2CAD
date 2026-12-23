"""DXF export with ezdxf: R2010, inches, architectural units, audited."""

import os
from pathlib import Path

import ezdxf

from .errors import EngineError


def build_doc(geom):
    doc = ezdxf.new("R2010", setup=False)
    doc.header["$INSUNITS"] = 1      # inches
    doc.header["$LUNITS"] = 4        # architectural
    doc.header["$MEASUREMENT"] = 0   # imperial
    doc.header["$EXTMIN"] = (0, 0, 0)
    doc.header["$EXTMAX"] = (geom["width"], geom["height"], 0)
    msp = doc.modelspace()
    for e in geom["entities"]:
        layer = e.get("layer", "0")
        if layer not in doc.layers:
            doc.layers.add(layer)
        attribs = {"layer": layer}
        t = e["type"]
        if t == "line":
            msp.add_line(e["start"], e["end"], dxfattribs=attribs)
        elif t == "arc":
            msp.add_arc(e["center"], e["radius"], e["startAngle"], e["endAngle"], dxfattribs=attribs)
        elif t == "circle":
            msp.add_circle(e["center"], e["radius"], dxfattribs=attribs)
        elif t == "spline":
            msp.add_open_spline(e["controlPoints"], degree=e["degree"], knots=e["knots"],
                                dxfattribs=attribs)
        else:
            raise EngineError(f"Unknown entity type {t!r}")
    return doc


def write_dxf(geom, path):
    """Write the DXF; raises EngineError if the ezdxf audit finds unfixed errors."""
    doc = build_doc(geom)
    auditor = doc.audit()
    if auditor.has_errors:
        msgs = "; ".join(str(err.message) for err in auditor.errors[:5])
        raise EngineError(f"DXF audit failed: {msgs}")
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    doc.saveas(tmp)
    os.replace(tmp, path)
    return path
