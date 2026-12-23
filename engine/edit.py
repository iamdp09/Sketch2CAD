"""Edits to a converted drawing: delete entities and recompute the report.

The deviation values are the ones measured at conversion; deleting entities can
only leave ink unrepresented, which the report records as deletedIds.
"""

import copy

import numpy as np

from . import validate
from .errors import EngineError
from .fit import Arc, Circle, Ent, Line, Spline
from .units import format_length


def _geo(e):
    t = e.get("type")
    try:
        if t == "line":
            return Line(np.array(e["start"], float), np.array(e["end"], float))
        if t == "circle":
            return Circle(np.array(e["center"], float), float(e["radius"]))
        if t == "arc":
            c, r = np.array(e["center"], float), float(e["radius"])
            u = lambda a: np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
            return Arc(c, r, c + r * u(e["startAngle"]), c + r * u(e["endAngle"]), True)
        if t == "spline":
            return Spline(int(e["degree"]), np.array(e["controlPoints"], float),
                          np.array(e["knots"], float))
    except (KeyError, TypeError, ValueError):
        pass
    raise EngineError(f"Entity {e.get('id')!r} is not valid geometry.")


def keep_entities(geom, keep_ids):
    """Return a new geometry with only the entities whose ids are in keep_ids.

    keep_ids must be a subset of the ids in geom. The drawing is re-anchored so
    its lower-left corner stays at (0,0), and size, counts and open ends are
    recomputed.
    """
    current = {e["id"]: e for e in geom["entities"]}
    keep_ids = list(keep_ids)
    unknown = [i for i in keep_ids if i not in current]
    if unknown:
        raise EngineError(f"Unknown entity ids: {', '.join(map(str, unknown[:10]))}")
    if len(set(keep_ids)) != len(keep_ids):
        raise EngineError("Duplicate entity ids.")
    if not keep_ids:
        raise EngineError("A drawing must keep at least one entity.")

    keep = set(keep_ids)
    src = [e for e in geom["entities"] if e["id"] in keep]       # keep the server's order
    ents = [Ent(_geo(e), np.zeros((0, 2))) for e in src]
    ex0, ey0, ex1, ey1 = validate.overall_extents(ents)
    validate.translate(ents, -ex0, -ey0)

    out = copy.deepcopy(geom)
    out["entities"] = []
    for e, orig in zip(ents, src):
        j = validate.entity_json(e, 0)
        j["id"], j["layer"] = orig["id"], orig.get("layer", validate.LAYER)
        out["entities"].append(j)

    r = out["report"]
    open_pts = validate.open_ends(ents)
    r.update(width=float(ex1 - ex0), height=float(ey1 - ey0), counts=validate.counts(ents),
             openEnds=len(open_pts), openEndPoints=open_pts,
             sizeText=f"{format_length(ex1 - ex0)} x {format_length(ey1 - ey0)}")
    r["deletedIds"] = r.get("deletedIds", []) + [i for i in current if i not in keep]
    if "pixelTransform" in r:
        r["pixelTransform"]["dx"] += float(ex0)
        r["pixelTransform"]["dy"] += float(ey0)
        r["pixelTransform"]["svgMatrix"] = validate.svg_matrix(r["pixelTransform"])
    out["width"], out["height"] = r["width"], r["height"]
    return out
