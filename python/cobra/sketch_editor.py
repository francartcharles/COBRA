"""Logic of the sketch editor (without Qt): drawing tools, snapping, editing, fillets, undo / redo.

Coordinates in metres (u, v of the sketch plane). The Qt widget (gui/sketcher.py) only forwards the mouse
events to a SketchModel and draws its entities, pending points and dimension labels.

    ed = SketchModel()
    ed.set_tool("line"); ed.click((0, 0)); ed.click((1e-2, 0)); ed.click((1e-2, 5e-3)); ed.click((0, 0))

Entities are dicts: {"type": "line", "p1", "p2"}, {"type": "arc", "p1", "p2", "pm" (through point)},
{"type": "circle", "c", "r"}, with the optional flags "construction" and "partition". Constraints and
dimensions are solved by sketch_constraints.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .sketch import Curve, SketchError, circle_3p, sketch_bounds, TEMPLATES
from . import sketch_constraints as sc

TOOLS = {
    "select": ("Select / move", "Click an entity (Shift: add), drag a vertex to "
                                          "move it, double-click to edit the coordinates"),
    "line": ("Lines (polyline)", None),
    "rect": ("Rectangle", None),
    "circle": ("Circle (centre, point)", None),
    "arc_c": ("Arc (centre, start, end)", None),
    "arc3": ("Arc (3 points)", None),
    "arc_t": ("Tangent arc (at the end of a line or an arc)", None),
    "fillet": ("Fillet", "Click the vertex shared by two lines (fillet radius above)"),
    "construction": ("Construction line (axis)", None),
    "horizontal": ("Horizontal", "Click a line to make it horizontal (click again: remove)"),
    "vertical": ("Vertical", "Click a line to make it vertical (click again: remove)"),
    "fix": ("Fix a point", "Click a vertex or a centre to fix it at its current coordinates "
                              "(click again: release)"),
    "dim": ("Dimension (length, distance, radius)", None),
}

_PROMPTS = {
    "line": ["Line: start point", "Line: next point (click on the start point to close; "
                                        "right click or Esc to finish)"],
    "rect": ["Rectangle: first corner", "Rectangle: opposite corner"],
    "circle": ["Circle: centre", "Circle: point on the circle"],
    "arc_c": ["Arc: centre", "Arc: start point (sets the radius)",
              "Arc: end point (counter-clockwise; Shift: clockwise)"],
    "arc3": ["Arc: start point", "Arc: end point", "Arc: through point"],
    "construction": ["Construction line: first point", "Construction line: second point"],
    "arc_t": ["Tangent arc: end of an existing line or arc",
              "Tangent arc: end point (chained; right click or Esc to finish)"],
    "dim": ["Dimension: click a point, a line, an arc or a circle (radius)",
            "Dimension: second point or line (distance, angle) — click in empty space after a line: its length"],
}


def _p(x):
    """Point as a list of two Python floats (JSON-friendly)."""
    return [float(x[0]), float(x[1])]


def distance_to_entity(e, p):
    """Distance from the point p to the entity e (line segment, circle, or arc; arc end points when outside the arc).
    """
    p = np.asarray(p, float)
    if e["type"] == "line":
        a, b = np.asarray(e["p1"], float), np.asarray(e["p2"], float)
        d = b - a
        t = np.clip(np.dot(p - a, d) / max(np.dot(d, d), 1e-300), 0, 1)
        return float(np.linalg.norm(p - (a + t * d)))
    if e["type"] == "circle":
        return abs(float(np.linalg.norm(p - np.asarray(e["c"], float))) - float(e["r"]))
    try:
        c = Curve.from_entity(e)
    except SketchError:
        return float(min(np.linalg.norm(p - np.asarray(e[k], float)) for k in ("p1", "p2")))
    ang = math.atan2(p[1] - c.c[1], p[0] - c.c[0])
    rel = (ang - c.a0) % (2 * math.pi) if c.sweep > 0 else (c.a0 - ang) % (2 * math.pi)
    if rel <= abs(c.sweep):
        return abs(float(np.linalg.norm(p - c.c)) - c.r)
    return float(min(np.linalg.norm(p - c.start), np.linalg.norm(p - c.end)))


def arc_from_center(c, s, e, cw=False):
    """Arc of centre c and radius |s - c|, from s towards the direction of e (counter-clockwise, clockwise if cw)."""
    c, s, e = (np.asarray(x, float) for x in (c, s, e))
    r = float(np.linalg.norm(s - c))
    if r <= 0 or np.linalg.norm(e - c) <= 0:
        raise SketchError("zero-radius arc")
    a1 = math.atan2(s[1] - c[1], s[0] - c[0])
    a2 = math.atan2(e[1] - c[1], e[0] - c[0])
    sweep = (a2 - a1) % (2 * math.pi)
    if cw:
        sweep -= 2 * math.pi
    if abs(sweep) < 1e-9:
        raise SketchError("zero-angle arc")
    am = a1 + 0.5 * sweep
    p2 = c + r * np.array([math.cos(a2), math.sin(a2)])
    pm = c + r * np.array([math.cos(am), math.sin(am)])
    return {"type": "arc", "p1": _p(s), "p2": _p(p2), "pm": _p(pm)}


def fillet(entities, vertex, radius, tol):
    """Fillet of radius radius between the two lines that meet at vertex (the list is modified in place).

    The two lines are trimmed at the tangent points and the tangent arc is appended; raises SketchError when
    the vertex is not shared by exactly two lines, the lines are aligned or the radius is too large.
    """
    v = np.asarray(vertex, float)
    hits = []
    for i, e in enumerate(entities):
        if e["type"] != "line" or e.get("construction"):
            continue
        for k, o in (("p1", "p2"), ("p2", "p1")):
            if np.linalg.norm(np.asarray(e[k], float) - v) <= tol:
                hits.append((i, k, o))
    if len(hits) != 2:
        raise SketchError("fillet: choose a vertex shared by exactly two lines", [v])
    (i1, k1, o1), (i2, k2, o2) = hits
    V = np.asarray(entities[i1][k1], float)
    A, B = np.asarray(entities[i1][o1], float), np.asarray(entities[i2][o2], float)
    la, lb = np.linalg.norm(A - V), np.linalg.norm(B - V)
    d1, d2 = (A - V) / la, (B - V) / lb
    phi = math.acos(float(np.clip(np.dot(d1, d2), -1.0, 1.0)))
    if phi < 1e-6 or phi > math.pi - 1e-6:
        raise SketchError("fillet: aligned lines", [v])
    if radius <= 0:
        raise SketchError("fillet: zero or negative radius")
    t = radius / math.tan(0.5 * phi)
    if t >= min(la, lb) * (1 - 1e-9):
        raise SketchError(f"fillet: radius too large (at most {min(la, lb) * math.tan(0.5 * phi):.4g} m)", [v])
    T1, T2 = V + t * d1, V + t * d2
    bis = (d1 + d2) / np.linalg.norm(d1 + d2)
    C = V + bis * radius / math.sin(0.5 * phi)
    M = C - bis * radius
    entities[i1][k1] = _p(T1)
    entities[i2][k2] = _p(T2)
    entities.append({"type": "arc", "p1": _p(T1), "p2": _p(T2), "pm": _p(M)})
    return entities


class SketchModel:
    """State of the editor: entities, constraints, current tool, pending points, selection, history."""

    def __init__(self, entities=None, constraints=None):
        """Editor state for the given entities and constraints (deep copies)."""
        self.entities = copy.deepcopy(entities or [])
        self.tool = "line"
        self.pending = []
        self.chain_start = None
        self.selected = set()
        self.undo_stack, self.redo_stack = [], []
        self.grid = 1e-3                 # grid step (m)
        self.snap_grid = True
        self.partition_mode = False         # drawn entities: partition lines (meshing only)
        self.fillet_radius = 1e-3
        self.message = ""
        self._drag = None
        self.constraints = copy.deepcopy(constraints or [])
        self.implicit = True             # keep horizontals, verticals and tangencies
        self._tan = None                 # start direction of the tangent arc

    # ---------------------------------------------------------------- history
    def _state(self):
        """Snapshot (deep copy) of the entities and constraints for the undo stack."""
        return copy.deepcopy((self.entities, self.constraints))

    def _push(self):
        """Save the current state before a modification (at most 200 undo levels; clears redo)."""
        self.undo_stack.append(self._state())
        del self.undo_stack[:-200]
        self.redo_stack.clear()

    def _restore(self, st):
        """Restore a snapshot."""
        self.entities, self.constraints = st

    def undo(self):
        """Undo the last modification."""
        if self.undo_stack:
            self.redo_stack.append(self._state())
            self._restore(self.undo_stack.pop())
            self.selected.clear(); self.cancel()

    def redo(self):
        """Redo the last undone modification."""
        if self.redo_stack:
            self.undo_stack.append(self._state())
            self._restore(self.redo_stack.pop())
            self.selected.clear(); self.cancel()

    def _revert(self):
        """Cancel the last modification (it cannot be redone)."""
        if self.undo_stack:
            self._restore(self.undo_stack.pop())

    def set_entities(self, ents, constraints=()):
        """Replace all the entities (and constraints), as one undoable step."""
        self._push()
        self.entities = copy.deepcopy(ents)
        self.constraints = copy.deepcopy(list(constraints))
        self.selected.clear(); self.cancel()

    def load_template(self, key):
        """Load one of the predefined sketches (TEMPLATES)."""
        self.set_entities(TEMPLATES[key][1]())

    def clear(self):
        """Remove all the entities (undoable)."""
        if self.entities:
            self.set_entities([])

    # ---------------------------------------------------------------- tools
    def set_tool(self, tool):
        """Select the current tool (key of TOOLS) and drop the pending points."""
        if tool not in TOOLS:
            raise ValueError(tool)
        self.tool = tool
        self.cancel()

    def cancel(self):
        """Drop the pending points (end of a polyline or of a tangent-arc chain)."""
        self.pending = []
        self.chain_start = None
        self._tan = None

    finish = cancel

    def prompt(self):
        """Help text of the current tool for its current step."""
        if self.tool in _PROMPTS:
            steps = _PROMPTS[self.tool]
            return steps[min(len(self.pending), len(steps) - 1)]
        return TOOLS[self.tool][1]

    # ---------------------------------------------------------------- snapping
    def vertices(self):
        """Vertices of the entities: end points, centres of circles and arcs."""
        out = []
        for e in self.entities:
            if e["type"] == "circle":
                out.append(np.asarray(e["c"], float))
            else:
                out += [np.asarray(e["p1"], float), np.asarray(e["p2"], float)]
                if e["type"] == "arc":
                    try:
                        out.append(Curve.from_entity(e).c)
                    except SketchError:
                        pass
        return out

    def ref_vertices(self):
        """Vertices and centres of the reference geometry (outlines of the part in the sketch plane)."""
        out = []
        for e in getattr(self, "reference", None) or []:
            if e["type"] == "circle":
                out.append(np.asarray(e["c"], float))
                continue
            out += [np.asarray(e["p1"], float), np.asarray(e["p2"], float)]
            if e["type"] == "arc":
                try:
                    out.append(Curve.from_entity(e).c)
                except SketchError:
                    pass
        return out

    def snap(self, p, tol):
        """Snapping: existing vertices (and centres) within tol (reference geometry included), then the grid.

        Returns (point, snapped_to_vertex).
        """
        p = np.asarray(p, float)
        best, bd = None, tol
        for q in self.vertices() + self.ref_vertices() + \
                ([np.asarray(self.chain_start, float)] if self.chain_start is not None else []):
            d = float(np.linalg.norm(q - p))
            if d <= bd:
                best, bd = q, d
        if best is not None:
            return _p(best), True
        if self.snap_grid and self.grid > 0:
            return _p(np.round(p / self.grid) * self.grid), False
        return _p(p), False

    # ---------------------------------------------------------------- drawing
    def click(self, p, shift=False, tol=0.0):
        """Point chosen (already snapped) for the current tool. Returns True if the sketch changed."""
        p = _p(p)
        t = self.tool
        if t == "select":
            i = self.pick(p, tol)
            if i is None:
                if not shift:
                    self.selected.clear()
            elif shift:
                self.selected ^= {i}
            else:
                self.selected = {i}
            return False
        if t == "fillet":
            self._push()
            n0 = len(self.entities)
            try:
                fillet(self.entities, p, self.fillet_radius, max(tol, 1e-12))
            except SketchError:
                self._revert()
                raise
            # the shortened lines lose their length dimension, the removed corner its constraints
            old = self.undo_stack[-1][0]
            moved = {(i, k) for i in range(n0) for k in ("p1", "p2")
                     if self.entities[i]["type"] == "line" and self.entities[i][k] != old[i][k]}
            trimmed = {i for i, _ in moved}
            keep = []
            for c in self.constraints:
                pts = [c["ref"]] if c["type"] == "fixed" else c.get("refs", [])
                if (c["type"] == "length" and c["ent"] in trimmed) or \
                        any((r["ent"], r["key"]) in moved for r in pts):
                    continue
                keep.append(c)
            self.constraints = keep
            return True
        if t == "fix":
            return self.toggle_fixed(p, tol)
        if t in ("horizontal", "vertical"):
            return self.toggle_direction(p, tol, t)
        if t == "arc_t":
            if not self.pending:
                cand = [(i, k) for i, e in enumerate(self.entities)
                        if e["type"] in ("line", "arc") and not e.get("construction")
                        for k in ("p1", "p2") if np.linalg.norm(np.subtract(e[k], p)) <= max(tol, 1e-12)]
                if len(cand) != 1:
                    raise SketchError("tangent arc: choose the free end of a line or an arc", [p])
                i, k = cand[0]
                self._tan = sc.end_tangent(self.entities[i], k)
                self.pending = [list(self.entities[i][k])]
                return False
            arc = sc.tangent_arc(self.pending[0], self._tan, p)
            self._push()
            self.entities.append(self._tag(arc))
            self._tan = sc.end_tangent(arc, "p2")
            self.pending = [arc["p2"]]
            return True
        if t == "line":
            if not self.pending:
                self.pending = [p]; self.chain_start = p
                return False
            a = self.pending[-1]
            if np.linalg.norm(np.subtract(p, a)) <= 1e-15:
                return False
            self._push()
            self.entities.append(self._tag({"type": "line", "p1": a, "p2": p}))
            if self.chain_start is not None and len(self.pending) >= 2 and \
                    np.linalg.norm(np.subtract(p, self.chain_start)) <= max(tol, 1e-15):
                self.cancel()                              # profile closed on its start point
            else:
                self.pending.append(p)
            return True
        self.pending.append(p)
        need = {"rect": 2, "circle": 2, "arc_c": 3, "arc3": 3, "construction": 2}[t]
        if len(self.pending) < need:
            return False
        pts = self.pending
        self.pending = []
        new = self._make(t, pts, shift)
        if not new:
            return False
        self._push()
        self.entities += [self._tag(e) for e in new]
        return True

    def _tag(self, e):
        """"Partition" mode: the drawn entity is a partition line (not a construction line)."""
        if self.partition_mode and not e.get("construction"):
            e["partition"] = True
        return e

    def _make(self, t, pts, shift=False):
        """Entities created by the tool t from its points pts (rectangle, circle, construction line, arcs)."""
        a = np.asarray(pts[0], float); b = np.asarray(pts[1], float)
        if t == "rect":
            if abs(a[0] - b[0]) <= 0 or abs(a[1] - b[1]) <= 0:
                raise SketchError("zero-thickness rectangle")
            from .sketch import rectangle
            return rectangle(min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
        if t == "circle":
            r = float(np.linalg.norm(b - a))
            if r <= 0:
                raise SketchError("zero-radius circle")
            return [{"type": "circle", "c": _p(a), "r": r}]
        if t == "construction":
            if np.linalg.norm(b - a) <= 0:
                raise SketchError("zero-length line")
            return [{"type": "line", "p1": _p(a), "p2": _p(b), "construction": True}]
        if t == "arc_c":
            return [arc_from_center(a, b, pts[2], cw=shift)]
        if t == "arc3":
            if circle_3p(a, np.asarray(pts[2], float), b) is None:
                raise SketchError("arc: three aligned points")
            return [{"type": "arc", "p1": _p(a), "p2": _p(b), "pm": _p(pts[2])}]
        return []

    def preview(self, p, shift=False):
        """Temporary (rubber-band) entities between the pending points and the cursor."""
        if not self.pending:
            return []
        try:
            if self.tool == "line":
                return [{"type": "line", "p1": self.pending[-1], "p2": _p(p)}]
            if self.tool == "arc_c" and len(self.pending) == 1:
                return [{"type": "circle", "c": self.pending[0], "r": float(np.linalg.norm(np.subtract(p, self.pending[0]))),
                         "construction": True}]
            if self.tool == "arc_t":
                return [sc.tangent_arc(self.pending[0], self._tan, p)]
            if self.tool == "dim":
                return [{"type": "line", "p1": self.pending[0], "p2": _p(p), "construction": True}]
            if self.tool == "arc3" and len(self.pending) == 1:
                return [{"type": "line", "p1": self.pending[0], "p2": _p(p), "construction": True}]
            return self._make(self.tool, self.pending + [_p(p)], shift)
        except SketchError:
            return []

    # ---------------------------------------------------------------- selection / editing
    def pick(self, p, tol):
        """Index of the entity nearest to p within tol, or None."""
        best, bd = None, tol
        for i, e in enumerate(self.entities):
            d = distance_to_entity(e, p)
            if d <= bd:
                best, bd = i, d
        return best

    def delete_selected(self):
        """Delete the selected entities (constraints renumbered / removed). Returns True if something was deleted."""
        if not self.selected:
            return False
        self._push()
        self.constraints = sc.remap_after_delete(self.constraints, self.selected)
        self.entities = [e for i, e in enumerate(self.entities) if i not in self.selected]
        self.selected.clear()
        return True

    def replace(self, i, e):
        """New coordinates of an entity, then the constraints are solved again (the edited points are imposed)."""
        self._push()
        old = self.entities[i]
        self.entities[i] = copy.deepcopy(e)
        pins = [({"ent": i, "key": k}, list(sc.entity_point(e, k))) for k in sc.entity_slots(e)
                if not np.allclose(sc.entity_point(e, k), sc.entity_point(old, k))]
        try:
            self.entities = sc.solve(self.entities, self.constraints, self.implicit, pins) if self.constraints \
                else self.entities
        except SketchError:
            self._revert()
            raise

    # ---------------------------------------------------------------- constraints and dimensions
    def toggle_fixed(self, p, tol):
        """"Fix" tool: fix the vertex or centre clicked at its current coordinates (a fixed point is released)."""
        refs = sc.refs_at(self.entities, p, max(tol, 1e-12))
        if not refs:
            raise SketchError("fix: click a vertex or a centre", [p])
        at = sc.entity_point(self.entities[refs[0]["ent"]], refs[0]["key"])
        self._push()
        for k, c in enumerate(self.constraints):
            if c["type"] == "fixed" and np.linalg.norm(
                    sc.entity_point(self.entities[c["ref"]["ent"]], c["ref"]["key"]) - at) <= max(tol, 1e-12):
                del self.constraints[k]                      # already fixed: released
                return True
        self.constraints.append({"type": "fixed", "ref": refs[0], "at": [float(at[0]), float(at[1])]})
        return True

    def fixed_points(self):
        """Coordinates of the fixed points (for the display)."""
        return [np.asarray(c["at"], float) for c in self.constraints if c["type"] == "fixed"]

    def dim_click(self, p, tol):
        """Dimension tool (two clicks). Returns None (first object memorised) or:
        ("radius", i)                  arc or circle (a single click)
        ("length", i)                  line then a click in empty space or on the same line
        ("distance", ref_a, ref_b)     two points (true / horizontal / vertical type to be chosen)
        ("pl_dist", ref, i)            a point and a line (in any order)
        ("ll", i, j, parallel)         two lines: distance (if parallel) or angle
        """
        tol = max(tol, 1e-12)
        refs = sc.refs_at(self.entities, p, tol)
        hit = None if refs else self.pick(p, tol)
        if not self.pending:
            if refs:
                self._dim_first = ("point", refs[0])
                self.pending = [list(sc.entity_point(self.entities[refs[0]["ent"]], refs[0]["key"]))]
                return None
            if hit is None:
                raise SketchError("dimension: click a line, an arc, a circle or a vertex", [p])
            if self.entities[hit]["type"] != "line":
                return ("radius", hit)
            self._dim_first = ("line", hit)
            e = self.entities[hit]
            self.pending = [list(0.5 * (np.asarray(e["p1"], float) + np.asarray(e["p2"], float)))]
            return None
        kind, first = self._dim_first
        self.cancel()
        if kind == "point":
            if refs:
                a, b = first, refs[0]
                if np.allclose(sc.entity_point(self.entities[a["ent"]], a["key"]),
                               sc.entity_point(self.entities[b["ent"]], b["key"]), atol=1e-15):
                    raise SketchError("dimension: the two points coincide", [p])
                return ("distance", a, b)
            if hit is not None and self.entities[hit]["type"] == "line":
                return self._pl(first, hit, p)
            raise SketchError("dimension: click a second point or a line", [p])
        # first selection: a line
        if refs:
            return self._pl(refs[0], first, p)
        if hit is None or hit == first:
            return ("length", first)
        if self.entities[hit]["type"] != "line":
            raise SketchError("dimension: a line and an arc cannot be dimensioned together (dimension the centre or "
                              "an end of the arc)", [p])
        u = sc._unit(np.subtract(self.entities[first]["p2"], self.entities[first]["p1"]))
        w = sc._unit(np.subtract(self.entities[hit]["p2"], self.entities[hit]["p1"]))
        return ("ll", first, hit, abs(u[0] * w[1] - u[1] * w[0]) < 1e-9)

    def _pl(self, ref, i, p):
        """Point-to-line dimension (refused when the point is an end of that line)."""
        if ref["ent"] == i and ref["key"] in ("p1", "p2"):
            raise SketchError("dimension: the point lies on the line", [p])
        return ("pl_dist", ref, i)

    def add_dimension(self, kind, value, ent=None, refs=None, ents=None):
        """Add a dimension of type kind and value (m, or degrees for an angle), then solve; returns its index."""
        if kind == "angle":
            if not 0 < value < 180:
                raise SketchError("angle expected in ]0, 180[°")
        elif value <= 0:
            raise SketchError("zero or negative dimension")
        c = {"type": kind, "value": float(value)}
        if ent is not None:
            c["ent"] = int(ent)
        if refs is not None:
            c["refs"] = copy.deepcopy(list(refs))
        if ents is not None:
            c["ents"] = [int(i) for i in ents]
        self._push()
        self.constraints.append(c)
        self._resolve()
        return len(self.constraints) - 1

    def toggle_direction(self, p, tol, kind):
        """Horizontal / Vertical tools: constraint on the clicked line (clicking again removes it)."""
        i = self.pick(p, max(tol, 1e-12))
        if i is None or self.entities[i]["type"] != "line":
            raise SketchError(f"{sc.GEOM_KINDS[kind].lower()}: click a line", [p])
        self._push()
        for k, c in enumerate(self.constraints):
            if c["type"] in ("horizontal", "vertical") and c["ent"] == i:
                del self.constraints[k]
                if c["type"] == kind:
                    return True                              # same constraint: removed
                break
        self.constraints.append({"type": kind, "ent": i})
        self._resolve()
        return True

    def set_value(self, k, value):
        """New value of the dimension k, then solve (undone if the sketch cannot satisfy it)."""
        if self.constraints[k]["type"] == "angle":
            if not 0 < value < 180:
                raise SketchError("angle expected in ]0, 180[°")
        elif value <= 0:
            raise SketchError("zero or negative dimension")
        self._push()
        self.constraints[k]["value"] = float(value)
        self._resolve()

    def delete_constraint(self, k):
        """Delete the constraint k (undoable)."""
        self._push()
        del self.constraints[k]

    def _resolve(self):
        """Solve the constraints; the last modification is undone if they cannot be satisfied."""
        try:
            self.entities = sc.solve(self.entities, self.constraints, self.implicit)
        except SketchError:
            self._revert()
            raise

    def constraint_text(self, k, unit=1.0, uname="m"):
        """Text of the constraint k for the constraint list (lengths in display units unit / uname)."""
        c = self.constraints[k]
        if c["type"] == "fixed":
            return f"Fixed point ({c['at'][0] / unit:.5g}, {c['at'][1] / unit:.5g}) {uname}"
        if c["type"] in ("horizontal", "vertical"):
            return f"{sc.GEOM_KINDS[c['type']]}: line {c['ent'] + 1}"
        if c["type"] == "angle":
            return f"Angle = {c['value']:.6g}°"
        return f"{sc.DIM_KINDS[c['type']]} = {c['value'] / unit:.6g} {uname}"

    def labels(self):
        """[(index, position, value)] of the dimensions to display."""
        out = []
        for k, c in enumerate(self.constraints):
            if c["type"] == "fixed":
                continue
            try:
                out.append((k, sc.label_position(self.entities, c),
                        None if "value" not in c else float(c["value"])))
            except (SketchError, IndexError, KeyError):
                pass
        return out

    def begin_drag(self, p, tol):
        """Start moving a vertex (all the coincident end points follow). Returns True if a vertex was grabbed."""
        p = np.asarray(p, float)
        best, bd = None, tol
        for q in self.vertices():
            d = float(np.linalg.norm(q - p))
            if d <= bd:
                best, bd = q, d
        if best is None:
            return False
        refs = []
        eps = max(1e-9 * max(tol, 1e-12), 1e-15)
        for i, e in enumerate(self.entities):
            keys = ["c"] if e["type"] == "circle" else ["p1", "p2"]
            for k in keys:
                if np.linalg.norm(np.asarray(e[k], float) - best) <= max(eps, 1e-12):
                    refs.append((i, k))
            if e["type"] == "arc":
                try:
                    if np.linalg.norm(Curve.from_entity(e).c - best) <= 1e-12:
                        refs.append((i, "center"))
                except SketchError:
                    pass
        if not refs:
            return False
        self._push()
        self._drag = (best, refs, copy.deepcopy(self.entities))
        return True

    def drag_to(self, p):
        """Move the dragged vertex to p: constraint solve when there are constraints, otherwise a free move
        (arc ends keep the opening angle of the arc).
        """
        if self._drag is None:
            return
        origin, refs, base = self._drag
        if self.constraints or (self.implicit and len(base) <= 150):     # large sketches: free dragging
            ref = sc.refs_at(base, origin, 1e-12)
            if ref:
                if any(c["type"] == "fixed" and np.linalg.norm(np.asarray(c["at"]) - origin) <= 1e-12
                       for c in self.constraints):
                    raise SketchError("fixed point: release it ('Fix' tool) before moving it", [origin])
                try:
                    self.entities = sc.solve(base, self.constraints, self.implicit, [(ref[0], _p(p))])
                except SketchError:
                    pass                                     # impossible position: the last one is kept
                return
        d = np.asarray(p, float) - origin
        ents = copy.deepcopy(base)
        for i, k in refs:
            e = ents[i]
            if k == "center":                                   # move of the whole arc
                for kk in ("p1", "p2", "pm"):
                    e[kk] = _p(np.asarray(base[i][kk], float) + d)
            elif e["type"] == "arc":                            # end of an arc: same opening angle
                e[k] = _p(np.asarray(base[i][k], float) + d)
                try:
                    sw = Curve.from_entity(base[i]).sweep
                except SketchError:
                    continue
                p1, p2 = np.asarray(e["p1"], float), np.asarray(e["p2"], float)
                chord = p2 - p1
                L = float(np.linalg.norm(chord))
                if L > 0:
                    r = L / (2 * abs(math.sin(0.5 * sw)))
                    sag = r * (1 - math.cos(0.5 * sw))
                    nrm = np.array([chord[1], -chord[0]]) / L * math.copysign(1.0, sw)
                    e["pm"] = _p(0.5 * (p1 + p2) + nrm * sag)
            else:
                e[k] = _p(np.asarray(base[i][k], float) + d)
        self.entities = ents

    def end_drag(self):
        """End of the drag."""
        self._drag = None

    @property
    def dragging(self):
        """True while a vertex is being dragged."""
        return self._drag is not None

    # ---------------------------------------------------------------- miscellaneous
    def construction_axis(self):
        """First construction line (revolution axis) as {"p1", "p2"}, or None."""
        for e in self.entities:
            if e["type"] == "line" and e.get("construction"):
                return {"p1": list(e["p1"]), "p2": list(e["p2"])}
        return None

    def bounds(self):
        """Bounding box of the sketch."""
        return sketch_bounds(self.entities)

    def describe(self, i, unit=1.0, uname="m"):
        """Short description of the entity i (type, length / radius / angle) in display units."""
        e = self.entities[i]
        if e["type"] == "line":
            L = float(np.linalg.norm(np.subtract(e["p2"], e["p1"]))) / unit
            return ("construction line" if e.get("construction") else "line") + f", length {L:.6g} {uname}"
        if e["type"] == "circle":
            return f"circle, radius {float(e['r']) / unit:.6g} {uname}"
        try:
            c = Curve.from_entity(e)
            return f"arc, radius {c.r / unit:.6g} {uname}, angle {math.degrees(abs(c.sweep)):.4g}°"
        except SketchError:
            return "degenerate arc"


def parse_point(text, last=None, unit=1.0):
    """"u, v" or "@du, dv" (relative to the last point) in display units -> point (m)."""
    t = text.strip()
    rel = t.startswith("@")
    if rel:
        t = t[1:].strip()
    if ";" in t:
        parts = t.split(";")
    elif t.count(",") == 1:
        parts = t.split(",")
    elif t.count(",") == 3:                                    # decimal commas: "1,5, 2,0"
        q = [x.strip() for x in t.split(",")]
        parts = [q[0] + "." + q[1], q[2] + "." + q[3]]
    else:
        parts = t.split()
    parts = [x.strip() for x in parts if x.strip()]
    if len(parts) != 2:
        raise ValueError("coordinates expected: u, v   (or @du, dv relative to the last point)")
    u, v = (float(s.replace(",", ".")) * unit for s in parts)
    if rel:
        if last is None:
            raise ValueError("relative coordinates: no previous point")
        u += last[0]; v += last[1]
    return [u, v]
