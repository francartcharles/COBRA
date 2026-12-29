"""Import of CAD geometries (STEP, IGES, BREP) and automatic meshing with Gmsh.

Dependency: pip install gmsh   (includes the OpenCASCADE CAD kernel)

The volumes are meshed freely (unstructured) with linear tetrahedra (C3D4) or with hexahedra (C3D8R, each
tetrahedron split into 4 hexahedra: Mesh.SubdivisionAlgorithm = 2). The coordinates are converted to metres
by OpenCASCADE (option Geometry.OCCTargetUnit = "M"), whatever the unit of the STEP / IGES file; an
additional scale factor remains possible.

    from cobra.cad import mesh_cad, cad_volumes
    parts = mesh_cad("piece.step", mesh_size=1e-3, merge=False)   # [(name, nodes, [("C3D4", conn)])]
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CAD_EXTENSIONS = (".step", ".stp", ".iges", ".igs", ".brep", ".brp")

_cache: dict = {}


def gmsh_available() -> bool:
    """True if the gmsh Python module can be imported."""
    try:
        import gmsh  # noqa: F401
        return True
    except ImportError:
        return False


def _gmsh():
    """The gmsh module (RuntimeError if missing), with gmsh.initialize patched once so that it can be called
    from a worker thread (interruptible=False outside the main thread).
    """
    try:
        import gmsh
    except ImportError:
        raise RuntimeError("CAD import requires Gmsh: pip install gmsh") from None
    if not getattr(gmsh, "_cobra_init", False):
        # meshing run in a worker thread (progress bar of the GUI): no signal handler (Ctrl-C) installed by
        # Gmsh, which is impossible outside the main thread
        orig = gmsh.initialize

        def initialize(*a, **k):
            """gmsh.initialize that disables the signal handler when called outside the main thread."""
            import threading
            if threading.current_thread() is not threading.main_thread():
                k.setdefault("interruptible", False)
            try:
                return orig(*a, **k)
            except TypeError:                            # older Gmsh version
                k.pop("interruptible", None)
                return orig(*a, **k)
        gmsh.initialize = initialize
        gmsh._cobra_init = True
    return gmsh


def _load(gmsh, path, merge, heal=False):
    """Load the CAD file into a new Gmsh model (unit: metre); merge: fragment the volumes so that they share
    their common faces; heal: repair the shapes (degenerated edges such as cone apexes, small edges and faces,
    sewing). Returns the tags of the volumes; raises ValueError if the file has no solid.
    """
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")
    for opt in ("OCCFixDegenerated", "OCCFixSmallEdges", "OCCFixSmallFaces", "OCCSewFaces"):
        try:
            gmsh.option.setNumber(f"Geometry.{opt}", 1 if heal else 0)
        except Exception:  # noqa: BLE001  (option missing in an old Gmsh)
            pass
    gmsh.model.add("cobra_cad")
    gmsh.model.occ.importShapes(str(path))
    if heal:
        try:
            gmsh.model.occ.healShapes()
        except Exception:  # noqa: BLE001
            pass
    vols = gmsh.model.occ.getEntities(3)
    if not vols:
        raise ValueError(f"{Path(path).name}: no volume (solid) in the file")
    if merge and len(vols) > 1:
        # make the volumes conforming (shared common faces) for a continuous mesh
        gmsh.model.occ.fragment(vols[:1], vols[1:])
    gmsh.model.occ.synchronize()
    return [t for _, t in gmsh.model.getEntities(3)]


def cad_volumes(path) -> list[int]:
    """Tags of the volumes of a CAD file (no meshing)."""
    gmsh = _gmsh()
    gmsh.initialize()
    try:
        return _load(gmsh, path, merge=False)
    finally:
        gmsh.finalize()


#: meshing strategies tried in turn when Gmsh fails ("Identical points in triangulation", PLC errors...):
#: (heal the shapes, Gmsh options)
_ATTEMPTS = [
    (False, {}),
    (True, {"Mesh.RandomFactor": 1e-6}),
    (True, {"Mesh.RandomFactor": 1e-6, "Mesh.Algorithm": 1}),          # MeshAdapt (degenerated / periodic faces)
    (True, {"Mesh.RandomFactor": 1e-5, "Mesh.Algorithm": 5, "Mesh.Algorithm3D": 10}),   # Delaunay + HXT
]
_ATTEMPT_NAMES = ["default settings", "shape healing + random factor 1e-6",
                  "shape healing + MeshAdapt surface algorithm", "shape healing + Delaunay / HXT algorithms"]
#: note on the last CAD meshing (strategy used), shown by the interface
last_note: list[str] = []


def mesh_cad(path, mesh_size: float, merge: bool = False, volume: int | None = None,
             min_size_ratio: float = 0.2, optimize: bool = True, element: str = "C3D4"):
    """Mesh a CAD file. Returns a list of (name, nodes (N, 3), blocks).

    merge=True: all the volumes in a single conforming mesh (one part);
    merge=False: one entry per volume (each volume has its own nodes);
    volume: keep only one volume (Gmsh tag). Results are cached (file, mtime and settings).
    """
    path = Path(path)
    key = (str(path.resolve()), path.stat().st_mtime, float(mesh_size), bool(merge), volume, min_size_ratio, element)
    if key in _cache:
        return _cache[key]
    gmsh = _gmsh()
    errors = []
    for attempt, (heal, opts) in enumerate(_ATTEMPTS):
        gmsh.initialize()
        try:
            vols = _load(gmsh, path, merge, heal)
            for k, v in opts.items():
                gmsh.option.setNumber(k, v)
            coords, elems_of = _generate(gmsh, mesh_size, min_size_ratio, optimize, element)
        except ValueError:
            gmsh.finalize()
            raise
        except Exception as exc:  # noqa: BLE001  (Gmsh meshing failure: next strategy)
            errors.append(f"{_ATTEMPT_NAMES[attempt]}: {exc}")
            gmsh.finalize()
            continue
        break
    else:
        raise RuntimeError(
            f"{path.name}: Gmsh could not mesh the geometry with any strategy:\n  " + "\n  ".join(errors)
            + "\nTry another mesh size (finer than the smallest feature, or coarser), simplify the CAD (small "
            "faces, cone apexes, sliver faces) or export it again (STEP AP214 / BREP).")
    if errors:
        last_note[:] = [f"{path.name}: meshed with {_ATTEMPT_NAMES[attempt]} (failed before: {'; '.join(errors)})"]
    try:
        stem = path.stem
        result = []
        if merge:
            conn = np.concatenate([elems_of(v) for v in vols])
            result.append((stem,) + _compact(coords, conn, element))
        else:
            for v in vols:
                if volume is not None and v != volume:
                    continue
                conn = elems_of(v)
                if conn.shape[0]:
                    result.append((f"{stem}-vol{v}",) + _compact(coords, conn, element))
        if not result:
            raise ValueError(f"{path.name}: empty mesh (mesh size too large?)")
    finally:
        gmsh.finalize()
    _cache[key] = result
    return result


def _generate(gmsh, mesh_size, min_size_ratio, optimize, element):
    """3D mesh of the current Gmsh model: (coordinates, function volume tag -> connectivity).
    mesh_size: maximum size (minimum = min_size_ratio x mesh_size); element: "C3D4" or "C3D8R".
    """
    if element not in ("C3D4", "C3D8R"):
        raise ValueError(f"element not supported for free meshing: {element}")
    gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size))
    gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size) * min_size_ratio)
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    if element == "C3D8R":
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 2)     # all hexahedra (4 per tetrahedron)
    gmsh.model.mesh.generate(3)
    if optimize and element == "C3D4":
        gmsh.model.mesh.optimize("")
    tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    tags = np.asarray(tags, dtype=np.int64)
    lut = np.full(tags.max() + 1, -1, dtype=np.int64)
    lut[tags] = np.arange(tags.size)
    gtype, nn = (4, 4) if element == "C3D4" else (5, 8)        # Gmsh: 4 = tetrahedron, 5 = hexahedron

    def elems_of(vtag):
        """Connectivity (0-based node indices) of the volume elements of the Gmsh volume vtag."""
        etypes, _, enodes = gmsh.model.mesh.getElements(3, vtag)
        out = [lut[np.asarray(en, dtype=np.int64)].reshape(-1, nn)
               for et, en in zip(etypes, enodes) if int(et) == gtype]
        return np.concatenate(out) if out else np.zeros((0, nn), np.int64)

    return coords, elems_of


def mesh_primitive(kind: str, params: dict, mesh_size: float, element: str = "C3D4"):
    """Free (unstructured) mesh of a simple shape: "box" (lx, ly, lz) or "quarter_cylinder" (R, L; axis z,
    quarter x >= 0, y >= 0). Returns (nodes, blocks).
    """
    import math
    gmsh = _gmsh()
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cobra_primitive")
        if kind == "box":
            gmsh.model.occ.addBox(0, 0, 0, float(params["lx"]), float(params["ly"]), float(params["lz"]))
        elif kind == "quarter_cylinder":
            gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, float(params["L"]), float(params["R"]), angle=math.pi / 2)
        else:
            raise ValueError(f"unknown shape for free meshing: {kind}")
        gmsh.model.occ.synchronize()
        vols = [t for _, t in gmsh.model.getEntities(3)]
        coords, elems_of = _generate(gmsh, mesh_size, 0.5, True, element)
        conn = np.concatenate([elems_of(v) for v in vols])
    finally:
        gmsh.finalize()
    if conn.shape[0] == 0:
        raise ValueError("empty free mesh (mesh size too large?)")
    nodes, blocks = _compact(coords, conn, element)
    return nodes, blocks


def _compact(coords, conn, element="C3D4"):
    """Keep only the nodes used by conn and renumber them: (nodes, [(element, conn)])."""
    used = np.unique(conn)
    new = np.full(coords.shape[0], -1, dtype=np.int64)
    new[used] = np.arange(used.size)
    return coords[used], [(element, new[conn])]


def display_surface_cad(path, merge: bool = False, volume: int | None = None):
    """Display surface of a CAD file (part not meshed): triangulation of the skin of the volumes, fine on
    curved faces. Returns [(name, nodes (N, 3), triangles (M, 3), volume)].
    The triangulation is only a picture of the geometry: if Gmsh fails with every strategy (healing, other
    algorithms, coarser display), the bounding box of each volume is shown instead (exact volume and mass kept),
    so that the part can always be imported and its mesh set in the Mesh tab.
    """
    path = Path(path)
    gmsh = _gmsh()
    errors = []
    attempts = _ATTEMPTS + [(True, {"Mesh.RandomFactor": 1e-5, "Mesh.Algorithm": 1, "_coarse": 1})]
    for k, (heal, opts) in enumerate(attempts):
        gmsh.initialize()
        try:
            vols = _load(gmsh, path, merge, heal)
            result = _display_skin(gmsh, path, vols, merge, volume, opts)
        except ValueError:
            gmsh.finalize()
            raise
        except Exception as exc:  # noqa: BLE001  (triangulation failure: next strategy)
            errors.append(f"{(_ATTEMPT_NAMES + ['coarse display'])[k]}: {exc}")
            gmsh.finalize()
            continue
        gmsh.finalize()
        if errors:
            last_note[:] = [f"{path.name}: display surface made with {(_ATTEMPT_NAMES + ['coarse display'])[k]} "
                            f"(failed before: {'; '.join(errors)})"]
        return result
    # last resort: bounding boxes of the volumes (geometry still imported, exact volume)
    gmsh.initialize()
    try:
        vols = _load(gmsh, path, merge, False)
        groups = [(path.stem, vols)] if merge else [(f"{path.stem}-vol{v}", [v]) for v in vols
                                                     if volume is None or v == volume]
        result = []
        for name, vs in groups:
            bb = np.array([gmsh.model.getBoundingBox(3, v) for v in vs])
            lo, hi = bb[:, :3].min(axis=0), bb[:, 3:].max(axis=0)
            nodes, tri = _box_surface(lo, hi)
            V = float(sum(gmsh.model.occ.getMass(3, v) for v in vs))
            result.append((name, nodes, tri, V))
    finally:
        gmsh.finalize()
    last_note[:] = [f"{path.name}: the surface could not be triangulated for display ({errors[-1] if errors else ''}); "
                    "bounding box shown — the mesh is made in the Mesh tab"]
    return result


def _box_surface(lo, hi):
    """Triangulated surface of the box [lo, hi]: (nodes (8, 3), triangles (12, 3)), outward normals."""
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    n = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], float)
    q = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    tri = np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))], np.int64)
    return n, tri


def _display_skin(gmsh, path, vols, merge, volume, opts):
    """Triangulation of the skin of the loaded volumes (display surface) with the Gmsh options opts."""
    xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
    diag = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin])) or 1.0
    coarse = opts.get("_coarse", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", diag / (12.0 if coarse else 25.0))
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12 if coarse else 24)   # elements per 2 pi of curvature
    for k, v in opts.items():
        if not k.startswith("_"):
            gmsh.option.setNumber(k, v)
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    tags = np.asarray(tags, dtype=np.int64)
    lut = np.full(tags.max() + 1, -1, dtype=np.int64)
    lut[tags] = np.arange(tags.size)

    def skin(vs):
        """Triangles (global node indices) of the boundary faces of the volumes vs."""
        faces = {abs(t) for v in vs for _, t in gmsh.model.getBoundary([(3, v)], combined=merge,
                                                                        oriented=False, recursive=False)}
        out = []
        for f in sorted(faces):
            etypes, _, enodes = gmsh.model.mesh.getElements(2, f)
            out += [lut[np.asarray(en, dtype=np.int64)].reshape(-1, 3) for et, en in zip(etypes, enodes) if int(et) == 2]
        return np.concatenate(out) if out else np.zeros((0, 3), np.int64)

    result = []
    groups = [(path.stem, vols)] if merge else [(f"{path.stem}-vol{v}", [v]) for v in vols
                                                 if volume is None or v == volume]
    for name, vs in groups:
        tri = skin(vs)
        if tri.shape[0] == 0:
            continue
        used, inv = np.unique(tri, return_inverse=True)
        V = float(sum(gmsh.model.occ.getMass(3, v) for v in vs))
        result.append((name, coords[used], inv.reshape(tri.shape), V))
    if not result:
        raise ValueError(f"{path.name}: empty surface")
    return result
