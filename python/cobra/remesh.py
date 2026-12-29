"""Remeshing of an imported mesh ("orphan mesh"): the outer surface of the volume (triangles) is extracted
and the inside is meshed again with the chosen method.

    nodes, blocks, msg = remesh(nodes, blocks, {"method": ..., "size": h, "element": "C3D4" | "C3D8R",
                                                "keep_surface": True, "trim": True, "seed": 0})

Methods:
    "free"   : free tetrahedra (Gmsh); keep_surface=True: the triangles of the original surface are kept
               (same boundary nodes), otherwise the surface is remeshed at the size h (sharp edges kept);
               C3D8R: 4 hexahedra per tetrahedron;
    "voxel"  : Cartesian grid of hexahedra of side h, boundary trimmed onto the surface (trim);
    "random" : random points, smoothed Delaunay tetrahedra (no Gmsh; C3D8R: 4 hexahedra per tetrahedron),
               surface remeshed (sharp edges kept).
"""
from __future__ import annotations

import math

import numpy as np

METHODS = {"free": "Free tetrahedra (Gmsh): surface of the imported mesh kept or remeshed",
           "voxel": "Cartesian grid (voxels): hexahedra along X, Y, Z, boundary trimmed onto the surface",
           "random": "Random Delaunay tetrahedra (no Gmsh), surface remeshed"}


def boundary_surface(nodes, blocks):
    """Outer surface of the volume elements: (nodes (n, 3), triangles (m, 3) with outward normals)."""
    from .interactions import exterior_triangles
    solid = [(et, c) for et, c in blocks if str(et).startswith("C3D")]
    if not solid:
        raise ValueError("remesh: no volume element in the imported mesh")
    T = exterior_triangles(solid)
    used, inv = np.unique(T, return_inverse=True)
    return np.asarray(nodes, float)[used], inv.reshape(T.shape)


def mean_edge(V, T):
    """Mean edge length of the triangles T of the surface V (default element size of a remesh)."""
    return float(np.mean(np.linalg.norm(V[T[:, 1]] - V[T[:, 0]], axis=1)))


def _gmsh_free(V, T, h, element, keep_surface, feature_angle=40.0):
    """Free Gmsh mesh of the closed surface (V, T) at the element size h.

    The surface is passed to Gmsh as a discrete entity. keep_surface=True: its triangles are used as they are
    (the boundary nodes do not change, the size grows from the boundary); otherwise the surface is classified
    (patches split at feature_angle, in degrees), reparametrized and remeshed at the size h. element:
    "C3D4", or "C3D8R" (each tetrahedron split into 4 hexahedra). Returns (nodes, [(element, connectivity)]);
    raises ValueError when Gmsh produced no volume element, and the Gmsh error when it refuses the surface.
    """
    from .cad import _gmsh, _generate, _compact
    gmsh = _gmsh()
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("cobra_remesh")
        s = gmsh.model.addDiscreteEntity(2)
        tags = np.arange(1, len(V) + 1)
        gmsh.model.mesh.addNodes(2, s, tags.tolist(), V.ravel().tolist())
        gmsh.model.mesh.addElementsByType(s, 2, [], (T + 1).ravel().tolist())
        if keep_surface:
            surfs = [s]
        else:                                             # surface remeshed: sharp edges kept
            gmsh.model.mesh.classifySurfaces(math.radians(feature_angle), True, True, math.pi)
            gmsh.model.mesh.createGeometry()
            surfs = [e[1] for e in gmsh.model.getEntities(2)]
        loop = gmsh.model.geo.addSurfaceLoop(surfs)
        vol = gmsh.model.geo.addVolume([loop])
        gmsh.model.geo.synchronize()
        if keep_surface:
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        coords, elems_of = _generate(gmsh, h, 0.3 if keep_surface else 0.5, True, element)
        conn = elems_of(vol)
    finally:
        gmsh.finalize()
    if not len(conn):
        raise ValueError("remesh: Gmsh produced no volume element (surface not closed?)")
    return _compact(coords, conn, element)


def remesh(nodes, blocks, opts):
    """Remesh the volume of the blocks (see the module): returns (nodes, [(type, connectivity)], message)."""
    method = opts.get("method", "free")
    element = opts.get("element", "C3D4")
    if element not in ("C3D4", "C3D8R"):
        raise ValueError("remesh: element C3D4 or C3D8R expected")
    from . import progress
    V, T = boundary_surface(nodes, blocks)
    progress.report(0.1)
    h = float(opts.get("size") or 0.0) or mean_edge(V, T)
    if method == "voxel":
        from .voxel import voxel_mesh
        X, conn, msg = voxel_mesh(V, T, h, trim=bool(opts.get("trim", True)), element=element)
        return X, [(element, conn)], f"remeshed: {msg}"
    if method == "random":
        from .randmesh import random_mesh_domain
        solid = [(et, c) for et, c in blocks if str(et) in ("C3D4", "C3D8R")]
        if not solid:
            raise ValueError("remesh: random mesh needs C3D4 / C3D8R elements in the imported mesh")
        X, conn, msg = random_mesh_domain(nodes, solid, h, int(opts.get("seed", 0)), element)
        return X, [(element, conn)], f"remeshed: {msg}"
    if method == "free":
        X, bl = _gmsh_free(V, T, h, element, bool(opts.get("keep_surface", True)))
        kept = " (boundary nodes of the imported mesh kept)" if opts.get("keep_surface", True) else ""
        return X, bl, f"remeshed: {len(bl[0][1])} {element} free elements, size {h:.4g}{kept}"
    raise ValueError(f"remesh: unknown method {method}")
