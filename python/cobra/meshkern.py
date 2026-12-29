"""Compiled mesh kernels (Fortran library cobra_meshlib, OpenMP) with a numpy fallback.

The library is built with the solver (CMake: cobra_meshlib.dll on Windows, libcobra_meshlib.so on Linux, in
build/). Search order: variable COBRA_MESHLIB (path of the file), folder of COBRA_EXE, build/ and
build/Release/ of the repository. Missing, or COBRA_NO_MESHLIB=1: equivalent numpy functions (same results,
slower and more memory hungry).

Conventions: nodes (N, 3) float64, connectivities (E, k) int64 0-based; arrays that are already contiguous
with this type are passed without copy.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

import numpy as np

_LIB = None
_TRIED = False
_ERR = ""

_D = ctypes.POINTER(ctypes.c_double)
_I = ctypes.POINTER(ctypes.c_int64)
_I8 = ctypes.POINTER(ctypes.c_int8)
_N = ctypes.c_int64

_SIGS = {
    "cm_version": ([], ctypes.c_int),
    "cm_threads": ([], ctypes.c_int),
    "cm_set_threads": ([ctypes.c_int], None),
    "cm_box_hex": ([_N, _N, _N, _D, _D, _D, _D, _I], None),
    "cm_hex_vol_exact": ([_N, _D, _N, _I, _D], None),
    "cm_hex_vol_tri": ([_N, _D, _N, _I, _D], None),
    "cm_hex_vol_1pt": ([_N, _D, _N, _I, _D], None),
    "cm_tet_vol": ([_N, _D, _N, _I, _D], None),
    "cm_hex_corner_min": ([_N, _D, _N, _I, ctypes.c_int, _D], None),
    "cm_tet_quality": ([_N, _D, _N, _I, _D], None),
    "cm_tet_locate": ([_N, _D, _N, _I, _N, _D, _D, ctypes.c_double, _I8], None),
    "cm_face_match": ([_N, _I, _N, _I, _I, _I], None),
    "cm_elem_faces": ([_N, _N, _I, _N, _N, _I, _I], None),
}


def _candidates():
    """Candidate paths of the compiled library, in search order."""
    env = os.environ.get("COBRA_MESHLIB")
    if env:
        yield Path(env)
    names = ["cobra_meshlib.dll", "libcobra_meshlib.dll"] if sys.platform == "win32" else \
        ["libcobra_meshlib.dylib", "libcobra_meshlib.so"] if sys.platform == "darwin" else ["libcobra_meshlib.so"]
    dirs = []
    exe = os.environ.get("COBRA_EXE")
    if exe:
        dirs.append(Path(exe).parent)
    root = Path(__file__).resolve().parents[2]
    dirs += [root / "build", root / "build" / "Release"]
    for d in dirs:
        for n in names:
            yield d / n


def lib():
    """Loaded library, or None (numpy fallback). The first call searches and loads it, checks the
    version (>= 3) and declares the ctypes signatures; later calls return the cached result.
    """
    global _LIB, _TRIED, _ERR
    if _TRIED:
        return _LIB
    _TRIED = True
    if os.environ.get("COBRA_NO_MESHLIB", "").strip() not in ("", "0"):
        _ERR = "disabled by COBRA_NO_MESHLIB"
        return None
    for p in _candidates():
        if not p.is_file():
            continue
        try:
            if sys.platform == "win32":
                os.add_dll_directory(str(p.parent))          # Intel DLLs copied next to it (libiomp5md...)
                # several copies of the Intel OpenMP runtime in the process (numpy MKL): tolerated
                os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            L = ctypes.CDLL(str(p))
            for name, (args, res) in _SIGS.items():
                f = getattr(L, name)
                f.argtypes, f.restype = args, res
            if L.cm_version() < 3:
                raise OSError("incompatible version")
            _LIB = L
            _ERR = ""
            return _LIB
        except (OSError, AttributeError) as exc:
            _ERR = f"{p}: {exc}"
    if not _ERR:
        _ERR = "not built (cmake --build build)"
    return None


def status() -> str:
    """Status text (log, GUI): kernels in use and number of threads, or the reason of the fallback."""
    L = lib()
    if L is None:
        return f"mesh kernels: numpy ({_ERR})"
    return f"mesh kernels: Fortran/OpenMP, {L.cm_threads()} thread(s)"


def _f64(a):
    """Contiguous float64 view (or copy) of a."""
    return np.ascontiguousarray(a, dtype=np.float64)


def _i64(a):
    """Contiguous int64 view (or copy) of a."""
    return np.ascontiguousarray(a, dtype=np.int64)


def _p(a, t=_D):
    """ctypes pointer to the data of a (double by default)."""
    return a.ctypes.data_as(t)


# ---------------------------------------------------------------- generator
def box_hex(xs, ys, zs):
    """Grid of nodes (x fastest, then y, z) and hexahedra for the coordinates xs, ys, zs (meshgen.box_hex)."""
    xs, ys, zs = _f64(xs), _f64(ys), _f64(zs)
    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
    L = lib()
    if L is None:
        Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
        nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        nid = np.arange(nodes.shape[0]).reshape(nz + 1, ny + 1, nx + 1)
        k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        k, j, i = k.ravel(), j.ravel(), i.ravel()
        conn = np.column_stack([nid[k, j, i], nid[k, j, i + 1], nid[k, j + 1, i + 1], nid[k, j + 1, i],
                                nid[k + 1, j, i], nid[k + 1, j, i + 1], nid[k + 1, j + 1, i + 1], nid[k + 1, j + 1, i]])
        return nodes, conn
    nodes = np.empty(((nx + 1) * (ny + 1) * (nz + 1), 3))
    conn = np.empty((nx * ny * nz, 8), np.int64)
    L.cm_box_hex(nx, ny, nz, _p(xs), _p(ys), _p(zs), _p(nodes), _p(conn, _I))
    return nodes, conn


# ---------------------------------------------------------------- volumes
_XI = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
_HEX_FACES = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])
_HEX_NB = np.array([[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]])
_CHUNK = 1 << 20


def _chunked(fn, conn, *args):
    """numpy fallback by chunks (bounded memory on very large meshes)."""
    out = [fn(conn[s:s + _CHUNK], *args) for s in range(0, conn.shape[0], _CHUNK)]
    return np.concatenate(out) if out else np.zeros(0)


def _call_el(name, nodes, conn, *extra, k=None):
    """Call the per-element kernel name(nnode, nodes, nelem, conn, *extra, out) -> out (nelem,)."""
    L = lib()
    x, c = _f64(nodes), _i64(conn)
    out = np.empty(c.shape[0])
    if c.shape[0]:
        getattr(L, name)(x.shape[0], _p(x), c.shape[0], _p(c, _I), *extra, _p(out))
    return out


def _np_hex_exact(c, x):
    """numpy: exact volume of trilinear hexahedra (2 x 2 x 2 Gauss points)."""
    g = 1.0 / np.sqrt(3.0)
    xe = x[c]
    vol = np.zeros(c.shape[0])
    for a in (-g, g):
        for b in (-g, g):
            for cc in (-g, g):
                q = np.array([a, b, cc])
                dN = np.empty((8, 3))
                for k in range(3):
                    o = [m for m in range(3) if m != k]
                    dN[:, k] = _XI[:, k] * (1 + _XI[:, o[0]] * q[o[0]]) * (1 + _XI[:, o[1]] * q[o[1]]) / 8.0
                vol += np.linalg.det(np.einsum("eni,nk->eik", xe, dN))
    return vol


def hex_volumes_exact(nodes, conn):
    """Exact volume of the trilinear hexahedron (2 x 2 x 2 Gauss)."""
    if lib() is None:
        return _chunked(_np_hex_exact, np.asarray(conn), np.asarray(nodes, float))
    return _call_el("cm_hex_vol_exact", nodes, conn)


def _np_hex_tri(c, x):
    """numpy: volume of hexahedra with faces triangulated around their centre."""
    xe = x[c]
    C = xe.mean(axis=1)
    v = np.zeros(c.shape[0])
    for f in _HEX_FACES:
        fc = xe[:, f].mean(axis=1)
        for k in range(4):
            a, b = xe[:, f[k]], xe[:, f[(k + 1) % 4]]
            v -= np.einsum("ij,ij->i", b - C, np.cross(a - C, fc - C)) / 6.0
    return v


def hex_volumes_tri(nodes, conn):
    """Volume of the hexahedra, faces triangulated around their centre (degenerate ones included)."""
    if lib() is None:
        return _chunked(_np_hex_tri, np.asarray(conn), np.asarray(nodes, float))
    return _call_el("cm_hex_vol_tri", nodes, conn)


def _np_hex_1pt(c, x):
    """numpy: one-point volume 8 det J(0)."""
    J = np.einsum("eni,nj->eij", x[c], _XI) / 8.0
    return 8.0 * np.linalg.det(J)


def hex_volumes_1pt(nodes, conn):
    """Volume with one integration point (8 det J(0))."""
    if lib() is None:
        return _chunked(_np_hex_1pt, np.asarray(conn), np.asarray(nodes, float))
    return _call_el("cm_hex_vol_1pt", nodes, conn)


def _np_tet(c, x):
    """numpy: signed volume of tetrahedra."""
    p = x[c]
    return np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6.0


def tet_volumes(nodes, conn):
    """Signed volume of the tetrahedra."""
    if lib() is None:
        return _chunked(_np_tet, np.asarray(conn), np.asarray(nodes, float))
    return _call_el("cm_tet_vol", nodes, conn)


# ---------------------------------------------------------------- quality
def _np_corner(c, x, mode):
    """numpy: corner Jacobian ratios of hexahedra (see hex_corner_min for mode)."""
    xe = x[c]
    ed = xe[:, _HEX_NB, :] - xe[:, :, None, :]
    det = np.linalg.det(np.transpose(ed, (0, 1, 3, 2)))
    if mode == 2:
        ln = np.linalg.norm(ed, axis=3).prod(axis=2)
        return (det / np.maximum(ln, 1e-300)).min(axis=1)
    r = (det / np.maximum(det.mean(axis=1, keepdims=True), 1e-300)).min(axis=1)
    if mode == 1:
        deg = (np.diff(np.sort(c, axis=1), axis=1) == 0).any(axis=1)
        r = np.where(deg, 0.0, r)
    return r


def hex_corner_min(nodes, conn, mode=0):
    """mode 0: min of the corner Jacobians / mean; 1: same, 0 if nodes coincide (hex_quality);
    2: smallest scaled corner Jacobian (randmesh.scaled_jacobian).
    """
    if lib() is None:
        return _chunked(_np_corner, np.asarray(conn), np.asarray(nodes, float), mode)
    return _call_el("cm_hex_corner_min", nodes, conn, ctypes.c_int(mode))


def _np_tetq(c, x):
    """numpy: tetrahedron quality 6 sqrt(2) V / l_rms^3."""
    p = x[c]
    v = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6.0
    e = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    l2 = sum(np.sum((p[:, a] - p[:, b]) ** 2, axis=1) for a, b in e) / 6.0
    return 6.0 * np.sqrt(2.0) * v / np.maximum(l2, 1e-300) ** 1.5


def tet_quality(nodes, conn):
    """6 sqrt(2) V / l_rms^3 (1: regular tetrahedron, <= 0: inverted)."""
    if lib() is None:
        return _chunked(_np_tetq, np.asarray(conn), np.asarray(nodes, float))
    return _call_el("cm_tet_quality", nodes, conn)


# ---------------------------------------------------------------- location
def tet_locate(p, idx, tinv, ta, tol=1e-9):
    """Points p (n, 3) contained in one of their candidate tetrahedra idx (n, k) (indices >= nt: absent);
    tinv (nt, 3, 3), ta (nt, 3): barycentric coordinates lam = tinv (p - ta). Returns a boolean mask (n,).
    """
    p = _f64(p)
    idx = _i64(np.asarray(idx).reshape(p.shape[0], -1))
    tinv, ta = _f64(tinv), _f64(ta)
    nt = ta.shape[0]
    L = lib()
    if L is None:
        out = np.zeros(len(p), bool)
        for j in range(idx.shape[1]):
            rem = np.where(~out)[0]
            if rem.size == 0:
                break
            t = idx[rem, j]
            ok_t = t < nt
            rem, t = rem[ok_t], t[ok_t]
            lam = np.einsum("nij,nj->ni", tinv[t], p[rem] - ta[t])
            ok = (lam >= -tol).all(axis=1) & (lam.sum(axis=1) <= 1 + tol)
            out[rem[ok]] = True
        return out
    found = np.empty(p.shape[0], np.int8)
    if p.shape[0]:
        L.cm_tet_locate(p.shape[0], _p(p), idx.shape[1], _p(idx, _I), nt, _p(tinv), _p(ta), float(tol),
                        _p(found, _I8))
    return found.astype(bool)


# ---------------------------------------------------------------- faces
def face_match(fn):
    """Identical faces (same nodes, any order; -1 in 4th column for a triangle): (first, inv) with first =
    index of the first occurrence of each distinct face and inv = number of the distinct face of each face.
    Order of the distinct faces: order of appearance (compiled kernel) or sorted order (numpy fallback) -
    only the content matters.
    """
    fn = _i64(fn)
    if fn.shape[1] != 4:
        raise ValueError("face_match: (n, 4) faces expected")
    L = lib()
    if L is None or fn.shape[0] == 0:
        from .interactions import unique_rows
        first, inv, _ = unique_rows(np.sort(fn, axis=1))
        return first, inv
    nf = fn.shape[0]
    inv = np.empty(nf, np.int64)
    first = np.empty(nf, np.int64)
    nu = ctypes.c_int64(0)
    L.cm_face_match(nf, _p(fn, _I), 2 * nf + 1, _p(inv, _I), _p(first, _I), ctypes.byref(nu))
    return first[:nu.value].copy(), inv


def elem_faces(conn, ftab):
    """Faces of the elements (E nf, 4): conn[:, ftab] (-1 in 4th column for triangular faces)."""
    conn, ftab = _i64(conn), _i64(ftab)
    nface, nfv = ftab.shape
    L = lib()
    if L is None:
        f = conn[:, ftab].reshape(-1, nfv)
        return f if nfv == 4 else np.hstack([f, np.full((f.shape[0], 1), -1, np.int64)])
    fn = np.empty((conn.shape[0] * nface, 4), np.int64)
    if conn.shape[0]:
        L.cm_elem_faces(conn.shape[0], conn.shape[1], _p(conn, _I), nface, nfv, _p(ftab, _I), _p(fn, _I))
    return fn
