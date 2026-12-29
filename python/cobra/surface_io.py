"""Reading of triangulated surfaces (fragments): STL (ASCII / binary), PLY (ASCII / binary), legacy VTK (.vtk:
POLYDATA or UNSTRUCTURED_GRID, ASCII / binary, old and new cell formats) and VTU (XML: ascii, base64 binary
compressed or not, raw or base64 "appended" data).

    V, T = read_surface(path)     # vertices (n, 3), triangles (m, 3) oriented outwards

Volume mesh (.vtk / .vtu: tetrahedra, hexahedra, prisms, pyramids): outer surface. Polygons triangulated as
fans, coincident vertices merged, degenerate triangles removed, orientation made outward (positive volume).
Fallback: meshio, then pyvista, when they are installed.
"""
from __future__ import annotations

import base64
import re
import struct
import zlib
from pathlib import Path

import numpy as np

SURFACE_EXTENSIONS = (".stl", ".ply", ".vtk", ".vtu")


# --------------------------------------------------------------------------
# Clean-up
# --------------------------------------------------------------------------
def _fan(polys):
    """Polygons (lists of indices) -> fan triangles."""
    out = []
    for p in polys:
        for k in range(1, len(p) - 1):
            out.append((p[0], p[k], p[k + 1]))
    return np.asarray(out, np.int64).reshape(-1, 3)


# faces of the VTK volume cells (types 10 tetra, 12 hexa, 13 wedge, 14 pyramid), oriented outwards for a
# right-handed cell
_VTK_FACES = {10: [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)],
              12: [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
              13: [(0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)],
              14: [(0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]}
_VTK_SURF = {5, 7, 9, 6}                                  # triangle, polygon, quadrilateral, triangle strip


def _cells_to_triangles(conn_list, types):
    """VTK cells -> surface triangles (volume cells: their exterior faces, i.e. the faces found only once)."""
    surf, vol_faces = [], []
    for c, t in zip(conn_list, types):
        t = int(t)
        if t in (5, 7, 9):
            surf.append(list(c))
        elif t == 6:                                      # triangle strip
            for k in range(len(c) - 2):
                surf.append([c[k], c[k + 1], c[k + 2]] if k % 2 == 0 else [c[k + 1], c[k], c[k + 2]])
        elif t in _VTK_FACES:
            for f in _VTK_FACES[t]:
                vol_faces.append([c[i] for i in f])
    tris = _fan(surf) if surf else np.zeros((0, 3), np.int64)
    if vol_faces:
        keys = {}
        for f in vol_faces:
            k = tuple(sorted(f))
            keys[k] = None if k in keys else f
        tris = np.vstack([tris, _fan([f for f in keys.values() if f is not None])])
    return tris


def clean_surface(V, T, tol_rel=1e-9):
    """Coincident vertices merged (tolerance tol_rel x size), degenerate / duplicate triangles removed,
    outward orientation (positive enclosed volume).
    """
    V = np.asarray(V, float)
    T = np.asarray(T, np.int64).reshape(-1, 3)
    if not len(V) or not len(T):
        raise ValueError("empty surface")
    size = float(np.ptp(V, axis=0).max()) or 1.0
    q = np.round(V / (tol_rel * size)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    V, T = V[first], inv.ravel()[T]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    x = V[T]
    area = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    T = T[area > 1e-14 * size ** 2]
    _, uniq = np.unique(np.sort(T, axis=1), axis=0, return_index=True)
    T = T[np.sort(uniq)]
    used, inv = np.unique(T, return_inverse=True)
    V, T = V[used], inv.reshape(T.shape)
    x = V[T]
    vol = float(np.einsum("ij,ij->i", x[:, 0], np.cross(x[:, 1], x[:, 2])).sum() / 6.0)
    if vol < 0:
        T = T[:, [0, 2, 1]]
    return V, T


def repair_surface(V, T):
    """Surface prepared for a volume mesher: coincident vertices merged; coincident triangles of opposite
    orientation removed in pairs (internal wall); same-orientation duplicates kept once; then clean_surface.
    Returns (V, T, {"walls": triangles removed, "nonmanifold": edges shared by more than two triangles,
    "open": free edges}).
    """
    V = np.asarray(V, float)
    T = np.asarray(T, np.int64).reshape(-1, 3)
    size = float(np.ptp(V, axis=0).max()) or 1.0
    q = np.round(V / (1e-9 * size)).astype(np.int64)        # coincident vertices merged (before the duplicate test)
    _, first, inv0 = np.unique(q, axis=0, return_index=True, return_inverse=True)
    V, T = V[first], inv0.ravel()[T]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    key = np.sort(T, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    # orientation: even or odd permutation of the sorted vertices
    o = np.argsort(T, axis=1)
    par = ((o[:, 0] < o[:, 1]).astype(int) + (o[:, 0] < o[:, 2]) + (o[:, 1] < o[:, 2])) % 2
    sgn = np.where(par == 1, 1, -1)
    pos = np.bincount(inv, sgn > 0, minlength=len(cnt)).astype(int)
    neg = np.bincount(inv, sgn < 0, minlength=len(cnt)).astype(int)
    # internal wall: coincident opposite faces removed in pairs; same-direction duplicates: one is kept
    keep_pos = np.maximum(pos - neg, 0) > 0
    keep_neg = np.maximum(neg - pos, 0) > 0
    first = np.zeros(len(T), bool)
    order = np.lexsort((sgn, inv))
    st = np.ones(len(order), bool)
    st[1:] = (inv[order][1:] != inv[order][:-1]) | (sgn[order][1:] != sgn[order][:-1])
    first[order[st]] = True                               # first triangle of each (face, direction)
    keep = first & np.where(sgn > 0, keep_pos[inv], keep_neg[inv])
    dup = ~keep & (np.minimum(pos, neg)[inv] > 0)           # removed as part of a wall
    T = T[keep]
    V, T = clean_surface(V, T)                              # degenerate triangles, triplicates, orientation
    E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    _, ec = np.unique(E, axis=0, return_counts=True)
    used, inv2 = np.unique(T, return_inverse=True)
    return V[used], inv2.reshape(T.shape), {"walls": int(dup.sum()), "nonmanifold": int((ec > 2).sum()),
                                            "open": int((ec == 1).sum())}


# --------------------------------------------------------------------------
# STL
# --------------------------------------------------------------------------
def read_stl(path):
    """Read an STL file (binary, detected by its size, or ASCII): (vertices (3m, 3), triangles (m, 3))."""
    data = Path(path).read_bytes()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + 50 * n == len(data):                       # binary
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            V = rec["v"].reshape(-1, 3).astype(float)
            return V, np.arange(3 * n).reshape(-1, 3)
    txt = data.decode("latin-1")
    v = re.findall(r"vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)", txt)
    if not v:
        raise ValueError(f"{Path(path).name}: no triangle in the STL file")
    V = np.array(v, float)
    return V, np.arange(len(V)).reshape(-1, 3)


# --------------------------------------------------------------------------
# PLY
# --------------------------------------------------------------------------
_PLY_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2",
          "ushort": "u2", "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
          "float": "f4", "float32": "f4", "double": "f8", "float64": "f8"}


def read_ply(path):
    """Read a PLY file (ascii, binary little / big endian): (vertices, fan triangles of the faces)."""
    data = Path(path).read_bytes()
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise ValueError(f"{Path(path).name}: not a PLY file")
    nl = data.find(b"\n", end)
    head = data[:end].decode("latin-1").splitlines()
    body = data[nl + 1:]
    fmt, elements = "ascii", []
    for line in head:
        w = line.split()
        if not w:
            continue
        if w[0] == "format":
            fmt = w[1]
        elif w[0] == "element":
            elements.append([w[1], int(w[2]), []])
        elif w[0] == "property" and elements:
            elements[-1][2].append(w[1:])
    V, faces = None, []
    if fmt == "ascii":
        toks = body.decode("latin-1").split()
        pos = 0
        for name, n, props in elements:
            if name == "vertex":
                k = len(props)
                arr = np.array(toks[pos:pos + n * k], float).reshape(n, k)
                names = [p[-1] for p in props]
                V = arr[:, [names.index("x"), names.index("y"), names.index("z")]]
                pos += n * k
            elif name == "face":
                for _ in range(n):
                    row = []
                    for p in props:
                        if p[0] == "list":
                            m = int(float(toks[pos])); pos += 1
                            row.append([int(float(t)) for t in toks[pos:pos + m]]); pos += m
                        else:
                            row.append(toks[pos]); pos += 1
                    faces.append(next(r for r in row if isinstance(r, list)))
            else:
                for _ in range(n):                         # ignored element (edges...)
                    for p in props:
                        if p[0] == "list":
                            m = int(float(toks[pos])); pos += 1 + m
                        else:
                            pos += 1
    else:
        bo = "<" if fmt == "binary_little_endian" else ">"
        pos = 0
        for name, n, props in elements:
            if all(p[0] != "list" for p in props):
                dt = np.dtype([(p[-1], bo + _PLY_T[p[0]]) for p in props])
                arr = np.frombuffer(body, dtype=dt, count=n, offset=pos)
                pos += n * dt.itemsize
                if name == "vertex":
                    V = np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(float)
                continue
            for _ in range(n):                             # elements with lists (faces): sequential reading
                row = None
                for p in props:
                    if p[0] == "list":
                        ct, it = bo + _PLY_T[p[1]], np.dtype(bo + _PLY_T[p[2]])
                        m = int(np.frombuffer(body, dtype=ct, count=1, offset=pos)[0])
                        pos += np.dtype(ct).itemsize
                        vals = np.frombuffer(body, dtype=it, count=m, offset=pos)
                        pos += m * it.itemsize
                        if row is None:
                            row = vals.astype(np.int64).tolist()
                    else:
                        pos += np.dtype(bo + _PLY_T[p[0]]).itemsize
                if name == "face" and row is not None:
                    faces.append(row)
    if V is None or not faces:
        raise ValueError(f"{Path(path).name}: no vertex / face in the PLY file")
    return V, _fan(faces)


# --------------------------------------------------------------------------
# Legacy VTK
# --------------------------------------------------------------------------
def read_vtk_legacy(path):
    """Read a legacy VTK file (POLYDATA polygons / strips, or UNSTRUCTURED_GRID cells, versions < 5 and 5.x)."""
    data = Path(path).read_bytes()
    lines = data.split(b"\n", 4)
    if len(lines) < 4 or not lines[0].startswith(b"# vtk"):
        raise ValueError(f"{Path(path).name}: not a legacy VTK file")
    binary = lines[2].strip().upper() == b"BINARY"
    pos = sum(len(x) + 1 for x in lines[:3])
    n = len(data)

    def next_line():
        """Next non-empty text line (None at the end of the file)."""
        nonlocal pos
        while pos < n:
            e = data.find(b"\n", pos)
            e = n if e < 0 else e
            line = data[pos:e].strip()
            pos = e + 1
            if line:
                return line.decode("latin-1")
        return None

    def read_values(count, dtype):
        """Read count values of type dtype (big-endian binary, or text tokens)."""
        nonlocal pos
        if binary:
            dt = np.dtype(">" + dtype)
            arr = np.frombuffer(data, dtype=dt, count=count, offset=pos)
            pos += count * dt.itemsize
            if pos < n and data[pos:pos + 1] == b"\n":
                pos += 1
            return arr.astype(np.float64 if dtype[0] == "f" else np.int64)
        out = []
        while len(out) < count:
            line = next_line()
            if line is None:
                break
            out += line.split()
        return np.array(out[:count], float if dtype[0] == "f" else np.int64)
    types_map = {"float": "f4", "double": "f8", "int": "i4", "long": "i8", "vtktypeint64": "i8",
                 "unsigned_int": "u4", "vtkidtype": "i8", "unsigned_char": "u1", "char": "i1"}
    P, polys, cells, ctypes = None, [], None, None
    while True:
        line = next_line()
        if line is None:
            break
        w = line.split()
        key = w[0].upper()
        if key == "POINTS":
            P = read_values(3 * int(w[1]), types_map.get(w[2].lower(), "f4")).reshape(-1, 3)
        elif key in ("POLYGONS", "TRIANGLE_STRIPS", "CELLS"):
            nc, size = int(w[1]), int(w[2])
            nxt = pos
            peek = next_line()
            if peek is not None and peek.split()[0].upper() == "OFFSETS":    # format 5.x
                offs = read_values(nc, types_map.get(peek.split()[1].lower(), "i8"))
                cl = next_line().split()
                conn = read_values(size, types_map.get(cl[1].lower(), "i8"))
                lst = [conn[offs[i]:offs[i + 1]].tolist() for i in range(nc - 1)]
            else:
                pos = nxt
                flat = read_values(size, "i4")
                lst, k = [], 0
                while k < len(flat):
                    m = int(flat[k]); lst.append(flat[k + 1:k + 1 + m].tolist()); k += 1 + m
            if key == "CELLS":
                cells = lst
            elif key == "POLYGONS":
                polys += lst
            else:
                for c in lst:
                    polys += [[c[k], c[k + 1], c[k + 2]] if k % 2 == 0 else [c[k + 1], c[k], c[k + 2]]
                              for k in range(len(c) - 2)]
        elif key == "CELL_TYPES":
            ctypes = read_values(int(w[1]), "i4")
        elif key in ("POINT_DATA", "CELL_DATA"):
            break                                          # attached data: not read
    if P is None:
        raise ValueError(f"{Path(path).name}: no POINTS in the VTK file")
    if cells is not None and ctypes is not None:
        T = _cells_to_triangles(cells, ctypes)
    else:
        T = _fan(polys)
    return P, T


# --------------------------------------------------------------------------
# VTU (XML)
# --------------------------------------------------------------------------
_VTU_T = {"Float32": "f4", "Float64": "f8", "Int8": "i1", "UInt8": "u1", "Int16": "i2", "UInt16": "u2",
          "Int32": "i4", "UInt32": "u4", "Int64": "i8", "UInt64": "u8"}


def read_vtu(path):
    """Read a VTU file (ascii, base64 binary with or without zlib compression, appended raw / base64 data)."""
    import xml.etree.ElementTree as ET
    raw = Path(path).read_bytes()
    app_data = b""
    i = raw.find(b"<AppendedData")
    if i >= 0:                                            # raw binary data: kept out of the XML parsing
        j = raw.find(b"_", raw.find(b">", i)) + 1
        k = raw.rfind(b"</AppendedData>")
        app_data = raw[j:k]
        enc = re.search(rb'encoding="(\w+)"', raw[i:raw.find(b">", i)])
        app_enc = enc.group(1).decode() if enc else "raw"
        raw = raw[:i] + b"<AppendedData/>" + raw[k + len(b"</AppendedData>"):]
    root = ET.fromstring(raw)
    bo = "<" if root.get("byte_order", "LittleEndian") == "LittleEndian" else ">"
    hdr = bo + ("u8" if root.get("header_type", "UInt32") == "UInt64" else "u4")
    comp = root.get("compressor", "")

    def decode_block(buf):
        """Binary block (size header, optional zlib compression) -> (bytes, length consumed)."""
        hs = np.dtype(hdr).itemsize
        if not comp:
            nbytes = int(np.frombuffer(buf[:hs], hdr)[0])
            return buf[hs:hs + nbytes], hs + nbytes
        nb = int(np.frombuffer(buf[:hs], hdr)[0])
        h = np.frombuffer(buf[:hs * (3 + nb)], hdr)
        sizes = h[3:3 + nb]
        pos, out = hs * (3 + nb), []
        for s in sizes:
            out.append(zlib.decompress(buf[pos:pos + int(s)])); pos += int(s)
        return b"".join(out), pos

    def array(el):
        """Values of a DataArray element (ascii, binary or appended)."""
        dt = np.dtype(bo + _VTU_T[el.get("type")])
        f = el.get("format", "ascii")
        if f == "ascii":
            return np.array(el.text.split(), dt.newbyteorder("="))
        if f == "binary":
            txt = "".join(el.text.split())
            if comp:                                       # header encoded separately from the content
                hs = np.dtype(hdr).itemsize
                h0 = base64.b64decode(txt[:((hs + 2) // 3) * 4])
                nb = int(np.frombuffer(h0[:hs], hdr)[0])
                hl = ((hs * (3 + nb) + 2) // 3) * 4
                head = base64.b64decode(txt[:hl])[:hs * (3 + nb)]
                body = base64.b64decode(txt[hl:])
                buf, _ = decode_block(head + body)
            else:
                buf, _ = decode_block(base64.b64decode(txt))
            return np.frombuffer(buf, dt)
        off = int(el.get("offset", 0))                     # appended
        if app_enc == "base64":
            data = base64.b64decode(b"".join(app_data.split()))
        else:
            data = app_data
        buf, _ = decode_block(data[off:])
        return np.frombuffer(buf, dt)
    piece = root.find(".//Piece")
    if piece is None:
        raise ValueError(f"{Path(path).name}: no Piece in the VTU file")
    P = array(piece.find("Points/DataArray")).astype(float).reshape(-1, 3)
    arrs = {a.get("Name"): a for a in piece.findall("Cells/DataArray")}
    conn = array(arrs["connectivity"]).astype(np.int64)
    offs = array(arrs["offsets"]).astype(np.int64)
    types = array(arrs["types"]).astype(np.int64)
    starts = np.concatenate([[0], offs[:-1]])
    cells = [conn[a:b].tolist() for a, b in zip(starts, offs)]
    return P, _cells_to_triangles(cells, types)


# --------------------------------------------------------------------------
def read_surface(path):
    """Cleaned triangulated surface, oriented outwards, of an STL / PLY / VTK / VTU file."""
    p = Path(path)
    ext = p.suffix.lower()
    readers = {".stl": read_stl, ".ply": read_ply, ".vtk": read_vtk_legacy, ".vtu": read_vtu}
    if ext not in readers:
        raise ValueError(f"{p.name}: unsupported surface format (STL, PLY, VTK, VTU expected)")
    try:
        V, T = readers[ext](p)
    except Exception as exc:  # noqa: BLE001 (exotic format: external readers if they are installed)
        V = T = None
        for mod in ("meshio", "pyvista"):
            try:
                if mod == "meshio":
                    import meshio
                    m = meshio.read(str(p))
                    cl, ty = [], []
                    vt = {"triangle": 5, "quad": 9, "tetra": 10, "hexahedron": 12, "wedge": 13, "pyramid": 14}
                    for blk in m.cells:
                        if blk.type in vt:
                            cl += blk.data.tolist(); ty += [vt[blk.type]] * len(blk.data)
                    V, T = m.points, _cells_to_triangles(cl, ty)
                else:
                    import pyvista as pv
                    s = pv.read(str(p)).extract_surface().triangulate()
                    V, T = np.asarray(s.points), np.asarray(s.faces).reshape(-1, 4)[:, 1:]
                break
            except Exception:  # noqa: BLE001
                continue
        if V is None:
            raise ValueError(f"{p.name}: {exc}") from None
    return clean_surface(V, T)
