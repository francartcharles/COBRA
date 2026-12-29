"""Persistent material database (reused from one session to the next).

JSON file in the user profile:
    Windows: %APPDATA%\\cobra\\materials.json
    Linux / macOS: ~/.config/cobra/materials.json
(or the path given by the environment variable COBRA_MATDB).

The presets (materials.PRESETS) are always available, read-only; the user materials are saved in the
database and can be exported / imported to be shared.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from . import materials as matlib

VERSION = 1


def db_path() -> Path:
    """Path of the database file (COBRA_MATDB / EXFEM_MATDB environment variables, else the user profile);
    the database of an older version (exfem folder) is copied to the new location the first time.
    """
    for var in ("COBRA_MATDB", "EXFEM_MATDB"):
        if os.environ.get(var):
            return Path(os.environ[var])
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    p = base / "cobra" / "materials.json"
    old = base / "exfem" / "materials.json"          # database of the previous versions (exfem): copied over
    if not p.exists() and old.exists():
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(old.read_bytes())
        except OSError:
            return old
    return p


def load_user() -> dict:
    """User materials {name: spec}. Missing or unreadable database: empty dictionary."""
    p = db_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: matlib.normalize(v) for k, v in data.get("materials", {}).items()}


def _write(mats: dict) -> None:
    """Write the user materials to the database (through a temporary file, atomic replace)."""
    p = db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"version": VERSION, "materials": mats}, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(p)                       # atomic write


def save_material(name: str, spec: dict, overwrite: bool = False) -> None:
    """Save (validate and normalize) a user material under name; a preset name is refused, an existing
    name raises FileExistsError unless overwrite is True.
    """
    name = name.strip()
    if not name:
        raise ValueError("empty material name")
    if name in matlib.PRESETS:
        raise ValueError(f"'{name}' is a preset: choose another name")
    spec = matlib.normalize(spec)
    matlib.validate(spec)
    spec.pop("preset", None)
    mats = load_user()
    if name in mats and not overwrite:
        raise FileExistsError(name)
    mats[name] = spec
    _write(mats)


def delete_material(name: str) -> None:
    """Delete the user material name (KeyError if it does not exist)."""
    mats = load_user()
    if name not in mats:
        raise KeyError(name)
    del mats[name]
    _write(mats)


def all_materials() -> list[tuple[str, dict, bool]]:
    """[(name, spec, built-in)]: the presets first, then the user materials (sorted by name)."""
    out = [(k, matlib.normalize(v), True) for k, v in matlib.PRESETS.items()]
    out += [(k, v, False) for k, v in sorted(load_user().items())]
    return out


def get(name: str) -> dict:
    """Material spec by name (a copy of the preset, or the user material); KeyError if unknown."""
    if name in matlib.PRESETS:
        return copy.deepcopy(matlib.normalize(matlib.PRESETS[name]))
    mats = load_user()
    if name not in mats:
        raise KeyError(name)
    return mats[name]


def export_file(path, names=None) -> int:
    """Export the user materials (all, or the given names) to a JSON file; returns their number."""
    mats = load_user()
    if names is not None:
        mats = {k: v for k, v in mats.items() if k in names}
    Path(path).write_text(json.dumps({"version": VERSION, "materials": mats}, indent=2, ensure_ascii=False),
                          encoding="utf-8")
    return len(mats)


def import_file(path, overwrite: bool = False) -> tuple[int, list[str]]:
    """Import the materials of a file; returns (number imported, names skipped because they exist)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mats = load_user()
    skipped, n = [], 0
    for k, v in data.get("materials", {}).items():
        if (k in mats and not overwrite) or k in matlib.PRESETS:
            skipped.append(k)
            continue
        spec = matlib.normalize(v)
        matlib.validate(spec)
        mats[k] = spec
        n += 1
    _write(mats)
    return n, skipped
