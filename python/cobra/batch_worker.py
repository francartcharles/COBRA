"""Worker process of the batch meshing (started by batchmesh.batch_mesh, no GUI):

    python -m cobra.batch_worker job.json

job.json: {"items": [[index, path], ...], "opts": {...}, "out": folder}. Each meshed fragment is written to
<out>/<index>.npz; a line "DONE <index>" is printed on the standard output after each one, so that the
parent process can follow the progress.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(argv=None):
    """Mesh the fragments listed in the job file argv[0]; one .npz result per fragment
    (ok=0 with the error message when the meshing failed). Returns the process exit code.
    """
    argv = sys.argv[1:] if argv is None else argv
    job = json.loads(Path(argv[0]).read_text())
    from .batchmesh import _mesh_one
    out = Path(job["out"])
    for k, path in job["items"]:
        name, X, et, conn, h, msg = _mesh_one((path, job["opts"]))
        f = out / f"{int(k)}.npz"
        if X is None:
            np.savez(f, ok=0, name=name, msg=msg)
        else:
            np.savez(f, ok=1, name=name, nodes=X, conn=conn, etype=et, h=h, msg=msg)
        print(f"DONE {int(k)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
