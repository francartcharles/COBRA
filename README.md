# COBRA

**Explicit finite element solver for fast dynamics**: impact, penetration, perforation, fragmentation and delamination. Cobra has a modern Fortran / OpenMP computation engine and a Python layer for pre- and post-processing. The Python layer includes a Qt graphical interface and handles meshing, materials, contact, cohesive interfaces, phase-field fracture, SPH and results.

> Developed and designed by Dr. Charles Francart · Current version: **v1.0** · Licence: **GPL-3.0**

Cobra has two programs that communicate through files:

- **The solver** (`src/`, Fortran 2008 + OpenMP, built with CMake into `build/cobra.exe`).
- **The Python package** (`python/cobra/`): it describes the case, meshes the parts, writes the input file, drives the solver and reads the results back. You can use it from the graphical interface, from the console or from Python scripts.

A full **user and technical documentation** (in English, about 210 pages) is included in [`docs/cobra_technical_documentation.pdf`](docs/cobra_technical_documentation.pdf). It contains a user guide, a theory manual (the equations as implemented), a reference generated from the code and the verification cases.

---

## Table of contents

- [Features](#features)
- [Requirements](#requirements)
- [Building the solver on Windows with Intel Fortran](#building-the-solver-on-windows-with-intel-fortran)
- [Building the solver on Linux](#building-the-solver-on-linux)
- [Installing the Python package](#installing-the-python-package)
- [Usage](#usage)
- [Tests](#tests)
- [Documentation](#documentation)
- [Project layout](#project-layout)

---

## Features

The interface tabs follow the order in which a case is built.

### Geometry and meshing

- **Parts**: 2D sketcher with constraints and dimensions (lines, arcs, fillets, construction lines); extrusion, revolution or sweep along a path; pockets and datum planes; import of `.inp` / `.npz` meshes and of CAD files (STEP, IGES, BREP through Gmsh). CAD files can be imported as geometry only, and Gmsh falls back to other strategies automatically when meshing fails.
- **Mesh**: C3D8R, C3D8 (fully integrated, B-bar), C3D4, and a hexahedral / tetrahedral hybrid mesh. Mesh types: structured, perturbed or random, free, radial, Cartesian (voxels) and fibre-aligned. Tools: partitions and *Smart partition*, line seeds and bias, Winslow smoothing, local refinement, swept hexahedra for CAD volumes, and batch meshing of fragment surfaces.
- **Mesh analysis**: quality metrics, stable time step, topology, overlaps between parts, mass and inertia; HTML and CSV report.
- **Composite laminates**: lay-up sequence (e.g. `[0/±45/90]s`), global or local ply axes, plies bonded, tied, in contact or linked by cohesive interfaces.
- **2D models**: plane strain, plane stress and axisymmetric (CPE / CPS / CAX); **conversion of a 3D model into an axisymmetric model** about a chosen axis.

### Materials

- **Modular laws**: elasticity (isotropic, orthotropic, hyperelastic), hardening, strain-rate dependence, thermal softening, hyperelastic network for polymers, adiabatic heating, equations of state (Mie-Grüneisen…), failure criteria (Johnson-Cook, Hashin, JH-2…) and damage evolution with erosion.
- **Material library**: about 80 presets with their literature sources, plus a personal library.
- **User materials (VUMAT)**: the solver is compiled and linked automatically. Several files can be used in one job, in SI or mm-t-s-MPa units, with a debug build and per-element tracing.
- **Single-element test** of every law against its theoretical response.

### Interactions, conditions and loads

- **Contact**: hard or penalty contact with friction, general contact, self-contact, and contact with surfaces uncovered by erosion.
- **Tie** constraints between non-coincident meshes.
- **Cohesive interfaces** (delamination): MAXS / QUADS initiation, BK energy evolution and pressure sensitivity. Optional stiffness from the adjacent elements and rate-dependent strengths and energies.
- **Boundary conditions**: symmetry, encastre, prescribed velocities with time amplitudes, displacement / rotation constraints by rigid coupling.
- **Initial conditions**: velocities and temperatures.
- **Loads**: pressure, traction, force, moment and gravity, with time and spatial amplitudes.
- **Rigid bodies**.

### Fracture and fragmentation

- **Erosion**: physical and geometric criteria.
- **Phase-field fracture**: AT1, AT2 and PF-CZM, with Weibull strengths and local remeshing of the crack.
- **Node splitting** of fully integrated elements.
- **SPH particles**: conversion of eroded elements to particles, granular behaviour of failed particles.

### Job and results

- **Job settings**: time-step factor, hourglass controls, bulk viscosity, OpenMP threads, output fields, restart files.
- **Running jobs**: job queue, *Continue simulation* from a restart file, console mode for remote machines.
- **Results**: contour plots and animations (MP4 / GIF), cut planes, probe, value filter, energy balance, set histories, X/Y curves, crack speed, sets created from results, ParaView export.
- **Interoperability**: import of keyword `.inp` models (parts, materials, interactions, conditions) and **export of the assembled meshed model to `.inp`**.
- **Journal** (`.rpy`): every operation of a session is recorded and can be replayed.

---

## Requirements

| Component | Version | Needed for |
|---|---|---|
| Windows 10 / 11 64-bit, or Linux | — | — |
| Intel Fortran Compiler **ifx** (oneAPI), or gfortran ≥ 10 | 2024 or later | the solver |
| Microsoft Visual Studio 2022 (Community) or *Build Tools for Visual Studio 2022*, with **Desktop development with C++** | 2022 | linker under Windows (required by ifx) |
| CMake ≥ 3.18 and Ninja | — | build |
| Python | 3.9 or later (3.12 recommended) | interface, scripts |
| Python packages of [`requirements.txt`](requirements.txt): `numpy`, `scipy`, `matplotlib`, `PySide6`, `pyvista`, `pyvistaqt`, `imageio`, `imageio-ffmpeg`, `gmsh`, `pytest` | — | case, meshing, interface, CAD files, tests |

No precompiled executable is provided yet: build the solver with the procedure below.

---

## Building the solver on Windows with Intel Fortran

### 1. Install Visual Studio (C++ linker)

On Windows, ifx uses the Microsoft linker and libraries. You need **one** of the following two options. Install it **before** the Intel compiler, so that the compiler installer can integrate with it.

- **Visual Studio 2022 Community** (free, with the IDE): <https://visualstudio.microsoft.com/vs/community/>
- **Build Tools for Visual Studio 2022** (command line only, smaller download): <https://visualstudio.microsoft.com/downloads/> → *Tools for Visual Studio* → *Build Tools for Visual Studio 2022*.

During the installation, tick the workload **Desktop development with C++**. Keep the default components, which include:

- *MSVC v143 – VS 2022 C++ x64/x86 build tools*;
- *Windows 11 SDK* (or Windows 10 SDK);
- *C++ CMake tools for Windows*, which provides CMake and Ninja.

### 2. Install the Intel Fortran Compiler (oneAPI)

1. Download the **Intel® Fortran Compiler** (stand-alone, free) for Windows from <https://www.intel.com/content/www/us/en/developer/tools/oneapi/fortran-compiler-download.html>. It is also part of the *Intel oneAPI HPC Toolkit*.
2. Run the installer (*Recommended installation*). When it asks about the integration with Visual Studio, keep Visual Studio 2022 ticked.
3. The compiler is installed in `C:\Program Files (x86)\Intel\oneAPI\`. The Start menu gets an entry **"Intel oneAPI command prompt for Intel 64 for Visual Studio 2022"**, which loads both the Intel and the Visual Studio environments.

Check the installation in that command prompt:

```bat
ifx /help | more
where link
cmake --version
ninja --version
```

If `cmake` or `ninja` is not found, install them separately:

```bat
winget install Kitware.CMake
winget install Ninja-build.Ninja
```

Then open a new prompt. If you work from an ordinary command prompt instead, load the environment first:

```bat
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 vs2022
```

### 3. Get the sources

```bat
git clone https://github.com/<your-account>/<your-repo>.git
cd <your-repo>
```

### 4. Configure and build

From the **Intel oneAPI command prompt for Intel 64 for Visual Studio 2022**, in the root folder of the repository:

```bat
cmake -S . -B build -G Ninja -DCMAKE_Fortran_COMPILER=ifx -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build
```

This produces:

- `build\cobra.exe`: the solver;
- `build\cobra_meshlib.dll`: the OpenMP meshing kernels used by Python. They are optional: numpy is used if the library is absent.

`CMakeLists.txt` sets the Intel options itself:

- `/O3 /QxHost` (optimised for the local processor);
- OpenMP;
- `/heap-arrays:64`: temporary arrays go on the heap, so that large models do not overflow the 1 MB Windows stack;
- a 256 MB main-thread stack.

Useful CMake options:

| Option | Effect |
|---|---|
| `-DCOBRA_NATIVE=OFF` | portable executable (no `/QxHost`), to run it on another machine |
| `-DCOBRA_OPENMP=OFF` | sequential build |
| `-DCMAKE_BUILD_TYPE=Debug` | bounds checking and floating-point traps |

> **Rebuild after every update of the Fortran sources** (`cmake --build build`). If in doubt, delete `build\` and `build_vumat\` and configure again. A solver older than the Python layer usually shows up as a reading error at the start of the job.

### 5. User materials (VUMAT)

Nothing more to do: when a case uses a VUMAT, the interface compiles a dedicated solver in `build_vumat\` with the compiler of `build\`. If ifx is not on the `PATH`, the oneAPI environment is loaded automatically from `ONEAPI_ROOT` or the standard installation folder.

---

## Building the solver on Linux

With gfortran:

```bash
sudo apt install gfortran cmake ninja-build python3-pip
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build
```

With Intel ifx (oneAPI for Linux, same download page):

```bash
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build -G Ninja -DCMAKE_Fortran_COMPILER=ifx -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

---

## Installing the Python package

All the Python dependencies are listed in [`requirements.txt`](requirements.txt). Install them in a virtual environment, from the root folder of the repository:

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

That is all: `lancer_interface.py` and `cobra_job.py` find the `cobra` package in `python/` by themselves, so you do not need to install it. Activate the environment (`.venv\Scripts\activate`) each time you open a new terminal.

Notes:

- `gmsh` is only needed for CAD files (STEP, IGES, BREP), free 3D meshing and the remeshing of imported meshes. `pytest` is only needed for the test suite. You can remove either line if you do not need it.
- On a machine without display (console mode only), `numpy` and `scipy` are enough: `pip install numpy scipy`.
- Optionally, `pip install -e python` installs the package itself and the `cobra-gui` command.
- The solver is looked for in `build\`. To use another location, set the environment variable `COBRA_EXE`.

---

## Usage

### Graphical interface

```bash
python lancer_interface.py [case.cobra.json]
```

At start-up, choose the model type (3D, 2D planar, 2D axisymmetric) or open a saved case. A typical study:

1. **Parts** → **Mesh** → **Assembly**: build or import the geometry, mesh it, position the parts.
2. **Materials**: take a preset from the library or define a law, and check it with *Test on 1 element*.
3. **Interactions**, **Boundary conditions**, **Initial conditions**, **Loads**, **Sets**.
4. **Job**: set the end time, the number of outputs and the threads, then click *Run the simulation* (or add the case to the queue).
5. **Results**: fields, animations, energy balance, histories, X/Y curves, ParaView export.

Press **F1** (or click a **?** button) to open the contextual help.

### Console mode (no display needed)

```bash
python cobra_job.py impact.cobra.json -t 16 --restart-dt 5e-5
python cobra_job.py impact.cobra.json --continue --t-end 4e-4
python cobra_job.py -h
```

### Python API

Scripts outside the repository folder need the package installed (`pip install -e python`) or `python/` added to `sys.path`.

```python
from cobra import Model, Control, JohnsonCook, meshgen

nodes, conn = meshgen.quarter_cylinder_hex(R=3.81e-3, L=25.4e-3, n_core=4, n_ring=4, n_z=50)
m = Model(nodes)
m.add_material("copper", JohnsonCook(E=124e9, nu=0.34, rho=8960, A=90e6, B=292e6, n=0.31,
                                     C=0.025, epsdot0=1.0, m=1.09, Tref=298, Tmelt=1356, Cp=383, chi=0.9))
m.add_block("C3D8R", conn, "copper")
m.set_initial_velocity([0, 0, -190.0])
m.fix_velocity(m.nodes_where(lambda x, y, z: z < 1e-9), "z")     # rigid wall
res = m.run("runs/taylor", Control(t_end=80e-6, n_frames=40), threads=4)
```

The reference case is the Taylor bar (`python examples/taylor_bar.py`). It should give L/L0 = 0.679 and D/D0 = 1.87.

All quantities are in **SI units** (m, kg, s, N, Pa, J, K).

---

## Tests

```bash
ctest --test-dir build              # Fortran element kernels
python -m pytest tests -q           # Python test suite (about 330 tests)
```

The tests that need the solver are skipped if it has not been built.

---

## Documentation

| Document | Content |
|---|---|
| [User and technical documentation v2.0](docs/cobra_technical_documentation.pdf) | Five parts: user guide, theory manual, pre- and post-processing, reference generated from the code, verification |
| [`docs/technical/`](docs/technical/) | LaTeX sources |
| [`docs/material_library.md`](docs/material_library.md) | Material library and sources |

To regenerate the PDF:

```bash
cd docs/technical
python reference.py && python routines.py
latexmk -pdf cobra_technical_documentation.tex
```

---

## Project layout

```
cobra/
├── CMakeLists.txt         # build of the solver, meshing kernels and unit tests
├── src/                   # Fortran solver (elements, materials, contact, cohesive, phase-field, SPH, I/O)
│   ├── vumat/             # empty user-material stub, vaba_param.inc
│   └── meshlib/           # OpenMP meshing kernels (cobra_meshlib)
├── python/
│   ├── pyproject.toml
│   └── cobra/             # case, meshing, materials, .inp import/export, results
│       └── gui/           # PySide6 / PyVista interface and contextual help
├── lancer_interface.py    # start the interface
├── cobra_job.py           # console mode
├── requirements.txt       # Python dependencies
├── cobra.ico              # icon
├── examples/              # Taylor bar and its plotting script
├── tests/                 # Fortran unit tests and Python test suite
└── docs/                  # documentation (PDF + LaTeX sources), material library
```

---

## Citation and licence

Cobra is free software: you can redistribute it and/or modify it under the terms of the **GNU General Public License v3.0** as published by the Free Software Foundation. It is distributed in the hope that it will be useful, but **without any warranty**; see the [`LICENSE`](LICENSE) file for the full text.

Third-party packages keep their own licences. Among them, Gmsh (GPL) and PySide6 (LGPL) are installed separately by the user and are not part of this repository. User material subroutines (VUMAT) written for Cobra remain the property of their authors.

If you use Cobra in academic work, please cite the author: Dr. Charles Francart.
