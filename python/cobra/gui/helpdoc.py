"""Contextual help of the interface: help window with a table of contents, a search field and anchors.

Every "?" button of the interface opens this window directly at the right section; F1 opens the help of the
current tab, or of the dialog in front. The figures (help_img/*.png) are drawn by help_figures.py.
"""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

IMG_DIR = Path(__file__).resolve().parent / "help_img"

# (anchor, title, level) - order of the table of contents
SECTIONS = [
    ("start", "Quick start", 0),
    ("interface", "Interface and 3D view", 0),
    ("journal", "Journal (.rpy) and console mode", 1),
    ("parts", "Parts tab", 0),
    ("part_options", "Part options (formulation, hourglass, distortion)", 1),
    ("sketch", "Geometry: sketch, CAD, import", 1),
    ("composite", "Composite laminates", 1),
    ("mesh", "Mesh tab", 0),
    ("elements", "Elements: C3D8R, C3D8, C3D4", 0),
    ("hourglass", "Hourglass control", 1),
    ("model2d", "2D and axisymmetric models", 1),
    ("assembly", "Assembly tab", 0),
    ("materials", "Materials tab", 0),
    ("elasticity", "Elasticity (linear, E(T), hyperelastic)", 1),
    ("plasticity", "Plasticity and hardening", 1),
    ("rate_temp", "Strain rate, temperature, heating", 1),
    ("eos", "Equations of state", 1),
    ("failure", "Failure, erosion, damage evolution", 1),
    ("vumat", "User materials (VUMAT)", 1),
    ("mattest", "Test on 1 element", 1),
    ("interactions", "Interactions tab", 0),
    ("contact", "Contact and tie", 1),
    ("cohesive", "Cohesive interfaces", 1),
    ("bc", "Boundary conditions tab", 0),
    ("initial", "Initial conditions tab", 0),
    ("loads", "Loads tab", 0),
    ("sets", "Sets tab", 0),
    ("job", "Job tab", 0),
    ("solver", "Explicit time integration", 1),
    ("timestep", "Critical time step", 1),
    ("bulkvisc", "Bulk viscosity", 1),
    ("outputs", "Outputs, restart, run / stop / continue", 1),
    ("phasefield", "Phase-field fracture", 0),
    ("sph", "SPH particles", 0),
    ("results", "Results tab", 0),
    ("fields", "Result fields", 1),
    ("histories", "Set histories", 1),
    ("plots", "Plot windows", 1),
    ("xy", "X/Y curves", 1),
    ("crack", "Crack speed", 1),
    ("energy", "Energy balance", 1),
    ("troubleshooting", "Troubleshooting", 0),
]

#: dialog class name -> anchor (F1 and "?" button of the dialogs)
DIALOG_ANCHORS = {
    "PartDialog": "part_options", "GeometryDialog": "sketch", "EntityDialog": "sketch", "ImportDialog": "sketch",
    "CompositeDialog": "composite", "DatumPlaneDialog": "sketch", "PocketDialog": "sketch",
    "ElementControlsDialog": "part_options", "RefineDialog": "mesh", "SeedDialog": "mesh",
    "BatchMeshDialog": "mesh", "MeshAnalysisDialog": "mesh",
    "MaterialLibraryDialog": "materials", "MaterialTestDialog": "mattest",
    "InteractionDialog": "contact", "InteractionPropertyDialog": "contact",
    "BCDialog": "bc", "VelocityDialog": "initial", "TemperatureDialog": "initial",
    "LoadDialog": "loads", "AmplitudeDialog": "loads", "SetDialog": "sets",
    "SetHistoryDialog": "histories", "XYPlotDialog": "xy", "CrackSpeedDialog": "crack",
    "ResultSetDialog": "sets", "DisplaySettingsDialog": "interface",
}

CSS = """
body { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 10.5pt; color: #1f2328; }
h1 { font-size: 17pt; color: #17375e; margin-top: 4px; margin-bottom: 2px; }
h2 { font-size: 13.5pt; color: #17375e; margin-top: 26px; margin-bottom: 4px; border-bottom: 1px solid #c9d3df; }
h3 { font-size: 11.5pt; color: #2a6fdb; margin-top: 16px; margin-bottom: 2px; }
p { margin-top: 4px; margin-bottom: 6px; line-height: 135%; }
li { margin-bottom: 3px; }
code { font-family: Consolas, 'Courier New', monospace; background-color: #eef1f5; color: #6b2fa0; }
.lead { color: #57606a; font-size: 10pt; }
.ui { font-weight: bold; color: #1f2328; background-color: #eaf1fb; }
.eq { font-family: 'Cambria Math', 'STIX Two Math', 'Times New Roman', serif; font-size: 11.5pt; color: #17375e; }
th { background-color: #17375e; color: #ffffff; font-weight: bold; text-align: left; }
td { vertical-align: top; }
.small { font-size: 9pt; color: #57606a; }
.cap { font-size: 9pt; color: #57606a; font-style: italic; }
"""


def _box(kind: str, title: str, body: str) -> str:
    """Coloured box: tip, warn or info."""
    colors = {"tip": ("#e8f5ec", "#2b9c5a", "Tip"), "warn": ("#fff4e0", "#c77800", "Caution"),
              "info": ("#eaf1fb", "#2a6fdb", "Good to know")}
    bg, fg, default = colors[kind]
    return (f'<table width="100%" cellspacing="0" cellpadding="8" style="margin-top:8px; margin-bottom:8px;">'
            f'<tr><td width="5" bgcolor="{fg}"></td><td bgcolor="{bg}"><span style="color:{fg}; '
            f'font-weight:bold;">{title or default}</span><br>{body}</td></tr></table>')


def _table(rows, head=("Option", "Role", "Advice")) -> str:
    """Table with a header row and alternating row colours."""
    h = "".join(f"<th>{x}</th>" for x in head)
    out = ['<table width="100%" cellspacing="0" cellpadding="6" border="1" style="border-color:#d0d7de; '
           f'border-style:solid; margin-top:6px; margin-bottom:8px;"><tr>{h}</tr>']
    for i, r in enumerate(rows):
        bg = ' bgcolor="#f6f8fa"' if i % 2 else ""
        out.append("<tr>" + "".join(f"<td{bg}>{c}</td>" for c in r) + "</tr>")
    out.append("</table>")
    return "".join(out)


def ui(t: str) -> str:
    """Name of an interface element."""
    return f'<span class="ui">&nbsp;{t}&nbsp;</span>'


def eq(t: str) -> str:
    """Displayed equation (centred)."""
    return f'<p align="center" class="eq">{t}</p>'


def fig(name: str, caption: str = "", width: int = 700) -> str:
    """Figure of help_img with its caption."""
    cap = f'<br><span class="cap">{caption}</span>' if caption else ""
    return f'<p align="center"><img src="{name}" width="{width}">{cap}</p>'


def build_html() -> str:
    """Whole help document (HTML, anchors of SECTIONS)."""
    H = []
    a = H.append
    a(f"<html><head><style>{CSS}</style></head><body>")

    # ------------------------------------------------------------------------------------------- start
    a('<a name="start"></a><h1>Cobra — help</h1>')
    a('<p class="lead">Explicit finite element solver for fast dynamics (impact, penetration, fragmentation, '
      'delamination). The interface prepares the case (parts, mesh, materials, interactions, boundary conditions, '
      'loads, sets), runs the Fortran solver and post-processes its results.</p>')
    a("<h2>Quick start</h2><ol>"
      f"<li><b>Create the parts</b> ({ui('Parts')}): {ui('Add geometry…')} (sketch extruded or revolved), CAD file "
      "or <code>.inp</code> / <code>.npz</code> mesh import.</li>"
      f"<li><b>Mesh</b> them ({ui('Mesh')}): divisions or element size, C3D8R / C3D8 / C3D4.</li>"
      f"<li><b>Position</b> them ({ui('Assembly')}): translations, rotations, face to face, snap.</li>"
      f"<li><b>Define the materials</b> ({ui('Materials')}): family, then one model per module (elasticity, "
      "hardening, rate, temperature, EOS, failure); check them with " + ui("Test on 1 element") + ".</li>"
      f"<li><b>Connect the parts</b> ({ui('Interactions')}): contact, tie, cohesive interfaces.</li>"
      f"<li><b>Boundary and initial conditions, loads</b> ({ui('Boundary conditions')}, "
      f"{ui('Initial conditions')}, {ui('Loads')}).</li>"
      f"<li><b>Sets</b> of nodes / elements to follow quantities in time ({ui('Sets')}).</li>"
      f"<li><b>Run</b> ({ui('Job')}): end time, outputs, threads, then {ui('▶ Run the simulation')}.</li>"
      f"<li><b>Post-process</b> ({ui('Results')}): contours, animation, probe, histories, X/Y curves, "
      "energy balance, ParaView export.</li></ol>")
    a(_box("tip", "Contextual help", "Every panel has a <b>?</b> button that opens this help at the right "
           "section; <b>F1</b> opens the help of the current tab, or of the dialog in front. The tooltips of the "
           "fields (hover) recall the role of each setting."))
    a(_box("info", "Units", "Cobra works in <b>SI units</b>: m, kg, s, N, Pa, J, K. A mesh in mm is converted by "
           "the scale factor of the import (0.001). Densities in kg/m³, moduli in Pa (210 GPa = 2.1e11)."))

    # ------------------------------------------------------------------------------------------- interface
    a('<a name="interface"></a><h2>Interface and 3D view</h2>')
    a("<p>The tabs on the left build the case; the 3D view on the right shows the model, then the results. The "
      "toolbar of the view gives the standard views, the mouse selection, the probe and the measure.</p>")
    a(_table([
        ("Rotate / pan / zoom", "Left button / middle button or Shift + left / wheel.", "—"),
        (ui("Selection"), "Drag a rectangle (or circle) with the left button: nodes inside. Shift = add, "
                          "Ctrl = remove. Turn the mode off to rotate the view again.",
         "Used by BCs, loads, sets"),
        (ui("Probe"), "Click an element of the results: values at the element and at the nearest node; "
                      "time history of the probed point.", "Results tab"),
        (ui("Measure"), "Click two nodes: distance and components (current and initial in the results).", "—"),
        ("Enable / disable", "Uncheck the first column of a table (or right click > Disable selection): the item "
                             "is kept in the case but not sent to the solver.", "Quick what-if studies"),
        (ui("View ▸ Display settings…"), "Background, text colours, font sizes; stored between sessions.", "—"),
        (ui("View ▸ Dark mode"), "Day / night theme (Ctrl+Shift+N).", "—"),
    ], head=("Tool", "Usage", "Notes")))
    a('<a name="journal"></a><h3>Journal (.rpy) and console mode</h3>')
    a("<p>Every operation of the interface (tabs and File menu) is written as a Python command in a journal "
      f"<code>.rpy</code> next to the case. {ui('File ▸ Replay journal (.rpy)…')} re-executes it: a session can be "
      "replayed on another mesh or after a change in a script.</p>")
    a("<p>Without the interface, <code>cobra_job.py case.cobra.json [options]</code> runs a job from a saved case "
      "(threads, end time, restart, outputs, overrides of any case value with <code>--set key=value</code>). "
      "Ctrl+C stops the job cleanly (last frame and restart file written). <code>cobra_job.py</code> without "
      "arguments lists all options.</p>")
    a(_box("tip", "Self-contained cases", f"{ui('File ▸ Save case as…')} can embed the meshes and the other "
           "referenced files in the <code>.cobra.json</code> (optionally the user subroutines): the case no longer "
           "depends on other files. When a referenced file is missing at opening, Cobra asks for its new location."))

    # ------------------------------------------------------------------------------------------- parts
    a('<a name="parts"></a><h2>Parts tab</h2>')
    a("<p>A <b>part</b> is a mesh with one material and its own options (formulation, hourglass, phase-field, "
      "rigid body…). The table gives the volume and the mass of each part and the total of the active parts.</p>")
    a(_table([
        (ui("Add geometry…"), "2D sketch extruded along X, Y, Z or revolved (0 to 360°), structured or free "
                              "mesh, holes. See <a href='#sketch'>Geometry</a>.", "—"),
        (ui("Import…"), "Several <code>.inp</code> / <code>.npz</code> files at once (one part per file and per "
                        "instance, or everything merged), CAD files (STEP, IGES, BREP) meshed by Gmsh.",
         "Scale 0.001 for meshes in mm"),
        (ui("Edit…"), "Part window: geometry, mesh, material, formulation and options.",
         "<a href='#part_options'>Part options</a>"),
        (ui("Material of the selected parts…"), "Same material for all the selected parts (Ctrl / Shift + click, "
                                                 "Ctrl + A); also with Edit… when several parts are selected.", "—"),
        (ui("Composite laminate from a part…"), "Stacks copies of a ply with a lay-up.",
         "<a href='#composite'>Composites</a>"),
        (ui("Pocket (cut)…") + " " + ui("Datum plane…"), "Features applied to the geometry of a part "
                                                           "(suppress / resume, edit).", "—"),
    ], head=("Action", "Effect", "See also")))

    a('<a name="part_options"></a><h3>Part options</h3>')
    a(_table([
        ("Formulation", "<b>Finite elements</b> or <b>SPH</b> particles (each element replaced by k³ "
                        "particles). See <a href='#sph'>SPH</a>.", "Elements; SPH for fragmentation / debris"),
        ("Hexahedra integration", "<b>Reduced</b> (C3D8R: 1 point + hourglass control) or <b>full</b> (C3D8: "
                                  "2 × 2 × 2 points, B-bar, no hourglass). See <a href='#elements'>Elements</a>.",
         "Reduced for impact; full for bending / contact with few elements"),
        ("Deletion (C3D8)", "When the material of a point fails: <b>first point</b> — the element is deleted "
                            "at once (default); <b>all points</b> — the failed point no longer carries stress "
                            "(state frozen) and the element is deleted when its 8 points have failed; "
                            "<b>node splitting</b> — no deletion: the node nearest to the failed point is "
                            "duplicated and a crack opens along the element faces (also for fully integrated "
                            "quadrilaterals CPE4 / CPS4 / CAX4). See <a href='#elements'>Elements</a>.",
         "First point; all points to reproduce a VUMAT run of another code; node splitting for cracks "
         "without mass loss"),
        ("Node splitting: reserve, contact, μ, G<sub>f</sub>", "Reserve of new nodes (fraction of the nodes of "
         "the part, at least 64); contact between the lips (hard, penalty or none: self-contact of the part, an "
         "existing self-contact is used as it is) and its friction; G<sub>f</sub> &gt; 0: cohesive release of the "
         "new lips (energy G<sub>f</sub> per unit area), 0: free at once.", "Reserve 1; hard contact; "
         "G<sub>f</sub> = 0"),
        ("Hourglass control of partly failed elements", "With <i>all points</i>: viscous Flanagan-Belytschko "
         "control of the elements of which some points have failed, coefficient q<sub>v</sub> of the part "
         "(0.1 by default) × failed fraction n<sub>f</sub>/8.", "Checked for production runs; unchecked for a "
         "strict comparison with another code"),
        ("Hourglass (C3D8R)", "Type and coefficients for this part (default: those of the Job tab). See "
                              "<a href='#hourglass'>Hourglass control</a>.", "Viscous 0.1 for impacts"),
        ("Scale with G<sub>t</sub>/G", "The hourglass stiffness follows the tangent shear modulus (plasticity, "
                                       "damage), with a minimum ratio.", "On for plastic flow"),
        ("Distortion control", "Compression penalty when V/V<sub>0</sub> &lt; r and extra hourglass stiffness "
                               "when a corner Jacobian ratio &lt; r: prevents inverted elements.",
         "r = 0.1 for very large strains"),
        ("Rigid body", "The part moves as a solid (centre of mass + rotation): momentum and angular momentum of "
                       "its nodes projected at each step; no stress. Elastic material only (time step, contact "
                       "stiffness).", "Rigid impactors, anvils"),
        ("Phase-field damage", "Non-local fracture by a damage field d. See <a href='#phasefield'>Phase-field</a>.",
         "Brittle / quasi-brittle materials"),
        ("Convert eroded elements to SPH", "An eroded element becomes particles that keep its mass and "
                                           "velocity (debris).", "Mass conservation after erosion"),
    ]))

    a('<a name="sketch"></a><h3>Geometry: sketch, CAD, import</h3>')
    a("<p>The sketcher draws a 2D profile (lines, rectangles, circles, arcs, fillets, holes, construction "
      "lines). The profile is <b>extruded</b> along X, Y or Z or <b>revolved</b> around an axis. Meshes:</p><ul>"
      "<li><b>structured</b>: profiles with 3, 4 or more sides, O-grid disks and rings around circular holes;</li>"
      "<li><b>random</b>: structured mesh with perturbed nodes (volume and outline kept) — breaks the symmetry of "
      "crack paths;</li>"
      "<li><b>free swept</b>: Delaunay triangulation of the profile (C3D8R: 3 quadrangles per triangle);</li>"
      "<li><b>free 3D</b> (Gmsh): tetrahedra, or hexahedra swept from recognised extruded / revolved CAD "
      "volumes.</li></ul>")
    a("<p>Datum planes and pockets cut a part after its creation. Imported <code>.inp</code> files keep their "
      "instances (translation / rotation); coincident nodes can be merged with a tolerance.</p>")

    a('<a name="composite"></a><h3>Composite laminates</h3>')
    a("<p>A laminate is built from a part (one ply) replicated in adjacent layers along X, Y or Z with a lay-up: "
      "<code>[0/90]s</code>, <code>[0/±45/90]s</code>, <code>[0_2/90]</code>, <code>[0/90]2s</code>… Each element "
      "receives its <b>material axes</b> (axis 3 = stacking, axis 1 = 0° direction), rotated with the part in the "
      "assembly. Plies are bonded (common nodes) or separate parts linked by tie, contact or "
      "<a href='#cohesive'>cohesive interfaces</a> (delamination).</p>")
    a(_box("tip", "", "With one element through the thickness of each ply, use the <b>enhanced</b> hourglass "
           "control (exact bending) or full integration (C3D8)."))

    # ------------------------------------------------------------------------------------------- mesh
    a('<a name="mesh"></a><h2>Mesh tab</h2>')
    a(_table([
        (ui("Edit mesh…"), "Divisions or target element size, element type, generator.", "—"),
        (ui("Mesh selected parts") + " / " + ui("Regenerate mesh"), "Remeshes after a change of geometry or "
                                                                     "settings.", "—"),
        ("Seeds / local refinement", "Number of divisions per edge or region refined around a point / box.",
         "≥ 3 elements in thin walls"),
        (ui("Analyze mesh of the selected parts…"), "Summary, element quality metrics (limits, percentiles, "
                                                    "histograms), critical time step per element, topology, "
                                                    "overlaps between parts; double-click a row to show the "
                                                    "element.", "Check before long runs"),
        (ui("Generate material orientation"), "Material axes per element (composites, orthotropic materials) "
                                              "shown as arrows.", "—"),
    ], head=("Action", "Effect", "Advice")))
    a(_box("warn", "Time step", "The critical time step is controlled by the <b>smallest</b> element "
           "(Δt ∝ l<sub>e</sub>/c): one tiny element slows down the whole computation. See "
           "<a href='#timestep'>Critical time step</a>."))

    # ------------------------------------------------------------------------------------------- elements
    a('<a name="elements"></a><h2>Elements</h2>')
    a(fig("elements.png", "Integration points (red) of the three solid elements."))
    a("<p>All elements are <b>updated Lagrangian</b>: the strain rate is computed at mid-step, "
      "<span class='eq'>D = sym(∂v/∂x)</span>, <span class='eq'>W = skew(∂v/∂x)</span>, and the stress is "
      "rotated objectively with the incremental rotation of Hughes-Winget "
      "<span class='eq'>R = (I − ½WΔt)<sup>−1</sup>(I + ½WΔt)</span> (Jaumann rate). Nodal forces:</p>")
    a(eq("f<sub>a</sub><sup>int</sup> = ∫<sub>V</sub> σ · ∇N<sub>a</sub> dV"))
    a(_table([
        ("<b>C3D8R</b>", "8-node hexahedron, 1 point. Uniform gradient of Flanagan-Belytschko "
                         "b<sub>a</sub> = ∂V/∂x<sub>a</sub> (exact volume). Cheap and robust in large strains, "
                         "but 12 zero-energy <b>hourglass modes</b> need a <a href='#hourglass'>control</a>.",
         "Default for impact and penetration"),
        ("<b>C3D8</b>", "Full 2 × 2 × 2 integration, state per point (stress, variables, SDV). Selective "
                        "<b>B-bar</b>: deviatoric part per point, volumetric part with the element mean "
                        "(F-bar for laws in F and VUMATs) — no volumetric locking (plasticity, EOS, "
                        "quasi-incompressible), no hourglass. Outputs: volume means of the 8 points.",
         "Bending, thin parts, elastomers; ~4 × the cost of C3D8R"),
        ("<b>C3D4</b>", "4-node tetrahedron, constant strain. Free meshing of any geometry, but stiff in bending "
                        "and locking for incompressible flow: use fine meshes.", "CAD geometries"),
    ], head=("Element", "Formulation", "Use")))
    a("<p>B-bar of the C3D8 element: with w<sub>g</sub> = V<sub>g</sub>/V and the mean volumetric gradient "
      "b̄<sub>a</sub> = Σ<sub>g</sub> w<sub>g</sub> ∇N<sub>a</sub>(ξ<sub>g</sub>), the strain rate of a point is</p>")
    a(eq("D<sub>g</sub> = dev D(∇N(ξ<sub>g</sub>)) + ⅓ tr D̄ I, &nbsp;&nbsp; "
         "f<sub>a</sub> = Σ<sub>g</sub> V<sub>g</sub> s<sub>g</sub>·∇N<sub>a</sub>(ξ<sub>g</sub>) + σ̄<sub>m</sub> "
         "b<sub>a</sub>, &nbsp; b<sub>a</sub> = ∂V/∂x<sub>a</sub>"))
    a("<p>(s<sub>g</sub>: deviatoric stress of point g, σ̄<sub>m</sub>: volume mean of the mean stress.)</p>")
    a("<p><b>Failure of a C3D8.</b> By default the element is deleted as soon as one of its 8 points has failed "
      "(same rule as the single point of the C3D8R). With the part option <i>Deletion: all points</i>, a failed "
      "point is deactivated (zero stress, state variables and SDVs frozen) and the element is deleted when the 8 "
      "points have failed — the usual rule of other explicit codes for user materials. A partly failed element keeps "
      "zero-stiffness points without hourglass control: check that the kinetic energy does not grow. The option "
      "<i>hourglass control of partly failed elements</i> adds to them the viscous control of the C3D8R, "
      "f<sub>a</sub> = c q γ<sub>a</sub> with c = q<sub>v</sub> (n<sub>f</sub>/8) ρ c<sub>d</sub> V<sup>2/3</sup>/4 "
      "(n<sub>f</sub>: failed points), capped by the stability limit 0.5/(Δt Σ1/m<sub>a</sub>).</p>")
    a("<p><b>Node splitting</b> (part option <i>Deletion: node splitting</i>, C3D8 and fully integrated "
      "quadrilaterals CPE4 / CPS4 / CAX4). The failure criteria of the material are unchanged; instead of deleting "
      "the element, a failed point g splits its nearest node (point g lies next to node g): the elements around the "
      "node are sorted by the side of their centroid with respect to the plane through the node normal to the max "
      "principal stress σ<sub>1</sub> of the point, and the smaller group takes a copy of the node (same position, "
      "velocity, prescribed conditions; nodal masses moved with the elements, so mass and momentum are conserved "
      "exactly). A free crack surface opens along the element faces and the stress around it is released "
      "progressively by the dynamics (no artificial relaxation). Each point splits its node once (it is then "
      "<i>consumed</i>); the other points of the element can open other faces later. Order: the nodes all of "
      "whose points have failed first, then by decreasing σ<sub>1</sub>. Shielding: a node is not split when one "
      "of its elements already has a face opened normal to the same direction (|n·n<sub>0</sub>| &gt; 0.7), so no "
      "fragment thinner than two elements is created. The lips get the contact of the part (hard by default); "
      "with G<sub>f</sub> &gt; 0 the new lips are first held by cohesive springs (peak = σ<sub>1</sub> of the "
      "point, linear softening, energy G<sub>f</sub>; the work of the springs is the <i>cohesive</i> energy of the "
      "balance, and their stiffness enters the critical step, combined with that of the elements). After each "
      "splitting event the step is limited to 0.5 × the critical step until the release has settled, i.e. until "
      "the velocity of the split nodes no longer alternates from one step to the next (sudden release excites the "
      "highest mesh frequencies; at least 20 steps, at most 5000). The cracks follow "
      "the mesh: their resolution is that of the elements.</p>")

    a('<a name="model2d"></a><h3>2D and axisymmetric models</h3>')
    a("<p>The <b>model type</b> is chosen when Cobra starts and with <i>File &gt; New case</i>: <b>3D</b>, "
      "<b>2D planar</b> or <b>2D axisymmetric</b> (at start, <i>Open a case…</i> opens an existing .cobra.json "
      "model instead, with its own model type). It is saved in the project; a project without a model type "
      "opens as a 3D model. <i>File &gt; Model type…</i> changes it (parts with elements of the other type must "
      "then be re-meshed). The type is shown in the status bar. <i>File &gt; Convert to 2D axisymmetric…</i> (3D "
      "models) builds a new, unsaved axisymmetric case about a chosen axis (X, Y, Z or a vector; its point given or "
      "located from the geometry: centre of a model all around the axis, vertex of a sector model): "
      "each part becomes the profile of its section by a meridian half-plane (a sketch revolved about the same "
      "axis keeps its exact profile and mesh settings; any other part — generator, extrusion, CAD, imported mesh — "
      "is cut in 36 meridian half-planes and the section of median area kept — a radial hole, a flat or bolt holes on a minority of the angles do not cut the profile —, simplified and meshed freely), symmetry planes containing the axis are dropped "
      "(automatic), planes normal to the axis, boxes and cylinders are mapped to (r, z), components normal to the "
      "axis are dropped. A 3D model covering a sector of angle D gives the full 360° body: its concentrated forces "
      "are multiplied by 2π / D and the energies, forces and reactions of the results are those of the full body "
      "(divide by 2π / D to compare). The details of the conversion are listed before the new case opens; a part "
      "whose section changes with the angle is reported as not axisymmetric. Overlaps between the sections of "
      "neighbouring parts (faceting of the 3D surfaces, interference in the CAD) are removed (option, on by "
      "default): the larger part keeps its boundary, the smaller loses the common region and both touch along a "
      "common boundary. In an axisymmetric model the axis of "
      "revolution (x = 0) is drawn as an orange dash-dot line on the model and on the results.</p>")
    a(_table([
        ("<b>CPE3 / CPE4R / CPE4</b>", "Plane strain (ε<sub>33</sub> = 0): thick parts, long structures. "
                                       "Thickness of the part (Parts tab) for masses, forces and energies.",
         "2D planar"),
        ("<b>CPS3 / CPS4R / CPS4</b>", "Plane stress (σ<sub>33</sub> = 0, solved at each point by iteration on "
                                       "the out-of-plane strain, built-in laws and VUMATs): thin plates loaded in "
                                       "their plane; the thickness follows ε<sub>33</sub>.", "2D planar, "
                                       "'2D formulation: plane stress' of the part"),
        ("<b>CAX3 / CAX4R / CAX4</b>", "Axisymmetric: x = radius (≥ 0), y = axis of revolution; hoop strain "
                                       "v<sub>r</sub>/r. Masses, forces, energies and reactions are those of "
                                       "the full 360° body. Nodes on the axis get a radial condition "
                                       "automatically.", "2D axisymmetric"),
    ], head=("Elements", "Formulation", "Model")))
    a("<p>3-node triangles have a constant strain; 4R quadrilaterals have 1 point and an hourglass control "
      "(viscous, stiffness or combined); 4-node quadrilaterals have 2 × 2 points (selective B-bar, no "
      "hourglass). Geometry: <i>rectangle</i> generator, 2D sketch (the profile itself is meshed, no "
      "extrusion), or .inp import of CPE / CPS / CAX elements (the section thickness and the plane stress "
      "type are read). Contact, tie, cohesive interfaces, pressures, boundary conditions, sets, phase-field "
      "(erosion or local remeshing: quadrilaterals split into 4 triangles around their centre, triangles "
      "bisected along the cut edges, reserve of triangles of the same formulation and thickness) and VUMATs "
      "work as in 3D. Not available in 2D yet: SPH, CAD geometries, laminates.</p>")

    a('<a name="hourglass"></a><h3>Hourglass control (C3D8R)</h3>')
    a(fig("hourglass.png", "With a single point at the centre, the x-shaped mode produces no strain at the point: "
                           "it has no stiffness without a control."))
    a("<p>The hourglass velocity of an element is the part of the nodal velocity field not represented by the "
      "linear field: <span class='eq'>q̇<sub>i</sub> = Σ<sub>a</sub> v<sub>a</sub>·γ<sub>ai</sub></span>, with "
      "the four Flanagan-Belytschko vectors γ<sub>i</sub> = h<sub>i</sub> − (h<sub>i</sub>·x<sub>a</sub>) "
      "b<sub>a</sub>/V. Resisting forces are applied on these modes only:</p>")
    a(_table([
        ("Viscous", "f = −q<sub>v</sub> ρ c V<sup>⅔</sup>/4 · q̇ γ (dissipative).",
         "Fast impacts, q<sub>v</sub> ≈ 0.05 – 0.15"),
        ("Stiffness", "f = −q<sub>s</sub> (λ + 2μ)(b·b)/(3V) · q γ (elastic, accumulated q).",
         "Long durations, low speed; q<sub>s</sub> ≈ 0.03 – 0.1"),
        ("Combined", "Both.", "—"),
        ("Enhanced", "Assumed strain: stiffness computed from E and ν so that bending is "
                     "exact with <b>one element through the thickness</b>. No coefficient.",
         "Plies, thin plates; viscous for very large plastic flow"),
        ("None", "No hourglass forces.", "Tests, C3D4 meshes"),
    ], head=("Type", "Force on the modes", "Use")))
    a(_box("warn", "Check", "Watch the <b>hourglass energy</b> in the <a href='#energy'>energy balance</a>: it "
           "should stay below 5 – 10 % of the internal energy. If not: finer mesh, enhanced control, or C3D8."))

    # ------------------------------------------------------------------------------------------- assembly
    a('<a name="assembly"></a><h2>Assembly tab</h2>')
    a("<p>Positions the parts with exact operations (the history can be undone):</p>")
    a(_table([
        ("Points A and B", "Picked in the 3D view (nearest node) on the part to move and on the reference part.",
         "—"),
        ("Translation", "By a vector, A onto B, distance d along A→B, A at distance d from B.", "—"),
        ("Rotation", "Around X / Y / Z or the axis A→B through a point, by an angle.", "—"),
        ("Face to face", "Faces given by nodes selected with the rectangle: normals opposed or aligned, gap, "
                         "centring.", "Stacking plates"),
        ("Snap", "Translate the part along a direction until contact with the reference part.", "Impactors"),
        ("Check", "Interpenetrations between parts.", "Before every run"),
    ], head=("Operation", "Effect", "Use")))

    # ------------------------------------------------------------------------------------------- materials
    a('<a name="materials"></a><h2>Materials tab</h2>')
    a("<p>A material is built from <b>modules</b>: elasticity × hardening × rate × thermal softening × heating "
      "× equation of state × failure (× damage evolution). The <b>family</b> (metal, polymer, ceramic, elastomer, "
      "composite, other) filters the models offered. The yield stress of the integrated laws is the product</p>")
    a(eq("σ<sub>y</sub> = H(ε<sub>p</sub>, p, D) · R(ε̇<sub>p</sub>) · Θ(T)"))
    a("<p>where H is the hardening, R the rate factor and Θ the thermal factor. The boxed formula under the forms "
      "shows the resulting law with the values of the parameters. For some laws the factors R and Θ can be applied "
      "to the ε<sub>p</sub> term only (scope options).</p>")
    a(_table([
        (ui("From the library…"), "Presets and your own materials, by family, with a filter; import / export "
                                  "<code>.json</code>.", "—"),
        (ui("Save to the library…"), "Stores the material for the next sessions.", "—"),
        (ui("Test on 1 element"), "Runs the solver on one element and compares with the theory.",
         "<a href='#mattest'>Test on 1 element</a>"),
        ("Tables (εp / σy, strain / stress)", "Paste from a spreadsheet (Ctrl+V) or import a CSV; stress in MPa "
                                              "or Pa; preview of the curve and of its extrapolation.", "—"),
    ], head=("Action", "Effect", "See also")))

    a('<a name="elasticity"></a><h3>Elasticity</h3>')
    a("<p><b>Isotropic hypoelasticity</b>: the objective stress rate is linear in D, "
      "<span class='eq'>σ̇ = λ tr(D) I + 2μ D</span> (Hughes-Winget rotation, see "
      "<a href='#elements'>Elements</a>). <b>Orthotropic</b> and <b>transversely isotropic</b> elasticity "
      "(E1, E2, E3, ν12, ν13, ν23, G12, G13, G23 or E<sub>L</sub>, E<sub>T</sub>, ν<sub>LT</sub>, ν<sub>TT</sub>, "
      "G<sub>LT</sub>) are written in the material axes, rotated with the element.</p>")
    a("<p><b>Polymer modulus E(T, ε̇)</b> (model <i>Richeton</i>, polymer family; Richeton et al., Polymer 46, "
      "2005): Young's modulus across the β, glass and flow transitions, "
      "<span class='eq'>E = (E<sub>1</sub> − E<sub>2</sub>) e<sup>−(T/T<sub>β</sub>)<sup>m1</sup></sup> + "
      "(E<sub>2</sub> − E<sub>3</sub>) e<sup>−(T/T<sub>g</sub>)<sup>m2</sup></sup> + E<sub>3</sub> "
      "e<sup>−(T/T<sub>f</sub>)<sup>m3</sup></sup></span>, with E<sub>i</sub> = E<sub>i</sub><sup>ref</sup>(1 + s log "
      "ε̇/ε̇<sub>ref</sub>), T<sub>β</sub> shifted by an Arrhenius law (ΔH<sub>β</sub>), T<sub>g</sub> by the WLF "
      "law (c<sub>1</sub>, c<sub>2</sub>) and T<sub>f</sub> by 1 % per decade. ε̇ is the largest principal strain "
      "rate of the step (bounded by the minimum and maximum rates), ν is constant and the stress increments use "
      "the current modulus. The maximum rate sets the stiffness of the time step. Presets: PMMA and "
      "polycarbonate (paper, Table 2). Can be combined with plasticity, heating and failure.</p>")
    a("<p><b>Temperature-dependent modulus</b> (optional, parameters T<sub>m</sub> and θ*):</p>")
    a(eq("E(T) = E<sub>0</sub> {1 − (T/T<sub>m</sub>) exp[θ* (1 − T<sub>m</sub>/T)]}"))
    a("<p>All the moduli (E, G, K, or E1…G23) are scaled by the same factor E(T)/E<sub>0</sub>, evaluated at the "
      "temperature of the beginning of each step (adiabatic heating included); the Poisson ratios stay constant. "
      "E<sub>0</sub> is the modulus at T = 0 K. T<sub>m</sub> = 0 switches the dependence off.</p>")
    a("<p><b>Hyperelasticity</b> (elastomers): total Cauchy stress from the deformation gradient F, with the "
      "isochoric left Cauchy-Green tensor B̄ = J<sup>−⅔</sup> F Fᵀ and Ī<sub>1</sub> = tr B̄:</p>")
    a(eq("σ = (2/J) dev[(∂W/∂Ī<sub>1</sub> + Ī<sub>1</sub> ∂W/∂Ī<sub>2</sub>) B̄ − ∂W/∂Ī<sub>2</sub> B̄²] "
         "+ K (J − 1) I"))
    a(_table([
        ("Neo-Hooke", "W = μ/2 (Ī<sub>1</sub> − 3)", "μ (parameter)"),
        ("Mooney-Rivlin", "W = C10 (Ī<sub>1</sub> − 3) + C01 (Ī<sub>2</sub> − 3)", "μ = 2 (C10 + C01)"),
        ("Yeoh", "W = Σ C<sub>i0</sub> (Ī<sub>1</sub> − 3)<sup>i</sup>, i = 1…3", "μ = 2 C10"),
        ("Gent", "W = −(μ J<sub>m</sub>/2) ln[1 − (Ī<sub>1</sub> − 3)/J<sub>m</sub>]", "chain locking"),
        ("Arruda-Boyce", "eight-chain series in Ī<sub>1</sub>, locking stretch λ<sub>m</sub>", "—"),
        ("Ogden (2, 3 terms)", "W = Σ 2μ<sub>i</sub>/α<sub>i</sub>² (λ̄<sub>1</sub><sup>α<sub>i</sub></sup> + "
                               "λ̄<sub>2</sub><sup>α<sub>i</sub></sup> + λ̄<sub>3</sub><sup>α<sub>i</sub></sup> − 3)",
         "principal stretches"),
        ("<b>Tabulated uniaxial curve</b>", "W(Ī<sub>1</sub>) from a measured curve (see below)", "μ<sub>0</sub> = "
                                                                                                    "E<sub>0</sub>/3"),
    ], head=("Model", "Energy W", "Initial shear modulus")))
    a("<p><b>Tabulated hyperelasticity</b>: the points of a uniaxial test (tension <i>or</i> compression; total "
      "strain nominal or logarithmic, stress nominal or true) form the <b>master curve</b> T(λ) (nominal stress, "
      "incompressible: T = σ/λ for a true stress). The energy depends on Ī<sub>1</sub> only and reproduces it "
      "exactly in incompressible uniaxial loading:</p>")
    a(eq("∂W/∂Ī<sub>1</sub> = T(λ) / [2 (λ − λ<sup>−2</sup>)], &nbsp; with λ such that λ² + 2/λ = Ī<sub>1</sub>"))
    a("<p>At each point the stretch λ of the tabulated branch is found by a Newton iteration safeguarded by "
      "bisection, T(λ) is interpolated linearly in the table and continued beyond the last point by a power-law "
      "trend fitted in log-log. The other loadings (shear, biaxial, the other uniaxial sense) follow from "
      "W(Ī<sub>1</sub>).</p>")
    a(fig("hyper_tabular.png", "Left: the tabulated tension curve is reproduced (K ≫ μ). Right: predictions in "
                               "shear and compression."))
    a(_box("warn", "", "A W(Ī<sub>1</sub>) energy fitted on tension may differ from a compression or biaxial "
           "test of the same rubber: tabulate the loading closest to the application."))

    a('<a name="plasticity"></a><h3>Plasticity and hardening</h3>')
    a("<p>J2 plasticity with isotropic hardening, integrated by a <b>radial return</b> at each point and step: "
      "elastic trial, then projection on the yield surface along the normal (exact for J2).</p>")
    a("<p><b>Cooperative yield of amorphous polymers</b> (hardening <i>Richeton cooperative</i>, polymer family; "
      "Richeton et al., Polymer 46, 2005): <span class='eq'>σ<sub>y</sub> = σ<sub>i</sub>(0) − mT + (2k<sub>B</sub>T/V) "
      "asinh[(ε̇<sub>p</sub>/ε̇*)<sup>1/n</sup>]</span>, ε̇* = ε̇<sub>0</sub> e<sup>−ΔH<sub>β</sub>/RT</sup> below "
      "T<sub>g</sub>; above T<sub>g</sub> the internal stress vanishes and ε̇* follows the WLF law. Rate and "
      "temperature are in the law (rate and softening boxes: none). Optional (Francart 2017): strain softening "
      "M(ε<sub>p</sub>) = α e<sup>βε<sub>p</sub></sup> + γ e<sup>δε<sub>p</sub></sup> multiplying the yield stress. "
      "Combine with the Richeton modulus E(T, ε̇) for the elasticity and with the network below. Presets: PMMA, "
      "PC, PVC (Richeton 2005). In the Arrhenius terms, k of the paper is the gas constant R (ΔH<sub>β</sub> "
      "in J/mol); k<sub>B</sub> (Boltzmann) in 2k<sub>B</sub>T/V (V per chain segment, m³).</p>")
    a('<a name="network"></a>')
    a("<p><b>Hyperelastic network in parallel</b> (box <i>Hyperelastic network in parallel</i>, polymer family; "
      "Francart 2017): stress added to the total stress, function of the total deformation gradient F and multiplied "
      "by the softening M(ε<sub>p</sub>) of the cooperative yield (M = 1 with the other plasticity models): "
      "<span class='eq'>σ = σ<sub>law</sub> + M σ<sub>R</sub>(F)</span>, σ<sub>R</sub> deviatoric (the pressure "
      "stays given by the elasticity or the EOS). Models: <b>Gent N(T)</b> σ<sub>R</sub> = μ<sub>R</sub>/(3J) "
      "dev(B̄)/(1 − (Ī<sub>1</sub> − 3)/N), N = N<sub>0</sub> + k<sub>N</sub>(min(T, T<sub>g</sub>) − T<sub>N</sub>) "
      "(requires the cooperative yield; uniaxial: (μ<sub>R</sub>/3)(λ² − 1/λ)/(1 − (I<sub>1</sub> − 3)/N)); or the "
      "deviatoric part of an elastomer model: Yeoh, Gent, Arruda-Boyce, Ogden 2 or 3 terms, tabulated uniaxial curve "
      "(same parameters as in the elasticity box, without K; see the hyperelastic models above). The network stress "
      "is stored in the state variables 22-27 and rotated with the stress.</p>")
    a(fig("radial_return.png", "Left: the trial deviator s<sup>tr</sup> outside the surface is brought back along "
                               "its own direction. Right: scalar equation for Δγ."))
    a(eq("q<sup>tr</sup> − 3G Δγ = σ<sub>y</sub>(ε<sub>p</sub> + Δγ, Δγ/Δt, T), &nbsp;&nbsp; "
         "s<sup>n+1</sup> = (1 − 3G Δγ / q<sup>tr</sup>) s<sup>tr</sup>"))
    a("<p>The scalar equation is solved by a <b>secured Newton</b> method (bracketing + bisection when a Newton "
      "step leaves the bracket): robust with discontinuous slopes (tables, rate laws). With orthotropic elasticity "
      "the closest-point projection σ = σ<sup>tr</sup> − Δγ C : N is solved in the material axes.</p>")
    a(fig("hardening.png"))
    a(_table([
        ("Perfect, linear", "σ<sub>0</sub>, σ<sub>0</sub> + H ε<sub>p</sub>", "—"),
        ("Ludwik (Johnson-Cook A, B, n)", "A + B ε<sub>p</sub><sup>n</sup>", "Metals"),
        ("Voce", "σ<sub>0</sub> + Q (1 − e<sup>−b ε<sub>p</sub></sup>)", "Saturating hardening"),
        ("<b>Piecewise linear</b>", "Table (ε<sub>p</sub>, σ<sub>y</sub>) interpolated linearly; σ<sub>1</sub> "
                                    "below the first point; beyond the last point σ<sub>n</sub> "
                                    "(ε<sub>p</sub>/ε<sub>n</sub>)<sup>b</sup>, b = least-squares slope in log-log "
                                    "on the points ε<sub>p</sub> &gt; 0.", "Measured curves"),
        ("Zerilli-Armstrong BCC / FCC", "C0 + C1 e<sup>−C3T + C4T ln ε̇*</sup> + C5 ε<sub>p</sub><sup>n</sup> / "
                                        "C0 + C2 ε<sub>p</sub><sup>½</sup> e<sup>−C3T + C4T ln ε̇*</sup>",
         "Rate and T inside the law"),
        ("G'Sell-Jonas", "K (1 − e<sup>−w ε<sub>p</sub></sup>) e<sup>h ε<sub>p</sub>²</sup> (rate by the rate "
                         "module)", "Polymers"),
        ("JH-1, JH-2, JHB", "Intact / fractured strength in pressure, damage D", "Ceramics"),
        ("Drucker-Prager", "q = d<sub>0</sub> + H ε<sub>p</sub> + p tan β, dilatancy angle ψ; hydrostatic tension "
                           "cut off at the apex of the cone, p ≥ −(d<sub>0</sub> + H ε<sub>p</sub>)/tan β",
         "Geomaterials, concrete"),
    ], head=("Hardening", "σ<sub>y</sub> or strength", "Use")))
    a(_box("tip", "Measured curves", "For a tensile test give the <b>true</b> plastic strain and the <b>true</b> "
           "stress up to necking (ε<sub>p</sub> = ln(1 + e) − σ/E, σ = s (1 + e)). The power-law trend beyond the "
           "last point governs large strains: check the dashed extrapolation in the preview."))

    a('<a name="rate_temp"></a><h3>Strain rate, temperature, heating</h3>')
    a(fig("rate_temperature.png", "Rate factors R (left) and thermal factors Θ (right)."))
    a(_table([
        ("Johnson-Cook", "R = 1 + C ln(ε̇<sub>p</sub>/ε̇<sub>0</sub>) (ε̇<sub>p</sub> &gt; ε̇<sub>0</sub>)"),
        ("Cowper-Symonds", "R = 1 + (ε̇<sub>p</sub>/D)<sup>1/p</sup>"),
        ("Power law", "R = (ε̇<sub>p</sub>/ε̇<sub>0</sub>)<sup>m</sup>"),
        ("JC + power law", "R = 1 + C ln(ε̇<sub>p</sub>/ε̇<sub>0</sub>) + q (ε̇<sub>p</sub>/ε̇<sub>0</sub>)"
                           "<sup>p</sup> (log term for ε̇<sub>p</sub> &gt; ε̇<sub>0</sub>)"),
    ], head=("Rate law", "Factor")))
    a(_table([
        ("Johnson-Cook", "Θ = 1 − T*<sup>m</sup>, T* = (T − T<sub>ref</sub>)/(T<sub>melt</sub> − T<sub>ref</sub>)"),
        ("Modified Johnson-Cook", "Θ = (1 − T*)<sup>m</sup>"),
        ("Modulus ratio", "Θ = E(T)/E<sub>0</sub> = 1 − (T/T<sub>m</sub>) exp[θ* (1 − T<sub>m</sub>/T)]"),
        ("Power law", "Θ = (T/T<sub>ref</sub>)<sup>−m</sup>"),
    ], head=("Thermal softening", "Factor")))
    a("<p><b>Adiabatic heating</b>: a fraction χ (Taylor-Quinney, ≈ 0.9) of the plastic work becomes heat, with no "
      "conduction (valid for fast loadings):</p>")
    a(eq("ΔT = χ σ<sub>y</sub> Δε<sub>p</sub> / (ρ C<sub>p</sub>)"))

    a('<a name="eos"></a><h3>Equations of state</h3>')
    a("<p>Without EOS the pressure follows the elastic bulk modulus. With an EOS the pressure is given by the "
      "equation of state (function of the compression μ = ρ/ρ<sub>0</sub> − 1 and of the internal energy) and the "
      "elasticity / plasticity act on the deviator only.</p>")
    a(fig("eos.png"))
    a(_table([
        ("Polynomial", "p = K<sub>1</sub>μ + K<sub>2</sub>μ² + K<sub>3</sub>μ³, tensile pressure cut-off T"),
        ("Mie-Grüneisen", "Hugoniot U<sub>s</sub> = C<sub>0</sub> + S<sub>1</sub> u<sub>p</sub> (+ S<sub>2</sub>, "
                          "S<sub>3</sub> terms) as reference curve, Grüneisen coefficient Γ<sub>0</sub>: "
                          "p = p<sub>H</sub>(μ) + Γ ρ (e − e<sub>H</sub>(μ))"),
    ], head=("EOS", "Pressure")))
    a("<p><b>Polymers and elastomers of the library</b>: Mie-Grüneisen EOS from the linear Hugoniot of the material "
      "or of a close material (PMMA, polystyrene for ABS: Marsh, LASL Shock Hugoniot Data 1980; polycarbonate: "
      "Carter &amp; Marsh 1995; PVC, polyethylene (also used for PP): Millett et al. 2016; PEEK: Boettger &amp; "
      "Johnson 1993; natural rubber: neoprene, generic elastomer: Adiprene polyurethane rubber, both fitted on the "
      "LASL points; silicones: S<sub>1</sub> of the Silastic RTV-521 rubber with C<sub>0</sub> = (K/ρ<sub>0</sub>)"
      "<sup>½</sup>). Γ<sub>0</sub> = 3αK/(ρ<sub>0</sub>c<sub>p</sub>) (usual α, c<sub>p</sub>; K = ρ<sub>0</sub>"
      "C<sub>0</sub>² for the polymers, K of the preset for the elastomers), except PEEK (Γ<sub>0</sub> of the "
      "report). These shock fits are made in the GPa range: at low pressure they overestimate the bulk modulus of the "
      "rubbers. To check for your grade.</p>")

    a('<a name="failure"></a><h3>Failure, erosion, damage evolution</h3>')
    a("<p>Failure is modelled by <b>erosion</b>: when the criterion is met, the element (or the integration "
      "point) carries no more stress, the contact surfaces are updated and the element is hidden in the results. "
      "Every failure model needs a maximum erosion strain ε<sub>max</sub> (effective strain accumulated "
      "Σ√(⅔ dev Δε : dev Δε)), and a crushed or inverted element (V &lt; 1 % V<sub>0</sub>) is eroded instead of "
      "stopping the computation.</p>")
    a(_table([
        ("Johnson-Cook", "D = Σ Δε<sub>p</sub>/ε<sub>f</sub>, ε<sub>f</sub> = [D1 + D2 exp(D3 σ*)][1 + D4 ln "
                         "ε̇*][1 + D5 T*], σ* = σ<sub>m</sub>/σ<sub>eq</sub> (triaxiality); failure at D = 1"),
        ("Critical PEEQ", "ε<sub>p</sub> ≥ ε<sub>crit</sub>"),
        ("Maximum principal stress", "σ<sub>1</sub> ≥ σ<sub>crit</sub>"),
        ("Hashin", "Fibre / matrix, tension / compression criteria (composites)"),
        ("JH-2 damage", "D ≥ D<sub>c</sub>"),
    ], head=("Criterion", "Definition")))
    a(fig("damage_evolution.png", "Left: damage evolution after initiation, the energy G<sub>v</sub> fixes the "
                                  "area. Right: Johnson-Cook failure strain against triaxiality."))
    a("<p><b>Damage evolution</b> (optional): the criterion becomes an <b>initiation</b> criterion; then "
      "σ = (1 − D) σ<sub>eff</sub> with D = f(W/W<sub>f</sub>), W = ∫ σ<sub>eff</sub> : dε from initiation "
      "(linear, exponential or inverse exponential shape), W<sub>f</sub> such that the energy absorbed per unit "
      "volume from initiation to erosion equals G<sub>v</sub> (J/m³). Erosion at D = 1.</p>")
    a(_box("warn", "Mesh dependence", "With erosion the dissipated energy scales with the element volume. Give "
           "the fracture energy per unit area G<sub>c</sub> &gt; 0 (J/m²): the solver then uses "
           "G<sub>v</sub> = G<sub>c</sub>/l<sub>e</sub> in each element (l<sub>e</sub>: cube root of the element "
           "volume), which keeps the energy per crack area constant when the mesh changes; with G<sub>c</sub> = 0 "
           "the energy G<sub>v</sub> is used as given. For a regularised crack path see "
           "<a href='#phasefield'>phase-field</a>."))

    a('<a name="vumat"></a><h3>User materials (VUMAT)</h3>')
    a("<p>A user material is a Fortran subroutine with the VUMAT interface (packets of <code>NBLK</code> points, "
      "Voigt order 11, 22, 33, 12, 23, 31, tensor shear strains, stress in the corotational frame). It is compiled "
      "with the solver (<code>build_vumat</code>). Settings: number of state variables NSTATEV, PROPS, deletion "
      "SDV (erosion when it becomes 0), optional orthotropic <b>reference stiffness</b> E1…G23 (critical time "
      "step on the largest Christoffel wave speed, enhanced hourglass in the material axes).</p>")
    a(_box("tip", "Debugging", "Option <b>Debug build</b>: the VUMAT is compiled without optimisation with "
           "bounds checks and floating-point traps; the job stops on the faulty line of the .for file. When the "
           "time step collapses, the solver log decomposes it (length l<sub>e</sub>, wave speed c) and lists the "
           "last steps of the critical element."))

    a('<a name="mattest"></a><h3>Test on 1 element</h3>')
    a("<p>Runs the solver on one C3D8R element in tension, compression, simple shear, confined compression "
      "(uniaxial strain) and hydrostatic loading, at several strain rates and temperatures (inertia adjusted: "
      "true quasi-static tests even at 1e-3 /s), and compares with the <b>theoretical response</b> (closed forms "
      "or fine integration of the model equations). The rms / max differences, the failure strain and the "
      "formulas of the active graph are shown; CSV export.</p>")
    a(_box("info", "", "A difference larger than a few per mille usually means an inconsistent parameter set "
           "(units, EOS vs elasticity, tables) — or a solver build older than the interface: recompile."))

    # ------------------------------------------------------------------------------------------- interactions
    a('<a name="interactions"></a><h2>Interactions tab</h2>')
    a("<p>Interactions link the parts: <b>contact</b> (with friction), <b>tie</b> (bonded) and <b>cohesive "
      "interfaces</b> (bonded until delamination). The master surface and the slave nodes of the selected line are "
      "highlighted in the view. Contact properties are defined once and assigned to several interactions. <i>Edit…</i> with several "
      "interactions selected: the edited one gives its behaviour (contact or cohesive law, advanced options, "
      "interaction property, Tie tolerance) to all the selected interactions of the same kind; their parts, names "
      "and the position tolerance of cohesive interfaces are kept.</p>")
    a('<a name="contact"></a><h3>Contact and tie</h3>')
    a(fig("contact_cohesive.png", "Left: volumetric contact of a slave node. Right: bilinear traction-separation "
                                  "law of a cohesive interface."))
    a("<p><b>Volumetric contact</b>: a slave node is in contact as soon as it is inside an active element of the "
      "master part, whatever the depth; the surfaces are rebuilt from the active elements (faces uncovered by "
      "erosion included). Normal behaviour:</p>")
    a(_table([
        ("Hard", "Kinematic predictor-corrector: the penetration is removed at each step and the momentum is "
                 "exchanged between the slave node and the master nodes (impulses).", "Default, exact"),
        ("Penalty", "f<sub>n</sub> = k g + damping, k = κ m/Δt² (κ: fraction of the stable penalty, "
                    "0.05 – 0.2); small penetration (~1 % of the element size).", "Soft contacts, robust"),
        ("Friction", "Coulomb with a tangential penalty (× m/Δt²): |f<sub>t</sub>| ≤ μ f<sub>n</sub>.",
         "μ = 0.1 – 0.3"),
        ("Symmetric", "Each side is master and slave in turn.", "Similar meshes"),
        ("Self-contact", "Master = slave: pieces and crack lips after erosion, folding.", "Fragmentation"),
        ("Tie", "Slave nodes bound to the master surface (non-coincident meshes): mass and forces transferred to "
                "the master nodes.", "Mesh transitions"),
    ], head=("Option", "Behaviour", "Use")))
    a(_box("tip", "", "Use the finer mesh as <b>slave</b> (master surface = coarser mesh). Small initial "
           "overlaps can be removed at the start (option <i>Adjust initial overlaps</i>); check interpenetrations in "
           "the Assembly tab first."))
    a('<a name="cohesive"></a><h3>Cohesive interfaces</h3>')
    a("<p>Surface-based cohesive behaviour between two parts or the plies of a laminate: uncoupled stiffnesses "
      "K<sub>nn</sub>, K<sub>ss</sub>, K<sub>tt</sub>; initiation by maximum (MAXS) or quadratic (QUADS) "
      "nominal stress; linear softening driven by energy (Benzeggagh-Kenane mixed mode or mode-independent) or "
      "by displacement; irreversible damage, no damage in compression, hard contact after failure. Optional "
      "pressure sensitivity μp: the shear initiation strengths are raised by the normal compression, "
      "t<sub>s</sub><sup>0</sup>' = t<sub>s</sub><sup>0</sup> + μp⟨−t<sub>n</sub>⟩ (Mohr-Coulomb type; 0 = usual "
      "criteria), so that strongly compressed interfaces do not fail in shear. Option <i>μp also raises the shear "
      "fracture energy</i> (off by default): the shear energy is multiplied by the square of the strength ratio, "
      "which keeps the softening of the unconfined law; without it, under a strong compression the failure "
      "separation can fall below the initiation separation (failure at initiation).</p>")
    a(eq("(⟨t<sub>n</sub>⟩/t<sub>n</sub><sup>0</sup>)² + (t<sub>s</sub>/t<sub>s</sub><sup>0</sup>)² + "
         "(t<sub>t</sub>/t<sub>t</sub><sup>0</sup>)² = 1 &nbsp;(QUADS), &nbsp;&nbsp; "
         "G<sub>c</sub> = G<sub>Ic</sub> + (G<sub>IIc</sub> − G<sub>Ic</sub>) "
         "[G<sub>shear</sub>/G<sub>T</sub>]<sup>η</sup> &nbsp;(BK)"))
    a("<p><b>Advanced settings (optional).</b> <i>Stiffness from the adjacent elements</i>: K<sub>nn</sub>, "
      "K<sub>ss</sub>, K<sub>tt</sub> are recomputed at every step from the current moduli of the two elements on "
      "each side of the spring (in series), divided by the thickness t<sub>i</sub> of the interface (resin-rich "
      "layer, typically 1-5 % of a ply): K<sub>nn</sub> = E<sub>n</sub>/t<sub>i</sub>, K<sub>ss</sub> = "
      "G<sub>s</sub>/t<sub>i</sub>, K<sub>tt</sub> = G<sub>t</sub>/t<sub>i</sub>, E<sub>n</sub> being the modulus "
      "normal to the interface and G<sub>s</sub>, G<sub>t</sub> the shear moduli in the tangent directions. Built-in "
      "laws need nothing more (isotropic E(T), orthotropic in the material axes, rate-dependent Richeton modulus, "
      "initial modulus of the hyperelastic laws); VUMAT materials give the numbers of the SDVs in which the VUMAT "
      "writes E<sub>n</sub>, G<sub>s</sub>, G<sub>t</sub> (stress units of the VUMAT; the reference stiffness of "
      "the material is used until the SDVs are written). The stiffness only increases (maximum reached, at most "
      "5 % per step) with a continuous traction; the fracture energies are kept and the time step follows the "
      "current stiffness. <i>Rate-dependent strengths and fracture energies</i>: initiation stresses and energies "
      "scaled with the filtered rate of separation r of each spring:</p>")
    a(eq("t<sup>0</sup> × [1 + C<sub>t</sub> ln(r/r<sub>0</sub>)], &nbsp;&nbsp; G<sub>c</sub> × "
         "[1 + C<sub>G</sub> ln(r/r<sub>0</sub>)] &nbsp;(r &gt; r<sub>0</sub>; factors capped at r<sub>cap</sub> "
         "if &gt; 0)"))

    # ------------------------------------------------------------------------------------------- BC / IC / loads
    a('<a name="bc"></a><h2>Boundary conditions tab</h2>')
    a("<p>Conditions applied on a node selection (mouse, part, plane, box, cylinder, NSET; restriction to a part "
      "possible):</p>")
    a(_table([
        ("Encastre / pinned", "All velocities zero."),
        ("Symmetry X / Y / Z", "Normal velocity zero."),
        ("Imposed velocity", "Velocity components, constant or multiplied by a time amplitude a(t) (amplitudes defined "
                             "in the Loads tab): v(t) = value × a(t), evaluated at mid-step like the velocities of the "
                             "explicit scheme; also on rigid parts. Start the amplitude at 0 to avoid a shock."),
        ("Displacement / rotation", "U1–U3 and UR1–UR3 free or fixed per axis; a fixed rotation links the "
                                    "selection to its centre of mass by a rigid coupling (rigid-body projection "
                                    "of momentum and angular momentum at each step)."),
    ], head=("Type", "Effect")))
    a("<p>Solid elements have no rotational degree of freedom: rotations act through the rigid coupling.</p>")
    a('<a name="initial"></a><h2>Initial conditions tab</h2>')
    a("<p><b>Initial velocities</b> (arrows in the view) on parts or selections — the usual way to launch an "
      "impactor — and <b>initial temperatures</b> per node selection (thermal softening, adiabatic heating).</p>")
    a('<a name="loads"></a><h2>Loads tab</h2>')
    a(_table([
        ("Pressure", "Follower pressure on surfaces chosen by a click (faces propagated within an angle) or on the "
                     "faces of a node selection; faces of eroded elements unloaded."),
        ("Concentrated force", "Total force shared between the selected nodes, or per node."),
        ("Spatial amplitude", "Value × f(s, r, x, y, z) at the centre of each face: linear (s = (x − O)·d), "
                              "spherical (r = |x − O|) or cylindrical mapping and a formula (exp, sqrt, minimum, "
                              "where…), e.g. exp(−r/r0)."),
        ("Amplitude a(t)", "Table (pasted from a spreadsheet, CSV) or analytical function of t (sin, exp, smooth "
                           "ramps…), checked and plotted."),
    ], head=("Load", "Definition")))
    a(_box("tip", "", "Smooth ramps avoid exciting high-frequency oscillations; a step load in an explicit code "
           "creates a stress wave of twice the static value at reflections."))

    # ------------------------------------------------------------------------------------------- sets
    a('<a name="sets"></a><h2>Sets tab</h2>')
    a("<p>Sets of nodes or elements (mouse, click on a node / element, part, plane, box, cylinder, NSET; elements "
      "with all / at least one node selected) are frozen at launch (<code>sets.npz</code>). They give time "
      "histories in the Results tab. A set can have its <b>own output interval</b> (finer than the frames, "
      "<code>sethist.bin</code>) and its <b>own list of output fields</b> (U and STATUS always written).</p>")
    a("<p>Sets can also be created <b>from the results</b>: criterion ≥, ≤, between, outside an interval on a "
      "field, at the displayed frame, at least one frame or all frames.</p>")
    a(_box("info", "Large sets", "For sets of hundreds of thousands of entities only the needed part of "
           "<code>results.bin</code> is read (indexed reading), the fields are evaluated on the sub-mesh, and "
           "node ↔ element averages use a sparse operator built once; reductions are computed frame by frame."))

    # ------------------------------------------------------------------------------------------- job
    a('<a name="job"></a><h2>Job tab</h2>')
    a(_table([
        ("End time (s)", "Simulated duration.", "A few wave transits for impacts"),
        ("Field outputs", "Number of outputs or interval between outputs (exact times).", "50 – 200 frames"),
        ("Critical time step factor", "Δt = f · Δt<sub>crit</sub>.", "0.9 (0.6 – 0.8 if unstable)"),
        ("Combine the cohesive spring step with the element step", "Cohesive interactions: 1/Δt² = 1/Δt<sub>elements"
         "</sub>² + 1/Δt<sub>springs</sub>² instead of the smaller of the two (rigorous bound, step reduced by at "
         "most 29 %).", "off; on if the energy drifts on the interfaces"),
        ("Hourglass control (C3D8R)", "Default type and coefficients for the parts.",
         "<a href='#hourglass'>Hourglass</a>"),
        ("Bulk viscosity b<sub>1</sub>, b<sub>2</sub>", "Linear / quadratic artificial viscosity.",
         "0.06 / 1.2, see <a href='#bulkvisc'>Bulk viscosity</a>"),
        ("OpenMP threads", "0 = all cores.", "Physical cores"),
        ("Field output variables", "Fields written, component by component; SDV as a block.",
         "Fewer fields = smaller files"),
        ("Restart", "Write restart files (at the end and every … s).", "Long jobs"),
        ("Job folder", "Directory of the input, log and results.", "One folder per job"),
    ], head=("Setting", "Role", "Advice")))
    a('<a name="solver"></a><h3>Explicit time integration</h3>')
    a("<p>The equations of motion M a = f<sub>ext</sub> − f<sub>int</sub> are integrated by <b>central "
      "differences</b> with a variable step. The mass matrix is <b>lumped</b> (diagonal): the vector 1/m is "
      "computed once and no system of equations is ever solved. Velocities live at half steps, displacements "
      "and forces at full steps.</p>")
    a(fig("central_difference.png"))
    a(fig("explicit_loop.png", "One time step of the solver."))
    a("<p>Elements are processed in packets, in parallel with OpenMP; an element <b>colouring</b> (no two "
      "elements of a colour share a node) lets the threads assemble the nodal forces without atomic operations.</p>")
    a('<a name="timestep"></a><h3>Critical time step</h3>')
    a("<p>The scheme is conditionally stable (Courant-Friedrichs-Lewy): a wave must not cross an element in one "
      "step. For each element, with l<sub>e</sub> the characteristic length (V / largest face area for a hexahedron, "
      "3V / largest face area for a tetrahedron) and c the dilatational wave speed "
      "c = √((K + 4G/3)/ρ) (EOS tangent included; hyperelastic laws use their initial moduli):</p>")
    a(eq("Δt<sub>e</sub> = (l<sub>e</sub>/c) (√(1 + ξ²) − ξ), &nbsp; ξ = b<sub>1</sub> − b<sub>2</sub>² "
         "(l<sub>e</sub>/c) min(tr D, 0), &nbsp;&nbsp; Δt = f · min<sub>e</sub> Δt<sub>e</sub>"))
    a("<p>It is recomputed at every step (the elements get thinner when crushed). Contact penalties, distortion "
      "control and SPH particles add their own limits.</p>")
    a(_box("warn", "Small time step?", "The log gives the critical element, its length and wave speed (current "
           "and initial): a crushed element (geometry) or an exploding modulus (material, VUMAT). Distortion "
           "control, erosion or a coarser local mesh fix the former."))
    a('<a name="bulkvisc"></a><h3>Bulk viscosity</h3>')
    a("<p>A shock cannot be represented on a mesh: without dissipation it rings. An artificial viscous pressure "
      "spreads it over a few elements:</p>")
    a(eq("q = −b<sub>1</sub> ρ c l<sub>e</sub> tr D + ρ (b<sub>2</sub> l<sub>e</sub> min(tr D, 0))²"))
    a("<p>The linear term (b<sub>1</sub> ≈ 0.06) damps the oscillations, the quadratic term (b<sub>2</sub> ≈ 1.2) "
      "acts in compression only. Its work appears as <i>bulk viscosity</i> in the energy balance. SPH particles use "
      "their own artificial viscosity α / β.</p>")
    a('<a name="outputs"></a><h3>Outputs, restart, run / stop / continue</h3>')
    a(_table([
        (ui("▶ Run the simulation"), "Writes the input, launches the solver, shows its log and progress."),
        (ui("■ Stop"), "First click: clean stop (last frame and restart file written, the job can be continued); "
                       "second click: kill."),
        (ui("⏩ Continue simulation…"), "Resumes a finished or stopped job from its restart file up to a new end "
                                        "time (results appended)."),
        ("Restart files", "State of the model written at the end and every … s of simulated time."),
    ], head=("Action", "Effect")))
    a('<a name="queue"></a><h3>Job queue</h3>')
    a("<p>Jobs run one after the other without intervention. Each queued job has its own folder: its input files "
      "are written when it is added, so the case can be changed and added again (each job keeps the model it had "
      "when it was added). When a job ends — completed, stopped or failed — the next pending one starts; no dialog "
      "box is shown, the status and the exit reason are in the table and in the log. The queue is kept between "
      "sessions (~/.cobra_queue.json).</p>")
    a(_table([
        (ui("＋ Add current case…"), "Checks the case, writes its files in a new folder (proposed from the Job "
                                     "folder field: run, run_2, run_3…) and appends the job to the queue."),
        (ui("▶ Start queue"), "Runs the pending jobs in order (the first one now, or when the running job ends)."),
        (ui("⏸ Pause queue"), "No new job started; the running job continues (Stop stops it too)."),
        ("▲ / ▼, ↺ Rerun, ✕ Remove, Clear finished", "Reorder; set a finished job back to pending; remove rows "
                                                       "(folders kept)."),
        (ui("Results"), "Loads the results of the selected job (also: double-click). The results of the last job "
                        "of the queue are loaded when it ends."),
    ], head=("Action", "Effect")))

    # ------------------------------------------------------------------------------------------- phase-field
    a('<a name="phasefield"></a><h2>Phase-field fracture</h2>')
    a("<p>Per part, a nodal damage field d (0 intact, 1 broken) regularises the crack over a width ~ l (internal "
      "length). Staggered scheme at each explicit step: (1) stresses of the undamaged material and driving energy "
      "ψ<sup>+</sup> (Amor volumetric / deviatoric split, spectral split of Miehe, star-convex split or total "
      "energy) with the history H = max ψ<sup>+</sup>; (2) d solved <b>implicitly</b> on the mesh (Laplacian "
      "assembled once, conjugate gradient with Jacobi preconditioner, irreversibility d ≥ d<sub>old</sub>); "
      "(3) degraded stress σ = g(d) σ<sup>+</sup> + σ<sup>−</sup>.</p>")
    a(eq("(G<sub>c</sub>/l + 2H) d − G<sub>c</sub> l Δd = 2H &nbsp;&nbsp;(AT2)"))
    a(fig("phase_field.png"))
    a(_table([
        ("AT2", "g = (1 − d)², no elastic threshold.", "Simple, l ≪ size"),
        ("AT1", "Linear dissipation, elastic threshold ψ<sub>c</sub> = 3G<sub>c</sub>/16l.", "—"),
        ("PF-CZM (Wu)", "Rational degradation with a<sub>1</sub> = 4E<sub>0</sub>G<sub>f</sub>/(π l "
                        "f<sub>t</sub>²): peak strength f<sub>t</sub> and energy G<sub>f</sub> independent of l "
                        "(linear, exponential or Cornelissen softening). Weibull strengths optional.",
         "Quasi-brittle, concrete, ceramics"),
        ("Local remeshing", "Elements on the crest of d are cut into tetrahedra (2D: triangles) and the crack nodes are "
                            "duplicated: discrete crack without loss of matter.", "Crack paths, fragments"),
        ("Insertion criterion", "Non-local principal stress ≥ f<sub>t</sub>: cut + extrinsic cohesive lips.",
         "Very brittle materials"),
    ], head=("Option", "Effect", "Use")))
    a(_box("tip", "Mesh", "Use elements of size ≤ l/2 in the crack region. The crack speed can be measured in "
           "the Results tab (<a href='#crack'>Crack speed</a>)."))

    # ------------------------------------------------------------------------------------------- SPH
    a('<a name="sph"></a><h2>SPH particles</h2>')
    a("<p>With the SPH formulation each element of the part becomes k³ particles. Fields are interpolated with a "
      "cubic spline kernel W(r, h) on the neighbours within 2h:</p>")
    a(fig("sph_kernel.png"))
    a(eq("∇v<sub>i</sub> = [Σ<sub>j</sub> V<sub>j</sub> (v<sub>j</sub> − v<sub>i</sub>) ⊗ ∇W<sub>ij</sub>] · "
         "L<sub>i</sub>, &nbsp; L<sub>i</sub> = [Σ<sub>j</sub> V<sub>j</sub> (x<sub>j</sub> − x<sub>i</sub>) ⊗ "
         "∇W<sub>ij</sub>]<sup>−1</sup>"))
    a("<p>The corrected gradient is exact for a linear field; forces are symmetric (momentum conserved); the "
      "Monaghan artificial viscosity (α, β) stabilises shocks; the volume follows the continuity equation and "
      "h = h<sub>0</sub> J<sup>⅓</sup>; Verlet neighbour lists. The same material laws apply (integrated or "
      "VUMAT). A failed particle keeps its mass and velocity: fragments do not disappear; optionally it keeps a "
      "compaction pressure and a granular strength.</p>")

    # ------------------------------------------------------------------------------------------- results
    a('<a name="results"></a><h2>Results tab</h2>')
    a(_table([
        ("Field, frame", "Contour of a field at a frame; animation, MP4 / GIF export with common bounds.", "—"),
        ("Displayed parts, value filter", "Show only some parts, or the elements whose value is in a range. "
         "Isolate a part: the 'Isolate a part…' list (only the chosen part shown; 'All parts' shows them all), "
         "or in the drop-down list a double-click on a part, the Isolate button (highlighted parts) or the "
         "right-click menu (show only, hide, show all, restore the selection before isolating).", "—"),
        ("Deformation scale", "Amplification of the displacements in the view.", "1 for impacts"),
        ("SPH particles", "Apparent size of the particles on the screen (pixels, independent of the zoom) and style: "
         "shaded spheres, or flat points (never partly hidden by a face lying through the particle, so always the "
         "same visible size). Remembered between sessions.", "7 px"),
        ("Contours", "Number of levels, colour map, element fields averaged at nodes, edges, undeformed shape, "
                     "bounds.",
         "—"),
        (ui("Probe"), "Values at a clicked element / node; " + ui("Time history at the probed point…") + ".",
         "—"),
        (ui("Energy balance…"), "Energies of the computation.", "<a href='#energy'>Energy</a>"),
        (ui("Set histories…"), "Time histories on the sets.", "<a href='#histories'>Histories</a>"),
        (ui("X/Y curves…"), "Any quantity against any other.", "<a href='#xy'>X/Y curves</a>"),
        (ui("Crack speed…"), "Crack length and speed.", "<a href='#crack'>Crack speed</a>"),
        (ui("Create set from results…"), "Set from a criterion on a field or from the mouse selection.",
         "<a href='#sets'>Sets</a>"),
        (ui("File ▸ Export to ParaView"), "<code>.vtu</code> + <code>.pvd</code> of all frames.", "—"),
        (ui("File ▸ Export the meshed model (.inp)…"),
         "Assembled, meshed model as an .inp keyword file for explicit dynamics (SI or mm-t-s-MPa): parts and "
         "instances, elements, sections, ply orientations, materials, amplitudes, initial conditions, explicit "
         "step, boundary conditions, loads, ties, contact, cohesive interfaces, output requests. What has no "
         "keyword equivalent is listed after the export.", "—"),
    ], head=("Tool", "Effect", "See also")))
    a('<a name="fields"></a><h3>Result fields</h3>')
    a(_table([
        ("U, V, A", "Displacement, velocity, acceleration (nodes)."),
        ("S11…S31, MISES, PRESS", "Cauchy stress (element), von Mises σ<sub>eq</sub> = √(3/2 s:s), pressure "
                                  "p = −tr σ/3."),
        ("TRIAX, LODE, LODET", "Triaxiality σ<sub>m</sub>/σ<sub>eq</sub>, Lode parameter "
                               "(2σ<sub>2</sub> − σ<sub>1</sub> − σ<sub>3</sub>)/(σ<sub>1</sub> − σ<sub>3</sub>), "
                               "normalised Lode angle 1 − 6θ/π."),
        ("PEEQ, EPDOT, EEFF, EEDOT", "Equivalent plastic strain and its rate, effective strain and its rate."),
        ("LE_EQ, LE_MAX, LE_VOL, LE11…", "Logarithmic strains computed from the displacements "
                                         "(post-processing): equivalent, max principal, ln J, components."),
        ("TEMP, DENS", "Temperature, current density."),
        ("DAMAGE, CSDMG, FT", "Damage (failure indicator, damage evolution, phase-field d), damage of the cohesive "
                              "interfaces, tensile strength of each element (phase-field, Weibull)."),
        ("CFORCE, CPRESS, COPEN, CSLIP", "Contact force, contact pressure, opening and slip of the contact "
                                         "surfaces (post-processing)."),
        ("EVDOT", "Volumetric strain rate tr D = div v (&lt; 0: compression)."),
        ("STATUS", "1 active, 0 eroded."),
        ("SDV<i>k</i>", "State variables of a VUMAT."),
    ], head=("Field", "Meaning")))
    a("<p>Element values are shown per element or averaged at the nodes (smoothing); invariants are recomputed "
      "from the components when all six are written.</p>")
    a('<a name="histories"></a><h3>Set histories</h3>')
    a("<p>Time histories of chosen quantities on a set: all the entities, or reduced by <b>mean</b>, <b>min</b>, "
      "<b>max</b> or <b>sum</b> (NaN of eroded elements ignored). Sampling: the field frames, or the set's own "
      "output (finer). Element fields on a node set are averaged from the elements around each node (and "
      "conversely). Plot or CSV / TXT export.</p>")
    a('<a name="plots"></a><h3>Plot windows</h3>')
    a("<p>All the curve windows (set histories, X/Y curves, energy balance, probe, crack speed, material test) "
      "have a toolbar: <b>Home</b> (initial view), <b>Back / Forward</b> (previous views), <b>Pan</b> (left "
      "button: move, right button: stretch the axes), <b>Zoom</b> (rectangle; right button: zoom out), "
      "<b>Subplots</b> (margins), <b>Customize</b> (axis limits, labels, linear / log scales, curve colours, "
      "styles and markers), <b>Save</b> (PNG, PDF, SVG…), <b>Data cursor</b> (nearest point of the curves under "
      "the mouse with its curve, x and y; left click keeps the label, right click removes the kept labels), "
      "<b>Copy data</b> (curves to the clipboard, tab-separated) and <b>Grid</b>. The mouse coordinates are "
      "shown at the right of the toolbar. Keyboard: <code>h</code> home, <code>p</code> pan, <code>o</code> "
      "zoom, <code>g</code> grid, <code>l</code> / <code>k</code> log scale of y / x.</p>")
    a('<a name="xy"></a><h3>X/Y curves</h3>')
    a("<p>Plots any quantity against any other: X and Y are each a <b>source</b> — time, a field on a set "
      "(mean / min / max / sum, frames or set output), a field on one node / element (number typed or taken from "
      "the probe), or an energy — with an optional <b>scale factor</b> (−1 to change the sign, 1e3 for mm, 1e-6 for "
      "MPa…). Several curves can be superimposed and exported (time, X, Y per curve).</p>")
    a(fig("xy_interp.png", "When X and Y have different time points, X is interpolated linearly at the times "
                           "of Y (points outside the time range of X dropped)."))
    a(_box("tip", "Force / displacement", "X = U3 mean on the node set of the loaded face; Y = an average "
           "stress on an element set times its area, or the sum of CF3 (contact forces) on the impacted nodes."))
    a('<a name="crack"></a><h3>Crack speed</h3>')
    a("<p>Crack length L(t) = curvilinear length (initial configuration), along the cracked material, between the "
      "origin (automatic or typed / probed) and the farthest cracked point connected to it; measured on the "
      "duplicated nodes at each remeshing event (fine time resolution) or on the elements with d ≥ threshold at "
      "each frame. The speed dL/dt is a linear regression on a sliding window; the Rayleigh wave speed "
      "c<sub>R</sub> ≈ c<sub>s</sub>(0.862 + 1.14ν)/(1 + ν) is drawn as a reference.</p>")
    a('<a name="energy"></a><h3>Energy balance</h3>')
    a("<p>Kinetic, internal, hourglass, bulk viscosity, contact (friction, penalty), cohesive, external work and "
      "total. The total (sum of the energies minus the external work) must stay nearly constant: a drift of a few "
      "per cent reveals an instability, a too large time step factor or excessive hourglass.</p>")

    # ------------------------------------------------------------------------------------------- troubleshooting
    a('<a name="troubleshooting"></a><h2>Troubleshooting</h2>')
    a(_table([
        ("The job stops with a small time step", "Look at the critical element in the log; distortion control, "
                                                  "erosion (ε<sub>max</sub>), mesh quality, VUMAT moduli."),
        ("Elements turn inside out (negative volume)", "Distortion control r = 0.1, viscous hourglass, finer "
                                                       "mesh, lower time step factor."),
        ("Large hourglass energy (&gt; 10 %)", "Enhanced control, finer mesh, or C3D8 (full integration)."),
        ("Parts go through each other", "Contact missing or disabled, slave on the coarse mesh, very thin parts "
                                        "(one element): penalty contact or more elements."),
        ("Oscillations behind a wave", "Bulk viscosity (b<sub>1</sub>), smooth loading ramps."),
        ("Material test differs from theory", "Units (Pa, kg/m³), table measures, EOS bulk modulus vs elastic "
                                              "modulus; recompile the solver after an update."),
        ("Solver missing / old", "Delete <code>build</code> and <code>build_vumat</code> and recompile after "
                                 "every update of the Fortran sources."),
        ("A file of the case is missing", "Cobra asks for its new location at opening; save the case as "
                                          "self-contained to avoid it."),
    ], head=("Symptom", "What to do")))
    a('<p class="small" style="margin-top:20px;">Figures: <code>python -m cobra.gui.help_figures</code> '
      "regenerates them (matplotlib).</p>")
    a("</body></html>")
    return "".join(H)


class HelpDialog(QtWidgets.QDialog):
    """Non-modal help window: table of contents, search, content with anchors."""

    def __init__(self, parent=None):
        """Help window (built once, reused)."""
        super().__init__(parent)
        self.setWindowTitle("Cobra — help")
        self.resize(1100, 800)
        self.setWindowFlag(QtCore.Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setWindowFlag(QtCore.Qt.WindowType.WindowMaximizeButtonHint, True)
        v = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search the help…  (Enter = next)")
        self.search.returnPressed.connect(self.find_next)
        top.addWidget(QtWidgets.QLabel("🔎"))
        top.addWidget(self.search, 1)
        b_prev = QtWidgets.QPushButton("◀"); b_prev.setToolTip("Previous occurrence")
        b_prev.clicked.connect(lambda: self.find_next(backward=True))
        b_next = QtWidgets.QPushButton("▶"); b_next.setToolTip("Next occurrence")
        b_next.clicked.connect(lambda: self.find_next())
        top.addWidget(b_prev); top.addWidget(b_next)
        self.lbl_find = QtWidgets.QLabel(""); self.lbl_find.setStyleSheet("color:#b35c00")
        top.addWidget(self.lbl_find)
        v.addLayout(top)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.toc = QtWidgets.QListWidget()
        self.toc.setMaximumWidth(320)
        self.toc.setStyleSheet("QListWidget{font-size:10.5pt;} QListWidget::item{padding:3px;}")
        for anchor, title, level in SECTIONS:
            it = QtWidgets.QListWidgetItem(("      " if level else "") + title)
            it.setData(QtCore.Qt.ItemDataRole.UserRole, anchor)
            if level == 0:
                f = it.font(); f.setBold(True); it.setFont(f)
            self.toc.addItem(it)
        self.toc.currentItemChanged.connect(self._on_toc)
        split.addWidget(self.toc)
        self.browser = QtWidgets.QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(self._on_link)
        self.browser.setSearchPaths([str(IMG_DIR)])
        # light document whatever the theme (readable boxes and tables)
        self.browser.setStyleSheet("QTextBrowser{background:#fcfcfb; color:#1f2328; border:none; "
                                   "padding:10px 18px;}")
        self.browser.setHtml(build_html())
        split.addWidget(self.browser)
        split.setStretchFactor(1, 1)
        split.setSizes([260, 840])
        v.addWidget(split, 1)
        bot = QtWidgets.QHBoxLayout()
        bot.addWidget(QtWidgets.QLabel("<span style='color:#777'>F1: help of the current tab or dialog · "
                                       "“?” buttons: help of the panel</span>"))
        bot.addStretch(1)
        b = QtWidgets.QPushButton("Close"); b.clicked.connect(self.close)
        bot.addWidget(b)
        v.addLayout(bot)
        sc = QtGui.QShortcut(QtGui.QKeySequence.StandardKey.Find, self)
        sc.activated.connect(self.search.setFocus)

    def show_section(self, anchor: str):
        """Show the window at the section anchor."""
        for i in range(self.toc.count()):
            if self.toc.item(i).data(QtCore.Qt.ItemDataRole.UserRole) == anchor:
                self.toc.blockSignals(True)
                self.toc.setCurrentRow(i)
                self.toc.blockSignals(False)
                break
        self.show()
        self.browser.scrollToAnchor(anchor)
        self.raise_()
        self.activateWindow()

    def _on_toc(self, cur, _prev):
        """Entry of the table of contents clicked."""
        if cur is not None:
            self.browser.scrollToAnchor(cur.data(QtCore.Qt.ItemDataRole.UserRole))

    def _on_link(self, url):
        """Internal link (#anchor) clicked; external links opened by the system."""
        frag = url.fragment()
        if frag:
            self.show_section(frag)
        elif url.scheme() in ("http", "https"):
            QtGui.QDesktopServices.openUrl(url)

    def find_next(self, backward=False):
        """Next (previous) occurrence of the searched text, wrapping around."""
        txt = self.search.text().strip()
        if not txt:
            return
        flags = QtGui.QTextDocument.FindFlag.FindBackward if backward else QtGui.QTextDocument.FindFlag(0)
        if not self.browser.find(txt, flags):
            cur = self.browser.textCursor()
            cur.movePosition(QtGui.QTextCursor.MoveOperation.End if backward
                             else QtGui.QTextCursor.MoveOperation.Start)
            self.browser.setTextCursor(cur)
            found = self.browser.find(txt, flags)
            self.lbl_find.setText("" if found else "not found")
        else:
            self.lbl_find.setText("")


def help_button(callback, anchor: str, tip: str = "Help on this panel (F1)") -> QtWidgets.QToolButton:
    """Small round "?" button opening the help at the section anchor."""
    b = QtWidgets.QToolButton()
    b.setText("?")
    b.setToolTip(tip)
    b.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
    b.setFixedSize(20, 20)
    b.setStyleSheet("QToolButton{border:1px solid #2a6fdb; border-radius:10px; color:#2a6fdb; font-weight:bold;"
                    "background:transparent;} QToolButton:hover{background:#2a6fdb; color:white;}")
    b.clicked.connect(lambda *_: callback(anchor))
    return b


def header_row(callback, anchor: str, text: str = "") -> QtWidgets.QWidget:
    """Compact row: grey help text on the left, "?" button on the right."""
    w = QtWidgets.QWidget()
    h = QtWidgets.QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    if text:
        lb = QtWidgets.QLabel(text)
        lb.setStyleSheet("color:#888; font-size:10px")
        lb.setWordWrap(True)
        h.addWidget(lb, 1)
    else:
        h.addStretch(1)
    h.addWidget(help_button(callback, anchor))
    return w


def with_help(widget, callback, anchor: str) -> QtWidgets.QWidget:
    """Input widget + small "?" button on its right."""
    w = QtWidgets.QWidget()
    h = QtWidgets.QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(4)
    h.addWidget(widget, 1)
    h.addWidget(help_button(callback, anchor, "Help on this option"))
    return w


class DialogHelp(QtCore.QObject):
    """Application event filter: a "?" button in the top-right corner of the known dialogs (DIALOG_ANCHORS) and
    F1 in any window (dialog in front: its section; main window: the section of the current tab).

    callback(anchor, parent) opens the help; tab_anchor() gives the section of the current tab."""

    def __init__(self, callback, tab_anchor, parent=None):
        """Filter calling callback(anchor, window)."""
        super().__init__(parent)
        self.callback, self.tab_anchor = callback, tab_anchor

    @staticmethod
    def anchor_of(widget):
        """Section of a dialog (by its class or one of its base classes), None if unknown."""
        for cls in type(widget).__mro__:
            if cls.__name__ in DIALOG_ANCHORS:
                return DIALOG_ANCHORS[cls.__name__]
        return None

    def _place(self, dlg):
        """Keep the floating "?" button in the bottom-left corner of the dialog (dialogs without button box)."""
        b = getattr(dlg, "_help_btn", None)
        if b is not None and getattr(dlg, "_help_floating", False):
            b.move(6, dlg.height() - b.height() - 6)
            b.raise_()

    def _attach(self, dlg, anchor):
        """Help button of a dialog: standard Help button of its button box, else a floating "?"."""
        open_ = (lambda *_, a=anchor, o=dlg: self.callback(a, o))
        box = dlg.findChild(QtWidgets.QDialogButtonBox)
        if box is not None:
            b = box.addButton(QtWidgets.QDialogButtonBox.StandardButton.Help)
            b.setToolTip("Help on this window (F1)")
            b.clicked.connect(open_)
            dlg._help_btn = b
            return
        b = help_button(lambda a, o=dlg: self.callback(a, o), anchor, "Help on this window (F1)")
        lay = dlg.layout()
        if isinstance(lay, (QtWidgets.QVBoxLayout, QtWidgets.QFormLayout)):   # row "… ?" on top of the dialog
            row = QtWidgets.QWidget()
            h = QtWidgets.QHBoxLayout(row)
            h.setContentsMargins(0, 0, 0, 0)
            h.addStretch(1)
            h.addWidget(b)
            if isinstance(lay, QtWidgets.QVBoxLayout):
                lay.insertWidget(0, row)
            else:
                lay.insertRow(0, row)
            dlg._help_btn = b
            return
        b.setParent(dlg)
        b.show()
        dlg._help_btn, dlg._help_floating = b, True

    def eventFilter(self, obj, ev):
        """Show / resize of the dialogs, F1."""
        t = ev.type()
        E = QtCore.QEvent.Type
        if t == E.Show and isinstance(obj, QtWidgets.QDialog) and not isinstance(obj, HelpDialog):
            an = self.anchor_of(obj)
            if an and getattr(obj, "_help_btn", None) is None:
                self._attach(obj, an)
            self._place(obj)
        elif t == E.Resize and isinstance(obj, QtWidgets.QDialog):
            self._place(obj)
        elif t == E.KeyPress and ev.key() == QtCore.Qt.Key.Key_F1:
            w = QtWidgets.QApplication.activeModalWidget() or QtWidgets.QApplication.activeWindow()
            if isinstance(w, HelpDialog) or not isinstance(w, QtWidgets.QDialog):
                return False                    # main window: Help menu shortcut
            self.callback(self.anchor_of(w) or self.tab_anchor(), w)
            return True
        return False
