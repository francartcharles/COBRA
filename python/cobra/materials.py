"""Modular constitutive laws (mirror of src/cobra_mat_*.f90), sorted by family.

A material = family + density + initial temperature + one model per category:

    elasticity       : isotropic | neo-Hooke | Mooney-Rivlin | Yeoh | Gent | Arruda-Boyce | Ogden |
                       orthotropic | transversely isotropic
    equation of state: none | polynomial | Mie-Grueneisen
    hardening        : none | perfect | linear | Ludwik | Voce | G'Sell-Jonas | Johnson-Holmquist 1 / 2 /
                       Beissel | Zerilli-Armstrong | Drucker-Prager
    rate             : none | Johnson-Cook | Cowper-Symonds | power law
    softening        : none | Johnson-Cook | modified Johnson-Cook | modulus ratio E(T)/E0 | power law
    heating          : none | adiabatic
    failure          : none | critical eps_p | Johnson-Cook | principal stress | Hashin | damage | max strain
    damage           : none | energy-based evolution after initiation (linear, exponential, inverse)

User material (family "user"): VUMAT compiled with the solver, spec
    {"family": "user", "rho", "T0", "vumat": {"file", "E", "nu", "nstatev", "delete_sdv",
     "peeq_sdv", "damage_sdv", "props": [...]}}   (see vumat.py; erosion is driven by the VUMAT through the
     erosion SDV, "eps_max" is no longer used and is 0)

Families (FAMILIES): metals, polymers, ceramics, elastomers, composites, other. Each family restricts the
models offered per category; the interface uses it for its forms.

Adding a model: implement it in the Fortran module of its category (a "case" with a new code), declare it in
CATEGORIES, and allow it in the relevant families. to_records() writes the binary records read by
src/cobra_io.f90.
"""
from __future__ import annotations

import math
import copy

import numpy as np

# category -> (Fortran code, label, {model: (code, label, [(param, label, unit, default)])})
# Parameter common to all the failure models: cumulative effective strain
# eps_eff = sum sqrt(2/3 dev(d_eps):dev(d_eps)) beyond which the element is deleted, whatever the physical
# criterion (avoids very distorted elements, then negative volumes, which stop the computation).
EPS_MAX = ("eps_max", "Max erosion strain ε_max (cumulative effective)", "-", 2.0)
# scope of the rate factor R and temperature factor Theta (laws with a separable initial term sy0 / A):
# 0 = both terms (whole H, classical Johnson-Cook), 1 = eps_p term only (H - sy0), 2 = initial term sy0 / A
# only
SCOPE_CHOICES = {0.0: "both terms (whole H)", 1.0: "εp-dependent term only", 2.0: "initial yield term only"}
SCOPE_R = ("R_on_ep", "Rate factor R applied to", "choice", 0.0)
SCOPE_T = ("T_on_ep", "Thermal factor Θ applied to", "choice", 0.0)
STRAIN_MEAS = {0.0: "nominal (engineering)  ε = λ − 1", 1.0: "logarithmic (true)  ε = ln λ"}
STRESS_MEAS = {0.0: "nominal (force / initial area)", 1.0: "true (Cauchy, force / current area)"}
CHOICES = {"R_on_ep": SCOPE_CHOICES, "T_on_ep": SCOPE_CHOICES, "strain_meas": STRAIN_MEAS,
           "stress_meas": STRESS_MEAS}
#: tabulated uniaxial curve of the elastomers (nominal strain, nominal stress in Pa)
DEFAULT_HYPER_TABLE = [[0.0, 0.0], [0.1, 0.14e6], [0.25, 0.30e6], [0.5, 0.52e6], [1.0, 0.88e6], [2.0, 1.5e6],
                       [3.0, 2.4e6]]
#: column titles of the table parameters (category, model) -> (x, y)
TABLE_COLUMNS = {("hardening", "tabular"): ("plastic strain εp", "yield stress σy"),
                 ("elasticity", "tabular_hyper"): ("total strain ε", "stress σ")}
SCOPED = ("linear", "ludwik", "voce", "tabular")
#: piecewise-linear hardening: at most TABLE_MAX points (TABLE_MAX in cobra_mat_plastic.f90)
TABLE_MAX = 1000
DEFAULT_TABLE = [[0.0, 300e6], [0.02, 360e6], [0.05, 400e6], [0.1, 440e6], [0.2, 480e6]]
DMG_KEEP = ("keep_p", "Compressive pressure not degraded (1 = yes, 0 = whole stress degraded)", "-", 0.0)
#: fracture energy per unit area (crack band regularisation): when > 0, the solver uses G_v = Gc / element size in
#: each element (cube root of its volume), so that the energy dissipated per unit crack area does not depend on the
#: mesh; 0: G_v as given (energy per unit volume, mesh dependent in a localised failure). SPH particles keep G_v;
#: the material test uses the size of its test element (1 mm).
DMG_GC = ("Gc", "Fracture energy per unit area Gc (0 = use G_v; > 0: G_v = Gc / element size)", "J/m²", 0.0)

CATEGORIES = {
    "elasticity": (1, "Elasticity", {
        "isotropic": (1, "Isotropic (hypoelastic)", [
            ("E", "Young's modulus E", "Pa", 210e9), ("nu", "Poisson's ratio ν", "-", 0.3),
            ("Tm_E", "E(T): melting T Tm (0 = E independent of T)", "K", 0.0),
            ("theta_E", "E(T): θ*  —  E = E0 {1 − T/Tm exp[θ* (1 − Tm/T)]}", "-", 1.0)]),
        # amorphous polymers: modulus across the beta, glass and flow transitions, function of T and of the strain
        # rate (Richeton, Schlatter, Vecchio, Rémond, Ahzi, Polymer 46 (2005) 8194; defaults: PMMA, compression)
        "richeton": (10, "Richeton E(T, ε̇): polymer across β, glass and flow transitions", [
            ("E1", "E1 ref: instantaneous modulus, β region (glassy)", "Pa", 5.1e9),
            ("E2", "E2 ref: instantaneous modulus, glass transition", "Pa", 2.7e9),
            ("E3", "E3 ref: instantaneous modulus, rubbery / flow", "Pa", 20e6),
            ("nu", "Poisson's ratio ν", "-", 0.35),
            ("Tb", "Tβ ref: β-transition temperature at ε̇ ref", "K", 290.0),
            ("Tg", "Tg ref: glass transition temperature at ε̇ ref", "K", 387.0),
            ("Tf", "Tf ref: flow temperature at ε̇ ref", "K", 466.0),
            ("m1", "Weibull modulus m1 (β)", "-", 5.0), ("m2", "Weibull modulus m2 (glass)", "-", 40.0),
            ("m3", "Weibull modulus m3 (flow)", "-", 20.0),
            ("s", "Rate sensitivity s of the moduli  Ei = Ei ref (1 + s log(ε̇/ε̇ref))", "-", 0.087),
            ("dHb", "β activation energy ΔHβ", "J/mol", 90e3),
            ("c1", "WLF constant c1 (uniaxial, at Tg ref)", "-", 32.58),
            ("c2", "WLF constant c2 (uniaxial, at Tg ref)", "K", 83.5),
            ("rate_ref", "Reference strain rate ε̇ref", "1/s", 1.0),
            ("rate_min", "Minimum strain rate used (quasi-static floor)", "1/s", 1e-5),
            ("rate_max", "Maximum strain rate used (also sets the stiffness of the time step)", "1/s", 1e5)]),
        "neo_hooke": (2, "Neo-Hooke (hyperelastic)", [
            ("mu", "Shear modulus μ", "Pa", 1e6), ("K", "Bulk modulus K", "Pa", 1e9)]),
        "mooney_rivlin": (3, "Mooney-Rivlin (hyperelastic)", [
            ("C10", "C10", "Pa", 0.4e6), ("C01", "C01", "Pa", 0.1e6), ("K", "Bulk modulus K", "Pa", 1e9)]),
        "yeoh": (5, "Yeoh (hyperelastic)  W = Σ Ci0 (Ī1 − 3)^i", [
            ("C10", "C10", "Pa", 0.4e6), ("C20", "C20", "Pa", -0.01e6), ("C30", "C30", "Pa", 0.001e6),
            ("K", "Bulk modulus K", "Pa", 1e9)]),
        "gent": (6, "Gent (hyperelastic, chain locking)  W = −μ Jm/2 ln(1 − (Ī1 − 3)/Jm)", [
            ("mu", "Shear modulus μ", "Pa", 0.6e6), ("Jm", "Locking parameter Jm (max of Ī1 − 3)", "-", 40.0),
            ("K", "Bulk modulus K", "Pa", 1e9)]),
        "arruda_boyce": (7, "Arruda-Boyce eight-chain (hyperelastic)", [
            ("mu", "μ (μ0 = μ (1 + 3/5λm² + …))", "Pa", 0.5e6),
            ("lambda_m", "Locking stretch λm", "-", 4.0), ("K", "Bulk modulus K", "Pa", 1e9)]),
        "ogden2": (8, "Ogden, 2 terms (hyperelastic)", [
            ("mu1", "μ1", "Pa", 0.4e6), ("alpha1", "α1", "-", 1.3), ("mu2", "μ2", "Pa", 0.003e6),
            ("alpha2", "α2", "-", 5.0), ("K", "Bulk modulus K", "Pa", 1e9)]),
        "ogden3": (8, "Ogden, 3 terms (hyperelastic)", [
            ("mu1", "μ1", "Pa", 0.4095e6), ("alpha1", "α1", "-", 1.3), ("mu2", "μ2", "Pa", 0.003e6),
            ("alpha2", "α2", "-", 5.0), ("mu3", "μ3", "Pa", 0.01e6), ("alpha3", "α3", "-", -2.0),
            ("K", "Bulk modulus K", "Pa", 1e9)]),
        "tabular_hyper": (9, "Tabulated uniaxial curve (hyperelastic, W(Ī1) from the master curve)", [
            ("table", "Uniaxial test (tension or compression): total strain / stress", "table", DEFAULT_HYPER_TABLE),
            ("strain_meas", "Strain of the table", "choice", 0.0),
            ("stress_meas", "Stress of the table", "choice", 0.0),
            ("K", "Bulk modulus K", "Pa", 1e9)]),
        "orthotropic": (4, "Orthotropic (material axes rotating with the material)", [
            ("E1", "E1", "Pa", 135e9), ("E2", "E2", "Pa", 10e9), ("E3", "E3", "Pa", 10e9),
            ("nu12", "ν12", "-", 0.3), ("nu13", "ν13", "-", 0.3), ("nu23", "ν23", "-", 0.4),
            ("G12", "G12", "Pa", 5e9), ("G13", "G13", "Pa", 5e9), ("G23", "G23", "Pa", 3.6e9),
            ("a1x", "Axis 1: x", "-", 1.0), ("a1y", "Axis 1: y", "-", 0.0), ("a1z", "Axis 1: z", "-", 0.0),
            ("a2x", "Vector in plane 1-2: x", "-", 0.0), ("a2y", "Vector in plane 1-2: y", "-", 1.0),
            ("a2z", "Vector in plane 1-2: z", "-", 0.0),
            ("Tm_E", "E(T): melting T Tm, all moduli Ei, Gij (0 = independent of T)", "K", 0.0),
            ("theta_E", "E(T): θ*  —  Ei, Gij × {1 − T/Tm exp[θ* (1 − Tm/T)]}", "-", 1.0)]),
        # transverse isotropy: symmetry axis L (material axis 1, fibre / rolling direction...), isotropic
        # plane T; converted to orthotropic (E2 = E3, nu13 = nu12, G13 = G12, G23 = E_T / 2(1 + nu_TT))
        "transverse_isotropic": (4, "Transversely isotropic (symmetry axis L, isotropic plane T)", [
            ("EL", "E_L (along the symmetry axis)", "Pa", 135e9), ("ET", "E_T (isotropic plane)", "Pa", 10e9),
            ("nuLT", "ν_LT", "-", 0.3), ("nuTT", "ν_TT (in the isotropic plane)", "-", 0.4),
            ("GLT", "G_LT", "Pa", 5e9),
            ("ax", "Symmetry axis L: x", "-", 1.0), ("ay", "Symmetry axis L: y", "-", 0.0),
            ("az", "Symmetry axis L: z", "-", 0.0),
            ("Tm_E", "E(T): melting T Tm, moduli E_L, E_T, G_LT (0 = independent of T)", "K", 0.0),
            ("theta_E", "E(T): θ*  —  E_L, E_T, G_LT × {1 − T/Tm exp[θ* (1 − Tm/T)]}", "-", 1.0)]),
    }),
    "hardening": (2, "Plasticity — hardening", {
        "none": (0, "None (elastic)", []),
        "perfect": (1, "Perfect  σy = σy0", [("sy0", "Yield stress σy0", "Pa", 300e6)]),
        "linear": (2, "Linear  σy0 + H εp", [("sy0", "Yield stress σy0", "Pa", 300e6),
                                               ("H", "Hardening modulus H", "Pa", 1e9), SCOPE_R, SCOPE_T]),
        "ludwik": (3, "Ludwik / Johnson-Cook  A + B εpⁿ", [("A", "A", "Pa", 300e6), ("B", "B", "Pa", 300e6),
                                                         ("n", "n", "-", 0.3), SCOPE_R, SCOPE_T]),
        "voce": (4, "Voce  σy0 + Q (1 − e^(−b εp))", [("sy0", "σy0", "Pa", 300e6), ("Q", "Q", "Pa", 200e6),
                                                       ("b", "b", "-", 10.0), SCOPE_R, SCOPE_T]),
        "tabular": (12, "Piecewise linear  σy(εp) tabulated (power-law trend beyond the last point)", [
            ("table", "Plastic strain εp / yield stress σy", "table", DEFAULT_TABLE), SCOPE_R, SCOPE_T]),
        "gsell_jonas": (5, "G'Sell-Jonas  K (1 − e^(−w εp)) e^(h εp²)", [
            ("K", "K", "Pa", 70e6), ("w", "w", "-", 50.0), ("h", "h", "-", 0.5)]),
        "jh2": (6, "Johnson-Holmquist 2 (strength function of p and D)", [
            ("A", "A (intact)", "-", 0.96), ("B", "B (fractured)", "-", 0.35), ("N", "N", "-", 0.65),
            ("M", "M", "-", 1.0), ("sHEL", "σ_HEL = 1.5 (HEL − P_HEL)", "Pa", 13.0e9), ("pHEL", "P_HEL", "Pa", 5.9e9),
            ("T", "T (hydrostatic tensile strength)", "Pa", 0.75e9), ("SFMAX", "σ*f max", "-", 1.0),
            ("D1", "D1", "-", 0.48), ("D2", "D2", "-", 0.48)]),
        "jh1": (7, "Johnson-Holmquist 1 (piecewise linear in p, sudden failure at D = 1)", [
            ("S1", "S1 (intact strength at P1)", "Pa", 7.0e9), ("P1", "P1", "Pa", 2.5e9),
            ("S2", "S2 (intact strength at P2)", "Pa", 11.0e9), ("P2", "P2", "Pa", 10.0e9),
            ("T", "T (hydrostatic tensile strength)", "Pa", 0.75e9),
            ("alpha", "α (slope of the failed strength S = α P)", "-", 0.4),
            ("SFMAX", "SFMAX (max failed strength)", "Pa", 4.0e9),
            ("EPFMIN", "ε_f min (at P = −T)", "-", 0.0), ("EPFMAX", "ε_f max", "-", 0.8),
            ("DP1", "P where ε_f = ε_f max", "Pa", 5.0e9)]),
        "jhb": (8, "Johnson-Holmquist-Beissel (curves through (Pi, σi) and (Pf, σf), sudden failure at D = 1)", [
            ("Si", "σ_i (intact strength at P_i)", "Pa", 6.85e9), ("Pi", "P_i", "Pa", 2.25e9),
            ("Simax", "σ_i max (intact strength limit)", "Pa", 14.2e9),
            ("ai", "α_i (1/Pa; 0 = slope continuity at P_i)", "1/Pa", 0.0),
            ("Sf", "σ_f (failed strength at P_f)", "Pa", 1.5e9), ("Pf", "P_f", "Pa", 2.5e9),
            ("Sfmax", "σ_f max (failed strength limit)", "Pa", 5.0e9),
            ("af", "α_f (1/Pa; 0 = slope continuity at P_f)", "1/Pa", 0.0),
            ("T", "T (hydrostatic tensile strength)", "Pa", 0.43e9),
            ("D1", "D1  (ε_f = D1 ((P + T)/P_n)^D2)", "-", 0.016), ("D2", "D2", "-", 1.0),
            ("Pn", "P_n (normalising pressure of ε_f)", "Pa", 2.25e9)]),
        "za_bcc": (10, "Zerilli-Armstrong BCC  C0 + C1 e^(−C3 T + C4 T ln ε̇*) + C5 εpⁿ (rate, T included)", [
            ("C0", "C0", "Pa", 0.0), ("C1", "C1", "Pa", 1033e6), ("C3", "C3", "1/K", 6.98e-3),
            ("C4", "C4", "1/K", 4.15e-4), ("C5", "C5", "Pa", 266e6), ("n", "n", "-", 0.289),
            ("epsdot0", "ε̇0 (ε̇* = ε̇p/ε̇0)", "1/s", 1.0)]),
        "za_fcc": (11, "Zerilli-Armstrong FCC  C0 + C2 εp^½ e^(−C3 T + C4 T ln ε̇*) (rate, T included)", [
            ("C0", "C0", "Pa", 65e6), ("C2", "C2", "Pa", 890e6), ("C3", "C3", "1/K", 2.8e-3),
            ("C4", "C4", "1/K", 1.15e-4), ("epsdot0", "ε̇0 (ε̇* = ε̇p/ε̇0)", "1/s", 1.0)]),
        # amorphous polymers: cooperative model of the yield stress (Richeton et al., Polymer 46 (2005) 6035; defaults:
        # PC of the paper) and strain softening M(eps_p); the hyperelastic network in parallel is the "network"
        # category
        "cooperative": (13, "Richeton cooperative yield σy(ε̇p, T) + softening M(εp) (polymers)", [
            ("si0", "σi(0): internal stress at 0 K", "Pa", 190e6),
            ("m", "m: slope of the internal stress  σi = σi(0) − m T", "Pa/K", 0.384e6),
            ("V", "Activation volume V", "m³", 4.66e-29), ("n", "Number of cooperative transitions n", "-", 3.91),
            ("epsdot0", "Pre-exponential strain rate ε̇0", "1/s", 1.25e9),
            ("dHb", "β activation energy ΔHβ", "J/mol", 20900.0),
            ("Tg", "Glass transition temperature Tg", "K", 413.0),
            ("c1", "WLF c1 (above Tg)", "-", 17.44), ("c2", "WLF c2 (above Tg)", "K", 51.6),
            ("Ma", "Softening M = α e^(β εp) + γ e^(δ εp): α", "-", 1.0), ("Mb", "Softening: β", "-", 0.0),
            ("Mc", "Softening: γ", "-", 0.0), ("Md", "Softening: δ", "-", 0.0)]),
        "drucker_prager": (9, "Drucker-Prager  q = d0 + H εp + P tan β  (dilatancy angle ψ)", [
            ("d0", "Cohesion-like intercept d0", "Pa", 50e6), ("beta", "Friction angle β", "°", 35.0),
            ("H", "Hardening modulus H (on d)", "Pa", 0.0), ("qmax", "Strength cap q_max (0 = none)", "Pa", 0.0),
            ("psi", "Dilatancy angle ψ (0 = no dilatancy, ψ = β: associated)", "°", 0.0)]),
    }),
    "rate": (3, "Plasticity — rate sensitivity", {
        "none": (0, "None", []),
        "johnson_cook": (1, "Johnson-Cook  1 + C ln(ε̇p/ε̇0)", [("C", "C", "-", 0.01),
                                                              ("epsdot0", "ε̇0", "1/s", 1.0)]),
        "cowper_symonds": (2, "Cowper-Symonds  1 + (ε̇p/D)^(1/p)", [("D", "D", "1/s", 40.0),
                                                                    ("p", "p", "-", 5.0)]),
        "power_law": (3, "Power law  (ε̇p/ε̇0)^m", [("m", "m", "-", 0.05), ("epsdot0", "ε̇0", "1/s", 1e-3)]),
        "jc_power": (4, "Johnson-Cook + power law  1 + C ln(ε̇p/ε̇0) + q (ε̇p/ε̇0)^p", [
            ("C", "C", "-", 0.01), ("q", "q (coefficient of the power term)", "-", 1e-4),
            ("p", "p (exponent of the power term)", "-", 1.0), ("epsdot0", "ε̇0", "1/s", 1.0)]),
    }),
    "softening": (4, "Thermal — softening", {
        "none": (0, "None", []),
        "johnson_cook": (1, "Johnson-Cook  1 − T*ᵐ", [("m", "m", "-", 1.0), ("Tref", "Reference T", "K", 293.0),
                                                     ("Tmelt", "Melting T", "K", 1800.0)]),
        "johnson_cook_mod": (3, "Modified Johnson-Cook  (1 − T*)ᵐ", [
            ("m", "m", "-", 1.0), ("Tref", "Reference T", "K", 293.0), ("Tmelt", "Melting T", "K", 1800.0)]),
        "modulus": (4, "Modulus ratio  E(T)/E0 = 1 − T/Tm exp[θ* (1 − Tm/T)]", [
            ("theta", "θ*", "-", 1.0), ("Tm", "Melting T Tm", "K", 1800.0)]),
        "power_law": (2, "Power law  (T / T_ref)^(−m)", [("m", "m", "-", 0.5), ("Tref", "Reference T", "K", 293.0),
                                                          ("Tmelt", "Melting T (Θ = 0 above; 0 = none)", "K", 0.0)]),
    }),
    "heating": (5, "Thermal — heating", {
        "none": (0, "None", []),
        "adiabatic": (1, "Adiabatic  ΔT = χ σy Δεp / (ρ Cp)", [("Cp", "Specific heat Cp", "J/(kg·K)", 450.0),
                                                                 ("chi", "Taylor-Quinney χ", "-", 0.9)]),
    }),
    "eos": (6, "Equation of state", {
        "none": (0, "None (linear elastic pressure)", []),
        "polynomial": (1, "Polynomial  P = K1 μ + K2 μ² + K3 μ³", [
            ("K1", "K1", "Pa", 220e9), ("K2", "K2", "Pa", 361e9), ("K3", "K3", "Pa", 0.0),
            ("T", "Tensile pressure cut-off T", "Pa", 0.75e9)]),
        "gruneisen": (2, "Mie-Grüneisen  (Hugoniot Us = C0 + S1 Up + S2 Up²/Us + S3 Up³/Us²)", [
            ("C0", "Sound speed C0 (Us-Up intercept)", "m/s", 3940.0), ("S1", "S1", "-", 1.49),
            ("S2", "S2", "-", 0.0), ("S3", "S3", "-", 0.0), ("gamma0", "Grüneisen coefficient γ0", "-", 2.02),
            ("a", "Volume correction a", "-", 0.47),
            ("T", "Tensile pressure cut-off T (0 = none)", "Pa", 0.0)]),
    }),
    "failure": (7, "Failure — element erosion", {
        "none": (0, "None", []),
        "peeq": (1, "Critical plastic strain  εp ≥ εf", [("eps_f", "Failure strain εf", "-", 1.0), EPS_MAX]),
        "johnson_cook": (2, "Johnson-Cook  D = Σ Δεp / εf ≥ 1", [
            ("D1", "D1", "-", 0.05), ("D2", "D2", "-", 3.44), ("D3", "D3", "-", -2.12), ("D4", "D4", "-", 0.002),
            ("D5", "D5", "-", 0.61), ("epsdot0", "ε̇0", "1/s", 1.0), ("Tref", "Reference T", "K", 293.0),
            ("Tmelt", "Melting T", "K", 1800.0), EPS_MAX]),
        "principal_stress": (3, "Maximum principal stress  σ1 ≥ σt", [
            ("sigma_t", "Tensile strength σt", "Pa", 100e6), EPS_MAX]),
        "hashin": (4, "Hashin 3D (composites, material axes)", [
            ("Xt", "Xt (fibre tension)", "Pa", 1500e6), ("Xc", "Xc (fibre compression)", "Pa", 1200e6),
            ("Yt", "Yt (matrix tension)", "Pa", 50e6), ("Yc", "Yc (matrix compression)", "Pa", 250e6),
            ("S12", "S12 (longitudinal shear)", "Pa", 70e6), ("S23", "S23 (transverse shear)", "Pa", 50e6), EPS_MAX]),
        "damage": (5, "Critical damage  D ≥ Dc (JH-2...)", [("Dc", "Dc", "-", 1.0), EPS_MAX]),
        "max_strain": (6, "Maximum effective strain only  ε_eff ≥ ε_max", [EPS_MAX]),
    }),
    # Damage evolution (optional): the failure criterion above becomes an INITIATION criterion;
    # then sigma = (1 - D) sigma_eff, D = f(W / Wf), W = integral of sigma_eff : d_eps since initiation, Wf
    # such that the energy absorbed (degraded stress) from initiation to erosion equals G_v; erosion when D = 1.
    "damage": (9, "Failure — damage evolution after initiation (optional)", {
        "none": (0, "None (the criterion above erodes the element immediately)", []),
        "energy_linear": (1, "Energy G_v, linear softening  D = W / Wf", [
            ("Gv", "Energy absorbed from initiation to erosion G_v", "J/m³", 5e7), DMG_KEEP, DMG_GC]),
        "energy_exponential": (2, "Energy G_v, exponential softening (fast then slow)", [
            ("Gv", "Energy absorbed from initiation to erosion G_v", "J/m³", 5e7),
            ("alpha", "Shape α > 0  (D = (1 − e^(−α x)) / (1 − e^(−α)))", "-", 5.0), DMG_KEEP, DMG_GC]),
        "energy_inverse": (3, "Energy G_v, inverse exponential softening (slow then fast)", [
            ("Gv", "Energy absorbed from initiation to erosion G_v", "J/m³", 5e7),
            ("alpha", "Shape α > 0  (D = (1 − e^(α x)) / (1 − e^(α)))", "-", 5.0), DMG_KEEP, DMG_GC]),
    }),
}

#: area under 1 - D(x) over [0, 1] (relative energy absorbed by the evolution law)
def damage_area(alpha: float) -> float:
    """Area under 1 - D(x) over [0, 1] for the shape alpha (0.5 for the linear law)."""
    if abs(alpha) < 1e-6:
        return 0.5
    return 1.0 - 1.0 / (1.0 - np.exp(-alpha)) + 1.0 / alpha


def damage_shape(alpha: float, x):
    """D(x), x = W / Wf in [0, 1] (alpha = 0: linear; < 0: inverse shape)."""
    x = np.clip(x, 0.0, 1.0)
    if abs(alpha) < 1e-6:
        return x
    return (1.0 - np.exp(-alpha * x)) / (1.0 - np.exp(-alpha))

AB_C = (0.5, 1 / 20, 11 / 1050, 19 / 7000, 519 / 673750)     # Arruda-Boyce series


def hyper_shear_modulus(model: str, pe: dict) -> float:
    """Initial shear modulus mu0 of a hyperelastic model."""
    if model == "neo_hooke":
        return float(pe["mu"])
    if model == "mooney_rivlin":
        return 2 * (float(pe["C10"]) + float(pe["C01"]))
    if model == "yeoh":
        return 2 * float(pe["C10"])
    if model == "gent":
        return float(pe["mu"])
    if model == "arruda_boyce":
        lm = float(pe["lambda_m"])
        return sum(2 * float(pe["mu"]) * i * c * 3 ** (i - 1) / lm ** (2 * i - 2) for i, c in enumerate(AB_C, 1))
    if model.startswith("ogden"):
        return sum(float(pe[k]) for k in pe if k.startswith("mu"))
    if model == "tabular_hyper":                         # mu0 = E0 / 3 (initial slope of the master curve)
        m = hyper_master(pe["table"], pe.get("strain_meas", 0.0), pe.get("stress_meas", 0.0))
        return m["t"][1] / m["u"][1] / 3.0
    raise KeyError(model)


# --------------------------------------------------------------------------
# Hyperelasticity from a tabulated uniaxial curve (master curve): W(I1b) such that the incompressible uniaxial
# response reproduces the curve; the other loadings (other uniaxial direction, shear, biaxial...) follow from W
# --------------------------------------------------------------------------
def hyper_master(table, strain_meas=0.0, stress_meas=0.0) -> dict:
    """Master curve of the tabulated hyperelasticity: data converted to stretch lambda and nominal stress T
    (incompressible: T = sigma / lambda for a true stress), branch +1 (tension, points lambda > 1, used when
    present) or -1 (compression, lambda < 1), u = |lambda - 1| and t = |T| from (0, 0), and the power-trend
    exponent b of t(u) beyond the last point. ValueError when the table is not admissible."""
    x, y = table_arrays(table)
    if x.size == 0 or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("tabulated hyperelasticity: empty table or non-numeric value")
    if np.any(np.diff(x) <= 0):
        raise ValueError("tabulated hyperelasticity: the strains must be strictly increasing")
    lam = np.exp(x) if strain_meas else 1.0 + x
    if np.any(lam <= 0):
        raise ValueError("tabulated hyperelasticity: nominal strains must be > −1")
    T = y / lam if stress_meas else y
    z = np.abs(lam - 1.0) <= 1e-12
    if np.any(np.abs(T[z]) > 0):
        raise ValueError("tabulated hyperelasticity: the stress must be 0 at zero strain")
    branch = 1 if np.any(lam > 1.0 + 1e-12) else -1
    k = (lam > 1.0 + 1e-12) if branch > 0 else (lam < 1.0 - 1e-12)
    if not k.any():
        raise ValueError("tabulated hyperelasticity: at least one point with a non-zero strain is required")
    u = np.abs(lam[k] - 1.0); t = branch * T[k]
    o = np.argsort(u)
    u, t = np.r_[0.0, u[o]], np.r_[0.0, t[o]]
    if np.any(t[1:] <= 0):
        raise ValueError("tabulated hyperelasticity: the stress must have the sign of the strain "
                         "(tension > 0, compression < 0) on the branch used")
    if u.size - 1 > TABLE_MAX:
        raise ValueError(f"tabulated hyperelasticity: at most {TABLE_MAX} points")
    return {"branch": branch, "u": u, "t": t, "b": table_trend_exponent(u, t)}


def hyper_T(m: dict, lam: float) -> float:
    """Nominal uniaxial stress T(lambda) of the master curve on its branch (linear interpolation of t(u), power
    trend beyond the last point; the other branch is not defined by the data: |lambda - 1| on the branch)."""
    u = abs(lam - 1.0)
    return m["branch"] * table_flow(m["u"], m["t"], m["b"], u)[0]


def hyper_stretch(m: dict, i1: float) -> float:
    """Uniaxial incompressible stretch lambda of the branch of m with lambda^2 + 2/lambda = I1 (mirror of the
    solver: Newton safeguarded by bisection)."""
    if i1 <= 3.0:
        return 1.0
    if m["branch"] > 0:
        lo, hi = 1.0, math.sqrt(i1)                     # f = l^2 + 2/l - I1 increasing on [1, sqrt(I1)]
    else:
        lo, hi = 2.0 / i1, 1.0                          # f decreasing on [2/I1, 1]
    lam = hi if m["branch"] > 0 else lo
    for _ in range(100):
        f = lam * lam + 2.0 / lam - i1
        if (f > 0) == (m["branch"] > 0):
            hi = lam
        else:
            lo = lam
        df = 2.0 * lam - 2.0 / (lam * lam)
        nl = lam - f / df if df != 0 else 0.5 * (lo + hi)
        if not lo < nl < hi:
            nl = 0.5 * (lo + hi)
        if abs(nl - lam) <= 1e-15 * max(lam, 1.0):
            return nl
        lam = nl
    return lam


def hyper_w1(m: dict, i1: float) -> float:
    """dW/dI1b of the tabulated hyperelasticity: T(lambda) / 2(lambda - lambda^-2), lambda = uniaxial stretch of
    the branch at I1b (limit E0/6 at I1b = 3, E0 = initial slope of the master curve)."""
    lam = hyper_stretch(m, i1)
    d = lam - 1.0 / (lam * lam)
    if abs(lam - 1.0) <= 1e-9:
        return m["t"][1] / m["u"][1] / 6.0
    return hyper_T(m, lam) / (2.0 * d)


# Hyperelastic network in parallel (polymers, total stress): sigma = sigma_law + M(eps_p) sigma_R(F), sigma_R
# deviatoric (the pressure stays given by the elasticity / EOS), M = softening of the cooperative yield (1 for the
# other plasticity models). Models: Gent with a temperature-dependent locking (Francart 2017) and the deviatoric
# part of the elastomer models (neo-Hooke and Mooney-Rivlin excepted); defaults of the glassy-polymer scale.
NET_HYPER = ["yeoh", "gent", "arruda_boyce", "ogden2", "ogden3", "tabular_hyper"]
NET_SCALE = 20.0                                         # elastomer defaults x 20 (network of a glassy polymer)


def _net_params(model):
    out = []
    for k, lab, unit, d in CATEGORIES["elasticity"][2][model][2]:
        if k == "K":
            continue
        if unit == "Pa":
            d = d * NET_SCALE
        elif unit == "table":
            d = [[x, y * NET_SCALE] for x, y in d]
        out.append((k, lab, unit, d))
    return out


_NET = {"none": (0, "None", []),
        "gent_temperature": (1, "Gent, locking N(T) (Francart)  σR = μR/(3J) dev B̄ / (1 − (Ī1 − 3)/N(T))", [
            ("muR", "Rubber modulus μR", "Pa", 30e6),
            ("N0", "Locking parameter N at T_N", "-", 6.0),
            ("kN", "Slope of N with T (N saturated above Tg of the cooperative yield)", "1/K", 0.0),
            ("TN", "Reference temperature T_N of N", "K", 273.15)])}
for _m in NET_HYPER:
    _c, _lab, _ = CATEGORIES["elasticity"][2][_m]
    _NET[_m] = (_c, _lab.replace(" (hyperelastic)", "").replace("(hyperelastic, ", "(").replace(
        "(hyperelastic", "("), _net_params(_m))
CATEGORIES = dict(list(CATEGORIES.items())[:4]
                  + [("network", (10, "Hyperelastic network in parallel (polymers, total stress)", _NET))]
                  + list(CATEGORIES.items())[4:])
TABLE_COLUMNS[("network", "tabular_hyper")] = ("total strain ε", "stress σ")


def hyper_dev_stress(model: str, pe: dict, F, master=None) -> np.ndarray:
    """Deviatoric Cauchy stress (3 x 3) of an isochoric hyperelastic model, dev(T(B̄)) / J (mirror of
    elastic_hyper_stress without the volumetric term); master: master curve of the tabulated model."""
    F = np.asarray(F, float)
    J = float(np.linalg.det(F))
    if J <= 0:
        return np.zeros((3, 3))
    Bb = F @ F.T * J ** (-2.0 / 3.0)
    i1 = float(np.trace(Bb))
    if model == "neo_hooke":
        Tm = pe["mu"] * Bb
    elif model == "mooney_rivlin":
        Tm = 2 * ((pe["C10"] + i1 * pe["C01"]) * Bb - pe["C01"] * Bb @ Bb)
    elif model.startswith("ogden"):                      # spectral decomposition of B_bar
        w, V = np.linalg.eigh(Bb)
        lb = np.sqrt(np.maximum(w, 1e-30))
        ta = np.zeros(3)
        for k in (1, 2, 3):
            if f"mu{k}" not in pe:
                continue
            mu, a = pe[f"mu{k}"], pe[f"alpha{k}"]
            ta += 2 * mu / a * (lb ** a - np.mean(lb ** a))
        Tm = (V * ta) @ V.T
    else:
        x = i1 - 3
        if model == "tabular_hyper":
            if master is None:
                master = hyper_master(pe["table"], pe["strain_meas"], pe["stress_meas"])
            w1 = hyper_w1(master, i1)
        elif model == "yeoh":
            w1 = pe["C10"] + 2 * pe["C20"] * x + 3 * pe["C30"] * x * x
        elif model == "gent":
            w1 = 0.5 * pe["mu"] / max(1 - x / pe["Jm"], 1e-4)
        else:                                            # Arruda-Boyce
            w1 = sum(pe["mu"] * k * c * i1 ** (k - 1) / pe["lambda_m"] ** (2 * k - 2)
                     for k, c in enumerate(AB_C, 1))
        Tm = 2 * w1 * Bb
    return (Tm - np.trace(Tm) / 3 * np.eye(3)) / J


def network_stress(spec: dict, F, ep, T, master=None) -> np.ndarray:
    """Network stress (3 x 3) in parallel of a polymer: M(eps_p) sigma_R(F) (zero without network); mirror of
    network_stress in cobra_material.f90."""
    net = spec["network"]
    m = net["model"]
    if m == "none":
        return np.zeros((3, 3))
    hd = spec["hardening"]
    M = coop_softening(hd["params"], ep) if hd["model"] == "cooperative" else 1.0
    pn = net["params"]
    if m == "gent_temperature":
        F = np.asarray(F, float)
        J = float(np.linalg.det(F))
        if J <= 0:
            return np.zeros((3, 3))
        B = F @ F.T * J ** (-2.0 / 3.0)
        i1 = float(np.trace(B))
        Tg = hd["params"]["Tg"] if hd["model"] == "cooperative" else math.inf
        N = max(pn["N0"] + pn["kN"] * (min(float(T), Tg) - pn["TN"]), 1e-3)
        return M * pn["muR"] / (3.0 * J * max(1.0 - (i1 - 3.0) / N, 0.01)) * (B - i1 / 3.0 * np.eye(3))
    return M * hyper_dev_stress(m, pn, F, master)


def network_shear_modulus(spec: dict) -> float:
    """Initial shear modulus of the network (M(0) included)."""
    net = spec["network"]
    if net["model"] == "none":
        return 0.0
    hd = spec["hardening"]
    M = coop_softening(hd["params"], 0.0) if hd["model"] == "cooperative" else 1.0
    if net["model"] == "gent_temperature":
        return M * net["params"]["muR"] / 3.0
    return M * hyper_shear_modulus(net["model"], net["params"])


# Families: label and allowed models per category (None = all)
ANISO = ["isotropic", "transverse_isotropic", "orthotropic"]
HYPER = ["neo_hooke", "mooney_rivlin", "yeoh", "gent", "arruda_boyce", "ogden2", "ogden3", "tabular_hyper"]
FAMILIES = {
    "metal": ("Metals", {
        "elasticity": ANISO, "hardening": ["none", "perfect", "linear", "ludwik", "voce", "tabular", "za_bcc",
                                           "za_fcc"],
        "rate": ["none", "johnson_cook", "cowper_symonds", "power_law", "jc_power"],
        "softening": ["none", "johnson_cook", "johnson_cook_mod", "modulus", "power_law"],
        "heating": ["none", "adiabatic"], "eos": ["none", "polynomial", "gruneisen"],
        "failure": ["none", "peeq", "johnson_cook", "principal_stress", "max_strain"]}),
    "polymer": ("Polymers", {
        "elasticity": ANISO + ["richeton"], "hardening": ["none", "perfect", "linear", "ludwik", "voce", "tabular",
                                                         "gsell_jonas", "drucker_prager", "cooperative"],
        "rate": ["none", "power_law", "johnson_cook", "cowper_symonds", "jc_power"],
        "softening": ["none", "johnson_cook", "johnson_cook_mod", "modulus", "power_law"],
        "heating": ["none", "adiabatic"], "eos": ["none", "gruneisen"],
        "failure": ["none", "peeq", "johnson_cook", "principal_stress", "max_strain"],
        "network": ["none", "gent_temperature"] + NET_HYPER}),
    "ceramic": ("Ceramics", {
        "elasticity": ANISO, "hardening": ["none", "jh2", "jh1", "jhb", "drucker_prager"],
        "rate": ["none", "johnson_cook"],
        "softening": ["none"], "heating": ["none"], "eos": ["none", "polynomial", "gruneisen"],
        "failure": ["none", "principal_stress", "damage", "max_strain"]}),
    "elastomer": ("Elastomers", {
        "elasticity": HYPER, "hardening": ["none"], "rate": ["none"],
        "softening": ["none"], "heating": ["none"], "eos": ["none", "polynomial", "gruneisen"],
        "failure": ["none", "johnson_cook", "principal_stress", "max_strain"]}),
    "composite": ("Composites", {
        "elasticity": ["orthotropic", "transverse_isotropic", "isotropic"],
        "hardening": ["none", "perfect", "linear", "voce", "tabular", "drucker_prager"],
        "rate": ["none", "johnson_cook"],
        "softening": ["none"], "heating": ["none"], "eos": ["none", "polynomial"], "failure": ["none", "hashin", "principal_stress", "max_strain"]}),
    "other": ("Other", {cat: None for cat in CATEGORIES}),
    "user": ("User (VUMAT)", {"elasticity": ["isotropic"], "hardening": ["none"], "rate": ["none"],
                                     "softening": ["none"], "heating": ["none"], "eos": ["none"],
                                     "failure": ["none"], "damage": ["none"]}),
}

for _k, (_, _cats) in FAMILIES.items():                  # network in parallel: polymers only
    if _k != "other":
        _cats.setdefault("network", ["none"])

# Initialisation call of the VUMAT (t = 0, fictitious strain):
# what happens to the state variables (SDV) computed during that call
VUMAT_INIT_CALL = {
    "keep": (0, "Init call at t = 0, its SDVs kept (non-finite ones reset to 0)"),
    "discard": (1, "Init call at t = 0, its SDVs discarded (stateNew = stateOld): first increment starts from the initial SDVs"),
    "skip": (2, "No init call (the first call is the first real increment)"),
}

# Unit systems in which the VUMAT (and its PROPS) is written; the Cobra model stays in SI.
VUMAT_UNITS = {"SI": (1, "SI: m, kg, s, Pa, J"),
               "mm": (2, "mm, t, s, MPa, mJ (usual .inp units)")}

VUMAT_DEFAULTS = {"file": "", "units": "SI", "E": 210e9, "nu": 0.3, "nstatev": 0, "delete_sdv": 0, "peeq_sdv": 0,
                  "damage_sdv": 0, "eps_max": 0.0, "props": [], "static_locals": False, "init_call": "keep",
                  "trace_elem": 0, "trace_calls": 6,
                  "debug": False, "ortho_ref": None,
                  "degrade_file": ""}
#: degrade_file: optional file defining "subroutine vudegrade" (user phase-field degradation) when it is
#: not in the VUMAT file.

#: Orthotropic reference stiffness of a VUMAT (material axes, SI): critical time step (maximum Christoffel
#: wave speed), enhanced hourglass in the material axes, tangent stiffness per direction.
ORTHO_REF_KEYS = ("E1", "E2", "E3", "nu12", "nu13", "nu23", "G12", "G13", "G23")
ORTHO_REF_LABELS = ("E1 (Pa)", "E2 (Pa)", "E3 (Pa)", "ν12", "ν13", "ν23", "G12 (Pa)", "G13 (Pa)", "G23 (Pa)")
ORTHO_REF_MODULI = ("E1", "E2", "E3", "G12", "G13", "G23")


def ortho_compliance(o: dict) -> np.ndarray:
    """6x6 compliance (Voigt 11, 22, 33, 12, 23, 31, engineering shears) of the orthotropic constants."""
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / o["E1"], 1 / o["E2"], 1 / o["E3"]
    S[0, 1] = S[1, 0] = -o["nu12"] / o["E1"]
    S[0, 2] = S[2, 0] = -o["nu13"] / o["E1"]
    S[1, 2] = S[2, 1] = -o["nu23"] / o["E2"]
    S[3, 3], S[4, 4], S[5, 5] = 1 / o["G12"], 1 / o["G23"], 1 / o["G13"]
    return S


def validate_ortho_ref(o: dict) -> None:
    """Check the orthotropic reference stiffness of a VUMAT (all keys, positive moduli, positive-definite
    compliance); raises ValueError.
    """
    missing = [k for k in ORTHO_REF_KEYS if k not in o]
    if missing:
        raise ValueError(f"VUMAT orthotropic reference stiffness: {', '.join(missing)} missing")
    if min(float(o[k]) for k in ORTHO_REF_MODULI) <= 0:
        raise ValueError("VUMAT orthotropic reference stiffness: moduli must be > 0")
    if np.linalg.eigvalsh(ortho_compliance({k: float(o[k]) for k in ORTHO_REF_KEYS})).min() <= 0:
        raise ValueError("VUMAT orthotropic reference stiffness: inadmissible constants "
                         "(compliance not positive definite: check the Poisson's ratios)")


def ortho_from_props(props, indices, units: str = "SI") -> dict:
    """Constants E1, E2, E3, nu12, nu13, nu23, G12, G13, G23 read from the PROPS (indices from 1, in this order),
    moduli converted to Pa from the units of the VUMAT.
    """
    if len(indices) != 9:
        raise ValueError("9 PROPS indices expected (E1, E2, E3, ν12, ν13, ν23, G12, G13, G23)")
    fs = 1.0e6 if units == "mm" else 1.0                # MPa -> Pa
    out = {}
    for k, i in zip(ORTHO_REF_KEYS, indices):
        if not 1 <= int(i) <= len(props):
            raise ValueError(f"PROPS index {i} for {k} outside [1, {len(props)}]")
        out[k] = float(props[int(i) - 1]) * (fs if k in ORTHO_REF_MODULI else 1.0)
    return out

DEFAULT_MODELS = {"elasticity": "isotropic", "hardening": "none", "rate": "none", "softening": "none",
                  "network": "none", "heating": "none", "eos": "none", "failure": "none", "damage": "none"}


#: family-specific default model
FAMILY_DEFAULTS = {"composite": {"elasticity": "orthotropic"}, "elastomer": {"elasticity": "neo_hooke"}}


def allowed_models(family: str, category: str) -> list[str]:
    """Models allowed for category in family (all the models of the category when unrestricted)."""
    allowed = FAMILIES.get(family, FAMILIES["other"])[1].get(category)
    return list(CATEGORIES[category][2]) if allowed is None else list(allowed)


def model_params(category: str, model: str):
    """Parameter list [(param, label, unit, default)] of a model."""
    return CATEGORIES[category][2][model][2]


def default_module(category: str, model: str) -> dict:
    """Module {"model", "params"} of a model with its default parameters."""
    return {"model": model, "params": {p: copy.deepcopy(d) for p, _, _, d in model_params(category, model)}}


def default_material(family: str = "metal") -> dict:
    """Default material of a family (density 7800, T0 = 293 K, default model of each category)."""
    mat = {"family": family, "rho": 7800.0, "T0": 293.0}
    for cat, model in DEFAULT_MODELS.items():
        allowed = allowed_models(family, cat)
        model = FAMILY_DEFAULTS.get(family, {}).get(cat, model)
        mat[cat] = default_module(cat, model if model in allowed else allowed[0])
    return mat


def normalize(spec: dict) -> dict:
    """Complete a material dictionary (missing categories = default model, new parameters added) and convert
    the old format {"law": "elastic"|"johnson_cook", "props": {...}}.
    """
    if "law" in spec:
        p = spec["props"]
        if spec["law"] == "elastic":
            return Elastic(p["E"], p["nu"], p["rho"])
        return JohnsonCook(**{k: p[k] for k in p})
    out = default_material(spec.get("family", "metal"))
    out["rho"] = float(spec.get("rho", out["rho"]))
    out["T0"] = float(spec.get("T0", out["T0"]))
    spec = _migrate_network(spec)
    for cat in CATEGORIES:
        if cat in spec:
            out[cat] = copy.deepcopy(spec[cat])
            for p, _, _, d in model_params(cat, out[cat]["model"]):     # parameters added since
                out[cat]["params"].setdefault(p, copy.deepcopy(d))
    for k in ("name", "preset", "color", "family", "description", "source"):
        if k in spec:
            out[k] = spec[k]
    if out.get("family") == "user":
        v = dict(VUMAT_DEFAULTS)
        v.update(copy.deepcopy(spec.get("vumat", {})))
        v["props"] = [float(x) for x in v["props"]]
        v["eps_max"] = 0.0                              # erosion driven by the VUMAT (erosion SDV)
        out["vumat"] = v
    return out


_GENT_T = ("muR", "N0", "kN", "TN")


def _migrate_network(spec: dict) -> dict:
    """Former format: Gent network (muR, N0, kN, TN) among the parameters of the cooperative yield -> category
    "network" (model gent_temperature when muR > 0)."""
    hd = spec.get("hardening")
    if not (isinstance(hd, dict) and hd.get("model") == "cooperative" and "muR" in hd.get("params", {})):
        return spec
    spec = copy.deepcopy(spec)
    ph = spec["hardening"]["params"]
    old = {k: float(ph.pop(k)) for k in _GENT_T if k in ph}
    if "network" not in spec and old.get("muR", 0.0) > 0:
        prm = {k: d for k, _, _, d in CATEGORIES["network"][2]["gent_temperature"][2]}
        prm.update(old)
        spec["network"] = {"model": "gent_temperature", "params": prm}
    return spec


def validate_network(spec: dict) -> None:
    """Hyperelastic network in parallel: admissible parameters; raises ValueError."""
    net = spec["network"]
    m, pn = net["model"], net["params"]
    if m == "none":
        return
    if spec["elasticity"]["model"] in HYPER:
        raise ValueError("network in parallel: not with a hyperelastic elasticity (elastomers: choose the model "
                         "in the elasticity)")
    if m == "gent_temperature":
        if spec["hardening"]["model"] != "cooperative":
            raise ValueError("network Gent N(T): the cooperative yield (Tg, softening M) is required; other "
                             "plasticity: choose the standard Gent network")
        if not (pn["muR"] > 0 and pn["N0"] > 0):
            raise ValueError("network Gent N(T): μR > 0 and N0 > 0 required")
        return
    if m == "tabular_hyper":
        hyper_master(pn["table"], pn["strain_meas"], pn["stress_meas"])            # ValueError if not admissible
        for k in ("strain_meas", "stress_meas"):
            if pn[k] not in (0.0, 1.0):
                raise ValueError(f"network (tabulated): '{k}' must be 0 or 1")
    if m == "gent" and not pn["Jm"] > 0:
        raise ValueError("network (Gent): Jm > 0 required")
    if m == "arruda_boyce" and not pn["lambda_m"] > 1:
        raise ValueError("network (Arruda-Boyce): locking stretch λm > 1 required")
    if m.startswith("ogden") and any(pn[k] == 0 for k in pn if k.startswith("alpha")):
        raise ValueError("network (Ogden): exponents α_i must be non-zero")
    if hyper_shear_modulus(m, pn) <= 0:
        raise ValueError("network: the initial shear modulus μ0 must be > 0")


def validate_vumat(spec: dict) -> None:
    """Check the VUMAT settings of a user material; raises ValueError."""
    v = spec["vumat"]
    if not v.get("file"):
        raise ValueError("VUMAT: source file not given")
    if v["E"] <= 0 or not -1.0 < v["nu"] < 0.5:
        raise ValueError("VUMAT: E > 0 and ν in ]-1, 0.5[ required (time step and hourglass)")
    ns = int(v["nstatev"])
    if ns < 0:
        raise ValueError("VUMAT: negative NSTATEV")
    if v.get("init_call", "keep") not in VUMAT_INIT_CALL:
        raise ValueError(f"VUMAT: unknown initialisation-call mode {v.get('init_call')!r}")
    for k, lab in (("delete_sdv", "erosion"), ("peeq_sdv", "PEEQ"), ("damage_sdv", "damage")):
        if not 0 <= int(v[k]) <= ns:
            raise ValueError(f"VUMAT: {lab} SDV = {v[k]} outside [0, NSTATEV = {ns}]")
    if len(v["props"]) > 1000:
        raise ValueError("VUMAT: 1000 PROPS at most")
    if v["eps_max"] < 0:
        raise ValueError("VUMAT: negative erosion ε_max")
    if v.get("units", "SI") not in VUMAT_UNITS:
        raise ValueError(f"VUMAT: unknown unit system '{v.get('units')}'")
    if v.get("ortho_ref"):
        validate_ortho_ref(v["ortho_ref"])


RGAS = 8.314462618                  # J/mol/K


def richeton_check(pe: dict) -> None:
    """Admissible parameters of the Richeton elasticity (ValueError)."""
    if min(pe["E1"], pe["E2"], pe["E3"]) <= 0:
        raise ValueError("Richeton elasticity: moduli E1, E2, E3 must be > 0")
    if not pe["E1"] >= pe["E2"] >= pe["E3"]:
        raise ValueError("Richeton elasticity: E1 ≥ E2 ≥ E3 expected (moduli at the beginning of each region)")
    if not 0 < pe["Tb"] < pe["Tg"] < pe["Tf"]:
        raise ValueError("Richeton elasticity: 0 < Tβ < Tg < Tf expected")
    if min(pe["m1"], pe["m2"], pe["m3"], pe["dHb"], pe["c1"], pe["c2"]) <= 0:
        raise ValueError("Richeton elasticity: Weibull moduli, ΔHβ, c1 and c2 must be > 0")
    if not -1.0 < pe["nu"] < 0.5:
        raise ValueError("Poisson's ratio outside ]-1, 0.5[")
    if not 0 < pe["rate_min"] <= pe["rate_max"] or pe["rate_ref"] <= 0:
        raise ValueError("Richeton elasticity: 0 < minimum rate ≤ maximum rate, reference rate > 0 expected")
    if pe["s"] < 0:
        raise ValueError("Richeton elasticity: rate sensitivity s ≥ 0 expected")


def richeton_modulus(pe: dict, T, rate):
    """Young's modulus E(T, rate) of the Richeton elasticity (mirror of richeton_modulus in cobra_mat_elastic.f90;
    T in K, rate in 1/s bounded to [rate_min, rate_max]); T and rate may be arrays."""
    T = np.maximum(np.asarray(T, float), 0.0)
    r = np.clip(np.asarray(rate, float), pe["rate_min"], pe["rate_max"])
    fr = np.maximum(1.0 + pe["s"] * np.log10(r / pe["rate_ref"]), 0.05)
    e1, e2, e3 = pe["E1"] * fr, pe["E2"] * fr, pe["E3"] * fr
    tb = 1.0 / np.maximum(1.0 / pe["Tb"] + RGAS / pe["dHb"] * np.log(pe["rate_ref"] / r), 1e-6)
    x = np.log10(pe["rate_ref"] / r)
    tg = np.maximum(pe["Tg"] - pe["c2"] * x / np.maximum(pe["c1"] + x, 1e-3), 1.0)
    tf = np.maximum(pe["Tf"] * (1.0 + 0.01 * np.log10(r / pe["rate_ref"])), 1.0)
    return (e1 - e2) * np.exp(-(T / tb) ** pe["m1"]) + (e2 - e3) * np.exp(-(T / tg) ** pe["m2"]) \
        + e3 * np.exp(-(T / tf) ** pe["m3"])


def richeton_emax(pe: dict) -> float:
    """Largest modulus of the Richeton elasticity (glassy modulus at the maximum rate): stiffness of the time step."""
    return float(pe["E1"]) * max(1.0, 1.0 + float(pe["s"]) * math.log10(float(pe["rate_max"]) / float(pe["rate_ref"])))


KB = 1.380649e-23                    # J/K


def coop_yield(ph: dict, rate, T, ep=0.0):
    """Cooperative yield stress (Richeton et al. 2005) with the softening M(eps_p); mirror of coop_stress in
    cobra_mat_plastic.f90."""
    Tk = max(float(T), 1.0)
    if Tk < ph["Tg"]:
        rstar = ph["epsdot0"] * math.exp(-ph["dHb"] / (RGAS * Tk))
        si = max(ph["si0"] - ph["m"] * Tk, 0.0)
    else:
        dT = Tk - ph["Tg"]
        rstar = ph["epsdot0"] * math.exp(-ph["dHb"] / (RGAS * ph["Tg"])) \
            * math.exp(math.log(10.0) * ph["c1"] * dT / (ph["c2"] + dT))
        si = 0.0
    r = max(float(rate), 1e-12 * rstar)
    base = si + 2.0 * KB * Tk / ph["V"] * math.asinh((r / rstar) ** (1.0 / ph["n"]))
    return base * coop_softening(ph, ep)


def coop_softening(ph: dict, ep) -> float:
    """Strain softening M(eps_p) = alpha e^(beta eps_p) + gamma e^(delta eps_p)."""
    e = max(float(ep), 0.0)
    return ph["Ma"] * math.exp(ph["Mb"] * e) + ph["Mc"] * math.exp(ph["Md"] * e)


def transverse_to_ortho(pe: dict) -> dict:
    """Orthotropic constants (axis 1 = symmetry axis L) of a transversely isotropic material; the second vector
    of the material axes is chosen perpendicular (the plane T is isotropic).
    """
    a = np.array([pe["ax"], pe["ay"], pe["az"]], float)
    a = a / (np.linalg.norm(a) or 1.0)
    e = np.eye(3)[int(np.argmin(np.abs(a)))]
    b = e - (e @ a) * a
    b = b / np.linalg.norm(b)
    return {"E1": pe["EL"], "E2": pe["ET"], "E3": pe["ET"], "nu12": pe["nuLT"], "nu13": pe["nuLT"],
            "nu23": pe["nuTT"], "G12": pe["GLT"], "G13": pe["GLT"], "G23": pe["ET"] / (2 * (1 + pe["nuTT"])),
            "a1x": a[0], "a1y": a[1], "a1z": a[2], "a2x": b[0], "a2y": b[1], "a2z": b[2],
            "Tm_E": pe.get("Tm_E", 0.0), "theta_E": pe.get("theta_E", 1.0)}


def table_arrays(table) -> tuple[np.ndarray, np.ndarray]:
    """Plastic strains and yield stresses of a piecewise-linear hardening table [[eps_p, sigma_y], ...]
    (ValueError when the table is not a list of numeric pairs)."""
    try:
        a = np.asarray(table, dtype=float).reshape(-1, 2)
    except (TypeError, ValueError):
        raise ValueError("piecewise-linear hardening: the table must be a list of (εp, σy) pairs") from None
    return a[:, 0].copy(), a[:, 1].copy()


def table_trend_exponent(e, s) -> float:
    """Exponent b of the power-law trend σ = a εp^b (least squares in log-log over the points with εp > 0 and
    σy > 0, as a spreadsheet power trend line); 0 (constant) with fewer than two such points. Beyond the last
    point the curve is continued as σ = σ_n (εp/ε_n)^b (continuous at the last point)."""
    e, s = np.asarray(e, float), np.asarray(s, float)
    k = (e > 0) & (s > 0)
    if k.sum() < 2:
        return 0.0
    return float(np.polyfit(np.log(e[k]), np.log(s[k]), 1)[0])


def table_flow(e, s, b, ep) -> tuple[float, float]:
    """H(εp) and dH/dεp of the piecewise-linear hardening (mirror of hardening_eval / HARD_TABULAR): σ1 below the
    first point, linear interpolation inside, σ_n (εp/ε_n)^b beyond the last point."""
    n = len(e)
    if n == 1 or ep <= e[0]:
        return float(s[0]), 0.0
    if ep >= e[-1]:
        if e[-1] <= 0:
            return float(s[-1]), 0.0
        h = s[-1] * (ep / e[-1]) ** b
        return float(h), float(b * h / ep)
    i = int(np.searchsorted(e, ep, side="right")) - 1
    sl = (s[i + 1] - s[i]) / (e[i + 1] - e[i])
    return float(s[i] + sl * (ep - e[i])), float(sl)


def table_preview(category: str, model: str, params: dict) -> dict:
    """Preview of a table parameter in the units of the data: points (x, y), continuation of the model beyond the
    last point (xe, ye: power trend; tabulated hyperelasticity: incompressible uniaxial curve of the master
    branch) and a one-line description; ValueError when the table is not admissible."""
    if (category, model) == ("hardening", "tabular"):
        e, s = table_arrays(params["table"])
        if e.size == 0 or e[0] < 0 or np.any(np.diff(e) <= 0):
            raise ValueError("εp must be ≥ 0 and strictly increasing")
        if np.any(s <= 0):
            raise ValueError("σy must be > 0")
        b = table_trend_exponent(e, s)
        xe = np.linspace(e[-1], 1.6 * e[-1] if e[-1] > 0 else 1.0, 40)
        ye = np.array([table_flow(e, s, b, x)[0] for x in xe])
        info = (f"{e.size} points, εp from {e[0]:.4g} to {e[-1]:.4g}; beyond: σ = {s[-1] / 1e6:.4g} MPa × "
                f"(εp/{e[-1]:.4g})<sup>{b:.4g}</sup> (dashed)")
        return {"x": e, "y": s, "xe": xe, "ye": ye, "info": info}
    sm, tm = float(params.get("strain_meas", 0.0)), float(params.get("stress_meas", 0.0))
    x, y = table_arrays(params["table"])
    hm = hyper_master(params["table"], sm, tm)
    um = float(hm["u"][-1])
    lam = 1.0 + hm["branch"] * np.linspace(um, min(1.6 * um, 0.95) if hm["branch"] < 0 else 1.6 * um, 40)
    T = np.array([hyper_T(hm, v) for v in lam])
    xe = np.log(lam) if sm else lam - 1.0
    ye = T * lam if tm else T
    br = "tension" if hm["branch"] > 0 else "compression"
    info = (f"{x.size} points; master curve: {br} branch (|λ − 1| up to {um:.4g}), μ0 = "
            f"{hm['t'][1] / hm['u'][1] / 3e6:.4g} MPa, power trend b = {hm['b']:.4g} beyond (dashed); the other "
            "loadings follow from W(Ī1)")
    return {"x": x, "y": y, "xe": xe, "ye": ye, "info": info}


def ortho_params(spec: dict) -> dict | None:
    """Orthotropic constants of the elasticity (orthotropic or transversely isotropic), None otherwise."""
    el = spec["elasticity"]
    if el["model"] == "orthotropic":
        return dict(el["params"])
    if el["model"] == "transverse_isotropic":
        return transverse_to_ortho(el["params"])
    return None


def _check_ortho_stiffness(pe: dict) -> None:
    """Raise ValueError when the orthotropic compliance is not positive definite."""
    S = np.zeros((6, 6))
    S[0, 0], S[1, 1], S[2, 2] = 1 / pe["E1"], 1 / pe["E2"], 1 / pe["E3"]
    S[0, 1] = S[1, 0] = -pe["nu12"] / pe["E1"]; S[0, 2] = S[2, 0] = -pe["nu13"] / pe["E1"]
    S[1, 2] = S[2, 1] = -pe["nu23"] / pe["E2"]
    S[3, 3], S[4, 4], S[5, 5] = 1 / pe["G12"], 1 / pe["G23"], 1 / pe["G13"]
    if np.linalg.eigvalsh(S).min() <= 0:
        raise ValueError("anisotropic elasticity: inadmissible constants (compliance not positive definite)")


def validate(spec: dict) -> None:
    """Check a (normalised) material: known models, all parameters present, admissible values and compatible
    combinations; raises ValueError with a readable message.
    """
    if spec["rho"] <= 0:
        raise ValueError("zero or negative density")
    if spec.get("family") == "user":
        validate_vumat(spec)
        return
    for cat, (_, label, models) in CATEGORIES.items():
        m = spec[cat]["model"]
        if m not in models:
            raise ValueError(f"{label}: unknown model '{m}'")
        for p, plab, _, _ in models[m][2]:
            if p not in spec[cat]["params"]:
                raise ValueError(f"{label} / {models[m][1]}: parameter '{plab}' missing")
    el = spec["elasticity"]
    pe = el["params"]
    if el["model"] in ANISO and pe.get("Tm_E", 0.0) < 0:
        raise ValueError("E(T): the melting temperature Tm must be ≥ 0 (0: moduli independent of the temperature)")
    if el["model"] == "richeton":
        richeton_check(pe)
    if el["model"] == "isotropic":
        if pe["E"] <= 0:
            raise ValueError("zero or negative Young's modulus")
        if not -1.0 < pe["nu"] < 0.5:
            raise ValueError("Poisson's ratio outside ]-1, 0.5[")
    elif el["model"] in HYPER:
        if pe["K"] <= 0:
            raise ValueError("zero or negative bulk modulus")
        if el["model"] == "tabular_hyper":
            hyper_master(pe["table"], pe["strain_meas"], pe["stress_meas"])        # ValueError if not admissible
            for k in ("strain_meas", "stress_meas"):
                if pe[k] not in (0.0, 1.0):
                    raise ValueError(f"tabulated hyperelasticity: '{k}' must be 0 or 1")
        if hyper_shear_modulus(el["model"], pe) <= 0:
            raise ValueError("hyperelasticity: the initial shear modulus μ0 must be > 0")
        m = el["model"]
        if m == "gent" and not pe["Jm"] > 0:
            raise ValueError("Gent: Jm > 0 required")
        if m == "arruda_boyce" and not pe["lambda_m"] > 1:
            raise ValueError("Arruda-Boyce: locking stretch λm > 1 required")
        if m.startswith("ogden") and any(pe[k] == 0 for k in pe if k.startswith("alpha")):
            raise ValueError("Ogden: exponents α_i must be non-zero")
        if spec["hardening"]["model"] != "none":
            raise ValueError("a hyperelastic material has no J2 plasticity")
    elif el["model"] == "transverse_isotropic":
        if min(pe[k] for k in ("EL", "ET", "GLT")) <= 0:
            raise ValueError("zero or negative transversely isotropic moduli")
        if not -1.0 < pe["nuTT"] < 1.0:
            raise ValueError("ν_TT outside ]-1, 1[")
        if np.linalg.norm([pe["ax"], pe["ay"], pe["az"]]) == 0:
            raise ValueError("transversely isotropic: zero symmetry axis")
        _check_ortho_stiffness(transverse_to_ortho(pe))
    elif el["model"] == "orthotropic":
        if min(pe[k] for k in ("E1", "E2", "E3", "G12", "G13", "G23")) <= 0:
            raise ValueError("zero or negative orthotropic moduli")
        _check_ortho_stiffness(pe)
        if np.linalg.norm(np.cross([pe["a1x"], pe["a1y"], pe["a1z"]], [pe["a2x"], pe["a2y"], pe["a2z"]])) == 0:
            raise ValueError("material axes: axis 1 and the vector in plane 1-2 must not be collinear")
    hd = spec["hardening"]; ph = hd["params"]
    if hd["model"] in ("za_bcc", "za_fcc"):
        if spec["rate"]["model"] != "none" or spec["softening"]["model"] != "none":
            raise ValueError("Zerilli-Armstrong: strain rate and temperature are in the law: rate sensitivity and "
                             "thermal softening must be 'none'")
        if ph["epsdot0"] <= 0:
            raise ValueError("Zerilli-Armstrong: ε̇0 must be > 0")
    if hd["model"] == "cooperative":
        if spec["rate"]["model"] != "none" or spec["softening"]["model"] != "none":
            raise ValueError("cooperative yield: strain rate and temperature are in the law: rate sensitivity and "
                             "thermal softening must be 'none'")
        if min(ph["V"], ph["n"], ph["epsdot0"], ph["Tg"], ph["c1"], ph["c2"]) <= 0 or ph["dHb"] < 0:
            raise ValueError("cooperative yield: V, n, ε̇0, Tg, c1, c2 > 0 and ΔHβ ≥ 0 required")
        if ph["si0"] < 0 or ph["m"] < 0:
            raise ValueError("cooperative yield: σi(0) ≥ 0 and m ≥ 0 required")
        if ph["Ma"] + ph["Mc"] <= 0:
            raise ValueError("cooperative yield: softening M(0) = α + γ must be > 0")
    if spec["rate"]["model"] == "jc_power":
        pr = spec["rate"]["params"]
        if pr["epsdot0"] <= 0:
            raise ValueError("rate sensitivity (Johnson-Cook + power law): ε̇0 must be > 0")
        if pr["p"] < 0:
            raise ValueError("rate sensitivity (Johnson-Cook + power law): the exponent p must be ≥ 0")
        if pr["q"] < 0:
            raise ValueError("rate sensitivity (Johnson-Cook + power law): the coefficient q must be ≥ 0")
    if spec["softening"]["model"] in ("johnson_cook", "johnson_cook_mod"):
        ps = spec["softening"]["params"]
        if ps["Tmelt"] <= ps["Tref"]:
            raise ValueError("thermal softening (Johnson-Cook): the melting temperature must be above the reference "
                             "temperature")
        if ps["m"] < 0:
            raise ValueError("thermal softening (Johnson-Cook): m must be ≥ 0")
    if spec["softening"]["model"] == "modulus" and spec["softening"]["params"]["Tm"] <= 0:
        raise ValueError("thermal factor E(T)/E0: the melting temperature Tm must be > 0")
    if spec["softening"]["model"] == "power_law" and spec["softening"]["params"]["Tref"] <= 0:
        raise ValueError("thermal softening power law: T_ref must be > 0")
    if hd["model"] == "jh1" and not (ph["P1"] > -ph["T"] and ph["P2"] > ph["P1"]):
        raise ValueError("JH-1: P1 > −T and P2 > P1 required")
    if hd["model"] == "jhb":
        if not (0 < ph["Si"] < ph["Simax"] and 0 < ph["Sf"] < ph["Sfmax"]):
            raise ValueError("JHB: 0 < σ_i < σ_i max and 0 < σ_f < σ_f max required")
        if not (ph["Pi"] + ph["T"] > 0 and ph["Pf"] > 0 and ph["Pn"] > 0):
            raise ValueError("JHB: P_i + T > 0, P_f > 0 and P_n > 0 required")
        if ph["ai"] < 0 or ph["af"] < 0:
            raise ValueError("JHB: α_i, α_f ≥ 0 (0 = slope continuity)")
    if hd["model"] == "drucker_prager":
        if not (0.0 <= ph["beta"] < 90.0):
            raise ValueError("Drucker-Prager: friction angle β in [0, 90[ °")
        if not (0.0 <= ph["psi"] <= ph["beta"]):
            raise ValueError("Drucker-Prager: dilatancy angle ψ in [0, β]")
        if ph["psi"] > 0 and spec["elasticity"]["model"] != "isotropic":
            raise ValueError("Drucker-Prager with dilatancy: isotropic elasticity required")
    if hd["model"] == "tabular":
        e, s = table_arrays(ph["table"])
        if e.size < 1 or e.size > TABLE_MAX:
            raise ValueError(f"piecewise-linear hardening: 1 to {TABLE_MAX} points required")
        if not (np.all(np.isfinite(e)) and np.all(np.isfinite(s))):
            raise ValueError("piecewise-linear hardening: non-numeric value in the table")
        if e[0] < 0 or np.any(np.diff(e) <= 0):
            raise ValueError("piecewise-linear hardening: the plastic strains must be ≥ 0 and strictly increasing")
        if np.any(s <= 0):
            raise ValueError("piecewise-linear hardening: the yield stresses must be > 0")
    if hd["model"] in SCOPED:
        for k in ("R_on_ep", "T_on_ep"):
            if hd["params"].get(k, 0.0) not in SCOPE_CHOICES:
                raise ValueError(f"hardening: '{k}' (scope of the rate / thermal factor) must be 0, 1 or 2")
    validate_network(spec)
    fl = spec["failure"]
    if fl["model"] != "none" and not fl["params"].get("eps_max", 0) > 0:
        raise ValueError("failure: the max erosion strain ε_max must be strictly positive")
    dm = spec["damage"]
    if dm["model"] != "none":
        if fl["model"] in ("none", "max_strain"):
            raise ValueError("damage evolution: choose a failure criterion (it becomes the damage initiation "
                             "criterion; ε_max alone stays a plain erosion limit)")
        if not dm["params"]["Gv"] > 0:
            raise ValueError("damage evolution: G_v must be > 0")
        if dm["model"] != "energy_linear" and not dm["params"]["alpha"] > 0:
            raise ValueError("damage evolution: shape α must be > 0")
        if dm["params"].get("Gc", 0.0) < 0:
            raise ValueError("damage evolution: the fracture energy Gc must be >= 0 (0: G_v used)")
        if dm["params"]["keep_p"] not in (0.0, 1.0):
            raise ValueError("damage evolution: 'compressive pressure not degraded' must be 0 or 1")


def to_records(spec: dict, vumat_index: int = 0) -> bytes:
    """Binary serialisation read by src/cobra_io.f90. vumat_index: number (0, 1...) of the VUMAT file in the
    dispatcher of the executable (several VUMATs per computation).
    """
    spec = normalize(spec)
    validate(spec)
    out = [np.array([spec["rho"], spec["T0"]], dtype=np.float64).tobytes()]
    if spec.get("family") == "user":                   # single module CAT_USER = 8
        v = spec["vumat"]
        orf = v.get("ortho_ref")
        vals = [v["E"], v["nu"], int(v["nstatev"]), int(v["delete_sdv"]), int(v["peeq_sdv"]),
                int(v["damage_sdv"]), v["eps_max"]]
        if orf:                                         # 9 reference orthotropic constants before the PROPS
            vals += [float(orf[k]) for k in ORTHO_REF_KEYS]
        vals += list(v["props"])
        out.append(np.array([1], dtype=np.int32).tobytes())
        code = VUMAT_UNITS[v.get("units", "SI")][0] + (10 if v.get("static_locals") else 0)   # +10: serial calls
        code += 100 * int(vumat_index)                                                        # VUMAT file
        code += 1000000 * VUMAT_INIT_CALL[v.get("init_call", "keep")][0]                     # call at t = 0
        if orf:
            code += 100000                                                                    # orthotropic stiffness
        out.append(np.array([8, code, len(vals)], dtype=np.int32).tobytes())
        out.append(np.array(vals, dtype=np.float64).tobytes())
        return b"".join(out)
    mods = []
    for cat, (code, _, models) in CATEGORIES.items():
        m = spec[cat]["model"]
        mcode, _, params = models[m]
        if mcode == 0:
            continue
        if cat == "elasticity" and m == "transverse_isotropic":     # written as orthotropic
            o = transverse_to_ortho(spec[cat]["params"])
            vals = [float(o[p]) for p, _, _, _ in models["orthotropic"][2]]
            mods.append((code, models["orthotropic"][0], vals))
            continue
        # network: parameters of the elasticity model with K = 0 (deviatoric stress only)
        kv = [float(spec[cat]["params"].get("K", 0.0))] if cat == "elasticity" else [0.0]
        if cat in ("elasticity", "network") and m == "ogden2":     # written as a 3-term Ogden (mu3 = 0)
            q = spec[cat]["params"]
            vals = [float(q[k]) for k in ("mu1", "alpha1", "mu2", "alpha2")] + [0.0, 1.0] + kv
            mods.append((code, mcode, vals))
            continue
        if cat in ("elasticity", "network") and m == "tabular_hyper":   # branch, b, n, u, t (from 0), K
            q = spec[cat]["params"]
            hm = hyper_master(q["table"], q["strain_meas"], q["stress_meas"])
            vals = [float(hm["branch"]), hm["b"], float(hm["u"].size)] + hm["u"].tolist() + hm["t"].tolist()
            mods.append((code, mcode, vals + kv))
            continue
        if cat == "network" and m in NET_HYPER:
            vals = [float(spec[cat]["params"][p]) for p, _, _, _ in params]
            mods.append((code, mcode, vals + kv))
            continue
        if cat == "hardening" and m == "tabular":                    # R/T scopes, trend exponent, n, eps, sigma
            q = spec[cat]["params"]
            e, s = table_arrays(q["table"])
            vals = [float(q["R_on_ep"]), float(q["T_on_ep"]), table_trend_exponent(e, s), float(e.size)]
            vals += e.tolist() + s.tolist()
            mods.append((code, mcode, vals))
            continue
        vals = [float(spec[cat]["params"][p]) for p, _, _, _ in params]
        mods.append((code, mcode, vals))
    out.append(np.array([len(mods)], dtype=np.int32).tobytes())
    for code, mcode, vals in mods:
        out.append(np.array([code, mcode, len(vals)], dtype=np.int32).tobytes())
        out.append(np.array(vals, dtype=np.float64).tobytes())
    return b"".join(out)


def describe(spec: dict) -> str:
    """One-line description of the material (models used, or VUMAT file and sizes)."""
    spec = normalize(spec)
    if spec.get("family") == "user":
        from pathlib import Path
        v = spec["vumat"]
        return f"VUMAT {Path(v['file']).name or '?'} ({len(v['props'])} PROPS, {int(v['nstatev'])} SDV)"
    parts = []
    for cat, (_, _, models) in CATEGORIES.items():
        m = spec[cat]["model"]
        if models[m][0] != 0:
            parts.append(models[m][1].split("  ")[0])
    return " + ".join(parts)


def family_label(spec: dict) -> str:
    """Label of the family of the material."""
    return FAMILIES.get(spec.get("family", "metal"), FAMILIES["other"])[0]


# --------------------------------------------------------------------------
# Shortcuts
# --------------------------------------------------------------------------
def Elastic(E: float, nu: float, rho: float, T0: float = 293.0, family: str = "metal") -> dict:
    """Isotropic linear elasticity."""
    m = default_material(family)
    m.update(rho=float(rho), T0=float(T0))
    m["elasticity"] = {"model": "isotropic", "params": {"E": float(E), "nu": float(nu)}}
    return m


def JohnsonCook(E, nu, rho, A, B, n, C=0.0, epsdot0=1.0, m=1.0, Tref=293.0, Tmelt=1.0e30,
                Cp=1.0, chi=0.9, T0=None, damage=None, eps_max=EPS_MAX[3]) -> dict:
    """Full Johnson-Cook = Ludwik + JC rate + JC softening + adiabatic heating.
    damage: (D1, D2, D3, D4, D5) to add the Johnson-Cook failure (element deletion).
    """
    mat = Elastic(E, nu, rho, Tref if T0 is None else T0)
    mat["hardening"] = {"model": "ludwik", "params": {"A": float(A), "B": float(B), "n": float(n)}}
    mat["rate"] = {"model": "johnson_cook", "params": {"C": float(C), "epsdot0": float(epsdot0)}}
    mat["softening"] = {"model": "johnson_cook", "params": {"m": float(m), "Tref": float(Tref), "Tmelt": float(Tmelt)}}
    mat["heating"] = {"model": "adiabatic", "params": {"Cp": float(Cp), "chi": float(chi)}}
    if damage is not None:
        d = [float(v) for v in damage]
        mat["failure"] = {"model": "johnson_cook", "params": {
            "D1": d[0], "D2": d[1], "D3": d[2], "D4": d[3], "D5": d[4], "epsdot0": float(epsdot0),
            "Tref": float(Tref), "Tmelt": float(Tmelt), "eps_max": float(eps_max)}}
    return mat


def _with(base: dict, **cats) -> dict:
    """Copy of base with some categories replaced: cats = {category: (model, params)}."""
    m = copy.deepcopy(base)
    for cat, (model, params) in cats.items():
        m[cat] = {"model": model, "params": dict(params)}
    return m


# Predefined materials (parameters from the literature or indicative values: check them for your grade
# before any serious study). Read-only; copy them into your database.
PRESETS = {
    # --- Metals (Johnson & Cook 1983 / 1985) ---------------------------------
    "OFHC copper (Johnson-Cook 1983)": JohnsonCook(124e9, 0.34, 8960.0, 90e6, 292e6, 0.31, 0.025, 1.0, 1.09,
                                                   298.0, 1356.0, 383.0, 0.9),
    "OFHC copper + JC failure (Johnson-Cook 1985)": JohnsonCook(124e9, 0.34, 8960.0, 90e6, 292e6, 0.31, 0.025, 1.0,
                                                                1.09, 298.0, 1356.0, 383.0, 0.9,
                                                                damage=(0.54, 4.89, -3.03, 0.014, 1.12), eps_max=3.0),
    "4340 steel (Johnson-Cook 1983)": JohnsonCook(200e9, 0.29, 7830.0, 792e6, 510e6, 0.26, 0.014, 1.0, 1.03,
                                                  298.0, 1793.0, 477.0, 0.9),
    "4340 steel + JC failure (Johnson-Cook 1985)": JohnsonCook(200e9, 0.29, 7830.0, 792e6, 510e6, 0.26, 0.014, 1.0,
                                                               1.03, 298.0, 1793.0, 477.0, 0.9,
                                                               damage=(-0.80, 2.10, -0.5, 0.002, 0.61), eps_max=2.0),
    "6061-T6 aluminium (Johnson-Cook 1983)": JohnsonCook(69e9, 0.33, 2700.0, 324e6, 114e6, 0.42, 0.002, 1.0, 1.34,
                                                         298.0, 925.0, 885.0, 0.9),
    "Elastic steel": Elastic(210e9, 0.3, 7800.0),
}
PRESETS["OFHC copper + Mie-Grüneisen (JC 1983, Steinberg EOS)"] = _with(
    PRESETS["OFHC copper (Johnson-Cook 1983)"],
    eos=("gruneisen", {"C0": 3940.0, "S1": 1.49, "S2": 0.0, "S3": 0.0, "gamma0": 2.02, "a": 0.47, "T": 0.0}))
_poly = Elastic(2.35e9, 0.37, 1200.0, family="polymer")
PRESETS["Polycarbonate (indicative values)"] = _with(
    _poly, hardening=("gsell_jonas", {"K": 75e6, "w": 60.0, "h": 0.4}),
    rate=("power_law", {"m": 0.03, "epsdot0": 1e-3}), failure=("peeq", {"eps_f": 1.2, "eps_max": 2.0}))
PRESETS["PMMA (indicative values)"] = _with(
    Elastic(3.0e9, 0.35, 1190.0, family="polymer"), hardening=("perfect", {"sy0": 110e6}),
    rate=("power_law", {"m": 0.04, "epsdot0": 1e-3}), failure=("principal_stress", {"sigma_t": 75e6, "eps_max": 0.5}))
# Richeton et al., Polymer 46 (2005) 8194, Table 2 (compression modulus, uniaxial tests, reference rate 1 /s)
_RICH = {"rate_ref": 1.0, "rate_min": 1e-5, "rate_max": 1e5}
PRESETS["PMMA, modulus E(T, ε̇) (Richeton 2005, compression)"] = _with(
    Elastic(3.0e9, 0.35, 1190.0, family="polymer"), elasticity=("richeton", {
        "E1": 5.1e9, "E2": 2.7e9, "E3": 20e6, "nu": 0.35, "Tb": 290.0, "Tg": 387.0, "Tf": 466.0, "m1": 5.0,
        "m2": 40.0, "m3": 20.0, "s": 0.087, "dHb": 90e3, "c1": 32.58, "c2": 83.5, **_RICH}))
PRESETS["Polycarbonate, modulus E(T, ε̇) (Richeton 2005, compression)"] = _with(
    Elastic(2.35e9, 0.37, 1200.0, family="polymer"), elasticity=("richeton", {
        "E1": 3.5e9, "E2": 1.7e9, "E3": 20e6, "nu": 0.37, "Tb": 195.0, "Tg": 423.0, "Tf": 436.0, "m1": 5.0,
        "m2": 80.0, "m3": 15.0, "s": 0.011, "dHb": 40e3, "c1": 16.19, "c2": 55.6, **_RICH}))
# + cooperative yield stress of the same group (Richeton, Ahzi, Daridon, Remond, Polymer 46 (2005) 6035, Table 2)
_COOP = {"Ma": 1.0, "Mb": 0.0, "Mc": 0.0, "Md": 0.0}
_RICH_SRC = ("Modulus: Richeton J., Schlatter G., Vecchio K.S., Rémond Y., Ahzi S., Polymer 46 (2005) 8194, Table 2; "
             "yield: Richeton J., Ahzi S., Daridon L., Rémond Y., A formulation of the cooperative model for the yield "
             "stress of amorphous polymers for a wide range of strain rates and temperatures, Polymer 46 (2005) 6035, "
             "Table 2; post-yield (softening M, network): fitted on the experimental compression curves of Richeton "
             "J., Ahzi S., Vecchio K.S., Jiang F.C., Makradi A., Int. J. Solids Struct. 44 (2007) 7938, Figs. 8-9")
# Post-yield response fitted (least squares, element-test reference of the code: constant displacement rate as in
# the tests, isothermal) on the digitised quasi-static experimental curves of Richeton et al. 2007 (Figs. 8-9):
# PMMA -40 / 0 °C 0.01 /s, 40 °C 0.1 /s, 80 °C 0.01 /s; PC -40 / 0 °C 0.01 /s, 25 °C 1e-4 /s, 60 °C 0.1 /s,
# with M(0) = alpha + gamma = 1 (peak = cooperative yield of the 2005 paper). PC: the softening M alone (gamma e^(delta
# eps_p), delta > 0, gives the hardening, proportional to the yield as observed); PMMA: the hardening does not scale
# with the yield (from 0.9 sigma_y at -40 °C to 3 sigma_y at 80 °C): Gent network in parallel (constant mu_R, N).
_POST = {
    "PMMA": ({"Ma": 0.4448, "Mb": -4.478, "Mc": 0.5552, "Md": 0.2156},
             ("gent_temperature", {"muR": 45.56e6, "N0": 5.039, "kN": 0.0, "TN": 298.15}),
             "rms error 5-10 % on the fitted curves (-40 to 80 °C), 16 % at 110 °C (above Tg) and on the 25 °C, 10 /s "
             "and dynamic curves (adiabatic heating not modelled: heating 'none')"),
    "Polycarbonate": ({"Ma": 0.7348, "Mb": -2.911, "Mc": 0.2652, "Md": 2.060}, None,
                      "rms error 4-6 % on the fitted curves (-40 to 60 °C), 12-15 % at 120 °C and 9-15 % on the "
                      "dynamic curves (adiabatic heating not modelled: heating 'none')")}
for _nm, _base, _y in (
        ("PMMA", "PMMA, modulus E(T, ε̇) (Richeton 2005, compression)",
         {"si0": 210e6, "m": 0.538e6, "V": 8.39e-29, "n": 6.65, "epsdot0": 3.60e17, "dHb": 109031.0, "Tg": 378.0,
          "c1": 9.0, "c2": 36.0}),
        ("Polycarbonate", "Polycarbonate, modulus E(T, ε̇) (Richeton 2005, compression)",
         {"si0": 190e6, "m": 0.384e6, "V": 4.66e-29, "n": 3.91, "epsdot0": 1.25e9, "dHb": 20900.0, "Tg": 413.0,
          "c1": 17.44, "c2": 51.6})):
    _soft, _net, _err = _POST[_nm]
    _m = _with(PRESETS[_base], hardening=("cooperative", {**_y, **_soft}))
    if _net:
        _m = _with(_m, network=_net)
    _m["source"] = _RICH_SRC
    _m["description"] = ("[checked] Richeton modulus E(T, rate) and cooperative yield stress (compression), both "
                         "from the parameters of the two 2005 papers; post-yield softening M(eps_p) = alpha e^(beta "
                         "eps_p) + gamma e^(delta eps_p)" + (" and Gent network in parallel" if _net else "")
                         + " fitted on the experimental compression curves of Richeton et al. 2007 (Figs. 8-9; "
                         + _err + ").")
    PRESETS[f"{_nm} — Richeton modulus E(T, ε̇) + cooperative yield σy(ε̇, T) (Richeton 2005)"] = _m
_m = _with(Elastic(3.3e9, 0.38, 1420.0, family="polymer"), hardening=("cooperative", {
    "si0": 199e6, "m": 0.570e6, "V": 10.5e-29, "n": 10.0, "epsdot0": 2.97e12, "dHb": 58387.0, "Tg": 348.0, "c1": 17.44,
    "c2": 51.6, **_COOP}))
_m["source"] = ("Yield: Richeton J. et al., Polymer 46 (2005) 6035, Table 2 (PVC, adapted from Povolo et al. 1996); "
                "E: Nakai & Yokoyama, J. Dyn. Behav. Mater. 1 (2015) 15 (value at 1 /s)")
_m["description"] = ("[checked] Cooperative yield stress of PVC; constant E (no Richeton modulus parameters for PVC); "
                    "no post-yield softening (M = 1): no stress-strain curves of PVC in the Richeton papers.")
PRESETS["PVC — cooperative yield σy(ε̇, T) (Richeton 2005)"] = _m
_sic = Elastic(450e9, 0.16, 3215.0, family="ceramic")
PRESETS["Silicon carbide SiC (JH-2, Holmquist & Johnson)"] = _with(
    _sic, hardening=("jh2", {"A": 0.96, "B": 0.35, "N": 0.65, "M": 1.0, "sHEL": 13.0e9, "pHEL": 5.9e9,
                             "T": 0.75e9, "SFMAX": 1.0, "D1": 0.48, "D2": 0.48}),
    rate=("johnson_cook", {"C": 0.0, "epsdot0": 1.0}),
    eos=("polynomial", {"K1": 220e9, "K2": 361e9, "K3": 0.0, "T": 0.75e9}),
    failure=("max_strain", {"eps_max": 1.0}))
PRESETS["Natural rubber (neo-Hooke, indicative)"] = _with(
    default_material("elastomer"), elasticity=("neo_hooke", {"mu": 0.6e6, "K": 1.0e9}))
PRESETS["Natural rubber (neo-Hooke, indicative)"]["rho"] = 1100.0
PRESETS["Elastomer (Mooney-Rivlin, indicative)"] = _with(
    default_material("elastomer"), elasticity=("mooney_rivlin", {"C10": 0.3e6, "C01": 0.05e6, "K": 1.0e9}))
PRESETS["Elastomer (Mooney-Rivlin, indicative)"]["rho"] = 1150.0
_cf = default_material("composite")
_cf["rho"] = 1600.0
PRESETS["Carbon / epoxy UD (indicative)"] = _with(
    _cf, failure=("hashin", {"Xt": 1500e6, "Xc": 1200e6, "Yt": 50e6, "Yc": 250e6, "S12": 70e6, "S23": 50e6, "eps_max": 0.3}))
from .presets_literature import add_presets as _add_lit  # noqa: E402  (literature sets, with their sources)
_add_lit(PRESETS)
for _k, _v in PRESETS.items():
    _v.setdefault("family", "metal")


# --- full flow-stress formula (display for validation) --------------------------------------------
def _fnum(v) -> str:
    """Number formatted for HTML (powers of ten as superscripts)."""
    v = float(v)
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    if -3 <= e <= 4:
        return f"{v:.4g}"
    return f"{v / 10 ** e:.4g}·10<sup>{e}</sup>"


def flow_formula_html(spec: dict) -> str:
    """HTML box: full expression of sigma_y for the chosen models (symbolic then with values), with the scope of
    the rate sensitivity R and temperature factor Theta ("" when there is no plasticity).
    """
    try:
        s = normalize(spec)
    except Exception:                                    # noqa: BLE001
        s = spec
    if s.get("family") == "user":
        return ""
    hd, ph = s["hardening"]["model"], s["hardening"]["params"]
    if hd == "none":
        return ""
    rt, pr = s["rate"]["model"], s["rate"]["params"]
    so, ps = s["softening"]["model"], s["softening"]["params"]
    n = _fnum
    ep, epd = "ε<sub>p</sub>", "ε̇<sub>p</sub>"
    lines, notes = [], []
    if hd in ("za_bcc", "za_fcc"):
        th = (f"e<sup>−C<sub>3</sub>T + C<sub>4</sub>T ln(ε̇<sub>p</sub>/ε̇<sub>0</sub>)</sup>")
        thv = (f"e<sup>−{n(ph['C3'])} T + {n(ph['C4'])} T ln(ε̇<sub>p</sub>/{n(ph['epsdot0'])})</sup>")
        if hd == "za_bcc":
            lines.append(f"σ<sub>y</sub> = C<sub>0</sub> + C<sub>1</sub> {th} + C<sub>5</sub> {ep}<sup>n</sup>")
            lines.append(f"σ<sub>y</sub> = {n(ph['C0'])} + {n(ph['C1'])} {thv} + {n(ph['C5'])} {ep}<sup>{n(ph['n'])}</sup>"
                         " &nbsp; [Pa]")
            notes.append("Rate and temperature act <b>only on the thermally activated term C<sub>1</sub></b>, which "
                         "does <b>not</b> depend on ε<sub>p</sub>; the strain-hardening term C<sub>5</sub> ε<sub>p</sub>"
                         "<sup>n</sup> and C<sub>0</sub> are athermal and rate-independent (BCC).")
        else:
            lines.append(f"σ<sub>y</sub> = C<sub>0</sub> + C<sub>2</sub> {ep}<sup>½</sup> {th}")
            lines.append(f"σ<sub>y</sub> = {n(ph['C0'])} + {n(ph['C2'])} {ep}<sup>½</sup> {thv} &nbsp; [Pa]")
            notes.append("Rate and temperature act <b>only on the strain-hardening term C<sub>2</sub> ε<sub>p</sub>"
                         "<sup>½</sup></b>; C<sub>0</sub> is athermal and rate-independent (FCC).")
        notes.append("T: current absolute temperature (K). The rate-sensitivity and thermal-softening boxes are not "
                     "used with Zerilli-Armstrong (built into the law).")
    else:
        # hardening H: initial term H0 (when separable) + eps_p term
        H0s = H0v = None
        if hd == "perfect":
            Hs, Hv = "σ<sub>y0</sub>", n(ph["sy0"])
        elif hd == "linear":
            H0s, H0v, Es, Ev = "σ<sub>y0</sub>", n(ph["sy0"]), f"H {ep}", f"{n(ph['H'])} {ep}"
        elif hd == "ludwik":
            H0s, H0v, Es, Ev = "A", n(ph["A"]), f"B {ep}<sup>n</sup>", f"{n(ph['B'])} {ep}<sup>{n(ph['n'])}</sup>"
        elif hd == "tabular":
            te, ts = table_arrays(ph["table"])
            b = table_trend_exponent(te, ts)
            H0s, H0v = "σ<sub>1</sub>", n(ts[0])
            Es = f"[σ<sub>tab</sub>({ep}) − σ<sub>1</sub>]"
            Ev = f"[σ<sub>tab</sub>({ep}) − {n(ts[0])}]"
            notes.append(f"σ<sub>tab</sub>: linear interpolation of the {te.size} points (ε<sub>p</sub> from "
                         f"{n(te[0])} to {n(te[-1])}); σ<sub>1</sub> below the first point; beyond the last point "
                         f"power-law trend σ<sub>n</sub> ({ep}/ε<sub>n</sub>)<sup>b</sup>, b = {b:.4g} "
                         "(log-log least squares on the points with ε<sub>p</sub> &gt; 0).")
        elif hd == "voce":
            H0s, H0v = "σ<sub>y0</sub>", n(ph["sy0"])
            Es, Ev = f"Q (1 − e<sup>−b {ep}</sup>)", f"{n(ph['Q'])} (1 − e<sup>−{n(ph['b'])} {ep}</sup>)"
        elif hd == "gsell_jonas":
            Hs = f"K (1 − e<sup>−w {ep}</sup>) e<sup>h {ep}<sup>2</sup></sup>"
            Hv = f"{n(ph['K'])} (1 − e<sup>−{n(ph['w'])} {ep}</sup>) e<sup>{n(ph['h'])} {ep}<sup>2</sup></sup>"
        elif hd == "drucker_prager":
            Hs = f"min(max(d<sub>0</sub> + H {ep} + p tan β, 0), q<sub>max</sub>)"
            Hv = (f"min(max({n(ph['d0'])} + {n(ph['H'])} {ep} + p tan {n(ph['beta'])}°, 0), "
                  + (n(ph["qmax"]) if ph["qmax"] > 0 else "∞") + ")")
        else:
            Hs = {"jh2": "σ<sub>HEL</sub> [σ<sub>i</sub>*(p) − D (σ<sub>i</sub>*(p) − σ<sub>f</sub>*(p))]",
                  "jh1": "S(p, D)  (intact / failed piecewise-linear curves)",
                  "jhb": "σ(p, D)  (intact / failed JHB curves)"}[hd]
            Hv = None
        # R and Theta
        Rs = {"none": None, "johnson_cook": f"[1 + C ln({epd}/ε̇<sub>0</sub>)]",
              "cowper_symonds": f"[1 + ({epd}/D)<sup>1/p</sup>]",
              "power_law": f"({epd}/ε̇<sub>0</sub>)<sup>m</sup>",
              "jc_power": f"[1 + C ln({epd}/ε̇<sub>0</sub>) + q ({epd}/ε̇<sub>0</sub>)<sup>p</sup>]"}[rt]
        Rv = {"none": None,
              "johnson_cook": lambda: f"[1 + {n(pr['C'])} ln({epd}/{n(pr['epsdot0'])})]",
              "cowper_symonds": lambda: f"[1 + ({epd}/{n(pr['D'])})<sup>1/{n(pr['p'])}</sup>]",
              "power_law": lambda: f"({epd}/{n(pr['epsdot0'])})<sup>{n(pr['m'])}</sup>",
              "jc_power": lambda: (f"[1 + {n(pr['C'])} ln({epd}/{n(pr['epsdot0'])}) + "
                                   f"{n(pr['q'])} ({epd}/{n(pr['epsdot0'])})<sup>{n(pr['p'])}</sup>]")}[rt]
        Rv = Rv() if Rv else None
        Ts = {"none": None, "johnson_cook": "[1 − T*<sup>m</sup>]", "johnson_cook_mod": "(1 − T*)<sup>m</sup>",
              "modulus": "[1 − T/T<sub>m</sub> exp(θ* (1 − T<sub>m</sub>/T))]",
              "power_law": "(T/T<sub>ref</sub>)<sup>−m</sup>"}[so]
        Tv = {"none": None,
              "johnson_cook": lambda: (f"[1 − ((T − {n(ps['Tref'])})/({n(ps['Tmelt'])} − {n(ps['Tref'])}))"
                                       f"<sup>{n(ps['m'])}</sup>]"),
              "johnson_cook_mod": lambda: (f"[1 − (T − {n(ps['Tref'])})/({n(ps['Tmelt'])} − {n(ps['Tref'])})]"
                                           f"<sup>{n(ps['m'])}</sup>"),
              "modulus": lambda: (f"[1 − T/{n(ps['Tm'])} exp({n(ps['theta'])} (1 − {n(ps['Tm'])}/T))]"),
              "power_law": lambda: f"(T/{n(ps['Tref'])})<sup>−{n(ps['m'])}</sup>"}[so]
        Tv = Tv() if Tv else None

        def fac(r, t):
            """Product of the non-empty factors r and t (" . r . t")."""
            return "".join(f" · {x}" for x in (r, t) if x)

        rsc = int(ph.get("R_on_ep", 0)) if hd in SCOPED else 0
        tsc = int(ph.get("T_on_ep", 0)) if hd in SCOPED else 0
        if H0s is not None:
            # factors on the initial term (sc != 1) and on the eps_p term (sc != 2)
            f0s = fac(Rs if rsc != 1 else None, Ts if tsc != 1 else None)
            f0v = fac(Rv if rsc != 1 else None, Tv if tsc != 1 else None)
            fes = fac(Rs if rsc != 2 else None, Ts if tsc != 2 else None)
            fev = fac(Rv if rsc != 2 else None, Tv if tsc != 2 else None)
            if f0s == fes:
                lines.append(f"σ<sub>y</sub> = [{H0s} + {Es}]{fes}")
                lines.append(f"σ<sub>y</sub> = [{H0v} + {Ev}]{fev} &nbsp; [Pa]")
            else:
                lines.append(f"σ<sub>y</sub> = {H0s}{f0s} + {Es}{fes}")
                lines.append(f"σ<sub>y</sub> = {H0v}{f0v} + {Ev}{fev} &nbsp; [Pa]")
        else:
            lines.append(f"σ<sub>y</sub> = {Hs}{fac(Rs, Ts)}")
            if Hv:
                lines.append(f"σ<sub>y</sub> = {Hv}{fac(Rv, Tv)} &nbsp; [Pa]")
            elif Rv or Tv:
                lines.append(f"σ<sub>y</sub> = H(p, D){fac(Rv, Tv)} &nbsp; [Pa]")

        def scope(name, sc, model):
            """Note explaining on which term of the hardening the factor name acts (None if the factor is unused)."""
            if model == "none":
                return None
            if hd in ("perfect", "gsell_jonas"):
                why = ("H has no ε<sub>p</sub>-independent term" if hd == "gsell_jonas"
                       else "H = σ<sub>y0</sub> is a single constant term")
                return f"{name} multiplies the <b>whole hardening H</b> ({why})."
            if hd in ("jh2", "jh1", "jhb", "drucker_prager"):
                return f"{name} multiplies the <b>whole strength H(p, D)</b> (pressure-dependent, not split)."
            if sc == 1:
                return (f"{name} multiplies <b>only the ε<sub>p</sub>-dependent term</b> {Es} (internal / effective "
                        f"stress); the initial yield {H0s} is not affected.")
            if sc == 2:
                return (f"{name} multiplies <b>only the initial yield term</b> {H0s}; the ε<sub>p</sub>-dependent "
                        f"term {Es} is not affected.")
            return (f"{name} multiplies <b>both terms (whole hardening H)</b>: initial yield {H0s} and "
                    f"ε<sub>p</sub> term {Es} (Johnson-Cook convention).")
        for x in (scope("Rate factor R", rsc, rt), scope("Thermal factor Θ", tsc, so)):
            if x:
                notes.append(x)
        if rt in ("johnson_cook", "power_law"):
            notes.append("R = 1 for ε̇<sub>p</sub> ≤ ε̇<sub>0</sub> (no strengthening below the reference rate).")
        if rt == "jc_power":
            notes.append("Logarithmic term only for ε̇<sub>p</sub> &gt; ε̇<sub>0</sub> (Johnson-Cook convention); "
                         "the power term q (ε̇<sub>p</sub>/ε̇<sub>0</sub>)<sup>p</sup> acts at all rates: R → 1 "
                         "quasi-statically, R = 1 + q at ε̇<sub>p</sub> = ε̇<sub>0</sub> (q and p describe the "
                         "high-rate upturn).")
        if so in ("johnson_cook", "johnson_cook_mod"):
            notes.append("T* = (T − T<sub>ref</sub>)/(T<sub>melt</sub> − T<sub>ref</sub>) clipped to [0, 1].")
        elif so == "power_law" and ps["Tmelt"] > 0:
            notes.append("Θ = 0 for T ≥ T<sub>melt</sub>.")
        elif so == "modulus":
            notes.append("Θ = E(T)/E<sub>0</sub>: 1 for T ≤ 0, 0 for T ≥ T<sub>m</sub>, clipped to ≥ 0.")
        if hd in SCOPED and (rt != "none" or so != "none"):
            notes.append("Scope chosen in the hardening box: “Rate factor R applied to” / “Thermal factor Θ applied to”.")
    if s["elasticity"]["model"] in ANISO and s["elasticity"]["params"].get("Tm_E", 0.0) > 0:
        pe = s["elasticity"]["params"]
        which = {"isotropic": "G and K scale with E, ν constant",
                 "orthotropic": "E1, E2, E3, G12, G13, G23 scaled by the same factor, ν<sub>ij</sub> constant",
                 "transverse_isotropic": "E_L, E_T, G_LT (and G_TT) scaled by the same factor, ν constant"}
        notes.append(f"Elasticity: E(T) = E<sub>0</sub> {{1 − T/T<sub>m</sub> exp[θ* (1 − T<sub>m</sub>/T)]}} "
                     f"(T<sub>m</sub> = {pe['Tm_E']:g} K, θ* = {pe['theta_E']:g}); "
                     f"{which[s['elasticity']['model']]}.")
    if s["elasticity"]["model"] == "richeton":
        notes.append("Elasticity (Richeton et al. 2005): E = (E<sub>1</sub> − E<sub>2</sub>) e<sup>−(T/T<sub>β</sub>)"
                     "<sup>m1</sup></sup> + (E<sub>2</sub> − E<sub>3</sub>) e<sup>−(T/T<sub>g</sub>)<sup>m2</sup></sup> "
                     "+ E<sub>3</sub> e<sup>−(T/T<sub>f</sub>)<sup>m3</sup></sup>, E<sub>i</sub> = E<sub>i</sub><sup>ref"
                     "</sup> (1 + s log ε̇/ε̇<sub>ref</sub>), 1/T<sub>β</sub> = 1/T<sub>β</sub><sup>ref</sup> + R/ΔH"
                     "<sub>β</sub> ln(ε̇<sub>ref</sub>/ε̇), T<sub>g</sub> = T<sub>g</sub><sup>ref</sup> − c<sub>2</sub> x "
                     "/ (c<sub>1</sub> + x), x = log(ε̇<sub>ref</sub>/ε̇), T<sub>f</sub> = T<sub>f</sub><sup>ref</sup> "
                     "(1 + 0.01 log ε̇/ε̇<sub>ref</sub>); ε̇ = largest principal strain rate of the step, ν constant, "
                     "stress increments with the current modulus.")
    if s["heating"]["model"] == "adiabatic":
        notes.append("T includes the adiabatic heating ΔT = χ σ<sub>y</sub> Δε<sub>p</sub> / (ρ C<sub>p</sub>).")
    if s.get("damage", {}).get("model", "none") != "none":
        notes.append("After damage initiation the stress is degraded: σ = (1 − D) σ<sub>eff</sub> (σ<sub>y</sub> applies to σ<sub>eff</sub>).")
    body = "".join(f"<p style='margin:2px 0; font-family:serif; font-size:14px'>{x}</p>" for x in lines)
    body += "".join(f"<p style='margin:2px 0; font-size:11px'>• {x}</p>" for x in notes)
    return ("<table border='1' cellspacing='0' cellpadding='6' width='100%' style='border-color:#4a7bd0; "
            "border-style:solid; margin:4px 0'><tr><td><p style='margin:0 0 4px 0'><b>Flow stress — full "
            "expression (please check)</b></p>" + body + "</td></tr></table>")
