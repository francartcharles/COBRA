"""Material presets from the literature (added to materials.PRESETS).

Each preset carries its "source" (publication of the parameters) and a "description" stating which values come
from that publication and which were completed from other sources (elastic constants, specific heat, equation of
state of the same or of a close material). Status of each set:
  - [checked]: values read in the publication (or in a document reproducing its table) when the library was built;
  - [to check]: classic set recalled from the publication, to be compared with the original before a serious study.
Units: SI (Pa, kg/m3, K, J/(kg K)).
"""
from __future__ import annotations

import math

MPa, GPa = 1e6, 1e9

# Mie-Grueneisen parameters (C0 m/s, S1, gamma0, a) used to complete the metal sets
EOS = {
    "copper": (3940.0, 1.489, 2.02, 0.47, "Steinberg 1996 (UCRL-MA-106439), copper"),
    "brass": (3726.0, 1.434, 2.04, 0.0, "Steinberg 1996, cartridge brass"),
    "nickel": (4602.0, 1.437, 1.93, 0.0, "Steinberg 1996, nickel"),
    "iron": (3935.0, 1.578, 1.69, 0.0, "Banerjee (MTS model of 4340, arXiv cond-mat/0510330): iron, Brown et al.; "
             "gamma0 after Gust"),
    "al2024": (5328.0, 1.338, 2.00, 0.48, "Steinberg 1996, aluminium 2024"),
    "al6061": (5350.0, 1.34, 1.97, 0.48, "Steinberg 1996, aluminium 6061"),
    "al7075": (5200.0, 1.36, 2.20, 0.0, "LASL Shock Hugoniot Data (Marsh 1980), aluminium 7075"),
    "ti64": (5130.0, 1.028, 1.23, 0.17, "Steinberg 1996, Ti-6Al-4V"),
    "tungsten": (4029.0, 1.237, 1.54, 0.0, "Steinberg 1996, tungsten"),
    "uranium": (2487.0, 2.20, 2.03, 0.0, "Steinberg 1996, uranium"),
    "az31b": (4520.0, 1.242, 1.54, 0.0, "Feng J. et al., Int. J. Multiphysics 11 (2017), via arXiv:2207.11314"),
}

JC1983 = "Johnson G.R., Cook W.H., A constitutive model and data for metals subjected to large strains, high " \
         "strain rates and high temperatures, 7th Int. Symp. Ballistics, The Hague, 1983, Table 1"
JC1985 = "Johnson G.R., Cook W.H., Fracture characteristics of three metals subjected to various strains, strain " \
         "rates, temperatures and pressures, Eng. Fract. Mech. 21 (1985) 31-48"


def _metal(M, name, E, nu, rho, A, B, n, C, m, Tm, Cp, eps0=1.0, Tref=293.0, dmg=None, eos=None, source="",
           note="", status="checked", eps_max=2.0, chi=0.9):
    """Johnson-Cook metal (Ludwik + JC rate + JC softening + adiabatic heating), optional JC failure and EOS."""
    mat = M.JohnsonCook(E, nu, rho, A, B, n, C, eps0, m, Tref, Tm, Cp, chi, damage=dmg, eps_max=eps_max)
    desc = [f"[{status}] {note}".strip()]
    if eos:
        c0, s1, g0, a, src = EOS[eos]
        mat["eos"] = {"model": "gruneisen", "params": {"C0": c0, "S1": s1, "S2": 0.0, "S3": 0.0, "gamma0": g0,
                                                       "a": a, "T": 0.0}}
        desc.append(f"EOS: {src}.")
    mat["family"] = "metal"
    mat["source"] = source
    mat["description"] = " ".join(d for d in desc if d)
    return name, mat


def metals(M):
    """About thirty metal sets (Johnson-Cook strength, JC failure when published, Mie-Grueneisen EOS)."""
    el = "E, nu, Cp: handbook values."
    out = [
        # --- Johnson & Cook 1983 (12 materials) + 1985 failure ------------------------------------------------
        _metal(M, "OFHC copper — JC strength + JC failure + EOS (JC 1983/1985)", 124 * GPa, 0.34, 8960, 90 * MPa,
               292 * MPa, 0.31, 0.025, 1.09, 1356, 383, Tref=298, dmg=(0.54, 4.89, -3.03, 0.014, 1.12), eos="copper",
               source=JC1983 + "; failure: " + JC1985, note=el + " Strength checked on the 1983 table; failure set recalled from the 1985 paper (to check).", eps_max=3.0),
        _metal(M, "Cartridge brass — JC + EOS (JC 1983)", 115 * GPa, 0.31, 8520, 112 * MPa, 505 * MPa, 0.42,
               0.009, 1.68, 1189, 385, Tref=298, eos="brass", source=JC1983, note=el),
        _metal(M, "Nickel 200 — JC + EOS (JC 1983)", 204 * GPa, 0.31, 8900, 163 * MPa, 648 * MPa, 0.33, 0.006,
               1.44, 1726, 446, Tref=298, eos="nickel", source=JC1983, note=el),
        _metal(M, "Armco iron — JC strength + JC failure + EOS (JC 1983/1985)", 211 * GPa, 0.29, 7890, 175 * MPa,
               380 * MPa, 0.32, 0.060, 0.55, 1811, 452, Tref=298, dmg=(-2.20, 5.43, -0.47, 0.016, 0.63),
               eos="iron", source=JC1983 + "; failure: " + JC1985,
               note=el + " n = 0.32 (value usually quoted; the OCR copy of the 1983 table reads 0.52, to check); failure recalled from the 1985 paper (to check).", eps_max=3.0),
        _metal(M, "Carpenter electrical iron — JC + EOS (JC 1983)", 211 * GPa, 0.29, 7890, 290 * MPa, 339 * MPa,
               0.40, 0.055, 0.55, 1811, 452, Tref=298, eos="iron", source=JC1983, note=el),
        _metal(M, "1006 steel — JC + EOS (JC 1983)", 207 * GPa, 0.29, 7890, 350 * MPa, 275 * MPa, 0.36, 0.022,
               1.00, 1811, 452, Tref=298, eos="iron", source=JC1983, note=el),
        _metal(M, "2024-T351 aluminium — JC + EOS (JC 1983)", 73 * GPa, 0.33, 2770, 265 * MPa, 426 * MPa, 0.34,
               0.015, 1.00, 775, 875, Tref=298, eos="al2024", source=JC1983, note=el),
        _metal(M, "7039 aluminium — JC + EOS (JC 1983)", 70 * GPa, 0.33, 2770, 337 * MPa, 343 * MPa, 0.41, 0.010,
               1.00, 877, 875, Tref=298, eos="al7075", source=JC1983, note=el + " EOS of the close alloy 7075."),
        _metal(M, "4340 steel — JC strength + JC failure + EOS (JC 1983/1985)", 200 * GPa, 0.29, 7830, 792 * MPa,
               510 * MPa, 0.26, 0.014, 1.03, 1793, 477, Tref=298, dmg=(-0.80, 2.10, -0.5, 0.002, 0.61), eos="iron",
               source=JC1983 + "; failure: " + JC1985, note=el + " Strength checked on the 1983 table; failure set recalled from the 1985 paper (to check)."),
        _metal(M, "S-7 tool steel — JC + EOS (JC 1983)", 207 * GPa, 0.29, 7750, 1539 * MPa, 477 * MPa, 0.18,
               0.012, 1.00, 1763, 477, Tref=298, eos="iron", source=JC1983, note=el),
        _metal(M, "Tungsten heavy alloy W-Ni-Fe — JC + EOS (JC 1983)", 345 * GPa, 0.28, 17000, 1506 * MPa,
               177 * MPa, 0.12, 0.016, 1.00, 1723, 134, Tref=298, eos="tungsten", source=JC1983,
               note=el + " EOS of pure tungsten (close material)."),
        _metal(M, "DU-0.75Ti depleted uranium — JC + EOS (JC 1983)", 172 * GPa, 0.21, 18600, 1079 * MPa,
               1120 * MPa, 0.25, 0.007, 1.00, 1473, 117, Tref=298, eos="uranium", source=JC1983,
               note=el + " Density 18600 kg/m3 (the OCR copy of the table is partly illegible); EOS of uranium."),
        # --- Lesuer (LLNL) Ti-6Al-4V and 2024-T3: strength + failure in the same report -----------------------
        _metal(M, "Ti-6Al-4V (TA6V) — JC strength + failure + EOS (Lesuer 1999)", 114 * GPa, 0.34, 4428,
               1098 * MPa, 1092 * MPa, 0.93, 0.014, 1.1, 1878, 580, dmg=(-0.09, 0.25, -0.50, 0.014, 3.87),
               eos="ti64", source="Lesuer D.R., Experimental investigations of material models for Ti-6Al-4V "
               "titanium and 2024-T3 aluminum, LLNL UCRL-ID-134691 / DOT/FAA/AR-00/25 (1999/2000), Tables 7-8",
               note="E, nu: handbook values; density, Cp, Tm (1605 °C) from the report."),
        _metal(M, "2024-T3 aluminium — JC strength + failure + EOS (Lesuer 1999)", 73 * GPa, 0.33, 2770,
               369 * MPa, 684 * MPa, 0.73, 0.0083, 1.7, 775, 875, dmg=(0.13, 0.13, -1.5, 0.011, 0.0), eos="al2024",
               source="Lesuer D.R., LLNL UCRL-ID-134691 / DOT/FAA/AR-00/25 (1999/2000), Tables 7-8",
               note="E, nu: handbook values; density, Cp, Tm (502 °C) from the report."),
        _metal(M, "Ti-6Al-4V (TA6V) — JC set of Meyer & Kleponis + Lesuer failure + EOS", 114 * GPa, 0.34, 4430,
               862 * MPa, 331 * MPa, 0.34, 0.012, 0.8, 1878, 580, dmg=(-0.09, 0.25, -0.50, 0.014, 3.87), eos="ti64",
               source="Meyer H.W., Kleponis D.S., Modeling the high strain rate behavior of titanium undergoing "
               "ballistic impact and penetration, Int. J. Impact Eng. 26 (2001) 509 (strength); failure of Lesuer; "
               "set reproduced in J. Dyn. Behav. Mater. 2 (2016) doi:10.1007/s40870-016-0059-1, Table 5",
               note="Lower-strength alternative to the Lesuer set (ballistic calibration)."),
        # --- Aluminium alloys ------------------------------------------------------------------------------------
        _metal(M, "7075-T6 aluminium — JC strength + failure + EOS (Brar et al. 2009)", 71.7 * GPa, 0.33, 2810,
               546 * MPa, 674 * MPa, 0.72, 0.059, 1.56, 908, 960, dmg=(-0.068, 0.451, -0.952, 0.036, 0.697),
               eos="al7075", source="Brar N.S., Joshi V.S., Harris B.W., Constitutive model constants for "
               "Al7075-T651 and Al7075-T6, AIP Conf. Proc. 1195 (2009) 945 (APS Shock 2009)",
               note="E, nu, rho, Cp, Tm: handbook values. Failure: D1 = -0.068, D2 = 0.451, D3 = -0.952 (order "
                    "of the paper, the conference abstract lists them shuffled)."),
        _metal(M, "7075-T651 aluminium — JC strength + failure + EOS (Brar et al. 2009)", 71.7 * GPa, 0.33, 2810,
               527 * MPa, 676 * MPa, 0.71, 0.017, 1.61, 908, 960, dmg=(0.110, 0.573, -3.4446, 0.016, 1.099),
               eos="al7075", source="Brar N.S., Joshi V.S., Harris B.W., AIP Conf. Proc. 1195 (2009) 945",
               note="E, nu, rho, Cp, Tm: handbook values."),
        _metal(M, "6061-T6 aluminium — JC + EOS (JC 1983 strength)", 69 * GPa, 0.33, 2700, 324 * MPa, 114 * MPa,
               0.42, 0.002, 1.34, 925, 885, Tref=298, eos="al6061",
               source="Johnson & Cook 1983 data as used in the literature for 6061-T6 (to compare with the original)",
               note=el, status="to check"),
        _metal(M, "5083-H116 aluminium — JC strength (Clausen et al. 2004)", 70 * GPa, 0.30, 2660, 167 * MPa,
               596 * MPa, 0.551, 0.001, 0.859, 893, 910, eps0=5e-4, eos="al6061",
               source="Clausen A.H., Børvik T., Hopperstad O.S., Benallal A., Flow and fracture characteristics of "
               "aluminium alloy AA5083-H116 as function of strain rate, temperature and triaxiality, Mater. Sci. "
               "Eng. A 364 (2004) 260",
               note="Failure in the paper: Cockcroft-Latham (not available in Cobra). EOS of the close alloy 6061.",
               status="to check"),
        # --- Steels -------------------------------------------------------------------------------------------
        _metal(M, "Weldox 460 E steel — JC strength + failure + EOS (Børvik et al. 2001)", 200 * GPa, 0.33, 7850,
               490 * MPa, 807 * MPa, 0.73, 0.0114, 0.94, 1800, 452, eps0=5e-4,
               dmg=(0.0705, 1.732, -0.54, -0.015, 0.0), eos="iron",
               source="Børvik T., Hopperstad O.S., Berstad T., Langseth M., A computational model of viscoplasticity "
               "and ductile damage for impact and penetration, Eur. J. Mech. A/Solids 20 (2001) 685",
               note="Modified JC rate law (1 + rate/rate0)^C in the paper: here 1 + C ln (close for C small). "
                    "Strength confirmed in Mech. Mater. 2009 (UC3M e-archivo 10016/11948, Table 7, C rounded 0.012); "
                    "damage constants confirmed in arXiv:2105.10035 (Sect. 2.3.5)."),
        _metal(M, "DH-36 steel — JC strength (Nemat-Nasser & Guo 2003)", 205 * GPa, 0.29, 7800, 1020 * MPa,
               1530 * MPa, 0.4, 0.015, 0.32, 1773, 470, eps0=0.1, Tref=50.0, eos="iron",
               source="Nemat-Nasser S., Guo W.G., Thermomechanical response of DH-36 structural steel over a wide "
                      "range of strain rates and temperatures, Mech. Mater. 35 (2003) 1023; constants as reproduced in "
                      "Mech. Mater. 2009 (UC3M e-archivo 10016/11948, Table 6)",
               note="Tref = 50 K and rate0 = 0.1 /s as given (fit over 77-800 K); Tm = 1773 K (not legible in the "
                    "copy, usual value); E, nu: usual values; rho, Cp: generic ferritic steel values of the paper."),
        _metal(M, "AZ31B magnesium — JC strength + failure + EOS", 45 * GPa, 0.35, 1770, 225.171 * MPa,
               168.346 * MPa, 0.242, 0.013, 1.55, 905, 1750, eps0=1e-3, Tref=298.0,
               dmg=(-0.35, 0.6025, -0.4537, 0.4738, 7.2), chi=0.6, eos="az31b",
               source="Strength: Hasenpouth D., Tensile high strain rate behavior of AZ31B magnesium alloy sheet, MSc "
                      "thesis, Univ. Waterloo (2010); failure: Feng F. et al., Mater. Sci. Eng. A 594 (2014) 334; EOS: "
                      "Feng J. et al., Int. J. Multiphysics 11 (2017); compiled in arXiv:2207.11314, Tables 1-2",
               note="Taylor-Quinney 0.6 of the compilation."),
        _metal(M, "1045 steel — JC strength + failure + EOS", 205 * GPa, 0.29, 7850, 553 * MPa, 600 * MPa, 0.234,
               0.0134, 1.0, 1733, 486, dmg=(0.06, 3.31, -1.96, 0.0018, 0.58), eos="iron",
               source="Strength: Jaspers S.P.F.C., Dautzenberg J.H., Material behaviour in conditions similar to "
               "metal cutting, J. Mater. Process. Technol. 122 (2002) 322; failure: set reproduced in J. Dyn. Behav. "
               "Mater. 2 (2016) doi:10.1007/s40870-016-0059-1, Table 5",
               note="D3 taken negative (the table prints 1.96 without sign).", status="to check"),
        _metal(M, "4130 steel (heat treated) — JC strength + failure + EOS (JDBM 2016)", 205 * GPa, 0.29, 7850,
               673 * MPa, 190 * MPa, 0.1538, 0.017, 1.07, 1705, 523, eps0=0.5,
               dmg=(-0.1895, 0.7324, -0.6633, 0.0291, 0.7162), eos="iron",
               source="Johnson-Cook parameters for heat-treated 4130 steel, J. Dyn. Behav. Mater. 2 (2016) "
               "doi:10.1007/s40870-016-0059-1, Tables 4-5",
               note="Paper: E = 160 GPa (kept here at 205 GPa, usual value); D3 printed positive, taken negative "
                    "(sign convention of D3 sigma*); reference rate 0.5 /s."),
        _metal(M, "FV535 martensitic stainless steel — JC strength + failure", 210 * GPa, 0.28, 7850, 1035 * MPa,
               190 * MPa, 0.3, 0.006, 4.5, 1143, 460, eps0=5e-4, dmg=(0.1133, 2.11, -1.65, 0.0125, 0.9768),
               eos="iron", source="Johnson-Cook fracture calibration of FV535 (9-12 % Cr martensitic stainless steel "
               "of jet-engine casings), article available at core.ac.uk/download/148663961.pdf, Table 2 (strength "
               "constants from Gálvez et al., fracture constants from the article)",
               note="Tm = 870 °C as given (effective softening temperature of the fit)."),
        _metal(M, "50SiB8 free-cutting steel — JC strength", 214 * GPa, 0.335, 7850, 430.9 * MPa, 908.7 * MPa,
               0.3854, 0.00447, 0.7361, 2006, 466, eps0=1e-3, eos="iron",
               source="Identification of Johnson-Cook parameters of 50SiB8 steel, arXiv:2007.14087, Tables 9 and 11",
               note="Tm = 2006 K as given in the paper."),
        # --- Nickel base, copper alloys -------------------------------------------------------------------------
        _metal(M, "Inconel 718 — JC strength + failure + EOS (Metals 2019)", 217 * GPa, 0.30, 8200, 790 * MPa,
               610 * MPa, 0.23, 0.011, 3.28, 1573, 435, eps0=0.01, dmg=(0.035, 0.65, -1.45, 0.04, 0.89),
               eos="nickel", source="Experimental and numerical analysis of conical projectile impact on Inconel 718 "
               "plates, Metals 9 (2019) 638, Tables 2-3 (strength from Díaz-Álvarez et al., Int. J. Mech. Sci. 2014)",
               note="Cp: handbook value; EOS of nickel (close material)."),
        _metal(M, "Aluminium bronze QAl9-4 — JC strength", 112 * GPa, 0.33, 7500, 430 * MPa, 904 * MPa, 0.66,
               0.016, 2.4, 1313, 435, eps0=1e-3, eos="copper",
               source="Li Z., Guo W., Zhou L., Experimental study and analysis of the dynamic mechanical properties "
               "of aluminium bronze, Strojniški vestnik 61 (2015) 680, doi:10.5545/sv-jme.2015.2698",
               note="Elastic constants, density, Cp, Tm: handbook values (CuAl9Fe4); EOS of copper (close)."),
    ]
    # Zerilli-Armstrong (rate and temperature inside the law)
    za = [("Armco iron — Zerilli-Armstrong BCC + EOS (ZA 1987)", "za_bcc",
           {"C0": 0.0, "C1": 1033 * MPa, "C3": 6.98e-3, "C4": 4.15e-4, "C5": 266 * MPa, "n": 0.289, "epsdot0": 1.0},
           211 * GPa, 0.29, 7890, 452, "iron"),
          ("OFHC copper — Zerilli-Armstrong FCC + EOS (ZA 1987)", "za_fcc",
           {"C0": 65 * MPa, "C2": 890 * MPa, "C3": 2.8e-3, "C4": 1.15e-4, "epsdot0": 1.0},
           124 * GPa, 0.34, 8960, 383, "copper")]
    for name, model, prm, E, nu, rho, cp, eos in za:
        m = M.Elastic(E, nu, rho)
        m["hardening"] = {"model": model, "params": prm}
        m["heating"] = {"model": "adiabatic", "params": {"Cp": float(cp), "chi": 0.9}}
        c0, s1, g0, a, src = EOS[eos]
        m["eos"] = {"model": "gruneisen", "params": {"C0": c0, "S1": s1, "S2": 0.0, "S3": 0.0, "gamma0": g0,
                                                     "a": a, "T": 0.0}}
        m["family"] = "metal"
        m["source"] = ("Zerilli F.J., Armstrong R.W., Dislocation-mechanics-based constitutive relations for "
                       "material dynamics calculations, J. Appl. Phys. 61 (1987) 1816")
        m["description"] = f"[to check] E, nu, Cp: handbook values. EOS: {src}."
        out.append((name, m))
    return out


def _phel(K1, K2, K3, G, hel):
    """Pressure at the HEL (uniaxial strain): HEL = P(mu) + 4/3 G mu / (1 + mu), P = K1 mu + K2 mu^2 + K3 mu^3."""
    lo, hi = 0.0, 0.5
    for _ in range(200):
        mu = 0.5 * (lo + hi)
        f = K1 * mu + K2 * mu ** 2 + K3 * mu ** 3 + 4.0 / 3.0 * G * mu / (1 + mu) - hel
        lo, hi = (mu, hi) if f < 0 else (lo, mu)
    return K1 * mu + K2 * mu ** 2 + K3 * mu ** 3


def ceramics(M):
    """Johnson-Holmquist ceramics (JH-2: strength, damage and polynomial EOS in the same publication)."""
    out = []
    data = [
        ("Alumina AD995 (Al2O3) — JH-2 (Cronin et al. 2003)", 3890, 152, 0.88, 0.28, 0.007, 0.6, 0.64, 0.262,
         1.0, 6.57, 0.01, 0.7, (231, -160, 2774),
         "Cronin D.S., Bui K., Kaufmann C., McIntosh G., Berstad T., Implementation and validation of the "
         "Johnson-Holmquist ceramic material model in LS-Dyna, 4th European LS-DYNA Users Conference (2003)"),
        ("Boron carbide B4C — JH-2 (Johnson & Holmquist 1999)", 2510, 197, 0.927, 0.7, 0.005, 0.85, 0.67, 0.26,
         0.2, 19.0, 0.001, 0.5, (233, -593, 2800),
         "Johnson G.R., Holmquist T.J., Response of boron carbide subjected to large strains, high strain rates and "
         "high pressures, J. Appl. Phys. 85 (1999) 8060"),
        ("Float glass — JH-2 (Holmquist et al. 1995)", 2530, 30.4, 0.93, 0.088, 0.003, 0.35, 0.77, 0.15, 0.5,
         5.95, 0.053, 0.85, (45.4, -138, 290),
         "Holmquist T.J., Johnson G.R., Lopatin C.M., Grady D.E., Hertel E.S., High strain rate properties and "
         "constitutive modeling of glass, 15th Int. Symp. Ballistics, Jerusalem (1995)"),
        ("Aluminium nitride AlN — JH-2 (Holmquist et al. 2001)", 3226, 127, 0.85, 0.31, 0.013, 0.21, 0.29, 0.32,
         1.0, 9.0, 0.02, 1.85, (201, 260, 0),
         "Holmquist T.J., Templeton D.W., Bishnoi K.D., Constitutive modeling of aluminum nitride for large "
         "strain, high-strain rate, and high-pressure applications, Int. J. Impact Eng. 25 (2001) 211"),
    ]
    for (name, rho, G, A, B, C, Mexp, N, T, sfmax, hel, D1, D2, K, src) in data:
        K1, K2, K3 = (k * GPa for k in K)
        Gp = G * GPa
        p_hel = _phel(K1, K2, K3, Gp, hel * GPa)
        E = 9 * K1 * Gp / (3 * K1 + Gp)
        nu = (3 * K1 - 2 * Gp) / (2 * (3 * K1 + Gp))
        m = M.Elastic(E, nu, rho, family="ceramic")
        m["hardening"] = {"model": "jh2", "params": {"A": A, "B": B, "N": N, "M": Mexp,
                                                     "sHEL": 1.5 * (hel * GPa - p_hel), "pHEL": p_hel,
                                                     "T": T * GPa, "SFMAX": sfmax, "D1": D1, "D2": D2}}
        m["rate"] = {"model": "johnson_cook", "params": {"C": C, "epsdot0": 1.0}}
        m["eos"] = {"model": "polynomial", "params": {"K1": K1, "K2": K2, "K3": K3, "T": T * GPa}}
        m["failure"] = {"model": "max_strain", "params": {"eps_max": 1.0}}
        m["family"] = "ceramic"
        m["source"] = src
        m["description"] = (f"[to check] JH-2 strength, damage and EOS of the publication; E, nu from G and K1; "
                            f"P_HEL = {p_hel / GPa:.3f} GPa and sigma_HEL = 1.5 (HEL - P_HEL) computed from "
                            f"HEL = {hel:g} GPa with the EOS; bulking beta = 1 of the paper not modelled.")
        out.append((name, m))
    # JH-1 SiC (defaults of the jh1 model)
    m = M.Elastic(9 * 220e9 * 193e9 / (3 * 220e9 + 193e9), (3 * 220e9 - 2 * 193e9) / (2 * (3 * 220e9 + 193e9)),
                  3215, family="ceramic")
    m["hardening"] = {"model": "jh1", "params": {"S1": 7.0e9, "P1": 2.5e9, "S2": 11.0e9, "P2": 10.0e9,
                                                 "T": 0.75e9, "alpha": 0.4, "SFMAX": 4.0e9, "EPFMIN": 0.0,
                                                 "EPFMAX": 0.8, "DP1": 5.0e9}}
    m["rate"] = {"model": "johnson_cook", "params": {"C": 0.009, "epsdot0": 1.0}}
    m["eos"] = {"model": "polynomial", "params": {"K1": 220e9, "K2": 361e9, "K3": 0.0, "T": 0.75e9}}
    m["failure"] = {"model": "max_strain", "params": {"eps_max": 1.0}}
    m["family"] = "ceramic"
    m["source"] = ("Holmquist T.J., Johnson G.R., Response of silicon carbide to high velocity impact, J. Appl. "
                   "Phys. 91 (2002) 5858 (JH-1 set)")
    m["description"] = "[to check] JH-1 strength (piecewise linear), sudden failure; polynomial EOS of the paper."
    out.append(("Silicon carbide SiC — JH-1 (Holmquist & Johnson 2002)", m))
    return out


def composites(M):
    """Unidirectional plies: transversely isotropic elasticity + Hashin 3D strengths."""
    WWFE = "Soden P.D., Hinton M.J., Kaddour A.S., Lamina properties, lay-up configurations and loading " \
           "conditions for a range of fibre-reinforced composite laminates, Compos. Sci. Technol. 58 (1998) 1011"
    DI = "Daniel I.M., Ishai O., Engineering Mechanics of Composite Materials, Oxford Univ. Press (2006), Table A.4"
    data = [
        ("Carbon/epoxy T300/BSL914C UD — Hashin (WWFE)", 1550, 138, 11, 0.28, 0.40, 5.5, 1500, 900, 27, 200, 80,
         WWFE, "to check"),
        ("Carbon/epoxy AS4/3501-6 UD — Hashin (WWFE)", 1580, 126, 11, 0.28, 0.40, 6.6, 1950, 1480, 48, 200, 79,
         WWFE, "to check"),
        ("Carbon/epoxy IM7/8552 UD — Hashin (Camanho et al. 2007)", 1570, 171.42, 9.08, 0.32, 0.487, 5.29,
         2323.5, 1200.1, 62.3, 199.8, 92.3,
         "Camanho P.P., Maimí P., Dávila C.G., Prediction of size effects in notched laminates using continuum "
         "damage mechanics, Compos. Sci. Technol. 67 (2007) 2715", "to check"),
        ("Glass/epoxy E-glass/LY556 UD — Hashin (WWFE)", 2000, 53.48, 17.7, 0.278, 0.40, 5.83, 1140, 570, 35, 114,
         72, WWFE, "to check"),
        ("Glass/epoxy E-glass/MY750 UD — Hashin (WWFE)", 1900, 45.6, 16.2, 0.278, 0.40, 5.83, 1280, 800, 40, 145,
         73, WWFE, "to check"),
        ("Carbon/PEEK AS4/APC-2 UD — Hashin (Daniel & Ishai)", 1600, 134, 8.9, 0.28, 0.45, 5.1, 2130, 1100, 80,
         200, 160, DI, "to check"),
        ("Aramid/epoxy Kevlar 49 UD — Hashin (Daniel & Ishai)", 1380, 80, 5.5, 0.34, 0.45, 2.2, 1400, 335, 30, 158,
         49, DI, "to check"),
    ]
    out = []
    for name, rho, EL, ET, nuLT, nuTT, GLT, Xt, Xc, Yt, Yc, S, src, status in data:
        m = M.default_material("composite")
        m["rho"] = float(rho)
        m["elasticity"] = {"model": "transverse_isotropic", "params": {
            "EL": EL * GPa, "ET": ET * GPa, "nuLT": nuLT, "nuTT": nuTT, "GLT": GLT * GPa, "ax": 1.0, "ay": 0.0,
            "az": 0.0, "Tm_E": 0.0, "theta_E": 1.0}}
        s23 = Yc / (2 * math.tan(math.radians(53.0)))
        m["failure"] = {"model": "hashin", "params": {"Xt": Xt * MPa, "Xc": Xc * MPa, "Yt": Yt * MPa,
                                                      "Yc": Yc * MPa, "S12": S * MPa, "S23": s23 * MPa,
                                                      "eps_max": 0.3}}
        m["family"] = "composite"
        m["source"] = src
        m["description"] = (f"[{status}] Ply moduli and strengths of the publication; transverse shear strength "
                            f"S23 = Yc / (2 tan 53°) = {s23:.0f} MPa (fracture plane at 53° in transverse "
                            "compression, Puck / Dávila), not given by the source; density: usual value.")
        out.append((name, m))
    return out


# --------------------------------------------------------------------------
# Mie-Grueneisen EOS of the polymers and elastomers: linear Hugoniot Us = C0 + S1 up of the material or of a close
# material; gamma0 = 3 alpha K_s / (rho0 cp) (thermodynamic definition, linear expansion alpha and specific heat cp:
# usual handbook values), K_s = rho0 C0^2 for the glassy / semicrystalline polymers (C0 close to the bulk sound
# speed: PMMA 0.97, as the classical tables), K_s = bulk modulus K of the preset for the elastomers (their shock fits,
# made in the GPa range, have C0 well above the ambient sound speed).
# --------------------------------------------------------------------------
MILLETT = "Millett J.C.F., Brown E.N., Gray G.T. III, Bourne N.K., Wood D.C., Appleby-Thomas G., The effects of " \
          "changing chemistry on the shock response of basic polymers, J. Dyn. Behav. Mater. 2 (2016) 326, Table 2"
MARSH = "Marsh S.P. (ed.), LASL Shock Hugoniot Data, University of California Press (1980)"
CARTER = "Carter W.J., Marsh S.P., Hugoniot equation of state of polymers, Los Alamos report LA-13006-MS (1995)"
MEYERS = "Meyers M.A., Dynamic Behavior of Materials, Wiley (1994), p. 106"
BOETTGER = "Boettger J.C., Johnson J.D., SESAME equation of state 8020 for PEEK, Los Alamos report LA-12684-MS (1993)"
# key -> (C0 m/s, S1, alpha 1/K, cp J/kg/K, gamma0 or None (computed), material of the Hugoniot, source, note)
POLY_EOS = {
    "PMMA": (2598.0, 1.516, 7.0e-5, 1466.0, None, "PMMA", MARSH + "; " + MEYERS, ""),
    "PC": (2330.0, 1.57, 6.75e-5, 1250.0, None, "polycarbonate", CARTER, ""),
    "PS": (2746.0, 1.319, 7.0e-5, 1300.0, None, "polystyrene (close material)", MARSH, ""),
    "PVC": (2250.0, 1.64, 7.0e-5, 1000.0, None, "PVC", MILLETT, ""),
    "PE": (2370.0, 2.49, 1.2e-4, 1900.0, None, "polyethylene", MILLETT, ""),
    "PE_PP": (2370.0, 2.49, 1.2e-4, 1900.0, None, "polyethylene (close material)", MILLETT, ""),
    "PEEK": (2390.0, 1.56, 0.0, 0.0, 0.33, "PEEK", BOETTGER,
             "C0, S1 fitted on the Hugoniot points of table 2 (up ≤ 2.7 km/s); γ0 of the report"),
    "NEOPRENE": (2765.0, 1.435, 2.2e-4, 1900.0, None, "neoprene (close elastomer)", MARSH,
                 "C0, S1 fitted on the LASL points (up 1.1 to 2.1 km/s)"),
    "ADIPRENE": (2332.0, 1.536, 1.6e-4, 1800.0, None, "Adiprene polyurethane rubber (close elastomer)", MARSH,
                 "C0, S1 fitted on the LASL points (up 1.4 to 3.6 km/s)"),
    "SILICONE": (None, 1.44, 3.0e-4, 1460.0, None, "silicone rubber", MARSH,
                 "S1 of the Silastic RTV-521 silicone rubber (LASL); C0 = (K/ρ0)^½ of the preset"),
}
ELASTOMER_EOS = ("NEOPRENE", "ADIPRENE", "SILICONE")


def _poly_eos(m, key):
    """Mie-Grueneisen EOS (polymers and elastomers) of POLY_EOS[key] set on the material m; returns the note of the
    description (Hugoniot used, gamma0)."""
    c0, s1, alpha, cp, g0, mat, src, note = POLY_EOS[key]
    rho = float(m["rho"])
    K = float(m.get("elasticity", {}).get("params", {}).get("K", 0.0)) if key in ELASTOMER_EOS else 0.0
    if c0 is None:
        c0 = round(math.sqrt(K / rho), 0)
    if g0 is None:
        ks = K if key in ELASTOMER_EOS else rho * c0 * c0
        g0 = round(3.0 * alpha * ks / (rho * cp), 2)
        gnote = (f"γ0 = 3αK/(ρ0 cp) = {g0:g} (α = {alpha:g} /K, cp = {cp:g} J/kg/K, "
                 + ("K of the preset" if key in ELASTOMER_EOS else "K = ρ0 C0²") + ")")
    else:
        gnote = f"γ0 = {g0:g}"
    m["eos"] = {"model": "gruneisen", "params": {"C0": float(c0), "S1": float(s1), "S2": 0.0, "S3": 0.0,
                                                 "gamma0": float(g0), "a": 0.0, "T": 0.0}}
    return (f" EOS Mie-Grüneisen [to check]: Hugoniot of {mat}, Us = {c0 / 1e3:g} + {s1:g} up (km/s)"
            + (f", {note}" if note else "") + f"; {gnote}.", src)


#: preset name (start or fragment) -> Hugoniot of POLY_EOS (polymers and elastomers of the library)
EOS_OF_PRESET = (("PMMA", "PMMA"), ("Polycarbonate", "PC"), ("ABS", "PS"), ("PVC", "PVC"), ("HDPE", "PE"),
                 ("Polypropylene", "PE_PP"), ("PEEK", "PEEK"), ("Natural rubber", "NEOPRENE"),
                 ("Elastomer (Mooney", "ADIPRENE"), ("Silicone", "SILICONE"))


def add_polymer_eos(presets):
    """Mie-Grueneisen EOS added to the polymer and elastomer presets (POLY_EOS, matching by name)."""
    for name, spec in presets.items():
        if spec.get("family") not in ("polymer", "elastomer"):
            continue
        key = next((k for frag, k in EOS_OF_PRESET if frag in name), None)
        if key is None:
            continue
        note, src = _poly_eos(spec, key)
        spec["description"] = spec.get("description", "").rstrip() + note
        if src not in spec.get("source", ""):
            spec["source"] = (spec.get("source", "") + "; EOS: " + src).lstrip("; ")


def polymers(M):
    """Thermoplastics: Johnson-Cook sets, rate-dependent power-law sets of Nakai & Yokoyama (6 polymers)."""
    out = []
    # --- Nakai & Yokoyama 2015: modified Ramberg-Osgood, E = a rate^b, H = c rate^d, n = p rate^q ---------------
    NY = ("Nakai K., Yokoyama T., Uniaxial compressive response and constitutive modeling of selected polymers over "
          "a wide range of strain rates, J. Dyn. Behav. Mater. 1 (2015) 15, Tables 5 and 7")
    ny = [("ABS", 2795, 0.073, 118.8, 0.064, 0.120, 0.083, 1040, 0.35),
          ("Polycarbonate PC", 3068, 0.081, 202.7, 0.057, 0.294, 0.052, 1200, 0.37),
          ("PVC (rigid)", 3307, 0.036, 161.7, 0.082, 0.142, 0.074, 1420, 0.38),
          ("HDPE", 1957, 0.028, 62.6, 0.058, 0.204, 0.0, 960, 0.42),
          ("POM (polyacetal)", 4574, 0.103, 272.3, 0.005, 0.333, 0.0, 1410, 0.35),
          ("Polypropylene PP", 2276, 0.156, 112.2, 0.068, 0.257, 0.0, 900, 0.42)]
    r0, e0 = 1e-3, 0.002                                       # reference rate, offset strain of the table
    for name, a, b, c, d, p, q, rho, nu in ny:
        H = c * MPa * r0 ** d                                  # strength coefficient at the reference rate
        n = p * r0 ** q
        eps = [0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1]
        table = [[x, H * (x + e0) ** n] for x in eps]
        m = M.Elastic(a * MPa, nu, rho, family="polymer")     # E at 1 /s (E = a rate^b)
        m["hardening"] = {"model": "tabular", "params": {"table": table, "R_on_ep": 0.0, "T_on_ep": 0.0}}
        m["rate"] = {"model": "power_law", "params": {"m": d, "epsdot0": r0}}
        m["family"] = "polymer"
        m["source"] = NY
        m["description"] = (f"[checked] Compression, room temperature, 1e-3 to 1e3 /s, valid up to ~5 % strain. "
                            f"Ramberg-Osgood eps = sigma/E + (sigma/H)^(1/n) written as a tabulated hardening "
                            f"sigma = H (eps_p + {e0:g})^n at {r0:g} /s (H = {H / MPa:.1f} MPa, n = {n:.3f}) and a "
                            f"power-law rate factor (rate/{r0:g})^{d:g} (H = c rate^d); E = a rate^b taken at 1 /s "
                            f"({a:g} MPa, constant here); nu assumed {nu:g}.")
        out.append((f"{name} — power-law rate, compression (Nakai & Yokoyama 2015)", m))
    # --- Johnson-Cook sets ----------------------------------------------------------------------------------
    m = M.JohnsonCook(2.6 * GPa, 0.397, 1220.0, 80 * MPa, 75 * MPa, 2.0, 0.052001, 1.0, 0.548, 295.0, 562.0, 1300.0,
                      0.5)
    m["family"] = "polymer"
    m["source"] = "Mechanical response of polycarbonate with strength model fits, US Army Research Laboratory, " \
                  "DTIC ADA566369, Table 2"
    m["description"] = ("[checked] Johnson-Cook fit (Tm = 562 K used as a fitting parameter, beta = 0.5); E and nu "
                        "from the reported G = 0.93 GPa and K = 4.20 GPa.")
    out.append(("Polycarbonate PC — Johnson-Cook (ARL)", m))
    m = M.JohnsonCook(3.6 * GPa, 0.40, 1300.0, 132 * MPa, 10 * MPa, 1.2, 0.034, 1e-3, 0.7, 296.0, 614.0, 2180.0, 0.9)
    m["family"] = "polymer"
    m["source"] = "García-González D., Rusinek A., Jankowiak T., Arias A., Mechanical impact behavior of " \
                  "polyether-ether-ketone (PEEK), Compos. Struct. 124 (2015) 88, Tables 1 and 4"
    m["description"] = ("[to check] PEEK 450G; A, C, rate0, m, Tm, Cp checked; B = 10 MPa and n = 1.2 read in a "
                        "garbled copy of Table 4 (to check); the paper's JC failure constants and the "
                        "rate-dependent modulus E = E0 + eta rate^k are not included.")
    out.append(("PEEK — Johnson-Cook (García-González et al. 2015)", m))
    m = M.Elastic(1.0 * GPa, 0.45, 955.0, family="polymer")
    m["hardening"] = {"model": "ludwik", "params": {"A": 8.859 * MPa, "B": 30.56 * MPa, "n": 0.3838,
                                                    "R_on_ep": 0.0, "T_on_ep": 0.0}}
    m["rate"] = {"model": "johnson_cook", "params": {"C": 0.0455, "epsdot0": 0.0033}}
    m["family"] = "polymer"
    m["source"] = ("Alhourani A., Barsoum I., Sheikh-Ahmad J., Deveci S., Development of Johnson-Cook plasticity and "
                   "damage model parameters for the time-dependent behavior of high-density polyethylene, MCM'24, "
                   "paper ICMIE 117, Table 1")
    m["description"] = ("[checked] Room temperature (no thermal term); density: usual value; the damage constants of "
                        "the paper are not included (sign convention of D3 unclear).")
    out.append(("HDPE — Johnson-Cook (Alhourani et al. 2024)", m))
    return out


def elastomers(M):
    """Rubbers and silicones: hyperelastic fits (true stress data)."""
    out = []
    m = M.default_material("elastomer")
    m["rho"] = 950.0
    m["elasticity"] = {"model": "arruda_boyce", "params": {"mu": 0.27e6, "lambda_m": 5.15, "K": 2.0e9}}
    m["source"] = "Boyce M.C., Direct comparison of the Gent and the Arruda-Boyce constitutive models of rubber " \
                  "elasticity, Rubber Chem. Technol. 69 (1996) 781 (Treloar's vulcanised natural rubber)"
    m["description"] = "[checked] mu = 0.27 MPa, lambda_m = 5.15; K and density: usual values for natural rubber."
    m["family"] = "elastomer"
    out.append(("Natural rubber (Treloar) — Arruda-Boyce (Boyce 1996)", m))
    m = M.default_material("elastomer")
    m["rho"] = 950.0
    m["elasticity"] = {"model": "ogden3", "params": {"mu1": 0.4095e6, "alpha1": 1.3, "mu2": 0.003e6, "alpha2": 5.0,
                                                     "mu3": 0.01e6, "alpha3": -2.0, "K": 2.0e9}}
    m["source"] = "Ogden R.W., Large deformation isotropic elasticity - on the correlation of theory and experiment " \
                  "for incompressible rubberlike solids, Proc. R. Soc. Lond. A 326 (1972) 565 (Treloar's data)"
    m["description"] = ("[to check] Original constants mu_i = 0.63, 0.0012, -0.01 MPa (W = sum mu_i/alpha_i (...)), "
                        "written here as mu_i alpha_i / 2 (convention W = sum 2 mu_i/alpha_i^2 (...), mu0 = sum mu_i); "
                        "K and density: usual values.")
    m["family"] = "elastomer"
    out.append(("Natural rubber (Treloar) — Ogden 3 terms (Ogden 1972)", m))
    MAR = ("Marechal L., Balland P., Lindenroth L., Petrou F., Kontovounisios C., Bello F., Toward a common framework "
           "and database of materials for soft robotics, Soft Robotics 8 (2021) 284, Table III (neo-Hookean fits)")
    sil = [("Ecoflex 00-10", 0.02264, 1040), ("Ecoflex 00-30", 0.03245, 1070), ("Ecoflex 00-50", 0.048176, 1070),
           ("Dragon Skin 10 Medium", 0.07888, 1070), ("Dragon Skin 20", 0.207047, 1080),
           ("Dragon Skin 30", 0.24203, 1080), ("Sorta-Clear 40", 0.290228, 1080), ("RTV615", 0.33861, 1020)]
    for name, mu, rho in sil:
        m = M.default_material("elastomer")
        m["rho"] = float(rho)
        m["elasticity"] = {"model": "neo_hooke", "params": {"mu": mu * MPa, "K": 1.0e9}}
        m["family"] = "elastomer"
        m["source"] = MAR
        m["description"] = ("[checked] Silicone; neo-Hookean coefficient of the paper taken as the shear modulus mu "
                            "(fits on true stress - true strain data); density: manufacturer specific gravity "
                            "(approximate); K = 1 GPa (nearly incompressible, not given). The paper also gives "
                            "Mooney-Rivlin, Yeoh and Ogden fits.")
        out.append((f"Silicone {name} — neo-Hooke (Marechal et al. 2021)", m))
    return out


def add_presets(presets):
    """Add the literature presets to the dictionary of presets (names unique)."""
    from . import materials as M
    for name, spec in metals(M) + ceramics(M) + composites(M) + polymers(M) + elastomers(M):
        presets[name] = spec
    add_polymer_eos(presets)
