"""Single-element tests of the built-in constitutive laws, compared with the theoretical response.

A 1 mm cube (one C3D8R) is loaded at a prescribed strain rate (nodal velocities):

    tension / compression   uniaxial tension / compression (uniaxial stress, lateral faces free), x axis
                            (material axis 1 of composites); tension_2: y axis (axis 2)
    shear                   simple shear in the x-y plane (plane 1-2)
    uniaxial_strain         confined compression (uniaxial strain, lateral faces blocked): pressure and
                            deviatoric stress together (EOS, JH-2)
    hydrostatic             hydrostatic compression (equation of state)

The theoretical response is computed independently of the solver, along the same loading path: closed
forms (elasticity, hyperelasticity, polynomial EOS, failure), or fine time integration of the differential
equation of the model (rate- and temperature-dependent hardening, adiabatic heating, JH-2 or Johnson-Cook
damage, Mie-Grueneisen isentrope, Jaumann rotation in simple shear). The strain rates and temperatures are
real: the inertia of the element is adjusted (density x f, specific heat / f, C0 / sqrt(f) of
Mie-Grueneisen, which leaves the material response unchanged) so that each test lasts ~3000 steps whatever
the rate (quasi-static test, even at 1e-3 /s).
"""
from __future__ import annotations

import copy
import math
import tempfile
from pathlib import Path

import numpy as np

from . import materials as matlib

A_CUBE = 1e-3
N_STEPS = 3000
N_FRAMES = 150

TESTS = {
    "tension": "Uniaxial tension",
    "compression": "Uniaxial compression",
    "tension_2": "Uniaxial tension, axis 2",
    "compression_2": "Uniaxial compression, axis 2",
    "shear": "Simple shear (x-y / 1-2)",
    "uniaxial_strain": "Confined compression (uniaxial strain)",
    "hydrostatic": "Hydrostatic compression",
}
#: (abscissa, ordinate) of the main curves
AXES = {
    "tension": ("log strain ε", "true stress σ (MPa)"),
    "compression": ("log strain ε", "true stress σ (MPa)"),
    "tension_2": ("log strain ε22", "true stress σ22 (MPa)"),
    "compression_2": ("log strain ε22", "true stress σ22 (MPa)"),
    "shear": ("shear γ", "shear stress σ12 (MPa)"),
    "uniaxial_strain": ("log strain ε33", "axial stress σ33 (MPa)"),
    "hydrostatic": ("compression μ = ρ/ρ0 − 1", "pressure p (MPa)"),
}


# ======================================================================
# Material parameters
# ======================================================================
def modulus_ratio(Tm, ths, T):
    """E(T)/E0 = 1 − T/Tm exp[θ* (1 − Tm/T)] (mirror of modulus_temp_factor): 1 if Tm ≤ 0 or T ≤ 0, 0 for
    T ≥ Tm, clipped to ≥ 0."""
    if Tm <= 0 or T <= 0:
        return 1.0
    if T >= Tm:
        return 0.0
    x = T / Tm
    return max(1.0 - x * math.exp(ths * (1.0 - 1.0 / x)), 0.0)


class _Mat:
    """Quantities of the material used by the theoretical responses (SI)."""

    def __init__(self, spec: dict):
        """Read the normalised material spec: densities, moduli (isotropic, hyperelastic or orthotropic
        compliance S / stiffness C), EOS bulk modulus and flags.
        """
        s = matlib.normalize(spec)
        self.spec = s
        self.family = s.get("family", "metal")
        self.rho = float(s["rho"])
        self.T0 = float(s.get("T0", 293.0))
        self.m = {c: s[c]["model"] for c in matlib.CATEGORIES}
        self.p = {c: dict(s[c]["params"]) for c in matlib.CATEGORIES}
        el, pe = self.m["elasticity"], self.p["elasticity"]
        self.rich = None                                 # Richeton E(T, rate): parameters
        self.cur_rate = 1.0                              # strain rate of the test (largest principal rate)
        if el == "richeton":                             # moduli of E_max, scaled by E(T, rate) / E_max (fE)
            self.rich = {k: float(v) for k, v in pe.items()}
            self.E, self.nu = matlib.richeton_emax(self.rich), float(pe["nu"])
            self.G = self.E / (2 * (1 + self.nu)); self.K = self.E / (3 * (1 - 2 * self.nu))
        elif el == "isotropic":
            self.E, self.nu = float(pe["E"]), float(pe["nu"])
            self.G = self.E / (2 * (1 + self.nu)); self.K = self.E / (3 * (1 - 2 * self.nu))
        elif el in matlib.HYPER:
            self.G, self.K = matlib.hyper_shear_modulus(el, pe), float(pe["K"])
            if el == "tabular_hyper":
                self.hmaster = matlib.hyper_master(pe["table"], pe["strain_meas"], pe["stress_meas"])
        else:                                            # orthotropic / transversely isotropic
            pe = matlib.ortho_params(s)
            self.op = pe
            S = np.zeros((6, 6))
            E1, E2, E3 = (float(pe[k]) for k in ("E1", "E2", "E3"))
            n12, n13, n23 = (float(pe[k]) for k in ("nu12", "nu13", "nu23"))
            S[0, 0], S[1, 1], S[2, 2] = 1 / E1, 1 / E2, 1 / E3
            S[0, 1] = S[1, 0] = -n12 / E1; S[0, 2] = S[2, 0] = -n13 / E1; S[1, 2] = S[2, 1] = -n23 / E2
            S[3, 3], S[4, 4], S[5, 5] = 1 / float(pe["G12"]), 1 / float(pe["G23"]), 1 / float(pe["G13"])
            self.S, self.C = S, np.linalg.inv(S)
            self.G = max(float(pe["G12"]), float(pe["G13"]), float(pe["G23"]))
            self.K = float(self.C[:3, :3].sum()) / 9
        if self.m["eos"] == "polynomial":                # initial bulk modulus
            self.Kv = float(self.p["eos"]["K1"])
        elif self.m["eos"] == "gruneisen":
            self.Kv = self.rho * float(self.p["eos"]["C0"]) ** 2
        else:
            self.Kv = self.K
        # apparent Young's modulus in uniaxial stress (EOS: initial compressibility)
        self.Eu = 9 * self.Kv * self.G / (3 * self.Kv + self.G) if el in ("isotropic", "richeton") else None
        lin = el == "isotropic" or el in ("orthotropic", "transverse_isotropic")   # E(T): linear elasticity
        self.TmE = float(pe.get("Tm_E", 0.0)) if lin else 0.0
        self.thE = float(pe.get("theta_E", 1.0)) if lin else 1.0
        if self.m["hardening"] == "tabular":           # (eps_p, sigma_y, trend exponent)
            e_, s_ = matlib.table_arrays(self.p["hardening"]["table"])
            self.table = (e_, s_, matlib.table_trend_exponent(e_, s_))
        self.hyper = el in matlib.HYPER
        self.ortho = el in ("orthotropic", "transverse_isotropic")

    # --- wave modulus (time step) ---------------------------------------
    def wave_modulus(self) -> float:
        """Wave modulus M (time step): K_v + 4/3 G, or the largest diagonal stiffness (orthotropic)."""
        if self.ortho:
            return float(max(self.C[0, 0], self.C[1, 1], self.C[2, 2]))
        return self.Kv + 4.0 / 3.0 * self.G

    # --- flow stress (mirror of cobra_mat_plastic / thermal) --
    def flow(self, ep, rate, T, p=0.0, D=0.0):
        """Flow stress sigma_y(eps_p, rate, T, p, D) of the hardening model with its rate and thermal factors
        (mirror of the solver); inf without plasticity.
        """
        h, ph = self.m["hardening"], self.p["hardening"]
        if h == "none":
            return math.inf
        if h == "cooperative":                          # Richeton cooperative model: rate and T inside the law
            return matlib.coop_yield(ph, rate, T, ep)
        if h in ("za_bcc", "za_fcc"):                   # Zerilli-Armstrong: rate and T inside the law
            e = max(ep, 1e-12)
            x = max(rate / ph["epsdot0"], 1e-6)
            ex = math.exp(-ph["C3"] * T + ph["C4"] * T * math.log(x))
            if h == "za_bcc":
                return ph["C0"] + ph["C1"] * ex + ph["C5"] * e ** ph["n"]
            return ph["C0"] + ph["C2"] * math.sqrt(e) * ex
        if h == "perfect":
            H = ph["sy0"]
        elif h == "linear":
            H = ph["sy0"] + ph["H"] * ep
        elif h == "ludwik":
            H = ph["A"] + ph["B"] * max(ep, 1e-12) ** ph["n"]
        elif h == "voce":
            H = ph["sy0"] + ph["Q"] * (1 - math.exp(-ph["b"] * ep))
        elif h == "tabular":
            H = matlib.table_flow(*self.table, ep)[0]
        elif h == "gsell_jonas":
            H = ph["K"] * (1 - math.exp(-ph["w"] * ep)) * math.exp(ph["h"] * ep * ep)
        elif h == "drucker_prager":
            H = max(ph["d0"] + ph["H"] * ep + p * math.tan(math.radians(ph["beta"])), 0.0)
            if ph["qmax"] > 0:
                H = min(H, ph["qmax"])
        else:                                            # JH-2, JH-1, JHB
            H = self.ceramic_strength(p, D)
        r, pr = self.m["rate"], self.p["rate"]
        R = 1.0
        if rate > 0:
            if r == "johnson_cook":
                x = rate / pr["epsdot0"]
                R = 1 + pr["C"] * math.log(x) if x > 1 else 1.0
            elif r == "cowper_symonds":
                R = 1 + (rate / pr["D"]) ** (1 / pr["p"])
            elif r == "power_law":
                x = rate / pr["epsdot0"]
                R = x ** pr["m"] if x > 1 else 1.0
            elif r == "jc_power":
                x = rate / pr["epsdot0"]
                R = 1 + pr["C"] * math.log(max(x, 1.0)) + pr["q"] * x ** pr["p"]
        th = self.theta(T)
        if h in matlib.SCOPED:                           # scope of R and Theta: whole H or only the eps_p term
            H0 = ph["A"] if h == "ludwik" else self.table[1][0] if h == "tabular" else ph["sy0"]
            rs, ts = int(ph.get("R_on_ep", 0)), int(ph.get("T_on_ep", 0))
            R0, T0 = (1.0 if rs == 1 else R), (1.0 if ts == 1 else th)
            Re, Te = (1.0 if rs == 2 else R), (1.0 if ts == 2 else th)
            return H0 * R0 * T0 + (H - H0) * Re * Te
        return H * R * th

    def ceramic_strength(self, p, D, part=None):
        """Strength of the ceramic models as a function of p (> 0 in compression) and D; part: "intact" /
        "fractured" for the limit curves.
        """
        h, ph = self.m["hardening"], self.p["hardening"]
        if h == "jh2":
            return self.jh2_strength(p, D, part)
        if h == "drucker_prager":
            q = max(ph["d0"] + p * math.tan(math.radians(ph["beta"])), 0.0)
            return min(q, ph["qmax"]) if ph["qmax"] > 0 else q
        broken = (D >= 1.0) if part is None else part == "fractured"
        if h == "jh1":
            if broken:
                return min(ph["alpha"] * p, ph["SFMAX"]) if p > 0 else 0.0
            if p < ph["P1"]:
                return max(ph["S1"] * (p + ph["T"]) / (ph["P1"] + ph["T"]), 0.0)
            return ph["S1"] + (ph["S2"] - ph["S1"]) * (p - ph["P1"]) / (ph["P2"] - ph["P1"])
        if h == "jhb":
            if broken:
                if p <= 0:
                    return 0.0
                if p < ph["Pf"]:
                    return ph["Sf"] * p / ph["Pf"]
                af = ph["af"] if ph["af"] > 0 else ph["Sf"] / ((ph["Sfmax"] - ph["Sf"]) * ph["Pf"])
                return ph["Sf"] + (ph["Sfmax"] - ph["Sf"]) * (1 - math.exp(-af * (p - ph["Pf"])))
            if p < ph["Pi"]:
                return max(ph["Si"] * (p + ph["T"]) / (ph["Pi"] + ph["T"]), 0.0)
            ai = ph["ai"] if ph["ai"] > 0 else ph["Si"] / ((ph["Simax"] - ph["Si"]) * (ph["Pi"] + ph["T"]))
            return ph["Si"] + (ph["Simax"] - ph["Si"]) * (1 - math.exp(-ai * (p - ph["Pi"])))
        return math.inf

    def jh2_strength(self, p, D, part=None):
        """JH-2 strength: sigma_HEL [sigma_i* - D (sigma_i* - sigma_f*)] (or the intact / fractured curve)."""
        ph = self.p["hardening"]
        ps, ts = p / ph["pHEL"], ph["T"] / ph["pHEL"]
        si = ph["A"] * (ps + ts) ** ph["N"] if ps + ts > 0 else 0.0
        sf = min(ph["B"] * ps ** ph["M"], ph["SFMAX"]) if ps > 0 else 0.0
        if part == "intact":
            return ph["sHEL"] * si
        if part == "fractured":
            return ph["sHEL"] * sf
        return ph["sHEL"] * max(si - min(max(D, 0.0), 1.0) * (si - sf), 0.0)

    def tan_psi(self):
        """tan psi of the dilatant Drucker-Prager (0 otherwise)."""
        if self.m["hardening"] != "drucker_prager":
            return 0.0
        return math.tan(math.radians(self.p["hardening"].get("psi", 0.0)))

    def jc_np(self, D, de, dt, p, q, T):
        """Johnson-Cook failure without plasticity: D += d_eps_eff / eps_f(sigma* = -p/q) (mirror of jc_nonplastic).
        """
        if self.m["failure"] != "johnson_cook" or self.m["hardening"] != "none" or de <= 0 or q <= 0:
            return D
        pf = self.p["failure"]
        rate = max(de / (dt * pf["epsdot0"]), 1.0) if dt > 0 else 1.0
        tstar = 0.0
        if pf["Tmelt"] > pf["Tref"]:
            tstar = min(max((T - pf["Tref"]) / (pf["Tmelt"] - pf["Tref"]), 0.0), 1.0)
        ef = (pf["D1"] + pf["D2"] * math.exp(min(pf["D3"] * (-p / q), 700.0))) * (1 + pf["D4"] * math.log(rate)) \
            * (1 + pf["D5"] * tstar)
        return D + de / max(ef, 1e-6)

    def net(self, F, ep, T):
        """Hyperelastic network stress in parallel (polymers; zero otherwise)."""
        if self.m["network"] == "none":
            return np.zeros((3, 3))
        if not hasattr(self, "_netmaster"):
            pn = self.p["network"]
            self._netmaster = (matlib.hyper_master(pn["table"], pn["strain_meas"], pn["stress_meas"])
                               if self.m["network"] == "tabular_hyper" else None)
        return matlib.network_stress(self.spec, F, ep, T, self._netmaster)

    def fE(self, T):
        """Elastic modulus ratio E(T)/E0 of the linear elasticity, all moduli (1 without Tm_E; mirror of
        elastic_temp_factor, floor 1e-6)."""
        if self.rich is not None:                        # Richeton: E(T, rate of the test) / E_max
            return min(max(float(matlib.richeton_modulus(self.rich, T, self.cur_rate)) / self.E, 1e-6), 1.0)
        if self.TmE <= 0:
            return 1.0
        return max(modulus_ratio(self.TmE, self.thE, T), 1e-6)

    def theta(self, T):
        """Thermal softening factor Theta(T)."""
        if self.m["softening"] == "modulus":
            ps = self.p["softening"]
            return modulus_ratio(ps["Tm"], ps["theta"], T)
        if self.m["softening"] == "power_law":
            ps = self.p["softening"]
            if ps["Tmelt"] > 0 and T >= ps["Tmelt"]:
                return 0.0
            return (max(T, 1e-6) / ps["Tref"]) ** (-ps["m"])
        if self.m["softening"] not in ("johnson_cook", "johnson_cook_mod"):
            return 1.0
        ps = self.p["softening"]
        th = min(max((T - ps["Tref"]) / (ps["Tmelt"] - ps["Tref"]), 0.0), 1.0)
        if self.m["softening"] == "johnson_cook_mod":
            return (1.0 - th) ** ps["m"]
        return 1.0 - th ** ps["m"]

    def heat(self, sy, dgam, rho):
        """Adiabatic temperature increment of a plastic increment dgam (0 without heating)."""
        if self.m["heating"] != "adiabatic":
            return 0.0
        ph = self.p["heating"]
        return ph["chi"] * sy * dgam / (rho * ph["Cp"])

    # --- damage -----------------------------------------------------------
    def damage_increment(self, D, dgam, dt, p, sy, T):
        """New damage after a plastic increment (JH-2, JH-1, JHB; Johnson-Cook)."""
        if dgam <= 0:
            return D
        if self.m["hardening"] == "jhb":
            ph = self.p["hardening"]
            x = (p + ph["T"]) / ph["Pn"]
            if x <= 0:
                return 1.0
            D = min(D + dgam / max(ph["D1"] * x ** ph["D2"], 1e-12), 1.0)
        elif self.m["hardening"] == "jh2":
            ph = self.p["hardening"]
            ps, ts = p / ph["pHEL"], ph["T"] / ph["pHEL"]
            if ps + ts <= 0:
                return 1.0
            ef = max(ph["D1"] * (ps + ts) ** ph["D2"], 1e-12)
            D = min(D + dgam / ef, 1.0)
        elif self.m["hardening"] == "jh1":
            ph = self.p["hardening"]
            if p + ph["T"] <= 0:
                return 1.0
            ef = ph["EPFMIN"] + (ph["EPFMAX"] - ph["EPFMIN"]) * min(max((p + ph["T"]) / (ph["DP1"] + ph["T"]), 0.0), 1.0)
            D = min(D + dgam / max(ef, 1e-12), 1.0)
        if self.m["failure"] == "johnson_cook":
            pf = self.p["failure"]
            sstar = -p / max(sy, 1e-300)
            rate = max(dgam / (dt * pf["epsdot0"]), 1.0) if dt > 0 else 1.0
            tstar = 0.0
            if pf["Tmelt"] > pf["Tref"]:
                tstar = min(max((T - pf["Tref"]) / (pf["Tmelt"] - pf["Tref"]), 0.0), 1.0)
            ef = (pf["D1"] + pf["D2"] * math.exp(min(pf["D3"] * sstar, 700.0))) * (1 + pf["D4"] * math.log(rate)) \
                * (1 + pf["D5"] * tstar)
            return D + dgam / max(ef, 1e-6)
        return D

    def failed(self, ep, D, eeff, smax, s_mat=None, evo=None):
        """Failure (erosion) according to the failure model (mirror of mat_failed): physical criterion, or D = 1 of
        the damage evolution law when it is defined.
        """
        f, pf = self.m["failure"], self.p["failure"]
        if f == "none":
            return False
        if eeff >= pf.get("eps_max", math.inf):
            return True
        if evo is not None and evo.on:
            return evo.eroded()
        return self.criterion(ep, D, smax, s_mat)

    def criterion(self, ep, D, smax, s_mat=None):
        """Physical criterion (without eps_max): failure, or damage initiation."""
        f, pf = self.m["failure"], self.p["failure"]
        if f == "peeq":
            return ep >= pf["eps_f"]
        if f == "johnson_cook":
            return D >= 1.0
        if f == "damage":
            return D >= pf["Dc"]
        if f == "principal_stress":
            return smax >= pf["sigma_t"]
        if f == "hashin" and s_mat is not None:
            return hashin(pf, s_mat)
        return False

    # --- pressure from the equation of state --------------------------------
    def eos_split(self, mu):
        """(A, B) of the EOS pressure p = A(mu) + B(mu) E, or None without EOS."""
        e, pe = self.m["eos"], self.p["eos"]
        if e == "polynomial":
            A = pe["K1"] * mu + (pe["K2"] * mu * mu + pe["K3"] * mu ** 3 if mu >= 0 else 0.0)
            return A, 0.0
        if e == "gruneisen":
            rc2, g0, a = self.rho * pe["C0"] ** 2, pe["gamma0"], pe["a"]
            if mu > 0:
                den = 1 - (pe["S1"] - 1) * mu - pe["S2"] * mu * mu / (mu + 1) - pe["S3"] * mu ** 3 / (mu + 1) ** 2
                den = max(den, 1e-3)
                A = rc2 * mu * (1 + (1 - 0.5 * g0) * mu - 0.5 * a * mu * mu) / den ** 2
            else:
                A = rc2 * mu
            return A, g0 + a * mu
        return None

    def eos_cut(self, pr):
        """EOS pressure limited by the tensile cut-off -T."""
        e, pe = self.m["eos"], self.p["eos"]
        T = pe.get("T", 0.0) if e in ("polynomial", "gruneisen") else 0.0
        return max(pr, -T) if T > 0 else pr


class _Evo:
    """Damage evolution after initiation (mirror of mat_update_core): W = integral of sigma_eff : d_eps,
    D = f(W / Wf), real stress (1 - D) sigma_eff (compressive pressure optionally kept).
    """

    def __init__(self, mp):
        """Settings of the damage evolution of the material mp (shape alpha, Wf, keep_p)."""
        m, p = mp.m.get("damage", "none"), mp.p.get("damage", {})
        self.on = m != "none"
        self.alpha = 0.0 if m in ("none", "energy_linear") else (abs(p["alpha"]) if m == "energy_exponential"
                                                                   else -abs(p["alpha"]))
        gv = p["Gv"] if self.on else 0.0
        if self.on and p.get("Gc", 0.0) > 0:          # Gc per unit area: G_v = Gc / size of the test element
            gv = p["Gc"] / A_CUBE
        self.wf = gv / matlib.damage_area(self.alpha) if self.on else math.inf
        self.keep = bool(p.get("keep_p", 0.0) > 0.5) if self.on else False
        self.ini, self.W, self.D, self.x_ini = False, 0.0, 0.0, None

    def step(self, crit, dw, x=None):
        """Advance the evolution: initiation when crit first holds, then W += dw (x: abscissa at initiation)."""
        if not self.on:
            return
        if not self.ini and crit:
            self.ini, self.x_ini = True, x
        if self.ini:
            self.W += max(dw, 0.0)
            self.D = max(float(matlib.damage_shape(self.alpha, self.W / self.wf)), self.D)
            if self.W >= self.wf:
                self.D = 1.0

    def degrade(self, s):
        """Real stress of an effective 3x3 tensor."""
        if not self.on or self.D <= 0:
            return s
        m = np.trace(s) / 3
        out = (1 - self.D) * s
        if self.keep and m < 0:
            out = out + self.D * m * np.eye(3)
        return out

    def eroded(self):
        """Has the damage reached 1 (element eroded)?"""
        return self.on and self.D >= 1 - 1e-9


def hashin(pf, s):
    """Hashin 3D criterion (material frame, s = (11, 22, 33, 12, 23, 31))."""
    s11, s22, s33, s12, s23, s13 = s[0], s[1], s[2], s[3], s[4], s[5]
    xt, xc, yt, yc, sl, st = (pf[k] for k in ("Xt", "Xc", "Yt", "Yc", "S12", "S23"))
    if s11 >= 0:
        if (s11 / xt) ** 2 + (s12 ** 2 + s13 ** 2) / sl ** 2 >= 1:
            return True
    elif (s11 / xc) ** 2 >= 1:
        return True
    i2 = s22 + s33
    if i2 >= 0:
        return (i2 / yt) ** 2 + (s23 ** 2 - s22 * s33) / st ** 2 + (s12 ** 2 + s13 ** 2) / sl ** 2 >= 1
    return ((yc / (2 * st)) ** 2 - 1) * i2 / yc + i2 ** 2 / (4 * st ** 2) + (s23 ** 2 - s22 * s33) / st ** 2 \
        + (s12 ** 2 + s13 ** 2) / sl ** 2 >= 1


# ======================================================================
# Default test plan
# ======================================================================
def available_tests(spec: dict) -> list[str]:
    """Tests suited to the material (none for a VUMAT)."""
    mp = _Mat(spec)
    if mp.family == "user":
        return []
    if mp.ortho:
        return ["tension", "compression", "tension_2", "compression_2", "shear"]
    if mp.hyper:
        return ["tension", "compression", "shear", "hydrostatic"] + (["uniaxial_strain"] if mp.m["eos"] != "none" else [])
    out = ["tension", "compression", "shear"]
    if mp.m["hardening"] in ("jh2", "jh1", "jhb"):
        out = ["compression", "tension", "uniaxial_strain", "hydrostatic"]
    elif mp.m["hardening"] == "drucker_prager":
        out = ["compression", "tension", "shear", "uniaxial_strain", "hydrostatic"]
    elif mp.m["eos"] != "none":
        out += ["uniaxial_strain", "hydrostatic"]
    else:
        out += ["uniaxial_strain"]
    return out


def default_plan(spec: dict) -> dict:
    """Tests, rates (1/s), temperatures (K) and representative strain range."""
    mp = _Mat(spec)
    tests = available_tests(spec)
    r, pr = mp.m["rate"], mp.p["rate"]
    if r == "johnson_cook" and pr.get("C", 0.0) != 0.0:
        e0 = pr["epsdot0"]; rates = [e0, 1e2 * e0, 1e4 * e0]
    elif r == "power_law":
        e0 = pr["epsdot0"]; rates = [10 * e0, 1e3 * e0, 1e5 * e0]
    elif r == "cowper_symonds":
        rates = [0.1 * pr["D"], pr["D"], 10 * pr["D"]]
    elif r == "jc_power":
        e0 = pr["epsdot0"]
        xq = (1.0 / pr["q"]) ** (1.0 / pr["p"]) if pr["q"] > 0 and pr["p"] > 0 else 1e2   # power term ~ 1
        rates = [10 * e0, 0.1 * xq * e0, xq * e0]
    else:
        rates = [1000.0]
    if mp.m["hardening"] in ("za_bcc", "za_fcc"):
        e0 = mp.p["hardening"]["epsdot0"]; rates = [e0, 1e2 * e0, 1e4 * e0]
    temps = [mp.T0]
    if mp.m["hardening"] in ("za_bcc", "za_fcc"):
        temps = [mp.T0, mp.T0 + 200.0, mp.T0 + 400.0]
    elif mp.m["softening"] == "power_law":
        temps = [mp.T0, 1.5 * mp.T0, 2.0 * mp.T0]
    if mp.m["softening"] == "modulus" or mp.TmE > 0:
        Tm = mp.p["softening"]["Tm"] if mp.m["softening"] == "modulus" else mp.TmE
        temps = [mp.T0, max(mp.T0, 0.4 * Tm), max(mp.T0, 0.6 * Tm)]
    if mp.m["softening"] in ("johnson_cook", "johnson_cook_mod"):
        ps = mp.p["softening"]
        t0 = max(mp.T0, ps["Tref"])
        temps = [t0, t0 + 0.3 * (ps["Tmelt"] - t0), t0 + 0.6 * (ps["Tmelt"] - t0)]
    if mp.m["hardening"] == "cooperative":           # cooperative yield: rates over 6 decades, up to near Tg
        rates = [1e-3, 1.0, 1e3]
        temps = [mp.T0, round(float(mp.p["hardening"]["Tg"]) - 30.0, 1)]
    if mp.rich is not None:                            # Richeton: rates over 6 decades, glassy -> glass transition
        rates = [1e-3, 1.0, 1e3]
        temps = [mp.T0, round(mp.rich["Tg"] - 10.0, 1)]
    strain = {}
    for t in tests:
        strain[t] = _default_strain(mp, t)
    return {"tests": tests, "rates": rates, "temps": temps, "strain": strain}


def _default_strain(mp: _Mat, test: str) -> float:
    """Representative strain range of a test for the material mp."""
    pf = mp.p["failure"]
    if mp.ortho:
        pe = mp.op
        lim = {"tension": ("Xt", "E1"), "compression": ("Xc", "E1"), "tension_2": ("Yt", "E2"),
               "compression_2": ("Yc", "E2"), "shear": ("S12", "G12")}[test]
        if mp.m["failure"] == "hashin":
            return round(1.5 * pf[lim[0]] / pe[lim[1]], 5)
        if mp.m["hardening"] != "none":
            return 0.3
        return 0.02
    if mp.hyper and mp.m["elasticity"] == "tabular_hyper":   # data range + part of the trend
        hm = mp.hmaster
        um = float(hm["u"][-1])
        st = {"tension": 1.1, "compression": 0.5, "shear": 1.5, "hydrostatic": 0.05, "uniaxial_strain": 0.1}
        if hm["branch"] > 0:
            st["tension"] = round(math.log(1 + 1.3 * um), 4)
        else:
            st["compression"] = round(-math.log(max(1 - min(1.2 * um, 0.9), 0.1)), 4)
        return st[test]
    if mp.hyper:
        return {"tension": 1.1, "compression": 0.5, "shear": 1.5, "hydrostatic": 0.05, "uniaxial_strain": 0.1}[test]
    if mp.m["hardening"] in ("jh2", "jh1", "jhb"):
        return {"compression": 0.04, "tension": 0.004, "uniaxial_strain": 0.08, "hydrostatic": 0.12}[test]
    if mp.m["hardening"] == "drucker_prager":
        return {"compression": 0.1, "tension": 0.02, "shear": 0.1, "uniaxial_strain": 0.1, "hydrostatic": 0.1}[test]
    big = 1.0 if mp.family == "polymer" else 0.6
    if mp.m["hardening"] == "tabular":                # table + part of the extrapolated trend
        big = min(max(big, 1.3 * float(mp.table[0][-1]) + 0.01), 2.0)
    if mp.m["failure"] not in ("none", "max_strain"):
        big = 2.0                                        # range then narrowed around the predicted failure
    if mp.m["hardening"] == "none":
        big = 0.02
    return {"tension": big, "compression": big, "shear": min(1.6 * big, 2.0), "uniaxial_strain": 0.15 if mp.m["eos"] != "none" else 0.1,
            "hydrostatic": 0.2}.get(test, 0.1)


def runs_of(plan: dict) -> list[tuple[float, float]]:
    """(rate, temperature) of the runs: all the rates at the 1st temperature, then the other temperatures at
    the median rate.
    """
    rates, temps = list(plan["rates"]), list(plan["temps"])
    out = [(r, temps[0]) for r in rates]
    rm = rates[len(rates) // 2]
    out += [(rm, T) for T in temps[1:]]
    return out


# ======================================================================
# Loading paths
# ======================================================================
def t_end_of(test: str, rate: float, strain: float) -> float:
    """End time of a test reaching the strain (log strain, shear or compression mu) at the nominal rate."""
    if test in ("tension", "tension_2"):
        return (math.exp(strain) - 1) / rate
    if test in ("compression", "compression_2", "uniaxial_strain"):
        return (1 - math.exp(-strain)) / rate
    if test == "shear":
        return strain / rate
    if test == "hydrostatic":                            # mu = 1/J - 1, J = (1 - e_dot t)^3
        return (1 - (1 / (1 + strain)) ** (1 / 3)) / rate
    raise ValueError(test)


# ======================================================================
# Finite element computation (solver)
# ======================================================================
def fe_spec(spec: dict, T0: float, t_end: float, nsteps: int = N_STEPS) -> tuple[dict, float]:
    """Material of the test: initial temperature, material axes = global axes, inertia adjusted for ~N_STEPS
    steps (f: density factor).
    """
    mp = _Mat(spec)
    s = copy.deepcopy(mp.spec)
    s["T0"] = float(T0)
    if mp.ortho:
        s["elasticity"]["params"].update(a1x=1.0, a1y=0.0, a1z=0.0, a2x=0.0, a2y=1.0, a2z=0.0)
    c = math.sqrt(mp.wave_modulus() / mp.rho)
    dt = 0.9 * A_CUBE / c * 0.6                          # estimated critical time step (characteristic length)
    f = (t_end / (nsteps * dt)) ** 2
    s["rho"] = mp.rho * f
    if s["heating"]["model"] == "adiabatic":
        s["heating"]["params"]["Cp"] = s["heating"]["params"]["Cp"] / f
    if s["eos"]["model"] == "gruneisen":
        s["eos"]["params"]["C0"] = s["eos"]["params"]["C0"] / math.sqrt(f)
    return s, f


def _initial_velocity(mp: _Mat, test: str, nodes, rate: float):
    """Initial velocity field compatible with the loading (homogeneous elastic field)."""
    x = np.asarray(nodes, float)
    v = np.zeros_like(x)
    if test in ("tension", "compression", "tension_2", "compression_2"):
        k = 1 if test.endswith("_2") else 0
        sg = 1.0 if test.startswith("tension") else -1.0
        for j in range(3):
            if j == k:
                v[:, j] = sg * rate * x[:, j]
            else:
                if mp.ortho:
                    r = float(mp.S[j, k] / mp.S[k, k])          # eps_j / eps_k in uniaxial stress
                else:
                    K, G = mp.Kv, mp.G
                    r = -(3 * K - 2 * G) / (2 * (3 * K + G))
                v[:, j] = r * sg * rate * x[:, j]
    elif test == "shear":
        v[:, 0] = rate * x[:, 1]
    elif test == "uniaxial_strain":
        v[:, 2] = -rate * x[:, 2]
    elif test == "hydrostatic":
        v = -rate * x
    return v


def run_fe(spec: dict, test: str, rate: float, T0: float, strain: float, exe=None,
           workdir=None) -> dict:
    """Run the solver on one cube for test / rate / temperature / strain range; returns the FE curves."""
    from .model import Model, Control
    from . import meshgen
    a = A_CUBE
    t_end = t_end_of(test, rate, strain)
    # steps: ~3000 for 0.6 of nominal strain, more for large ranges (the initial velocity jump excites an
    # oscillation whose amplitude is proportional to the strain per step)
    nom = rate * t_end
    nst = N_STEPS * max(1.0, nom / 0.6)
    if _Mat(spec).tan_psi() > 0:
        # dilatancy: the linear bulk viscosity (necessary damping) also acts in expansion, spurious pressure
        # proportional to d_eps_v per step -> more steps
        nst *= 10
    s, f = fe_spec(spec, T0, t_end, int(min(nst, 30 * N_STEPS)))
    nodes, conn = meshgen.box_hex(a, a, a, 1, 1, 1)
    m = Model(nodes)
    m.add_material("TEST", s)
    m.add_block("C3D8R", conn, "TEST")
    e = 1e-9 * a
    lo = {k: m.nodes_where(lambda x, y, z, k=k: (x, y, z)[k] < e) for k in range(3)}
    hi = {k: m.nodes_where(lambda x, y, z, k=k: (x, y, z)[k] > a - e) for k in range(3)}
    allc = np.arange(len(nodes))
    v = rate * a
    if test in ("tension", "compression", "tension_2", "compression_2"):
        k = 1 if test.endswith("_2") else 0
        for d, ax in enumerate("xyz"):
            m.fix_velocity(lo[d], ax)
        m.fix_velocity(hi[k], "xyz"[k], v if test.startswith("tension") else -v)
    elif test == "shear":
        m.fix_velocity(allc, "yz")
        m.fix_velocity(lo[1], "x")
        m.fix_velocity(hi[1], "x", v)
    elif test == "uniaxial_strain":
        m.fix_velocity(allc, "xy")
        m.fix_velocity(lo[2], "z")
        m.fix_velocity(hi[2], "z", -v)
    elif test == "hydrostatic":
        for d, ax in enumerate("xyz"):
            m.fix_velocity(lo[d], ax)
            m.fix_velocity(hi[d], ax, -v)
    else:
        raise ValueError(test)
    # initial velocity compatible with the loading (homogeneous elastic field): no velocity jump at the start,
    # hence no transient (important when K >> G: elastomers, EOS)
    m.v0 = _initial_velocity(_Mat(spec), test, nodes, rate)
    ctrl = Control(t_end=t_end, n_frames=N_FRAMES, hourglass_type="viscous")
    if workdir is None:
        with tempfile.TemporaryDirectory() as d:
            return _fe_curves(m.run(d, ctrl, exe=exe, quiet=True), test, nodes, a, f)
    return _fe_curves(m.run(workdir, ctrl, exe=exe, quiet=True), test, nodes, a, f)


def _fe_curves(res, test, nodes, a, f) -> dict:
    """FE curves of a test from the results: x, y, p, q, T, peeq, dmg, t, rates, density, failure abscissa."""
    corner = int(np.argmax(nodes.sum(axis=1)))          # node (a, a, a)
    out = {k: [] for k in ("x", "y", "p", "q", "T", "peeq", "dmg", "t", "epdot", "eedot", "dens")}
    failed_x = None
    for i in range(res.nframes):
        fr = res.frame(i)
        u = np.asarray(fr.u[corner], float)
        lam = 1 + u / a
        s = np.asarray(fr.stress[0], float)
        if test in ("tension", "compression"):
            x, y = math.log(lam[0]), s[0]
        elif test in ("tension_2", "compression_2"):
            x, y = math.log(lam[1]), s[1]
        elif test == "shear":
            x, y = u[0] / a, s[3]
        elif test == "uniaxial_strain":
            x, y = math.log(lam[2]), s[2]
        else:
            x, y = 1 / float(np.prod(lam)) - 1, -s[:3].mean()
        if fr.status is not None and fr.status[0] < 0.5:
            failed_x = x                                  # failure between the previous frame and this one
            break
        p = -s[:3].mean()
        dv = s[:3] + p
        q = math.sqrt(1.5 * (dv @ dv + 2 * (s[3:] @ s[3:])))
        out["x"].append(x); out["y"].append(y); out["p"].append(p); out["q"].append(q)
        out["T"].append(float(fr.temperature[0])); out["peeq"].append(float(fr.peeq[0]))
        out["dmg"].append(float(fr.damage[0]) if fr.damage is not None else 0.0)
        out["t"].append(fr.time)
        ex = getattr(fr, "extra", {}) or {}
        out["epdot"].append(float(ex["EPDOT"][0]) if "EPDOT" in ex else float("nan"))
        out["eedot"].append(float(ex["EEDOT"][0]) if "EEDOT" in ex else float("nan"))
        out["dens"].append(float(ex["DENS"][0]) if "DENS" in ex else float("nan"))
    c = {k: np.asarray(v_, float) for k, v_ in out.items()}
    c["failed_x"] = failed_x
    c["mass_factor"] = f
    c["dens"] = c["dens"] / f                          # real density (adjusted inertia)
    return c


# ======================================================================
# Theoretical responses
# ======================================================================
def reference(spec: dict, test: str, rate: float, T0: float, strain: float, n: int = 4000) -> dict:
    """Theoretical response of the test (same loading path as the FE run)."""
    mp = _Mat(spec)
    mp.cur_rate = 0.5 * rate if test == "shear" else rate     # largest principal strain rate (Richeton E)
    t_end = t_end_of(test, rate, strain)
    t = np.linspace(0.0, t_end, n + 1)
    if mp.hyper:
        return _ref_hyper(mp, test, rate, t)
    if mp.ortho:
        if test == "shear":
            return _ref_shear(mp, rate, t, T0)
        if mp.m["eos"] != "none":                   # EOS: pressure of the EOS, lateral strains solved
            return _ref_ortho_uniaxial_eos(mp, test, rate, t, T0)
        if mp.m["hardening"] != "none":             # uniaxial stress along a material axis
            k = 1 if test.endswith("_2") else 0
            nu = -mp.S[(k + 1) % 3, k] / mp.S[k, k]
            return _ref_uniaxial_stress(mp, 1 if test.startswith("tension") else -1, rate, t, T0,
                                        E=1 / mp.S[k, k], nu=nu, axis=k)
        if mp.m["eos"] != "none":
            return _ref_ortho_uniaxial_eos(mp, test, rate, t, T0)
        return _ref_ortho_uniaxial(mp, test, rate, t, T0)
    if test in ("tension", "compression"):
        return _ref_uniaxial_stress(mp, 1 if test == "tension" else -1, rate, t, T0)
    if test == "shear":
        return _ref_shear(mp, rate, t, T0)
    if test == "uniaxial_strain":
        return _ref_uniaxial_strain(mp, rate, t, T0)
    if test == "hydrostatic":
        return _ref_hydrostatic(mp, rate, t, T0)
    raise ValueError(test)


def _curve(**kw):
    """Curve dict of numpy arrays (failed_x kept as it is)."""
    out = {k: np.asarray(v, float) for k, v in kw.items() if k != "failed_x"}
    out["failed_x"] = kw.get("failed_x")
    return out


def _return_1d(f, q, k, hi):
    """Smallest d_gamma >= 0 such that q - k d_gamma = f(d_gamma) (bisection; f increasing or decreasing)."""
    g = lambda d: q - k * d - f(d)  # noqa: E731
    if g(0.0) <= 0:
        return 0.0
    lo_, hi_ = 0.0, hi
    if g(hi_) > 0:
        return hi_
    for _ in range(80):
        mid = 0.5 * (lo_ + hi_)
        if g(mid) > 0:
            lo_ = mid
        else:
            hi_ = mid
        if hi_ - lo_ <= 1e-14 * max(hi_, 1e-12):
            break
    return 0.5 * (lo_ + hi_)


def _ref_uniaxial_stress(mp: _Mat, sgn, rate, t, T0, E=None, nu=None, axis=None):
    """Uniaxial stress (lateral faces free): sigma = E (eps - eps_p), |sigma| = sigma_y(eps_p, rate, T,
    p = -sigma/3, D). E, nu, axis: modulus and Poisson ratio of the loaded axis of an orthotropic material
    (material axis axis).
    """
    if axis is None and not mp.ortho and (mp.m["eos"] != "none" or mp.m["network"] != "none") \
            and mp.tan_psi() == 0:                      # lateral equilibrium solved (EOS, network in parallel)
        return _ref_uniaxial_stress_eos(mp, sgn, rate, t, T0)
    E0 = mp.Eu if E is None else E
    nu = mp.nu if nu is None else nu
    lam = 1 + sgn * rate * t
    eps = np.log(lam)
    sig, ep, T, D, eeff = 0.0, 0.0, T0, 0.0, 0.0
    X, Y, TT, EP, DD = [0.0], [0.0], [T0], [0.0], [0.0]
    failed_x = None
    evo = _Evo(mp)
    partial = None
    for i in range(1, t.size):
        dt = t[i] - t[i - 1]
        de = eps[i] - eps[i - 1]
        E = E0 * mp.fE(T)                              # E(T) at the start of the step
        st = sig + E * de
        q = abs(st); sg = 1.0 if st >= 0 else -1.0

        def fy(d):
            """Flow stress after a plastic increment d."""
            return mp.flow(ep + d, d / dt, T, -sg * (q - E * d) / 3.0, D)
        dg = _return_1d(fy, q, E, q / E) if mp.m["hardening"] != "none" else 0.0
        sy = fy(dg) if dg > 0 else 0.0
        new = sg * (q - E * dg)
        p = -new / 3.0
        dsig = new - sig
        sig = new
        ep += dg
        T += mp.heat(sy, dg, mp.rho)
        D = mp.damage_increment(D, dg, dt, p, sy, T)
        dlat = -nu * dsig / E - 0.5 * sg * dg
        eeff += 2.0 / 3.0 * abs(de - dlat)
        D = mp.jc_np(D, 2.0 / 3.0 * abs(de - dlat), dt, -sig / 3.0, abs(sig), T)
        sm = None
        if axis is not None:
            sm = [0.0] * 6; sm[axis] = sig
        evo.step(mp.criterion(ep, D, max(sig, 0.0), sm), (sig - 0.5 * dsig) * de, eps[i])
        if evo.ini and evo.keep and sig < 0:          # the partial degradation makes the state non-uniaxial
            partial = "theory stops at damage initiation (uniaxial compression with compressive pressure kept)"
            break
        lam_ = math.exp(eps[i])                       # network stress in parallel (incompressible lateral stretch)
        sR = mp.net(np.diag([lam_, lam_ ** -0.5, lam_ ** -0.5]), ep, T)
        X.append(eps[i]); Y.append((1 - evo.D) * sig + sR[0, 0] - sR[1, 1]); TT.append(T); EP.append(ep)
        DD.append(evo.D if evo.ini else D)
        if mp.failed(ep, D, eeff, max(sig, 0.0), sm, evo=evo):
            failed_x = eps[i]
            break
    out = _curve(x=X, y=Y, T=TT, peeq=EP, dmg=DD, failed_x=failed_x)
    out["partial"], out["initiation_x"] = partial, evo.x_ini
    return out


def _ref_uniaxial_stress_eos(mp: _Mat, sgn, rate, t, T0):
    """Uniaxial stress with an equation of state or a network in parallel: hypoelastic deviator (+ radial
    return), pressure p(mu, E) of the EOS (tensile cut-off -T included; without EOS hypoelastic p = p_n - K d eps_v)
    and network stress of the current F; lateral strain eps_l such that the total lateral stress is 0 (no
    incompressibility assumption: near locking the network is balanced by a volume change). Uniaxial deviator
    diag(a, -a/2, -a/2), q = 3/2 |a|.
    """
    lam = 1 + sgn * rate * t
    eps = np.log(lam)
    a, ep, T, D, eeff, ev, en = 0.0, 0.0, T0, 0.0, 0.0, 0.0, 0.0
    sig, p_n = 0.0, 0.0
    X, Y, TT, EP, DD, P, QQ = [0.0], [0.0], [T0], [0.0], [0.0], [0.0], [0.0]
    failed_x, partial = None, None
    evo = _Evo(mp)
    plastic = mp.m["hardening"] != "none"
    elat, ex = 0.0, 0.0                               # lateral / axial log strains (network stress from F)

    def state(dl, de, dt):
        """Trial state for a lateral strain increment dl: (axial deviator a, pressure, d_gamma, sigma_y, d_eps_v)."""
        dv = de + 2 * dl
        ev1 = ev + dv
        mu = math.exp(-ev1) - 1
        vr = math.exp(ev1)
        if mp.m["eos"] == "none":                   # hypoelastic pressure (network in parallel without EOS)
            A_, B_ = p_n - mp.K * mp.fE(T) * dv, 0.0
        else:
            A_, B_ = mp.eos_split(mu)
        if B_:
            e_star = en + a * (de - dl) * vr - 0.5 * p_n * dv * vr
            pr = mp.eos_cut((A_ + B_ * e_star) / max(1 + 0.5 * B_ * dv * vr, 1e-6))
        else:
            pr = mp.eos_cut(A_)
        G = mp.G * mp.fE(T)
        a_tr = a + 2 * G * 2.0 / 3.0 * (de - dl)
        q_tr = 1.5 * abs(a_tr)
        sg_ = 1.0 if a_tr >= 0 else -1.0
        dg, sy = 0.0, 0.0
        if plastic:
            def fy(d):
                """Flow stress after a plastic increment d."""
                return mp.flow(ep + d, d / dt, T, pr, D)
            dg = _return_1d(fy, q_tr, 3 * G, q_tr / (3 * G))
            sy = fy(dg) if dg > 0 else 0.0
        a1 = sg_ * (q_tr - 3 * G * dg) / 1.5
        sR = mp.net(np.diag([math.exp(ex + de), math.exp(elat + dl), math.exp(elat + dl)]), ep + dg, T)
        return a1, pr, dg, sy, dv, sR

    for i in range(1, t.size):
        dt = t[i] - t[i - 1]
        de = eps[i] - eps[i - 1]
        lo, hi = -2.0 * abs(de) - 1e-12, 2.0 * abs(de) + 1e-12
        def g(d_):
            """Lateral stress (law + network) for a lateral strain increment d_."""
            st = state(d_, de, dt)
            return -0.5 * st[0] - st[1] + st[5][1, 1]
        for _ in range(40):                            # bracket widened (sudden loss of strength)
            glo = g(lo)
            if glo <= 0:
                break
            lo *= 2
        for _ in range(40):
            ghi = g(hi)
            if ghi > 0:
                break
            hi *= 2
        tol = 1e-13 * max(abs(de), 1e-12)
        side = 0
        for _ in range(100):                           # sigma_lat increasing in dl: Illinois (regula falsi)
            if hi - lo <= tol:
                break
            mid = hi - ghi * (hi - lo) / (ghi - glo) if ghi != glo else 0.5 * (lo + hi)
            if not lo < mid < hi:
                mid = 0.5 * (lo + hi)
            gm = g(mid)
            if gm > 0:
                hi, ghi = mid, gm
                if side == 1:
                    glo *= 0.5
                side = 1
            elif gm < 0:
                lo, glo = mid, gm
                if side == -1:
                    ghi *= 0.5
                side = -1
            else:
                lo = hi = mid
        dl = 0.5 * (lo + hi)
        a1, pr, dg, sy, dv, sR = state(dl, de, dt)
        new = a1 - pr
        vr = math.exp(ev + dv)
        en += 0.5 * (sig + new) * de * vr
        dsig = new - sig
        sig, a, p_n, ev = new, a1, pr, ev + dv
        elat, ex = elat + dl, ex + de
        ep += dg
        T += mp.heat(sy, dg, mp.rho)
        D = mp.damage_increment(D, dg, dt, pr, sy, T)
        eeff += 2.0 / 3.0 * abs(de - dl)
        D = mp.jc_np(D, 2.0 / 3.0 * abs(de - dl), dt, pr, 1.5 * abs(a), T)
        evo.step(mp.criterion(ep, D, max(sig, 0.0), None), (sig - 0.5 * dsig) * de, eps[i])
        if evo.ini and evo.keep and sig < 0:
            partial = "theory stops at damage initiation (uniaxial compression with compressive pressure kept)"
            break
        X.append(eps[i]); Y.append((1 - evo.D) * sig + sR[0, 0]); TT.append(T); EP.append(ep)
        DD.append(evo.D if evo.ini else D)
        P.append(pr); QQ.append(1.5 * abs(a))
        if mp.failed(ep, D, eeff, max(sig, 0.0), None, evo=evo):
            failed_x = eps[i]
            break
    out = _curve(x=X, y=Y, T=TT, peeq=EP, dmg=DD, failed_x=failed_x)
    out["partial"], out["initiation_x"] = partial, evo.x_ini
    return out


def _ref_shear(mp: _Mat, rate, t, T0):
    """Simple shear (v_x = gamma_dot y): hypoelasticity (Jaumann / Hughes-Winget rotation), J2 plasticity
    with radial return, or orthotropic elasticity in axes rotating with the material.
    """
    Lg = np.zeros((3, 3)); Lg[0, 1] = rate
    Dm = 0.5 * (Lg + Lg.T); W = 0.5 * (Lg - Lg.T)
    sig = np.zeros((3, 3)); Q = np.eye(3)
    ep, T, Dmg, eeff, evp, en = 0.0, T0, 0.0, 0.0, 0.0, 0.0
    X, Y, TT, EP, DD = [0.0], [0.0], [T0], [0.0], [0.0]
    failed_x = None
    I = np.eye(3)
    evo = _Evo(mp)
    for i in range(1, t.size):
        dt = t[i] - t[i - 1]
        R = np.linalg.solve(I - 0.5 * dt * W, I + 0.5 * dt * W)
        sig = R @ sig @ R.T
        de = Dm * dt
        s_old = sig.copy()
        if mp.ortho:
            Q = R @ Q
            em = Q.T @ de @ Q
            ev = np.array([em[0, 0], em[1, 1], em[2, 2], 2 * em[0, 1], 2 * em[1, 2], 2 * em[0, 2]])
            fe = mp.fE(T)
            ds = fe * (mp.C @ ev)
            dsm = np.array([[ds[0], ds[3], ds[5]], [ds[3], ds[1], ds[4]], [ds[5], ds[4], ds[2]]])
            sig = sig + Q @ dsm @ Q.T
            sm = Q.T @ sig @ Q
            if mp.m["hardening"] != "none":            # generalised return (mirror of ortho_return)
                p_ = -np.trace(sm) / 3
                sv = np.array([sm[0, 0], sm[1, 1], sm[2, 2], sm[0, 1], sm[1, 2], sm[0, 2]])
                if _mises6(sv) > mp.flow(ep, 0.0, T, p_, Dmg):
                    sv, dg = _ortho_return(mp, sv, ep, dt, T, p_, Dmg, fe)
                    sy_ = mp.flow(ep + dg, dg / dt, T, p_, Dmg)
                    ep += dg
                    T += mp.heat(sy_, dg, mp.rho)
                    Dmg = mp.damage_increment(Dmg, dg, dt, p_, sy_, T)
                    sm = np.array([[sv[0], sv[3], sv[5]], [sv[3], sv[1], sv[4]], [sv[5], sv[4], sv[2]]])
                    sig = Q @ sm @ Q.T
            s_mat = [sm[0, 0], sm[1, 1], sm[2, 2], sm[0, 1], sm[1, 2], sm[0, 2]]
            dev = de - np.trace(de) / 3 * I
            eeff += math.sqrt(2.0 / 3.0 * np.sum(dev * dev))
            Dmg = mp.jc_np(Dmg, math.sqrt(2.0 / 3.0 * np.sum(dev * dev)), dt, -np.trace(sig) / 3, _mises_t(sig), T)
            smax = float(np.linalg.eigvalsh(sig).max())
            evo.step(mp.criterion(ep, Dmg, smax, s_mat), 0.5 * float(np.sum((s_old + sig) * de)), rate * t[i])
            X.append(rate * t[i]); Y.append(evo.degrade(sig)[0, 1]); TT.append(T); EP.append(ep); DD.append(evo.D)
            if mp.failed(ep, Dmg, eeff, smax, s_mat, evo=evo):
                failed_x = rate * t[i]
                break
            continue
        fe = mp.fE(T)
        sig = sig + fe * (2 * mp.G * de + (mp.K - 2 * mp.G / 3) * np.trace(de) * I)
        if mp.m["eos"] != "none":                        # J = 1: pressure from the EOS (dilatancy, energy)
            A_, B_ = mp.eos_split(math.exp(evp) - 1)
            if B_ != 0.0:                                # Mie-Grueneisen: energy predictor (mirror of mat_update)
                po = -np.trace(s_old) / 3
                trd = np.trace(de)
                wd = float(np.sum((s_old + po * I) * (de - trd / 3 * I)))
                e_star = en + wd - 0.5 * po * trd
                pe = mp.eos_cut((A_ + B_ * e_star) / max(1 + 0.5 * B_ * trd, 1e-6))
            else:
                pe = mp.eos_cut(A_)
            sig = sig - np.trace(sig) / 3 * I - pe * I
        p = -np.trace(sig) / 3
        s = sig + p * I
        q = math.sqrt(1.5 * np.sum(s * s))
        dg = 0.0
        tps = mp.tan_psi()
        Kf = mp.K * fe
        if mp.m["hardening"] != "none" and q > 0:
            g3 = 3 * mp.G * fe
            dg = _return_1d(lambda d: mp.flow(ep + d, d / dt, T, p + Kf * d * tps, Dmg), q, g3, q / g3)
            if dg > 0:
                s = s * max(1 - g3 * dg / q, 0.0)
                sig = s - (p + Kf * dg * tps) * I
        sy = mp.flow(ep + dg, dg / dt, T, p + Kf * dg * tps, Dmg) if dg > 0 else 0.0
        evp += dg * tps
        p = p + Kf * dg * tps
        en += 0.5 * float(np.sum((s_old + sig) * de))     # internal energy (per initial volume, J = 1)
        ep += dg
        T += mp.heat(sy, dg, mp.rho)
        Dmg = mp.damage_increment(Dmg, dg, dt, p, sy, T)
        dev = de - np.trace(de) / 3 * I
        eeff += math.sqrt(2.0 / 3.0 * np.sum(dev * dev))
        Dmg = mp.jc_np(Dmg, math.sqrt(2.0 / 3.0 * np.sum(dev * dev)), dt, -np.trace(sig) / 3, _mises_t(sig), T)
        smax = float(np.linalg.eigvalsh(sig).max())
        evo.step(mp.criterion(ep, Dmg, smax), 0.5 * float(np.sum((s_old + sig) * de)), rate * t[i])
        Fs = np.eye(3); Fs[0, 1] = rate * t[i]
        X.append(rate * t[i]); Y.append(evo.degrade(sig)[0, 1] + mp.net(Fs, ep, T)[0, 1]); TT.append(T); EP.append(ep)
        DD.append(evo.D if evo.ini else Dmg)
        if mp.failed(ep, Dmg, eeff, smax, evo=evo):
            failed_x = rate * t[i]
            break
    out = _curve(x=X, y=Y, T=TT, peeq=EP, dmg=DD, failed_x=failed_x)
    out["initiation_x"] = evo.x_ini
    return out


def _mises_t(s):
    """Mises stress of a 3x3 tensor."""
    d = s - np.trace(s) / 3 * np.eye(3)
    return math.sqrt(1.5 * float(np.sum(d * d)))


def _mises6(s):
    """Mises stress of a Voigt 6-vector (11, 22, 33, 12, 23, 31)."""
    m = (s[0] + s[1] + s[2]) / 3
    return math.sqrt(1.5 * ((s[0] - m) ** 2 + (s[1] - m) ** 2 + (s[2] - m) ** 2 + 2 * (s[3] ** 2 + s[4] ** 2 + s[5] ** 2)))


def _mdot6(a, b):
    """Mises-type inner product of two Voigt 6-vectors (3/2 dev(a) : dev(b))."""
    ma, mb = a[:3].mean(), b[:3].mean()
    return 1.5 * (float((a[:3] - ma) @ (b[:3] - mb)) + 2 * float(a[3:] @ b[3:]))


def _ortho_return(mp: _Mat, st, ep, dt, T, p, D, fe=1.0):
    """J2 plasticity + orthotropic elasticity: sigma = sigma_tr - d_gamma C : N(sigma), q(sigma) = sigma_y
    (fixed point on N); fe = E(T)/E0 scales C.
    """
    sk, dg = st.copy(), 0.0
    eos = mp.m["eos"] != "none"                          # (mirror of the solver: p(d_gamma), EOS kept)
    m0 = st[:3].mean()
    cv = 0.0
    for _ in range(30):
        m = sk[:3].mean()
        dv = sk.copy(); dv[:3] -= m
        q = _mises6(sk)
        if q <= 0:
            break
        ne = np.r_[1.5 * dv[:3] / q, 3.0 * dv[3:] / q]
        cn = fe * (mp.C @ ne)
        cv = 0.0 if eos else float(cn[:3].mean())
        hi = _mdot6(st, cn) / max(_mdot6(cn, cn), 1e-300)      # minimum of q along the line
        if hi <= 0:
            break
        lo = 0.0
        for _ in range(80):
            d = 0.5 * (lo + hi)
            if _mises6(st - d * cn) - mp.flow(ep + d, d / dt, T, p + d * cv, D) > 0:
                lo = d
            else:
                hi = d
            if hi - lo <= 1e-13 * max(hi, 1e-12):
                break
        dg = 0.5 * (lo + hi)
        sn = st - dg * cn
        done = np.max(np.abs(sn - sk)) <= 1e-10 * max(np.max(np.abs(st)), 1.0)
        sk = sn
        if done:
            break
    if eos:
        sk = sk.copy(); sk[:3] += m0 - sk[:3].mean()
    return sk, dg


def _pressure(mp: _Mat, mu, en, lnJ):
    """Pressure: EOS (with energy for Mie-Grueneisen) or hypoelasticity p = -K ln J."""
    sp = mp.eos_split(mu)
    if sp is None:
        return -mp.K * lnJ
    return mp.eos_cut(sp[0] + sp[1] * en)


def _ref_uniaxial_strain(mp: _Mat, rate, t, T0):
    """Uniaxial strain (eps33 only): p = EOS(mu, E), q = min(q + 2G |d_eps33|, sigma_y(eps_p, rate, T, p, D)),
    sigma33 = -p - 2q/3; energy E = integral of sigma : d_eps V/V0 (Mie-Grueneisen, semi-implicit fixed point).
    """
    lam = 1 - rate * t
    lnJ = np.log(lam)
    q, ep, T, D, en, eeff, s33_old, evp, p_old = 0.0, 0.0, T0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    X, Y, P, QQ, TT, DD = [0.0], [0.0], [0.0], [0.0], [T0], [0.0]
    failed_x = None
    evo = _Evo(mp)
    tps = mp.tan_psi()
    for i in range(1, t.size):
        dt = t[i] - t[i - 1]
        de = lnJ[i] - lnJ[i - 1]                          # < 0
        mu = math.exp(evp) / lam[i] - 1                  # (plastic dilatancy removed)
        fe = mp.fE(T)                                    # E(T)/E0 at the start of the step
        g3, Kf = 3 * mp.G * fe, mp.K * fe
        qt = q + 2 * mp.G * fe * abs(de)
        sp = mp.eos_split(mu)
        vr = lam[i]                                      # V / V0
        if sp is not None and sp[1] != 0.0:              # Mie-Grueneisen: energy predictor (mirror of mat_update)
            A_, B_ = sp
            e_star = en - 2.0 / 3.0 * q * de * vr - 0.5 * p_old * de * vr
            pr0 = mp.eos_cut((A_ + B_ * e_star) / max(1 + 0.5 * B_ * de * vr, 1e-6))
        elif sp is None and (mp.TmE > 0 or mp.rich is not None):                # hypoelastic with E(T): incremental pressure
            pr0 = p_old - Kf * de
        else:
            pr0 = _pressure(mp, mu, en, lnJ[i] - evp)
        dg = 0.0
        if mp.m["hardening"] != "none":
            dg = _return_1d(lambda d: mp.flow(ep + d, d / dt, T, pr0 + Kf * d * tps, D), qt, g3, qt / g3)
        pr = pr0 + Kf * dg * tps
        qn = qt - g3 * dg
        s33 = -pr - 2.0 / 3.0 * qn
        e_new = en + vr * 0.5 * (s33_old + s33) * de
        sy = mp.flow(ep + dg, dg / dt, T, pr, D) if dg > 0 else 0.0
        dw = 0.5 * (s33_old + s33) * de
        q, en, s33_old, p_old = qn, e_new, s33, pr
        ep += dg
        evp += dg * tps
        T += mp.heat(sy, dg, mp.rho / lam[i])
        D = mp.damage_increment(D, dg, dt, pr, sy, T)
        eeff += 2.0 / 3.0 * abs(de)
        D = mp.jc_np(D, 2.0 / 3.0 * abs(de), dt, pr, q, T)
        smax = max(-pr + q / 3.0, 0.0)
        evo.step(mp.criterion(ep, D, smax), dw, lnJ[i])
        st = evo.degrade(np.diag([-pr + q / 3.0, -pr + q / 3.0, s33]))
        pt = -np.trace(st) / 3
        qt = abs(st[0, 0] - st[2, 2])
        st = st + mp.net(np.diag([1.0, 1.0, lam[i]]), ep, T)
        X.append(lnJ[i]); Y.append(st[2, 2]); P.append(pt); QQ.append(qt); TT.append(T)
        DD.append(evo.D if evo.ini else D)
        if mp.failed(ep, D, eeff, smax, evo=evo):
            failed_x = lnJ[i]
            break
    out = _curve(x=X, y=Y, p=P, q=QQ, T=TT, dmg=DD, failed_x=failed_x)
    out["initiation_x"] = evo.x_ini
    return out


def _ref_hydrostatic(mp: _Mat, rate, t, T0=0.0):
    """Hydrostatic compression: p(mu) of the equation of state (integrated Mie-Grueneisen isentrope)."""
    J = (1 - rate * t) ** 3
    lnJ = np.log(J)
    en, p = 0.0, 0.0
    X, Y = [0.0], [0.0]
    for i in range(1, t.size):
        mu = 1 / J[i] - 1
        dln = lnJ[i] - lnJ[i - 1]
        sp = mp.eos_split(mu)
        if sp is not None and sp[1] != 0.0:              # E = E0 - (p0 + p1)/2 dlnJ . J
            A_, B_ = sp
            e_star = en - 0.5 * J[i] * p * dln
            pn = mp.eos_cut((A_ + B_ * e_star) / max(1 + 0.5 * B_ * J[i] * dln, 1e-6))
            en = e_star - 0.5 * J[i] * pn * dln
        else:
            pn = _pressure(mp, mu, en, lnJ[i]) * (mp.fE(T0) if sp is None else 1.0)   # no heating
        p = pn
        X.append(mu); Y.append(p)
    return _curve(x=X, y=Y, failed_x=None)


def _ref_ortho_uniaxial(mp: _Mat, test, rate, t, T0):
    """Orthotropic, uniaxial stress along a material axis: sigma = E_k(T0) eps (hypoelastic, no heating)."""
    k = 1 if test.endswith("_2") else 0
    sgn = 1 if test.startswith("tension") else -1
    eps = np.log(1 + sgn * rate * t)
    Ek = mp.fE(T0) / mp.S[k, k]
    X, Y, DD = [0.0], [0.0], [0.0]
    failed_x, eeff = None, 0.0
    evo = _Evo(mp)
    partial = None
    Do = 0.0
    for i in range(1, t.size):
        s = Ek * eps[i]
        dsig = Ek * (eps[i] - eps[i - 1])
        dev_ = mp.S[:3, k] * dsig / mp.fE(T0)
        dev_ = dev_ - dev_.mean()
        eeff += math.sqrt(2.0 / 3.0 * float(dev_ @ dev_))
        Do = mp.jc_np(Do, math.sqrt(2.0 / 3.0 * float(dev_ @ dev_)), t[i] - t[i - 1], -s / 3, abs(s), mp.T0)
        sm = [0.0] * 6
        sm[k] = s
        evo.step(mp.criterion(0.0, Do, max(s, 0.0), sm), (s - 0.5 * dsig) * (eps[i] - eps[i - 1]), eps[i])
        if evo.ini and evo.keep and s < 0:
            partial = "theory stops at damage initiation (uniaxial compression with compressive pressure kept)"
            break
        X.append(eps[i]); Y.append((1 - evo.D) * s); DD.append(evo.D if evo.ini else Do)
        if mp.failed(0.0, Do, eeff, max(s, 0.0), sm, evo=evo):
            failed_x = eps[i]
            break
    out = _curve(x=X, y=Y, dmg=DD, failed_x=failed_x)
    out["partial"], out["initiation_x"] = partial, evo.x_ini
    return out


def _ref_ortho_uniaxial_eos(mp: _Mat, test, rate, t, T0):
    """Orthotropic + EOS (+ J2 plasticity) in uniaxial stress along a material axis (mirror of the solver):
    sigma_tr = sigma_n + C : d_eps, pressure replaced by the EOS pressure p(mu, E), plastic return
    (_ortho_return); lateral strains (2x2 Newton) such that sigma_lat = 0.
    """
    k = 1 if test.endswith("_2") else 0
    lat = [j for j in range(3) if j != k]
    sgn = 1 if test.startswith("tension") else -1
    eps = np.log(1 + sgn * rate * t)
    sig = np.zeros(6)
    ev, en, ep, T, Dh, eeff = 0.0, 0.0, 0.0, T0, 0.0, 0.0
    X, Y, P, QQ, TT, DD = [0.0], [0.0], [0.0], [0.0], [T0], [0.0]
    failed_x, partial = None, None
    evo = _Evo(mp)
    plastic = mp.m["hardening"] != "none"

    def step(dl, de, dt):
        """Trial state for the lateral strain increments dl: (stress, d_gamma, d_eps_v, pressure)."""
        d = np.zeros(6); d[k] = de; d[lat[0]], d[lat[1]] = dl
        dv = float(d[:3].sum())
        ev1 = ev + dv
        mu, vr = math.exp(-ev1) - 1, math.exp(ev1)
        st = sig + mp.fE(T) * (mp.C @ d)
        A_, B_ = mp.eos_split(mu)
        if B_:
            pn = -float(sig[:3].mean())
            dvd = d.copy(); dvd[:3] -= dv / 3
            sd = sig.copy(); sd[:3] += pn
            e_star = en + float(sd[:3] @ dvd[:3] + sd[3:] @ dvd[3:]) * vr - 0.5 * pn * dv * vr
            pr = mp.eos_cut((A_ + B_ * e_star) / max(1 + 0.5 * B_ * dv * vr, 1e-6))
        else:
            pr = mp.eos_cut(A_)
        st[:3] += -st[:3].mean() - pr
        dg = 0.0
        if plastic and _mises6(st) > 0:
            q0 = _mises6(st)
            if q0 > mp.flow(ep, 0.0, T, pr, Dh):
                st, dg = _ortho_return(mp, st, ep, dt, T, pr, Dh, mp.fE(T))
        return st, dg, dv, pr

    dl = np.zeros(2)
    for i in range(1, t.size):
        dt = t[i] - t[i - 1]
        de = eps[i] - eps[i - 1]
        r = mp.S[lat, k] / mp.S[k, k]
        dl = r * de if i == 1 else dl                     # start: elastic ratio / previous step
        for _ in range(12):                               # Newton on (sigma_jj, sigma_ll) = 0
            st, *_ = step(dl, de, dt)
            res = st[lat]
            if np.max(np.abs(res)) <= 1e-9 * max(abs(st[k]), 1.0):
                break
            h = 1e-6 * max(abs(de), 1e-12)
            Jm = np.zeros((2, 2))
            for c in range(2):
                e_ = dl.copy(); e_[c] += h
                Jm[:, c] = (step(e_, de, dt)[0][lat] - res) / h
            try:
                dl = dl - np.linalg.solve(Jm, res)
            except np.linalg.LinAlgError:
                break
        st, dg, dv, pr = step(dl, de, dt)
        d = np.zeros(6); d[k] = de; d[lat[0]], d[lat[1]] = dl
        vr = math.exp(ev + dv)
        en += 0.5 * float((sig[:3] + st[:3]) @ d[:3]) * vr
        dsig = st[k] - sig[k]
        dev_ = d[:3] - dv / 3
        eeff += math.sqrt(2.0 / 3.0 * float(dev_ @ dev_))
        sy = mp.flow(ep + dg, dg / dt, T, pr, Dh) if dg > 0 else 0.0
        ep += dg
        T += mp.heat(sy, dg, mp.rho)
        Dh = mp.jc_np(Dh, math.sqrt(2.0 / 3.0 * float(dev_ @ dev_)), dt, pr, _mises6(st), T)
        sig, ev = st, ev + dv
        s_ = float(sig[k])
        evo.step(mp.criterion(ep, Dh, max(s_, 0.0), list(sig)), (s_ - 0.5 * dsig) * de, eps[i])
        if evo.ini and evo.keep and s_ < 0:
            partial = "theory stops at damage initiation (uniaxial compression with compressive pressure kept)"
            break
        X.append(eps[i]); Y.append((1 - evo.D) * s_); P.append(pr); QQ.append(_mises6(sig)); TT.append(T)
        DD.append(evo.D if evo.ini else Dh)
        if mp.failed(ep, Dh, eeff, max(s_, 0.0), list(sig), evo=evo):
            failed_x = eps[i]
            break
    out = _curve(x=X, y=Y, T=TT, dmg=DD, failed_x=failed_x)
    out["partial"], out["initiation_x"] = partial, evo.x_ini
    return out


def _hyper_stress(mp: _Mat, F, eos_state=None):
    """Hyperelastic Cauchy stress; with an EOS the pressure K (J - 1) is replaced by the EOS pressure
    (mu = 1/J - 1; Mie-Grueneisen: energy E predicted as in the solver, eos_state = (E_n, sigma_n, F_n)).
    """
    s = _hyper_stress_k(mp, F)
    if mp.m["eos"] == "none":
        return s
    J = float(np.linalg.det(F))
    mu = 1.0 / J - 1.0
    A_, B_ = mp.eos_split(mu)
    sd = s - np.trace(s) / 3 * np.eye(3)
    if B_ and eos_state is not None:
        en, s_n, F_n = eos_state
        Lg = (F - F_n) @ np.linalg.inv(0.5 * (F + F_n))
        de = 0.5 * (Lg + Lg.T)
        tr = float(np.trace(de))
        vr = 1.0 / J
        p_n = -float(np.trace(s_n)) / 3
        e_star = en + float(np.sum((s_n + p_n * np.eye(3)) * (de - tr / 3 * np.eye(3)))) * vr - 0.5 * p_n * tr * vr
        pr = mp.eos_cut((A_ + B_ * e_star) / max(1 + 0.5 * B_ * tr * vr, 1e-6))
    else:
        pr = mp.eos_cut(A_)
    return sd - pr * np.eye(3)


def _hyper_stress_k(mp: _Mat, F):
    """Hyperelastic Cauchy stress of the deformation gradient F with the volumetric term K (J - 1)."""
    J = float(np.linalg.det(F))
    el = mp.m["elasticity"]
    Tm = matlib.hyper_dev_stress(el, mp.p["elasticity"], F, getattr(mp, "hmaster", None))
    return Tm + mp.K * (J - 1) * np.eye(3)


def _ref_hyper(mp: _Mat, test, rate, t):
    """Hyperelasticity (closed forms): uniaxial stress (lateral stretch such that sigma22 = 0), simple shear,
    hydrostatic compression; failure / initiation (sigma1, eps_eff) and damage evolution on the effective stress
    (W = integral of sigma_eff : d_eps).
    """
    X, Y, DD, P, QQ = [], [], [], [], []
    evo = _Evo(mp)
    eeff, failed_x, partial = 0.0, None, None
    s_old, F_old = np.zeros((3, 3)), np.eye(3)
    ll = 1.0
    Dh, t_prev = 0.0, 0.0
    en, sd_old = 0.0, np.zeros((3, 3))                    # internal energy / V0 (Mie-Grueneisen)
    for ti in t[:: max(1, t.size // 1500)]:
        if test in ("tension", "compression"):
            lam = 1 + (1 if test == "tension" else -1) * rate * ti
            st_ = (en, sd_old, F_old)
            g = lambda l_: _hyper_stress(mp, np.diag([lam, l_, l_]), st_)[1, 1]  # noqa: E731
            # root of sigma22(lambda_l) = 0 near the previous value (bracket widened step by step: with an
            # EOS, sigma22 is not monotonic far from the solution)
            lo, hi, w = ll, ll, 1e-3
            glo = ghi = g(ll)
            while glo > 0 and w < 1.0:
                lo = ll * (1 - w); glo = g(lo); w *= 2
            w = 1e-3
            while ghi <= 0 and w < 4.0:
                hi = ll * (1 + w); ghi = g(hi); w *= 2
            for _ in range(70):
                mid = 0.5 * (lo + hi)
                if g(mid) > 0:
                    hi = mid
                else:
                    lo = mid
            ll = 0.5 * (lo + hi)
            F = np.diag([lam, ll, ll])
            x = math.log(lam)
        elif test == "shear":
            F = np.eye(3); F[0, 1] = rate * ti
            x = rate * ti
        elif test == "hydrostatic":
            F = (1 - rate * ti) * np.eye(3)
            x = 1 / (1 - rate * ti) ** 3 - 1
        else:
            F = np.diag([1.0, 1.0, 1 - rate * ti])
            x = math.log(1 - rate * ti)
        s = _hyper_stress(mp, F, (en, sd_old, F_old))
        Lg = (F - F_old) @ np.linalg.inv(0.5 * (F + F_old))     # strain increment (midpoint)
        de = 0.5 * (Lg + Lg.T)
        dev = de - np.trace(de) / 3 * np.eye(3)
        eeff += math.sqrt(2.0 / 3.0 * float(np.sum(dev * dev)))
        Dh = mp.jc_np(Dh, math.sqrt(2.0 / 3.0 * float(np.sum(dev * dev))), ti - t_prev, -np.trace(s) / 3,
                      _mises_t(s), mp.T0)
        t_prev = ti
        smax = float(np.linalg.eigvalsh(s).max())
        evo.step(mp.criterion(0.0, Dh, smax), 0.5 * float(np.sum((s_old + s) * de)), x)
        s_old, F_old = s, F
        if evo.ini and evo.keep and np.trace(s) < 0 and test in ("tension", "compression"):
            partial = "theory stops at damage initiation (uniaxial compression with compressive pressure kept)"
            break
        st = evo.degrade(s)
        en += 0.5 * float(np.sum((sd_old + st) * de)) * float(np.linalg.det(F))   # V/V0 = J
        sd_old = st
        y = {"tension": st[0, 0], "compression": st[0, 0], "shear": st[0, 1], "hydrostatic": -np.trace(st) / 3,
             "uniaxial_strain": st[2, 2]}[test]
        X.append(x); Y.append(y); DD.append(evo.D if evo.ini else Dh)
        P.append(-float(np.trace(st)) / 3); QQ.append(_mises_t(st))
        if mp.failed(0.0, Dh, eeff, smax, evo=evo):
            failed_x = x
            break
    out = _curve(x=X, y=Y, dmg=DD, p=P, q=QQ, failed_x=failed_x)
    out["partial"], out["initiation_x"] = partial, evo.x_ini
    return out


def jh2_surfaces(spec: dict, pmax: float, n: int = 200) -> dict:
    """Intact and fractured strengths of the ceramic models (q as a function of p, reference rate);
    Drucker-Prager: initial strength line (both curves).
    """
    mp = _Mat(spec)
    ph = mp.p["hardening"]
    if mp.m["hardening"] == "drucker_prager":
        tb = math.tan(math.radians(ph["beta"]))
        pmin = -ph["d0"] / tb if tb > 0 else -pmax
        p = np.linspace(pmin, pmax, n)
        qd = np.maximum(ph["d0"] + p * tb, 0.0)
        if ph["qmax"] > 0:
            qd = np.minimum(qd, ph["qmax"])
        return {"p": p, "intact": qd, "fractured": qd}
    T = ph["T"]
    p = np.linspace(-T, pmax, n)
    return {"p": p, "intact": np.array([mp.ceramic_strength(x, 0.0, "intact") for x in p]),
            "fractured": np.array([mp.ceramic_strength(x, 1.0, "fractured") for x in p])}


# ======================================================================
# Test campaign
# ======================================================================
def deviation(fe: dict, ref: dict, rms: bool = False, key: str = "y", base: float = 0.0) -> float:
    """Deviation |sigma_FE - sigma_theory| relative to the maximum of |sigma_theory| (FE points before failure):
    maximum, or root mean square (rms); key: other quantity compared ("dmg", "T": base = T0).
    """
    if fe["x"].size < 2 or ref["x"].size < 2 or key not in ref or key not in fe:
        return float("nan")
    if ref[key].size != ref["x"].size or fe[key].size != fe["x"].size:
        return float("nan")
    xr, yr = ref["x"], ref[key] - base
    o = np.argsort(xr)
    xr, yr = xr[o], yr[o]
    m = (fe["x"] >= xr[0]) & (fe["x"] <= xr[-1])
    if not m.any():
        return float("nan")
    yi = np.interp(fe["x"][m], xr, yr)
    scale = max(float(np.abs(yr).max()), 1e-30)
    if key != "y" and scale < 1e-6:                 # quantity stayed ~zero: no relative deviation
        return 0.0
    d = np.abs(fe[key][m] - base - yi) / scale
    return float(np.sqrt(np.mean(d * d))) if rms else float(d.max())


def solver_error_hint(msg: str) -> str:
    """Error message of the solver, with the most likely explanation when the model is unknown to the
    executable (solver compiled before the model was added).
    """
    low = msg.lower()
    if "unknown" in low and ("model" in low or "category" in low) or "parameters expected" in low:
        return (msg.strip() + " — the solver executable does not know this model: it was compiled before the "
                "model was added; recompile build/ (and rebuild the VUMAT executables if any)")
    return msg


def run_plan(spec: dict, plan: dict, exe=None, progress=None) -> list[dict]:
    """Tests of the plan: [{test, rate, T, fe, ref, dev, ...}] (optional progress(i, n, text))."""
    jobs = [(test, r, T) for test in plan["tests"] for r, T in runs_of(plan)]
    out = []
    for i, (test, r, T) in enumerate(jobs):
        eps = float(plan["strain"][test]) if test in plan.get("strain", {}) else _default_strain(_Mat(spec), test)
        if progress:
            progress(i, len(jobs), f"{TESTS[test]}, ε̇ = {r:g} /s, T = {T:g} K")
        ref = reference(spec, test, r, T, eps)
        if ref["failed_x"] is not None and abs(ref["failed_x"]) < 0.8 * eps:
            eps = 1.3 * abs(ref["failed_x"])             # predicted failure: narrowed range (resolution)
            ref = reference(spec, test, r, T, eps)
        try:
            fe = run_fe(spec, test, r, T, eps, exe=exe)
            err = None
        except Exception as exc:  # noqa: BLE001
            fe, err = None, solver_error_hint(str(exc))
        out.append({"test": test, "rate": r, "T": T, "fe": fe, "ref": ref, "error": err, "strain": eps,
                    "dev": deviation(fe, ref) if fe is not None else float("nan"),
                    "rms": deviation(fe, ref, rms=True) if fe is not None else float("nan"),
                    "dev_dmg": deviation(fe, ref, key="dmg") if fe is not None else float("nan"),
                    "dev_T": deviation(fe, ref, key="T", base=T) if fe is not None else float("nan")})
    if progress:
        progress(len(jobs), len(jobs), "done")
    return out


def summary(results: list[dict]) -> str:
    """Text table of the results of a campaign (deviations, failure abscissae, notes)."""
    lines = ["test                                   rate (1/s)   T (K)    σ deviation rms / max   D / ΔT max   "
             "failure x (FE / theory)"]
    for r in results:
        fe, ref = r["fe"], r["ref"]
        if fe is None:
            lines.append(f"{TESTS[r['test']]:<38} {r['rate']:<12.4g} {r['T']:<8.4g} solver error: {r['error']}")
            continue
        if fe["failed_x"] is None:
            fx = "—"
        else:                                             # between the last active frame and the next one
            fx = f"{fe['x'][-1]:.4g}…{fe['failed_x']:.4g}" if fe["x"].size else f"{fe['failed_x']:.4g}"
        rx = "—" if ref["failed_x"] is None else f"{ref['failed_x']:.4g}"
        aux = "/".join("  — " if not np.isfinite(r.get(k, np.nan)) else f"{100 * r[k]:4.1f}"
                       for k in ("dev_dmg", "dev_T")) + " %"
        lines.append(f"{TESTS[r['test']]:<38} {r['rate']:<12.4g} {r['T']:<8.4g} {100 * r['rms']:6.2f} % / "
                     f"{100 * r['dev']:6.2f} %      {aux:<12} {fx} / {rx}")
    notes = sorted({r["ref"].get("partial") for r in results if r["ref"].get("partial")})
    if any(r["ref"].get("initiation_x") is not None for r in results):
        lines.append("")
        for r in results:
            xi = r["ref"].get("initiation_x")
            if xi is not None:
                lines.append(f"damage initiation (theory) {TESTS[r['test']]}, {r['rate']:g} /s, {r['T']:g} K: x = {xi:.4g}")
    lines += [f"note: {n}" for n in notes]
    return "\n".join(lines)


def export_csv(results: list[dict], path) -> None:
    """FE and theoretical curves (x, y columns per test)."""
    cols, names = [], []
    for r in results:
        tag = f"{r['test']}_rate{r['rate']:g}_T{r['T']:g}"
        for src in ("fe", "ref"):
            c = r[src]
            if c is None:
                continue
            cols += [c["x"], c["y"]]
            names += [f"{tag}_{src}_x", f"{tag}_{src}_y"]
    n = max((len(c) for c in cols), default=0)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(";".join(names) + "\n")
        for i in range(n):
            fh.write(";".join(f"{c[i]:.8g}" if i < len(c) else "" for c in cols) + "\n")


# ======================================================================
# Formulas of the theoretical response (displayed with the curves)
# ======================================================================
def _num(v) -> str:
    """Readable number (x 10^n) for the HTML display."""
    v = float(v)
    if v == 0:
        return "0"
    e = int(math.floor(math.log10(abs(v))))
    if -3 <= e <= 4:
        return f"{v:.4g}"
    m = v / 10 ** e
    return f"{m:.4g}·10<sup>{e}</sup>"


def _params(mp: _Mat, cat: str) -> str:
    """HTML list of the parameters of the model of a category (grey text)."""
    m = mp.m[cat]
    if m == "none":
        return ""
    labels = {p: (lab, unit) for p, lab, unit, _ in matlib.model_params(cat, m)}
    items = []
    for k, v in mp.p[cat].items():
        if k not in labels:
            continue
        unit = labels[k][1]
        if unit == "choice":
            continue
        if unit == "table":
            items.append(f"{len(v)} tabulated points")
            continue
        items.append(f"{k} = {_num(v)}" + ("" if unit in ("-", "") else f" {unit}"))
    return "<span style='color:#777'>(" + ", ".join(items) + ")</span>" if items else ""


def formulas(spec: dict, test: str, kind: str = "main") -> str:
    """Formulas (HTML) used for the theoretical response of the test (plot kind)."""
    mp = _Mat(spec)
    L = []
    h = lambda t: L.append(f"<p style='margin:6px 0 2px 0'><b>{t}</b></p>")  # noqa: E731
    eq = lambda t: L.append(f"<p style='margin:1px 0 1px 14px; font-family:serif; font-size:13px'>{t}</p>")  # noqa: E731
    box = matlib.flow_formula_html(spec)
    if box:
        L.append(box)
    h(f"{TESTS[test]} — kinematics")
    if test in ("tension", "compression", "tension_2", "compression_2"):
        s = "+" if test.startswith("tension") else "−"
        ax = "2" if test.endswith("_2") else "1"
        eq(f"uniaxial stress along {ax}: &nbsp; σ = σ<sub>{ax}{ax}</sub> e<sub>{ax}</sub>⊗e<sub>{ax}</sub>, "
           f"lateral faces free (σ<sub>lat</sub> = 0)")
        eq(f"ε = ln(1 {s} ė<sub>0</sub> t), &nbsp; ε̇ = ė<sub>0</sub> / (1 {s} ė<sub>0</sub> t) &nbsp; "
           f"(nominal rate ė<sub>0</sub> imposed by the face velocity)")
        if not mp.hyper and not (mp.ortho and mp.m["hardening"] == "none"):
            eq("pressure set by equilibrium: &nbsp; p = −σ / 3")
    elif test == "shear":
        eq("simple shear: &nbsp; v<sub>1</sub> = γ̇ x<sub>2</sub>, &nbsp; γ = γ̇ t, &nbsp; "
           "D<sub>12</sub> = W<sub>12</sub> = γ̇ / 2, &nbsp; J = 1")
        if not mp.hyper:
            eq("objective (Jaumann) rate, Hughes-Winget rotation: &nbsp; σ ← R σ R<sup>T</sup>, &nbsp; "
               "R = (I − ½ W Δt)<sup>−1</sup>(I + ½ W Δt)")
    elif test == "uniaxial_strain":
        eq("ε<sub>33</sub> = ln(1 − ė<sub>0</sub> t), &nbsp; ε<sub>11</sub> = ε<sub>22</sub> = 0, &nbsp; "
           "J = e<sup>ε<sub>33</sub></sup>, &nbsp; μ = 1/J − 1")
        eq("σ<sub>33</sub> = −p − ⅔ q, &nbsp; σ<sub>11</sub> = σ<sub>22</sub> = −p + ⅓ q")
    elif test == "hydrostatic":
        eq("J = (1 − ė<sub>0</sub> t)<sup>3</sup>, &nbsp; μ = ρ/ρ<sub>0</sub> − 1 = 1/J − 1, &nbsp; deviator s = 0")
    # elasticity
    el = mp.m["elasticity"]
    h("Elasticity " + _params(mp, "elasticity"))
    if el in ("isotropic", "richeton"):
        eq("σ̇ = λ tr(D) I + 2G D, &nbsp; G = E / 2(1+ν), &nbsp; K = E / 3(1−2ν), &nbsp; λ = K − ⅔G")
        eq(f"G = {_num(mp.G)} Pa, &nbsp; K = {_num(mp.K)} Pa")
        if test in ("tension", "compression"):
            eq(f"uniaxial: &nbsp; σ = E<sub>u</sub> (ε − ε<sub>p</sub>), &nbsp; E<sub>u</sub> = 9K<sub>v</sub>G / "
               f"(3K<sub>v</sub> + G) = {_num(mp.Eu)} Pa &nbsp; (K<sub>v</sub>: bulk modulus of the EOS at μ = 0)")
    elif el in matlib.HYPER:
        if el == "neo_hooke":
            eq("σ = (μ / J) dev(B̄) + K (J − 1) I, &nbsp; B̄ = J<sup>−2/3</sup> F F<sup>T</sup>")
        elif el == "mooney_rivlin":
            eq("σ = (2 / J) dev[(C<sub>10</sub> + Ī<sub>1</sub> C<sub>01</sub>) B̄ − C<sub>01</sub> B̄<sup>2</sup>] "
               "+ K (J − 1) I, &nbsp; B̄ = J<sup>−2/3</sup> F F<sup>T</sup>")
        elif el.startswith("ogden"):
            n = 2 if el == "ogden2" else 3
            eq(f"W = Σ<sub>i=1..{n}</sub> (2μ<sub>i</sub>/α<sub>i</sub><sup>2</sup>) (λ̄<sub>1</sub><sup>α<sub>i</sub></sup> + "
               "λ̄<sub>2</sub><sup>α<sub>i</sub></sup> + λ̄<sub>3</sub><sup>α<sub>i</sub></sup> − 3), &nbsp; "
               "λ̄<sub>a</sub><sup>2</sup>: eigenvalues of B̄ = J<sup>−2/3</sup> F F<sup>T</sup>")
            eq("σ = Σ<sub>a</sub> τ<sub>a</sub>/J n<sub>a</sub>⊗n<sub>a</sub> + K (J − 1) I, &nbsp; τ<sub>a</sub> = "
               "Σ<sub>i</sub> (2μ<sub>i</sub>/α<sub>i</sub>)(λ̄<sub>a</sub><sup>α<sub>i</sub></sup> − ⅓ Σ<sub>b</sub> "
               "λ̄<sub>b</sub><sup>α<sub>i</sub></sup>), &nbsp; μ<sub>0</sub> = Σ μ<sub>i</sub>")
        else:
            w1 = {"yeoh": "W = C<sub>10</sub>(Ī<sub>1</sub>−3) + C<sub>20</sub>(Ī<sub>1</sub>−3)<sup>2</sup> + "
                          "C<sub>30</sub>(Ī<sub>1</sub>−3)<sup>3</sup> &nbsp; (μ<sub>0</sub> = 2C<sub>10</sub>)",
                  "gent": "W = −(μ J<sub>m</sub>/2) ln(1 − (Ī<sub>1</sub>−3)/J<sub>m</sub>), &nbsp; ∂W/∂Ī<sub>1</sub> = "
                          "μ / 2(1 − (Ī<sub>1</sub>−3)/J<sub>m</sub>) &nbsp; (locking at Ī<sub>1</sub> − 3 = J<sub>m</sub>)",
                  "arruda_boyce": "W = μ Σ<sub>i=1..5</sub> C<sub>i</sub>/λ<sub>m</sub><sup>2i−2</sup> (Ī<sub>1</sub><sup>i</sup>"
                                  " − 3<sup>i</sup>), &nbsp; C<sub>i</sub> = ½, 1/20, 11/1050, 19/7000, 519/673750 "
                                  "(eight-chain series)",
                  "tabular_hyper": "W(Ī<sub>1</sub>) from the uniaxial master curve T(λ) (nominal stress, "
                                   "incompressible): ∂W/∂Ī<sub>1</sub> = T(λ) / 2(λ − λ<sup>−2</sup>), &nbsp; λ: "
                                   "stretch of the tabulated branch with λ<sup>2</sup> + 2/λ = Ī<sub>1</sub>; T(λ) "
                                   "interpolated linearly, power trend beyond the last point"}[el]
            eq(w1)
            if el == "tabular_hyper":
                hm = mp.hmaster
                br = "tension" if hm["branch"] > 0 else "compression"
                eq(f"master curve: {br} branch, {hm['u'].size - 1} points up to |λ − 1| = {hm['u'][-1]:.4g}, trend "
                   f"exponent b = {hm['b']:.4g}; the other loadings (the other uniaxial sense, shear, biaxial) "
                   "follow from W(Ī<sub>1</sub>); exact on the tabulated branch for K ≫ μ<sub>0</sub>")
            eq("σ = (2 / J) dev(∂W/∂Ī<sub>1</sub> B̄) + K (J − 1) I, &nbsp; B̄ = J<sup>−2/3</sup> F F<sup>T</sup>")
        eq(f"initial shear modulus μ<sub>0</sub> = {_num(mp.G)} Pa, &nbsp; K = {_num(mp.K)} Pa")
        if test in ("tension", "compression"):
            eq("F = diag(λ, λ<sub>l</sub>, λ<sub>l</sub>), &nbsp; λ = 1 ± ė<sub>0</sub>t, &nbsp; "
               "λ<sub>l</sub> solution of σ<sub>22</sub>(λ, λ<sub>l</sub>) = 0 (bisection)")
        elif test == "shear":
            eq("F = I + γ e<sub>1</sub>⊗e<sub>2</sub> (closed form)")
        elif test == "hydrostatic":
            eq("F = J<sup>1/3</sup> I &nbsp; ⇒ &nbsp; p = −K (J − 1)")
    else:
        eq("in the material axes Q (rotating with the material): &nbsp; σ<sub>m</sub> ← σ<sub>m</sub> + C : Δε<sub>m</sub>, "
           "&nbsp; Δε<sub>m</sub> = Q<sup>T</sup> D Δt Q, &nbsp; C = S<sup>−1</sup>")
        eq("S: compliance from E<sub>i</sub>, ν<sub>ij</sub>, G<sub>ij</sub>"
           + (" (transversely isotropic: E<sub>2</sub> = E<sub>3</sub> = E<sub>T</sub>, G<sub>23</sub> = "
              "E<sub>T</sub> / 2(1+ν<sub>TT</sub>))" if el == "transverse_isotropic" else ""))
        if test in ("tension", "compression", "tension_2", "compression_2"):
            k = 2 if test.endswith("_2") else 1
            eq(f"uniaxial along axis {k}: &nbsp; σ = E<sub>{k}</sub> (ε − ε<sub>p</sub>), &nbsp; "
               f"E<sub>{k}</sub> = 1/S<sub>{k}{k}</sub> = {_num(1 / mp.S[k - 1, k - 1])} Pa")
    # EOS
    if (test in ("uniaxial_strain", "hydrostatic", "shear") and not mp.hyper) or (mp.hyper and mp.m["eos"] != "none"):
        e = mp.m["eos"]
        h("Pressure " + _params(mp, "eos"))
        if mp.hyper:
            eq("hyperelastic deviator kept, the volumetric term K (J − 1) is replaced by the EOS pressure: &nbsp; "
               "σ = dev(σ<sub>hyper</sub>) − p I, &nbsp; μ = ρ/ρ<sub>0</sub> − 1 = 1/J − 1")
        if e == "none":
            eq("hypoelastic: &nbsp; ṗ = −K tr(D) &nbsp; ⇒ &nbsp; p = −K ln J")
        elif e == "polynomial":
            eq("p = K<sub>1</sub>μ + K<sub>2</sub>μ<sup>2</sup> + K<sub>3</sub>μ<sup>3</sup> (μ ≥ 0), &nbsp; "
               "p = K<sub>1</sub>μ (μ &lt; 0), &nbsp; p ≥ −T")
        else:
            eq("p = ρ<sub>0</sub>C<sub>0</sub><sup>2</sup> μ [1 + (1 − γ<sub>0</sub>/2) μ − (a/2) μ<sup>2</sup>] / "
               "[1 − (S<sub>1</sub> − 1) μ − S<sub>2</sub> μ<sup>2</sup>/(μ+1) − S<sub>3</sub> μ<sup>3</sup>/(μ+1)<sup>2</sup>]"
               "<sup>2</sup> + (γ<sub>0</sub> + a μ) E &nbsp; (μ &gt; 0)")
            eq("E = ∫ σ : dε V/V<sub>0</sub> (internal energy per initial volume, includes the plastic work: "
               "thermal pressure), predictor E* = E<sub>n</sub> + dev(σ<sub>n</sub>) : Δe − ½ p<sub>n</sub> Δε<sub>v</sub>, "
               "&nbsp; p = (A + B E*) / (1 + ½ B Δε<sub>v</sub>)")
        if mp.tan_psi() > 0:
            eq("plastic dilatancy removed from the density: &nbsp; μ<sub>e</sub> = (ρ/ρ<sub>0</sub>) "
               "e<sup>ε<sub>v</sub><sup>p</sup></sup> − 1")
    # plasticity
    hd = mp.m["hardening"]
    if hd != "none":
        h("Plasticity (J2 yield, radial return) " + _params(mp, "hardening"))
        eq("q = √(3/2 s : s) ≤ σ<sub>y</sub> &nbsp; (full expression in the box above)")
        H = {"perfect": "H = σ<sub>y0</sub>", "linear": "H = σ<sub>y0</sub> + H ε<sub>p</sub>",
             "ludwik": "H = A + B ε<sub>p</sub><sup>n</sup>",
             "voce": "H = σ<sub>y0</sub> + Q (1 − e<sup>−b ε<sub>p</sub></sup>)",
             "tabular": "H = σ<sub>i</sub> + (σ<sub>i+1</sub> − σ<sub>i</sub>)(ε<sub>p</sub> − ε<sub>i</sub>)/"
                        "(ε<sub>i+1</sub> − ε<sub>i</sub>) (ε<sub>i</sub> ≤ ε<sub>p</sub> ≤ ε<sub>i+1</sub>); "
                        "&nbsp; ε<sub>p</sub> &gt; ε<sub>n</sub>: H = σ<sub>n</sub> (ε<sub>p</sub>/ε<sub>n</sub>)"
                        "<sup>b</sup>, b = log-log least-squares slope",
             "gsell_jonas": "H = K (1 − e<sup>−w ε<sub>p</sub></sup>) e<sup>h ε<sub>p</sub><sup>2</sup></sup>",
             "jh2": "H = σ<sub>HEL</sub> [σ<sub>i</sub>* − D (σ<sub>i</sub>* − σ<sub>f</sub>*)], &nbsp; "
                    "σ<sub>i</sub>* = A (P* + T*)<sup>N</sup>, &nbsp; σ<sub>f</sub>* = min(B P*<sup>M</sup>, SFMAX), "
                    "&nbsp; P* = p/P<sub>HEL</sub>, T* = T/P<sub>HEL</sub>",
             "jh1": "intact: S = S<sub>1</sub>(p + T)/(P<sub>1</sub> + T) (p &lt; P<sub>1</sub>), "
                    "S<sub>1</sub> + (S<sub>2</sub> − S<sub>1</sub>)(p − P<sub>1</sub>)/(P<sub>2</sub> − P<sub>1</sub>); "
                    "&nbsp; failed (D = 1): S = min(α p, SFMAX)",
             "jhb": "intact: σ<sub>i</sub>(p + T)/(P<sub>i</sub> + T) (p &lt; P<sub>i</sub>), "
                    "σ<sub>i</sub> + (σ<sub>i</sub><sup>max</sup> − σ<sub>i</sub>)(1 − e<sup>−α<sub>i</sub>(p − P<sub>i</sub>)</sup>); "
                    "&nbsp; failed (D = 1): σ<sub>f</sub> p/P<sub>f</sub> (p &lt; P<sub>f</sub>), "
                    "σ<sub>f</sub> + (σ<sub>f</sub><sup>max</sup> − σ<sub>f</sub>)(1 − e<sup>−α<sub>f</sub>(p − P<sub>f</sub>)</sup>)"
                    "; &nbsp; α = 0: α<sub>i</sub> = σ<sub>i</sub>/((σ<sub>i</sub><sup>max</sup> − σ<sub>i</sub>)(P<sub>i</sub> + T))",
             "drucker_prager": "H = min(max(d<sub>0</sub> + H ε<sub>p</sub> + p tan β, 0), q<sub>max</sub>)",
             "za_bcc": "σ<sub>y</sub> = C<sub>0</sub> + C<sub>1</sub> e<sup>−C<sub>3</sub>T + C<sub>4</sub>T ln ε̇*</sup> + "
                       "C<sub>5</sub> ε<sub>p</sub><sup>n</sup>, &nbsp; ε̇* = ε̇<sub>p</sub>/ε̇<sub>0</sub> &nbsp; (R = Θ = 1)",
             "za_fcc": "σ<sub>y</sub> = C<sub>0</sub> + C<sub>2</sub> ε<sub>p</sub><sup>1/2</sup> e<sup>−C<sub>3</sub>T + "
                       "C<sub>4</sub>T ln ε̇*</sup>, &nbsp; ε̇* = ε̇<sub>p</sub>/ε̇<sub>0</sub> &nbsp; (R = Θ = 1)",
             "cooperative": "σ<sub>y</sub> = [σ<sub>i</sub>(0) − m T + (2k<sub>B</sub>T/V) asinh((ε̇<sub>p</sub>/ε̇*)"
                            "<sup>1/n</sup>)] M(ε<sub>p</sub>), ε̇* = ε̇<sub>0</sub> e<sup>−ΔH<sub>β</sub>/RT</sup> "
                            "(T &lt; T<sub>g</sub>; above: σ<sub>i</sub> = 0, ε̇* = ε̇<sub>0</sub> e<sup>−ΔH<sub>β</sub>"
                            "/RT<sub>g</sub></sup> 10<sup>c1(T−Tg)/(c2+T−Tg)</sup>), M = α e<sup>β ε<sub>p</sub></sup> "
                            "+ γ e<sup>δ ε<sub>p</sub></sup> &nbsp; (R = Θ = 1)"}[hd]
        eq(H)
        if mp.m["network"] != "none":
            nm = mp.m["network"]
            Mt = "M(ε<sub>p</sub>) " if mp.m["hardening"] == "cooperative" else ""
            if nm == "gent_temperature":
                eq(f"total stress + network σ<sub>R</sub> = {Mt}μ<sub>R</sub>/(3J) dev(B̄)/(1 − (Ī<sub>1</sub> − 3)/N), "
                   "N = N<sub>0</sub> + k<sub>N</sub> (min(T, T<sub>g</sub>) − T<sub>N</sub>) &nbsp; "
                   + _params(mp, "network"))
            else:
                eq(f"total stress + network σ<sub>R</sub> = {Mt}dev[T<sub>hyper</sub>(B̄)]/J, "
                   f"{matlib.CATEGORIES['network'][2][nm][1]} &nbsp; " + _params(mp, "network"))
        r, pr = mp.m["rate"], mp.p["rate"]
        Rf = {"none": "R = 1", "johnson_cook": "R = 1 + C ln(ε̇<sub>p</sub>/ε̇<sub>0</sub>) (ε̇<sub>p</sub> &gt; ε̇<sub>0</sub>)",
              "cowper_symonds": "R = 1 + (ε̇<sub>p</sub>/D)<sup>1/p</sup>",
              "power_law": "R = (ε̇<sub>p</sub>/ε̇<sub>0</sub>)<sup>m</sup> (ε̇<sub>p</sub> &gt; ε̇<sub>0</sub>)",
              "jc_power": "R = 1 + C ln(ε̇<sub>p</sub>/ε̇<sub>0</sub>) (ε̇<sub>p</sub> &gt; ε̇<sub>0</sub>) + "
                          "q (ε̇<sub>p</sub>/ε̇<sub>0</sub>)<sup>p</sup>"}[r]
        eq(Rf + " &nbsp; " + _params(mp, "rate"))
        if mp.m["softening"] == "johnson_cook":
            eq("Θ = 1 − T*<sup>m</sup>, &nbsp; T* = (T − T<sub>ref</sub>)/(T<sub>melt</sub> − T<sub>ref</sub>) &nbsp; "
               + _params(mp, "softening"))
        elif mp.m["softening"] == "johnson_cook_mod":
            eq("Θ = (1 − T*)<sup>m</sup>, &nbsp; T* = (T − T<sub>ref</sub>)/(T<sub>melt</sub> − T<sub>ref</sub>) &nbsp; "
               + _params(mp, "softening"))
        elif mp.m["softening"] == "modulus":
            eq("Θ = E(T)/E<sub>0</sub> = 1 − (T/T<sub>m</sub>) exp[θ* (1 − T<sub>m</sub>/T)] &nbsp; "
               + _params(mp, "softening"))
        if mp.rich is not None:
            r_ = mp.rich
            eq("E(T, ε̇) = (E<sub>1</sub> − E<sub>2</sub>) e<sup>−(T/T<sub>β</sub>)<sup>m1</sup></sup> + (E<sub>2</sub> − "
               "E<sub>3</sub>) e<sup>−(T/T<sub>g</sub>)<sup>m2</sup></sup> + E<sub>3</sub> e<sup>−(T/T<sub>f</sub>)"
               "<sup>m3</sup></sup> &nbsp; (Richeton et al. 2005)")
            eq("E<sub>i</sub> = E<sub>i</sub><sup>ref</sup> (1 + s log ε̇/ε̇<sub>ref</sub>), &nbsp; 1/T<sub>β</sub> = "
               "1/T<sub>β</sub><sup>ref</sup> + (R/ΔH<sub>β</sub>) ln(ε̇<sub>ref</sub>/ε̇), &nbsp; T<sub>g</sub> = "
               "T<sub>g</sub><sup>ref</sup> − c<sub>2</sub> x/(c<sub>1</sub> + x), x = log(ε̇<sub>ref</sub>/ε̇), &nbsp; "
               "T<sub>f</sub> = T<sub>f</sub><sup>ref</sup> (1 + 0.01 log ε̇/ε̇<sub>ref</sub>)")
            eq(f"ε̇ = largest principal strain rate; at T<sub>0</sub> = {mp.T0:g} K and ε̇<sub>ref</sub>: E = "
               f"{_num(float(matlib.richeton_modulus(r_, mp.T0, r_['rate_ref'])))} Pa &nbsp; (ν = {r_['nu']:g}; G, K "
               f"scaled by E/E<sub>max</sub>, E<sub>max</sub> = {_num(mp.E)} Pa)")
        if mp.TmE > 0:
            eq(f"E(T) = E<sub>0</sub> {{1 − (T/T<sub>m</sub>) exp[θ* (1 − T<sub>m</sub>/T)]}}, &nbsp; T<sub>m</sub> = "
               f"{mp.TmE:g} K, θ* = {mp.thE:g} &nbsp; (G, K scaled by E(T)/E<sub>0</sub> at each step)")
        if mp.m["softening"] == "power_law":
            eq("Θ = (T / T<sub>ref</sub>)<sup>−m</sup> &nbsp; (Θ = 0 for T ≥ T<sub>melt</sub>) &nbsp; " + _params(mp, "softening"))
        if test in ("tension", "compression", "tension_2", "compression_2"):
            eq("per step (Δt = t<sub>end</sub>/4000): &nbsp; E<sub>u</sub>(|ε<sub>n+1</sub>| − ε<sub>p,n</sub> − Δγ) = "
               "σ<sub>y</sub>(ε<sub>p,n</sub> + Δγ, Δγ/Δt, T<sub>n</sub>, p = −σ/3, D<sub>n</sub>) &nbsp; (bisection)")
        else:
            eq("per step: &nbsp; q<sub>tr</sub> − 3G Δγ = σ<sub>y</sub>(ε<sub>p,n</sub> + Δγ, Δγ/Δt, T<sub>n</sub>, p, "
               "D<sub>n</sub>), &nbsp; s = s<sub>tr</sub>(1 − 3GΔγ/q<sub>tr</sub>)"
               + (" &nbsp; (orthotropic: σ = σ<sub>tr</sub> − Δγ C : N, N = 3/2 s/q, fixed point on N)"
                  if mp.ortho else ""))
            if test == "uniaxial_strain":
                eq("q<sub>tr</sub> = q<sub>n</sub> + 2G |Δε<sub>33</sub>|")
        if mp.tan_psi() > 0:
            eq("dilatancy (potential q − p tan ψ): &nbsp; p ← p + K Δγ tan ψ, &nbsp; "
               "ε<sub>v</sub><sup>p</sup> ← ε<sub>v</sub><sup>p</sup> + Δγ tan ψ")
    if mp.m["heating"] == "adiabatic":
        h("Adiabatic heating " + _params(mp, "heating"))
        eq("ΔT = χ σ<sub>y</sub> Δε<sub>p</sub> / (ρ C<sub>p</sub>)")
    # damage and failure
    if hd in ("jh2", "jhb", "jh1") or mp.m["failure"] == "johnson_cook":
        h("Damage accumulation")
        if hd == "jh2":
            eq("D = Σ Δε<sub>p</sub> / ε<sub>f</sub>, &nbsp; ε<sub>f</sub> = D<sub>1</sub> (P* + T*)<sup>D<sub>2</sub></sup>")
        elif hd == "jhb":
            eq("D = Σ Δε<sub>p</sub> / ε<sub>f</sub>, &nbsp; ε<sub>f</sub> = D<sub>1</sub> ((p + T)/P<sub>n</sub>)<sup>D<sub>2</sub></sup>")
        elif hd == "jh1":
            eq("D = Σ Δε<sub>p</sub> / ε<sub>f</sub>, &nbsp; ε<sub>f</sub> = ε<sub>f</sub><sup>min</sup> + (ε<sub>f</sub><sup>max</sup>"
               " − ε<sub>f</sub><sup>min</sup>) min(max((p + T)/(DP<sub>1</sub> + T), 0), 1)")
        if mp.m["failure"] == "johnson_cook":
            if hd == "none":
                eq("no plasticity: &nbsp; D = Σ Δε<sub>eff</sub> / ε<sub>f</sub>, &nbsp; Δε<sub>eff</sub> = √(⅔ Δe : Δe), "
                   "&nbsp; σ* = −p/q, &nbsp; ε̇* = max(ε̇<sub>eff</sub>/ε̇<sub>0</sub>, 1)")
                eq("ε<sub>f</sub> = [D<sub>1</sub> + D<sub>2</sub> e<sup>D<sub>3</sub> σ*</sup>][1 + D<sub>4</sub> ln ε̇*]"
                   "[1 + D<sub>5</sub> T*]")
            else:
                eq("D = Σ Δε<sub>p</sub> / ε<sub>f</sub>, &nbsp; ε<sub>f</sub> = [D<sub>1</sub> + D<sub>2</sub> e<sup>D<sub>3</sub> σ*</sup>]"
                   "[1 + D<sub>4</sub> ln ε̇*][1 + D<sub>5</sub> T*], &nbsp; σ* = −p/σ<sub>y</sub>, &nbsp; "
                   "ε̇* = max(ε̇<sub>p</sub>/ε̇<sub>0</sub>, 1)")
    f = mp.m["failure"]
    if f != "none":
        evo = mp.m.get("damage", "none") != "none"
        h(("Damage initiation criterion " if evo else "Failure (element erosion) ") + _params(mp, "failure"))
        crit = {"peeq": "ε<sub>p</sub> ≥ ε<sub>f</sub>", "johnson_cook": "D ≥ 1", "damage": "D ≥ D<sub>c</sub>",
                "principal_stress": "σ<sub>1</sub> ≥ σ<sub>t</sub>",
                "hashin": "Hashin 3D (fibre: (σ<sub>11</sub>/X<sub>t</sub>)<sup>2</sup> + (σ<sub>12</sub><sup>2</sup> + "
                          "σ<sub>13</sub><sup>2</sup>)/S<sub>12</sub><sup>2</sup> ≥ 1 or |σ<sub>11</sub>| ≥ X<sub>c</sub>; matrix …)",
                "max_strain": "—"}[f]
        eq(crit + " &nbsp; ; &nbsp; erosion also when ε<sub>eff</sub> = Σ √(⅔ Δe : Δe) ≥ ε<sub>max</sub>")
        if evo:
            dm = mp.m["damage"]
            h("Damage evolution after initiation " + _params(mp, "damage"))
            eq("σ = (1 − D) σ<sub>eff</sub>, &nbsp; W = ∫ σ<sub>eff</sub> : dε (from initiation), &nbsp; x = W / W<sub>f</sub>")
            shape = {"energy_linear": "D = x", "energy_exponential":
                     "D = (1 − e<sup>−α x</sup>) / (1 − e<sup>−α</sup>)", "energy_inverse":
                     "D = (1 − e<sup>α x</sup>) / (1 − e<sup>α</sup>)"}[dm]
            eq(shape + " &nbsp; ; &nbsp; W<sub>f</sub> such that ∫<sub>0</sub><sup>W<sub>f</sub></sup> (1 − D) dW = G<sub>v</sub>"
               " &nbsp; ; erosion at D = 1")
            if mp.p["damage"].get("keep_p", 0) > 0.5:
                eq("compressive pressure kept: σ = (1 − D) σ<sub>eff</sub> + D p<sub>eff</sub>⁻ I")
    if kind == "pq":
        h("p – q plot")
        eq("theory: (p, q) along the uniaxial-strain path; dashed: strength surfaces q(p) at D = 0 and D = 1")
    elif kind == "T":
        h("Temperature plot")
        eq("T = T<sub>0</sub> + Σ ΔT")
    elif kind == "dmg":
        h("Damage plot")
        eq("D shown: accumulated damage, or evolution damage once initiated (DMG field of the solver)")
    L.append("<p style='color:#777; margin-top:8px'>Solver: one C3D8R, same loading, real rates and "
             "temperatures; inertia adjusted (ρ·f, C<sub>p</sub>/f, C<sub>0</sub>/√f) for a quasi-static test.</p>")
    return "".join(L)
