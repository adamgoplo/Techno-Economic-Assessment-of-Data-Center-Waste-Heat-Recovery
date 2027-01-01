"""
Scenario matrix, storage selection, one-at-a-time analysis and separation case
(Sections 3.5.4 and 3.6).

A cell is a technology ('A' single-phase immersion, 'B' cold plate), a network
('3G', '4G'), a size ratio kappa and an avoided-cost structure. In each cell
every design (kind, E, m) is simulated and priced, and the one with the highest
NPV is kept per storage kind.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np

from . import econ
from . import inputs as I
from . import model as M

TECHS = ("A", "B")
GENS = ("3G", "4G")
KAPPAS = (0.05, 0.25, 0.5)
STRUCTS = ("flat", "seasonal")
M_TTES = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
M_PTES = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)


class NoPointsError(ValueError):
    """The store has no usable temperature swing at this boundary temperature."""


def tech_params(p, tech, T_b=None, f=None):
    sc = (I.AIR_REF if tech == "Air" else I.AIR_REF_WARM if tech == "Air27"
          else I.SCEN[tech])
    T_b = sc["T_b"] if T_b is None else T_b
    f = sc["f_liq"] if f is None else f
    # scenario temperatures are given at the reference approach (Eq. 3.12)
    T_b = T_b - (p.dT_app - I.DT_APP_REF)
    return T_b, f


def grid_points(p, T_b, f, gen, kappa, Q_DH):
    """All (kind, E, m) designs of one cell."""
    Q_wh = f * p.phi * p.P_IT
    pts = [("none", 0.0, 0.0)]
    s0 = M.simulate(p, T_b, f, gen, kappa, Q_DH=Q_DH)
    if T_b - p.dT_ch - p.T_st_min <= 0.0:
        # no usable swing: no-storage run only
        return pts, s0["a_Q_rej"], 0.0
    # tank: lower end of the cost relation to one week of source output
    E_week = Q_wh * 168.0
    V_week = M.volume(p, E_week, T_b, "TTES")
    if V_week < p.ttes_Vmin_fit:
        warnings.warn(f"tank grid: one week of source output is {V_week:.0f} m3, below the "
                      f"lower end of the cost fit ({p.ttes_Vmin_fit:.0f} m3); the grid runs "
                      f"downwards outside the fit")
    for V in np.geomspace(p.ttes_Vmin_fit, V_week, 10):
        E = M.energy_from_volume(p, V, T_b, "TTES")
        for m in M_TTES:
            pts.append(("TTES", E, m))
    # pit: smallest plant in the cost relation to the annual surplus
    E_sur = s0["a_Q_rej"]
    V_sur = M.volume(p, E_sur, T_b, "PTES") if E_sur > 0 else 0.0
    V_hi = max(V_sur, p.ptes_Vmin_fit)
    for V in np.geomspace(p.ptes_Vmin_fit, V_hi, 8 if V_sur > p.ptes_Vmin_fit else 1):
        E = M.energy_from_volume(p, V, T_b, "PTES")
        for m in M_PTES:
            pts.append(("PTES", E, m))
    return pts, E_sur, V_sur


def run_cell(p, tech, gen, kappa, T_b=None, f=None, keep_points=True):
    T_b, f = tech_params(p, tech, T_b, f)
    Q_wh = f * p.phi * p.P_IT
    Q_DH = M.demand(p, Q_wh * M.H / kappa)
    pts, E_sur, V_sur = grid_points(p, T_b, f, gen, kappa, Q_DH)
    rows = []
    for kind, E, m in pts:
        # each avoided-cost structure has its own operation
        row = dict(tech=tech, gen=gen, kappa=kappa, kind=kind, E=E, m=m)
        for st in STRUCTS:
            s = M.simulate(p, T_b, f, gen, kappa, kind, E, m, Q_DH=Q_DH, structure=st)
            row["s" if st == "flat" else "s_" + st] = s
            row[st] = econ.evaluate(p, s, gen, st)
        rows.append(row)
    best = {}
    for st in STRUCTS:
        for kind in ("none", "TTES", "PTES"):
            cand = [r for r in rows if r["kind"] == kind]
            best[(st, kind)] = max(cand, key=lambda r: r[st]["NPV"])
        best[(st, "any")] = max((best[(st, k)] for k in ("none", "TTES", "PTES")),
                                key=lambda r: r[st]["NPV"])
    return dict(rows=rows if keep_points else None, best=best,
                E_surplus=E_sur, V_surplus=V_sur, T_b=T_b, f=f)


def matrix(p):
    out = {}
    for tech, gen, kappa in itertools.product(TECHS, GENS, KAPPAS):
        out[(tech, gen, kappa)] = run_cell(p, tech, gen, kappa)
    return out


# --- One-at-a-time analysis (Section 3.6) ---
BASE_CELL = ("4G", 0.25, "flat")


def best_in_case(p, tech, kind, gen="4G", kappa=0.25, structure="flat",
                 T_b=None, f=None):
    """Best design of one storage kind for a set of parameters."""
    T_b, f = tech_params(p, tech, T_b, f)
    Q_wh = f * p.phi * p.P_IT
    Q_DH = M.demand(p, Q_wh * M.H / kappa)
    pts, _, _ = grid_points(p, T_b, f, gen, kappa, Q_DH)
    best = None
    for k, E, m in pts:
        if k != kind:
            continue
        s = M.simulate(p, T_b, f, gen, kappa, k, E, m, Q_DH=Q_DH, structure=structure)
        e = econ.evaluate(p, s, gen, structure)
        if best is None or e["NPV"] > best[1]["NPV"]:
            best = (s, e)
    if best is None:
        raise NoPointsError(f"no {kind} points for {tech} at T_b {T_b:.1f} degC: the store swing "
                            f"T_b - dT_ch - T_st,min is not positive")
    return best


def oat(p, tech, kind):
    gen, kappa, st = BASE_CELL
    b = best_in_case(p, tech, kind, gen, kappa, st)
    base = dict(NPV=b[1]["NPV"], LCOH=b[1]["LCOH"])
    rows = []
    specs = [(k, lo, hi) for k, (lo, hi) in I.RANGES.items()]
    sc = I.SCEN[tech]
    specs.append(("T_b", *sc["T_b_rng"]))
    specs.append(("f_liq", *sc["f_rng"]))
    for key, lo, hi in specs:
        res = {}
        for tag, v in (("lo", lo), ("hi", hi)):
            if key == "T_b":
                r_ = best_in_case(p, tech, kind, gen, kappa, st, T_b=v)
            elif key == "f_liq":
                r_ = best_in_case(p, tech, kind, gen, kappa, st, f=v)
            else:
                q = I.variant(p, **{key: v})
                r_ = best_in_case(q, tech, kind, gen, kappa, st)
            res[tag] = dict(NPV=r_[1]["NPV"], LCOH=r_[1]["LCOH"])
        rows.append(dict(key=key, lo=lo, hi=hi,
                         NPV_lo=res["lo"]["NPV"], NPV_hi=res["hi"]["NPV"],
                         LCOH_lo=res["lo"]["LCOH"], LCOH_hi=res["hi"]["LCOH"],
                         NPV_span=abs(res["hi"]["NPV"] - res["lo"]["NPV"]),
                         LCOH_span=abs(res["hi"]["LCOH"] - res["lo"]["LCOH"])))
    rows.sort(key=lambda d: -d["NPV_span"])
    return base, rows


def mustrun_line(p, tech, gen="4G", kappa=0.25, T_b=None, P1=100.0, P2=200.0):
    """Break-even line c_av* = a + b p_el (Eq. 3.42), from the LCOH at two prices."""
    q = I.variant(p, dispatch="must-run")
    l1 = best_in_case(I.variant(q, p_el=P1), tech, "none", gen, kappa, "flat", T_b=T_b)[1]["LCOH"]
    l2 = best_in_case(I.variant(q, p_el=P2), tech, "none", gen, kappa, "flat", T_b=T_b)[1]["LCOH"]
    b = (l2 - l1) / (P2 - P1)
    return l1 - b * P1, b


def separation_case(p, tech, kind):
    """Dedicated against shared loop, priced as the shift of the break-even avoided cost.
    At base prices the shared loop never runs, so an NPV difference would only show idle capital."""
    gen, kappa, st = BASE_CELL
    T_sh = I.T_C_SHARED - I.DT_APP_REF  # tech_params subtracts the approach shift
    ded = best_in_case(p, tech, kind, gen, kappa, st)
    shr = best_in_case(p, tech, kind, gen, kappa, st, T_b=T_sh)
    a_d, b_d = mustrun_line(p, tech, gen, kappa)
    a_s, b_s = mustrun_line(p, tech, gen, kappa, T_b=T_sh)
    c_d, c_s = a_d + b_d * p.p_el, a_s + b_s * p.p_el
    q = I.variant(p, c_av=c_s)
    ded_at = best_in_case(q, tech, kind, gen, kappa, st)
    shr_at = best_in_case(q, tech, "none", gen, kappa, st, T_b=T_sh)
    return dict(dedicated=ded, shared=shr,
                line_dedicated=(a_d, b_d), line_shared=(a_s, b_s),
                c_star_dedicated=c_d, c_star_shared=c_s,
                value_of_separation=c_s - c_d,  # EUR/MWh
                NPV_dedicated_at_shared_breakeven=ded_at[1]["NPV"],
                NPV_shared_at_breakeven=shr_at[1]["NPV"],
                h_stop_shared_at_breakeven=shr_at[0]["h_stop"],
                h_stop_shared_base=shr[0]["h_stop"],
                NPV_shared_idle=shr[1]["NPV"])


def air_reference(p):
    """Air cooling as a reference run, without storage, in every cell."""
    out = {}
    for gen in GENS:
        for kappa in KAPPAS:
            for st in STRUCTS:
                s, e = best_in_case(p, "Air", "none", gen, kappa, st)
                out[f"{gen}|{kappa}|{st}"] = dict(
                    NPV=e["NPV"], LCOH=e["LCOH"], pdc_max=e["pdc_max"],
                    payback_status=e["payback_status"], h_stop=s["h_stop"],
                    util=s["util"], coverage=s["coverage"], SCOP=s["SCOP"],
                    W_HP_MWh=s["a_W_HP"], Q_del_MWh=s["a_Q_del"], C0=e["C0"])
            T_b, f = tech_params(p, "Air")
            Q_DH = M.demand(p, f * p.phi * p.P_IT * M.H / kappa)
            h = M.simulate(p, T_b, f, gen, kappa, Q_DH=Q_DH, keep_hourly=True)["h"]
            out[f"{gen}|{kappa}|flat"]["margin_max"] = float(np.max(h["margin_d"]))
            q = I.variant(p, dispatch="must-run")
            s, e = best_in_case(q, "Air", "none", gen, kappa, "flat")
            out[f"{gen}|{kappa}|must-run"] = dict(NPV=e["NPV"], LCOH=e["LCOH"], SCOP=s["SCOP"],
                                                  Q_del_MWh=s["a_Q_del"])
    return out


# --- Value of storage: best store minus no store (Section 3.6) ---
def _specs(tech):
    specs = [(k, lo, hi) for k, (lo, hi) in I.RANGES.items()]
    sc = I.SCEN[tech]
    specs.append(("T_b", *sc["T_b_rng"]))
    specs.append(("f_liq", *sc["f_rng"]))
    return specs


def _value(p, tech, kind, **kw):
    gen, kappa, st = BASE_CELL
    b = best_in_case(p, tech, kind, gen, kappa, st, **kw)
    n = best_in_case(p, tech, "none", gen, kappa, st, **kw)
    return dict(value=b[1]["NPV"] - n[1]["NPV"], NPV_store=b[1]["NPV"], NPV_none=n[1]["NPV"],
                V=b[0]["V"], m=b[0]["m"], eta_a=b[0]["eta_a"], cycles=b[0]["cycles"])


def storage_value_oat(p, tech, kind):
    base = _value(p, tech, kind)
    rows = []
    for key, lo, hi in _specs(tech):
        res = {}
        for tag, v in (("lo", lo), ("hi", hi)):
            if key in ("T_b", "f_liq"):
                res[tag] = _value(p, tech, kind, **{"T_b" if key == "T_b" else "f": v})
            else:
                res[tag] = _value(I.variant(p, **{key: v}), tech, kind)
        rows.append(dict(key=key, lo=lo, hi=hi,
                         value_lo=res["lo"]["value"], value_hi=res["hi"]["value"],
                         V_lo=res["lo"]["V"], V_hi=res["hi"]["V"],
                         span=abs(res["hi"]["value"] - res["lo"]["value"])))
    rows.sort(key=lambda d: -d["span"])
    return base, rows


def _cost_breakeven(p, tech, kind, V, m, gen, kappa, st="flat"):
    """Multiplier on the storage investment at which the store breaks even.
    Negative: it does not pay even if it is free."""
    key = "ttes_cost_scale" if kind == "TTES" else "ptes_cost_scale"
    v = []
    for sc in (0.0, 1.0):
        q = I.variant(p, **{key: sc})
        v.append(_fixed_value(q, tech, kind, V, m, gen, kappa, st)["value"])
    return -v[0] / (v[1] - v[0]) if v[1] != v[0] else float("nan")


def _fixed_value(p, tech, kind, V, m, gen, kappa, st="flat", T_b=None, f=None):
    """NPV of a store of fixed volume and margin, minus NPV without a store."""
    T_b, f = tech_params(p, tech, T_b, f)
    Q_wh = f * p.phi * p.P_IT
    Q_DH = M.demand(p, Q_wh * M.H / kappa)
    E = M.energy_from_volume(p, V, T_b, kind)
    s1 = M.simulate(p, T_b, f, gen, kappa, kind, E, m, Q_DH=Q_DH, structure=st)
    s0 = M.simulate(p, T_b, f, gen, kappa, Q_DH=Q_DH, structure=st)
    sm = M.simulate(p, T_b, f, gen, kappa, "none", 0.0, m, Q_DH=Q_DH, structure=st)  # larger heat pump, no store
    e1, e0, em = (econ.evaluate(p, x, gen, st) for x in (s1, s0, sm))
    return dict(value=e1["NPV"] - e0["NPV"],
                value_store=e1["NPV"] - em["NPV"],  # the store alone
                value_margin=em["NPV"] - e0["NPV"],  # the larger heat pump alone
                E=E, eta_a=s1["eta_a"], cycles=s1["cycles"],
                Q_dis=s1["a_Q_dis"], dQ_del=s1["a_Q_del"] - s0["a_Q_del"])


# Fixed designs: tank at 17 % of daily supply, pit holding the annual surplus
FIXED_CELL = ("4G", 0.5, "flat")
FIXED_M = {"TTES": 0.3, "PTES": 1.0}


def fixed_design(p, tech, kind):
    gen, kappa, st = FIXED_CELL
    T_b, f = tech_params(p, tech)
    Q_wh = f * p.phi * p.P_IT
    if kind == "TTES":
        E = 0.17 * (Q_wh * M.H / kappa) / 365.0
        V = M.volume(p, E, T_b, "TTES")
    else:
        Q_DH = M.demand(p, Q_wh * M.H / kappa)
        s0 = M.simulate(p, T_b, f, gen, kappa, Q_DH=Q_DH)
        V = max(M.volume(p, s0["a_Q_rej"], T_b, "PTES"), p.ptes_Vmin_fit)
    return V, FIXED_M[kind]


def storage_fixed_oat(p, tech, kind):
    """One-at-a-time ranges on the value of a store of fixed design."""
    gen, kappa, st = FIXED_CELL
    V, m = fixed_design(p, tech, kind)
    base = _fixed_value(p, tech, kind, V, m, gen, kappa, st)
    base.update(V=V, m=m, cost_breakeven=_cost_breakeven(p, tech, kind, V, m, gen, kappa, st))
    rows = []
    for key, lo, hi in _specs(tech):
        res = {}
        for tag, v in (("lo", lo), ("hi", hi)):
            if key in ("T_b", "f_liq"):
                res[tag] = _fixed_value(p, tech, kind, V, m, gen, kappa, st,
                                        **{"T_b" if key == "T_b" else "f": v})
            else:
                res[tag] = _fixed_value(I.variant(p, **{key: v}), tech, kind, V, m, gen, kappa, st)
        rows.append(dict(key=key, lo=lo, hi=hi,
                         value_lo=res["lo"]["value"], value_hi=res["hi"]["value"],
                         store_lo=res["lo"]["value_store"], store_hi=res["hi"]["value_store"],
                         eta_lo=res["lo"]["eta_a"], eta_hi=res["hi"]["eta_a"],
                         span=abs(res["hi"]["value"] - res["lo"]["value"])))
    rows.sort(key=lambda d: -d["span"])
    return base, rows


def argmax_breakeven(p, tech, kind):
    """Break-even cost multiplier of the best store in the base cell."""
    gen, kappa, st = BASE_CELL
    s, _ = best_in_case(p, tech, kind, gen, kappa, st)
    return _cost_breakeven(p, tech, kind, s["V"], s["m"], gen, kappa, st)
