"""
Part 2b: the economic model (Section 3.5), from the network operator's side.

Python copy of excel/Part2_Economics.xlsx; the sheet Check compares the two.
evaluate() prices one simulated year and returns, in EUR2025:

  C0, R, C_t     investment, annual revenue, annual cost
  RV, RP         residual value, present value of replacements
  NPV, LCOH      Eqs. 3.38 and 3.39
  payback        Eq. 3.40, with payback_status
  pdc_max        highest price for the source heat at which NPV is zero (Eq. 3.41)
  em             operational emissions, reported and not priced
"""
from __future__ import annotations

import numpy as np

from . import inputs as I

HOURS_M = 24.0 * np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


# --- Investment (Section 3.5.1) ---
def _line(Q, v1, v3):
    """Catalogue cost: constant below 1 MW and above 3 MW, linear in between."""
    if Q <= 1.0:
        return v1
    if Q >= 3.0:
        return v3
    return v1 + (v3 - v1) * (Q - 1.0) / 2.0


def hp_specific(p: I.P, Q_HP, gen):
    """Heat pump investment, EUR per MW of heat, with the premium for 3GDH."""
    s = _line(Q_HP, p.hp_spec_1MW, p.hp_spec_3MW)
    if np.isfinite(p.hp_machine):
        s = s - _line(Q_HP, p.hp_mach_1MW, p.hp_mach_3MW) + p.hp_machine
    prem = p.hp_premium_3G if gen == "3G" else p.hp_premium_4G
    return s * (1.0 + prem)


def pipe_diameter_mm(p: I.P, Q_MW):
    m_dot = Q_MW * 1e3 / (I.CP_W * p.pipe_dT)         # kg/s
    A = m_dot / (I.RHO_W * p.pipe_v)                  # m2
    return 1000.0 * np.sqrt(4.0 * A / np.pi)


def pipe_cost_per_m(p: I.P, d_mm):
    vals = sorted(c1 + c2 * d_mm for c1, c2 in I.PIPE_CURVES.values())
    if p.pipe_curve == "median":
        v = float(np.median(vals))
    elif p.pipe_curve == "min":
        v = vals[0]
    else:
        v = vals[-1]
    return I.to_base(v, 2020, "CEPCI")


def hx_area_ratio(p: I.P):
    """Exchanger area relative to the reference approach, effectiveness-NTU (Eq. 3.30)."""
    big = max(p.cool_dT, p.pipe_dT)
    Cr = min(p.cool_dT, p.pipe_dT) / big

    def ntu(approach):
        eps = big / (approach + p.pipe_dT)
        if eps >= 1.0:
            raise ValueError(
                f"interface approach {approach} K with coolant {p.cool_dT} K and "
                f"network {p.pipe_dT} K crosses the streams: the coolant cannot "
                f"drop more than the {approach + p.pipe_dT} K available")
        if abs(Cr - 1.0) < 1e-12:
            return eps / (1.0 - eps)
        return np.log((1.0 - Cr * eps) / (1.0 - eps)) / (1.0 - Cr)

    return ntu(p.dT_app) / ntu(I.DT_APP_REF)


def hx_cost(p: I.P, Q_wh):
    """Interface exchanger, scaled with capacity and area (Eq. 3.29)."""
    return (p.hx_ref_cost * (Q_wh / p.hx_ref_MW) ** p.hx_exp
            * hx_area_ratio(p) ** p.hx_exp)


def store_cost(p: I.P, V, kind):
    if kind == "TTES" and V > 0:
        n = int(np.ceil(V / p.ttes_Vmax_unit))
        v1 = V / n
        return p.ttes_cost_scale * n * p.ttes_c * v1 ** (1.0 - p.ttes_m)
    if kind == "PTES" and V > 0:
        return p.ptes_cost_scale * (p.ptes_a + p.ptes_b * V)
    return 0.0


def capex(p: I.P, s, gen):
    Q_wh, Q_HP = s["Q_wh"], s["Q_HP"]
    hx = hx_cost(p, Q_wh)
    d = pipe_diameter_mm(p, Q_wh)
    pipe = p.L_pipe * 1000.0 * pipe_cost_per_m(p, d)
    store = store_cost(p, s["V"], s["kind"])
    hp = hp_specific(p, Q_HP, gen) * Q_HP
    return dict(hx=hx, pipe=pipe, store=store, hp=hp, d_mm=d,
                total=hx + pipe + store + hp)


def _lives(p: I.P, C):
    life_store = p.life_ttes if C.get("kind") == "TTES" else p.life_ptes
    return ((C["hx"], p.life_hx), (C["pipe"], p.life_pipe),
            (C["hp"], p.life_hp), (C["store"], life_store))


def n_units(life, N):
    """Installations needed to cover N years."""
    return int(np.ceil(N / life - 1e-12))


def residual(p: I.P, C):
    """Straight-line remainder at year N of the last installation of each component."""
    return sum(cost * (n_units(L, p.N) * L - p.N) / L for cost, L in _lives(p, C))


def replacement_pv(p: I.P, C):
    """Present value of like-for-like replacements within N years."""
    pv = 0.0
    for cost, L in _lives(p, C):
        for k in range(1, n_units(L, p.N)):
            pv += cost * (1.0 + p.r) ** -(k * L)
    return pv


# --- Avoided cost, flat and seasonal (Eqs. 3.2-3.4) ---
def c_av_monthly(p: I.P, m_Q_DH, structure="flat"):
    if structure == "flat":
        return np.full(12, p.c_av)
    Q = np.asarray(m_Q_DH, float)
    # the shape follows mean load, so that a short month is not read as a warm one
    P = Q / HOURS_M
    if P.max() - P.min() <= 0.0:
        return np.full(12, p.c_av)
    s = (P - P.min()) / (P.max() - P.min())
    shape = 1.0 + (p.rho - 1.0) * s
    c_s = p.c_av * Q.sum() / (Q * shape).sum()
    return c_s * shape


# --- Emissions (Section 3.2.2) ---
def emissions(p: I.P, s, ef_el=None, ef_heat=None):
    """Avoided emissions against a gas boiler and against zero-carbon heat, t CO2/a (Eq. 3.5)."""
    ef_el = p.ef_el if ef_el is None else ef_el
    ef_heat = p.ef_heat_gas if ef_heat is None else ef_heat
    W = s["a_W_HP"] + s["a_W_pump"] + s["a_W_aux"]
    Q = s["a_Q_del"]
    E_el = ef_el * W
    return dict(W_MWh=W, E_el_t=E_el, E_displaced_gas_t=ef_heat * Q,
                net_vs_gas_t=ef_heat * Q - E_el, net_vs_zero_t=-E_el,
                net_vs_gas_per_MWh=(ef_heat * Q - E_el) / Q if Q > 0 else float("nan"),
                ef_el_breakeven=ef_heat * Q / W if W > 0 else float("inf"))


# --- Indicators (Section 3.5.3) ---
def evaluate(p: I.P, s, gen, structure="flat"):
    C = capex(p, s, gen)
    C["kind"] = s["kind"]
    Q_del, Q_src = s["a_Q_del"], s["a_Q_src"]
    W = s["a_W_HP"] + s["a_W_pump"] + s["a_W_aux"]
    c = c_av_monthly(p, s["m_Q_DH"], structure)
    R = float((c * s["m_Q_del"]).sum())

    fom_store = (p.ttes_fom_m3 if s["kind"] == "TTES" else p.ptes_fom_m3) * s["V"] \
        if s["kind"] != "none" else 0.0
    # operation and maintenance a year (Eq. 3.35)
    OM = p.hp_fom * s["Q_HP"] + p.hp_vom * Q_del + fom_store \
        + p.int_fom * (C["hx"] + C["pipe"])
    E_el = p.p_el * W
    C_t0 = E_el + OM
    C_t = C_t0 + p.p_DC * Q_src

    r, N = p.r, p.N
    AF = (1.0 - (1.0 + r) ** -N) / r  # annuity factor
    DF = (1.0 + r) ** -N  # discount factor of year N
    RV = residual(p, C)
    RP = replacement_pv(p, C)
    C0 = C["total"]
    NPV = -C0 - RP + (R - C_t) * AF + RV * DF
    NPV0 = -C0 - RP + (R - C_t0) * AF + RV * DF  # NPV at p_DC = 0
    LCOH = (C0 + RP + C_t * AF - RV * DF) / (Q_del * AF) if Q_del > 0 else np.nan
    cf = R - C_t
    pb, pb_status = payback_year(p, C, cf)
    # NPV is linear in p_DC, so its zero follows in closed form
    pdc_max = NPV0 / (Q_src * AF) if (Q_src > 0 and Q_del > 0) else np.nan
    em = emissions(p, s)
    return dict(C0=C0, capex=C, R=R, OM=OM, E_el=E_el, C_t=C_t, RV=RV, RP=RP, em=em,
                NPV=NPV, LCOH=LCOH, payback=pb, payback_status=pb_status,
                pdc_max=pdc_max, cf=cf, AF=AF)


def payback_year(p: I.P, C, cf):
    """First year from which the cumulative cash flow stays non-negative (Eq. 3.40).
    Returns (year or nan, status): 'ok', 'not within N' or 'never'."""
    if cf <= 0.0:
        return float("nan"), "never"
    reinv = {}
    for cost, L in _lives(p, C):
        for k in range(1, n_units(L, p.N)):
            reinv[k * L] = reinv.get(k * L, 0.0) + cost
    cum, path = -C["total"], []
    for t in range(1, p.N + 1):
        cum += cf - sum(v for y, v in reinv.items() if t - 1 < y <= t)
        path.append(cum)
    neg = [t for t, c in enumerate(path, start=1) if c < 0.0]
    if not neg:
        return 1, "ok"
    if neg[-1] >= p.N:
        return float("nan"), "not within N"
    return neg[-1] + 1, "ok"
