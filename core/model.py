"""
Part 2a: the hourly technical model (Section 3.4).

One year of 8760 hours in a fixed merit order: direct supply, charge, reject,
discharge. Energy only; money is in econ.py. Flows in MW, energy in MWh.

  T_b, T_s        boundary temperature, network supply temperature
  Q_wh, Q_DH      waste heat available, network demand
  cap             deliverable heat, limited by the demand and the rating Q_HP
  COP_d, COP_s    COP on direct supply and from the store
  k_d, k_s        source heat per unit delivered, (COP - 1) / COP
  Q_dir, ch, dis  source heat used directly, charged, discharged
  rej             source heat rejected to ambient
  Q_del, Q_src    heat delivered to the network, heat taken from the data center
  margin_d, _s    EUR per MWh delivered, direct and from the store (Eq. 3.19)

Keys of the returned dict: m_ monthly totals, a_ annual totals, h hourly arrays.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import econ
from . import inputs as I

H = 8760
HERE = Path(__file__).resolve().parent
TMY_FILE = HERE.parent / "data" / "tmy_55.305_10.345_2005_2023.csv"

# month index of every hour (non-leap year)
_DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MONTH = np.repeat(np.arange(12), _DAYS * 24)
HOD = np.arange(H) % 24
DAY = np.arange(H) // 24


# --- Weather ---
_T_CACHE = None


def ambient():
    """Hourly outdoor temperature in Odense, typical year (PVGIS), UTC+1."""
    global _T_CACHE
    if _T_CACHE is None:
        rows = []
        with open(TMY_FILE) as f:
            started = False
            for line in f:
                if line.startswith("time(UTC)"):
                    started = True
                    continue
                if started:
                    parts = line.strip().split(",")
                    if len(parts) < 2 or not parts[0][:4].isdigit():
                        break
                    rows.append(float(parts[1]))
        T = np.array(rows)
        assert T.size == H, T.size
        _T_CACHE = np.roll(T, 1)
    return _T_CACHE


# --- Network: supply temperature and demand (Section 3.2.3) ---
def supply_temperature(p: I.P, gen: str, T_amb=None):
    T = ambient() if T_amb is None else T_amb
    if gen == "3G":
        Td, Tf = p.gen3_design, p.gen3_floor
    elif gen == "4G":
        Td, Tf = p.gen4_design, p.gen4_floor
    else:
        raise ValueError(gen)
    x = (p.T_floor_amb - T) / (p.T_floor_amb - p.T_design_amb)
    return Tf + (Td - Tf) * np.clip(x, 0.0, 1.0)


# Within-day load shape, scaled in demand() to the measured variation G_a (Eq. 3.11)
_SHAPE = np.array([-0.55, -0.65, -0.70, -0.65, -0.45, -0.05, 0.55, 0.85,
                   0.75, 0.45, 0.20, 0.05, -0.05, -0.10, -0.05, 0.10,
                   0.30, 0.45, 0.40, 0.25, 0.10, -0.10, -0.25, -0.40])
_SHAPE = _SHAPE - _SHAPE.mean()


def demand(p: I.P, Q_annual_MWh: float, T_amb=None):
    """Hourly network demand, MW, summing to Q_annual_MWh."""
    T = ambient() if T_amb is None else T_amb
    T_day = T.reshape(365, 24).mean(axis=1).repeat(24)
    hdh = np.maximum(0.0, p.T_ref_heat - T_day)
    base = p.base_share * Q_annual_MWh / H
    k = (1.0 - p.base_share) * Q_annual_MWh / hdh.sum()
    daily = base + k * hdh
    a = 2.0 * p.G_a / np.abs(_SHAPE).mean()
    q = daily * (1.0 + a * _SHAPE[HOD])
    return q * Q_annual_MWh / q.sum()


def g_a(q):
    """Annual relative daily variation, Eq. 3.10."""
    Pd = q.reshape(365, 24).mean(axis=1).repeat(24)
    return 0.5 * np.abs(q - Pd).sum() / (q.mean() * H)


# --- Heat pump performance (Section 3.4.3) ---
LIFT_FIT_MIN = 15.0  # K, lower end of the Ruhnau fit


def cop_ruhnau(lift):
    return 10.29 - 0.21 * lift + 0.0012 * lift ** 2


def cop_powerlaw(lift):
    return 68.455 * np.maximum(lift, 1e-6) ** -0.76


def cop(lift, handover=25.0, model="thesis", blend=5.0, low="extrapolate",
        direct_margin=0.0):
    """COP as a function of lift (Eq. 3.24): Ruhnau fit, blended into a power law
    around the handover. A source warmer than the supply by direct_margin needs no
    compressor (COP = inf). 'romanov_eq6' is used by the reproduction test only."""
    lift = np.asarray(lift, float)
    if model == "romanov_eq6":
        v = (11.9894 * np.exp(-0.1251 * lift) + 0.0008 * lift ** 2
             - 0.1451 * lift + 8.2847)
    else:
        L = np.maximum(lift, LIFT_FIT_MIN if low == "clip15" else 0.0)
        ru, pl = cop_ruhnau(L), cop_powerlaw(L)
        if blend > 0:
            w = np.clip((L - (handover - blend)) / (2.0 * blend), 0.0, 1.0)
        else:
            w = (L >= handover).astype(float)
        v = (1.0 - w) * ru + w * pl
    return np.where(lift <= -direct_margin, np.inf, v)


def src_per_del(COP):
    """Source heat per unit of heat delivered, (COP - 1) / COP."""
    COP = np.asarray(COP, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isinf(COP), 1.0, (COP - 1.0) / COP)


# --- Storage (Section 3.4.2) ---
def rho_cp():
    """Volumetric heat capacity of water, MWh/(m3 K)."""
    return I.RHO_W * I.CP_W / 3.6e6


def store_dT(p: I.P, T_b):
    dT = T_b - p.dT_ch - p.T_st_min
    if dT <= 0.0:
        raise ValueError(f"store swing {dT:.2f} K <= 0: T_b {T_b} too low for "
                         f"T_st,min {p.T_st_min} and dT_ch {p.dT_ch}")
    return dT


def volume(p: I.P, E_MWh, T_b, kind):
    a = p.alpha_ttes if kind == "TTES" else p.alpha_ptes
    return E_MWh / (a * rho_cp() * store_dT(p, T_b))


def energy_from_volume(p: I.P, V, T_b, kind):
    a = p.alpha_ttes if kind == "TTES" else p.alpha_ptes
    return V * a * rho_cp() * store_dT(p, T_b)


def _rte_reference(sigma):
    """Round trip of the reference cycle: half a year of charge, half a year of discharge."""
    n = H // 2
    if sigma <= 0:
        return 1.0
    g = 1.0 - sigma
    En = (1.0 - g ** n) / sigma
    d = g ** n * En * sigma / (1.0 - g ** n)
    return d * n / n


def sigma_ref(rte):
    """Hourly loss that returns the given round trip on the reference cycle."""
    if not 0.0 < rte <= 1.0:
        raise ValueError(rte)
    return 1.0 - rte ** (1.0 / (H // 2))


def n_tanks(p: I.P, V):
    """Fewest equal tanks within the largest single tank."""
    return max(1, int(np.ceil(V / p.ttes_Vmax_unit))) if V > 0 else 1


def sigma(p: I.P, V, kind):
    """Hourly standing loss of one vessel, scaled with surface to volume (Eq. 3.21)."""
    if kind == "TTES":
        s0, V0 = 1.0 - (1.0 - p.loss_ttes_day) ** (1.0 / 24.0), p.V_ref_ttes
    else:
        s0, V0 = sigma_ref(p.rte_ptes), p.V_ref_ptes
    if V <= 0:
        raise ValueError(V)
    return s0 * (V0 / V) ** (1.0 / 3.0)


def store_dispatch(sur, need, E_cap, g, tol=1e-9, max_pass=200):
    """Charge and discharge over one year, repeated until the year is cyclic.

    sur: surplus source heat; need: source heat the heat pump can still take;
    g: hourly retention, 1 - sigma. Loss is applied first in every hour."""
    H_ = len(sur)
    E = 0.0
    for n_pass in range(1, max_pass + 1):
        E0 = E
        chl, disl, lol, El = [0.0] * H_, [0.0] * H_, [0.0] * H_, [0.0] * H_
        for t in range(H_):
            E1 = E * g
            lo = E - E1
            s = sur[t]
            if s > 0.0:
                c = min(s, E_cap - E1)
                if c < 0.0:
                    c = 0.0
                d = 0.0
            else:
                c = 0.0
                n_ = need[t]
                d = n_ if n_ < E1 else E1
            E = E1 + c - d
            chl[t], disl[t], lol[t], El[t] = c, d, lo, E
        if abs(E - E0) <= tol * max(E_cap, 1e-12):
            break
    else:
        raise RuntimeError(f"store not cyclic after {max_pass} passes")
    return (np.array(chl), np.array(disl), np.array(lol), np.array(El), E0, n_pass)


# --- One hourly run ---
def simulate(p: I.P, T_b: float, f_liq: float, gen: str, kappa: float,
             kind: str = "none", E_cap: float = 0.0, m: float = 0.0,
             T_s=None, cop_model="thesis", Q_wh_override=None,
             Q_DH=None, keep_hourly=False, cop_low=None, structure="flat"):
    """Simulate one year and return monthly, annual and optionally hourly results.

    T_b, f_liq   boundary temperature (degC) and liquid capture fraction
    gen          network generation, '3G' or '4G'
    kappa        annual waste heat / annual network demand
    kind, E_cap  'none', 'TTES' (tank) or 'PTES' (pit), and its capacity in MWh
    m            heat pump margin above the no-storage rating
    structure    avoided cost, 'flat' or 'seasonal'"""

    # weather, source and network
    T_amb = ambient()
    Q_wh = f_liq * p.phi * p.P_IT if Q_wh_override is None else Q_wh_override
    if T_s is None:
        T_s = supply_temperature(p, gen, T_amb)
    if Q_DH is None:
        Q_DH = demand(p, Q_wh * H / kappa, T_amb)
    Q_abs = p.lam * Q_DH

    # heat pump: COP and rating (Eq. 3.25)
    low = p.cop_low if cop_low is None else cop_low
    # direct exchange crosses one more exchanger, hence the approach p.dT_app
    COP_d = cop(T_s - T_b, p.cop_handover, cop_model, p.cop_blend, low, p.dT_app)
    T_dis = T_b - p.dT_ch
    COP_s = cop(T_s - T_dis, p.cop_handover, cop_model, p.cop_blend, low, p.dT_app)
    k_d, k_s = src_per_del(COP_d), src_per_del(COP_s)

    COP_min = float(np.min(COP_d))
    Q_HP = (1.0 + m) * Q_wh / (src_per_del(np.array(COP_min)).item())
    cap = np.minimum(Q_abs, Q_HP)

    # economic dispatch: run only where the heat is worth more than it costs (Eq. 3.19)
    aux_st = p.ttes_aux if kind == "TTES" else (p.ptes_aux if kind == "PTES" else 0.0)
    c_h = econ.c_av_monthly(p, np.bincount(MONTH, weights=Q_DH, minlength=12), structure)[MONTH]
    inv_d = np.where(np.isinf(COP_d), 0.0, 1.0 / np.where(np.isinf(COP_d), 1.0, COP_d))
    inv_s = np.where(np.isinf(COP_s), 0.0, 1.0 / np.where(np.isinf(COP_s), 1.0, COP_s))
    margin_d = c_h - p.hp_vom - p.p_el * (inv_d + p.hp_aux) - p.p_DC * k_d
    margin_s = c_h - p.hp_vom - p.p_el * (inv_s + p.hp_aux + aux_st * k_s)
    if p.dispatch == "economic":
        run_d, run_s = margin_d > 0.0, margin_s > 0.0
    elif p.dispatch == "must-run":
        run_d = run_s = np.ones(H, bool)
    else:
        raise ValueError(p.dispatch)

    # direct supply
    req_d = cap * k_d
    Q_dir = np.where(run_d, np.minimum(Q_wh, req_d), 0.0)
    del_dir = np.where(k_d > 0, Q_dir / k_d, 0.0)
    surplus = Q_wh - Q_dir
    # the store discharges only into spare capacity, in hours the heat pump runs
    can_dis = run_d & run_s
    room_del = np.where(can_dis, np.maximum(cap - del_dir, 0.0), 0.0)
    # without any discharge hour in the year, charging would only cover losses
    to_store = surplus if np.any(can_dis) else np.zeros(H)

    # storage
    ch = np.zeros(H)
    dis = np.zeros(H)
    loss = np.zeros(H)
    Es = np.zeros(H)
    n_pass = 0
    if kind != "none" and E_cap > 0:
        V = volume(p, E_cap, T_b, kind)
        n_v = n_tanks(p, V) if kind == "TTES" else 1
        sg = sigma(p, V / n_v, kind)
        ch, dis, loss, Es, E_start, n_pass = store_dispatch(
            to_store.tolist(), (room_del * k_s).tolist(), E_cap, 1.0 - sg)
    else:
        V, sg, E_start, n_v = 0.0, 0.0, 0.0, 0

    rej = surplus - ch
    del_dis = np.where(k_s > 0, dis / k_s, 0.0)
    Q_del = del_dir + del_dis
    # electricity
    W_HP = np.where(np.isinf(COP_d), 0.0, del_dir / np.where(np.isinf(COP_d), 1, COP_d)) \
        + np.where(np.isinf(COP_s), 0.0, del_dis / np.where(np.isinf(COP_s), 1, COP_s))
    W_pump = p.hp_aux * Q_del
    W_aux = aux_st * dis
    Q_src = Q_dir + ch

    def mon(x):
        return np.bincount(MONTH, weights=x, minlength=12)

    out = dict(
        kind=kind, E_cap=E_cap, V=V, n_units=n_v, n_pass=n_pass, m=m, sigma=sg,
        Q_HP=Q_HP, Q_wh=Q_wh,
        T_b=T_b, gen=gen, kappa=kappa, COP_min=COP_min,
        m_Q_del=mon(Q_del), m_W_HP=mon(W_HP), m_W_pump=mon(W_pump),
        m_W_aux=mon(W_aux), m_Q_src=mon(Q_src), m_Q_DH=mon(Q_DH),
        m_Q_ch=mon(ch), m_Q_dis=mon(dis), m_Q_rej=mon(rej),
        m_Q_dir=mon(Q_dir),
    )
    # annual totals and indicators (Eqs. 3.26-3.27)
    tot = {k[2:]: float(v.sum()) for k, v in out.items() if k.startswith("m_")}
    out.update({"a_" + k: v for k, v in tot.items()})
    Qwh_a = Q_wh * H
    out.update(
        util=(tot["Q_dir"] + tot["Q_ch"]) / Qwh_a,
        curtail=tot["Q_rej"] / Qwh_a,
        SCOP=tot["Q_del"] / tot["W_HP"] if tot["W_HP"] > 0 else np.inf,
        eta_a=tot["Q_dis"] / tot["Q_ch"] if tot["Q_ch"] > 0 else np.nan,
        cycles=tot["Q_dis"] / E_cap if E_cap > 0 else 0.0,
        coverage=tot["Q_del"] / tot["Q_DH"],
        loss=float(loss.sum()), E_start=E_start,
        h_lift_below_15=int(((T_s - T_b) < 15).sum()),
        h_direct=int(((T_s - T_b) <= -p.dT_app).sum()),
        h_stop=int((~run_d).sum()),
        lift_mean=float(np.average(T_s - T_b, weights=np.maximum(del_dir, 1e-12))),
    )
    if keep_hourly:
        out["h"] = dict(T_amb=T_amb, T_s=T_s, Q_DH=Q_DH, Q_abs=Q_abs, cap=cap,
                        COP_d=COP_d, COP_s=COP_s, Q_dir=Q_dir, del_dir=del_dir,
                        ch=ch, dis=dis, del_dis=del_dis, rej=rej, loss=loss,
                        E=Es, Q_del=Q_del, W_HP=W_HP, Q_src=Q_src, c=c_h,
                        margin_d=margin_d, margin_s=margin_s, run_d=run_d)
    return out
