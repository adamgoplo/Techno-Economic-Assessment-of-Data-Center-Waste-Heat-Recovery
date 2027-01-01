"""
Two tests of the storage result (Section 3.6).

A. Linear programme with perfect foresight, an upper bound on any operating rule:

    max  sum_t [ (c_av - vom - p_el*aux) * Q_del - p_el * (W_HP + W_aux) - p_DC * Q_src ]
    s.t. x_dir + ch + rej     = Q_wh                 source balance
         E(t)                 = g*E(t-1) + ch - dis  cyclic year
         x_dir/k_d + dis/k_s <= min(Q_abs, Q_HP)     delivery limit
         0 <= E <= E_cap, all flows >= 0

B. Hourly electricity prices, DK1 day-ahead 2024 (Energi Data Service):
    'spot+adder'  spot plus a constant that restores the flat annual mean (Eq. 3.44)
    'spot only'   spot alone, a lower bound on the price of electricity
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from . import econ
from . import inputs as I
from . import model as M
from . import sweep as S


def _c_hourly(p, Q_DH, structure):
    m_Q_DH = np.bincount(M.MONTH, weights=Q_DH, minlength=12)
    return econ.c_av_monthly(p, m_Q_DH, structure)[M.MONTH]


def lp_operate(p, T_b, f, gen, kappa, kind, E_cap, m, structure="flat", Q_DH=None, price=None):
    """Optimal operation of one design, in the format of model.simulate()."""
    H = M.H
    T_amb = M.ambient()
    Q_wh = f * p.phi * p.P_IT
    T_s = M.supply_temperature(p, gen, T_amb)
    if Q_DH is None:
        Q_DH = M.demand(p, Q_wh * H / kappa, T_amb)
    Q_abs = p.lam * Q_DH
    kw = dict(handover=p.cop_handover, blend=p.cop_blend, low=p.cop_low, direct_margin=p.dT_app)
    COP_d = M.cop(T_s - T_b, **kw)
    COP_s = M.cop(T_s - (T_b - p.dT_ch), **kw)
    k_d, k_s = M.src_per_del(COP_d), M.src_per_del(COP_s)
    COP_min = float(np.min(COP_d))
    Q_HP = (1.0 + m) * Q_wh / M.src_per_del(np.array(COP_min)).item()
    cap = np.minimum(Q_abs, Q_HP)

    store = kind != "none" and E_cap > 0
    if store:
        V = M.volume(p, E_cap, T_b, kind)
        n_v = M.n_tanks(p, V) if kind == "TTES" else 1
        g = 1.0 - M.sigma(p, V / n_v, kind)
        aux = p.ttes_aux if kind == "TTES" else p.ptes_aux
    else:
        V, n_v, g, aux = 0.0, 0, 1.0, 0.0

    c = _c_hourly(p, Q_DH, structure)
    pe = np.full(H, p.p_el) if price is None else np.asarray(price, float)
    unit = c - p.hp_vom - pe * p.hp_aux
    w_d = np.where(np.isinf(COP_d), 0.0, 1.0 / np.where(np.isinf(COP_d), 1.0, COP_d - 1.0))
    w_s = np.where(np.isinf(COP_s), 0.0, 1.0 / np.where(np.isinf(COP_s), 1.0, COP_s - 1.0))
    # objective per unit of source heat
    obj_dir = unit / k_d - pe * w_d - p.p_DC
    if not store:
        # without a store every hour is independent
        x_dir = np.where(obj_dir > 0, np.minimum(Q_wh, cap * k_d), 0.0)
        ch = dis = E = np.zeros(H)
        obj_dis = obj_ch = np.zeros(H)
        status = "closed form"
    else:
        obj_dis = unit / k_s - pe * w_s - pe * aux
        obj_ch = np.full(H, -p.p_DC)
        n = 5 * H                                       # x_dir, ch, dis, rej, E
        ix = lambda j: np.arange(H) + j * H
        cvec = -np.concatenate([obj_dir, obj_ch, obj_dis, np.zeros(H), np.zeros(H)])
        r = np.arange(H)
        # source balance: x + ch + rej = Q_wh
        A1 = sparse.csr_matrix((np.ones(3 * H), (np.tile(r, 3), np.concatenate([ix(0), ix(1), ix(3)]))),
                               shape=(H, n))
        # storage balance, cyclic
        prev = np.roll(ix(4), 1)
        A2 = sparse.csr_matrix((np.concatenate([np.ones(H), -g * np.ones(H), -np.ones(H), np.ones(H)]),
                                (np.tile(r, 4), np.concatenate([ix(4), prev, ix(1), ix(2)]))), shape=(H, n))
        A_eq = sparse.vstack([A1, A2]).tocsr()
        b_eq = np.concatenate([np.full(H, Q_wh), np.zeros(H)])
        # delivery limit
        A_ub = sparse.csr_matrix((np.concatenate([1.0 / k_d, 1.0 / k_s]),
                                  (np.tile(r, 2), np.concatenate([ix(0), ix(2)]))), shape=(H, n))
        bounds = [(0, None)] * (4 * H) + [(0, E_cap)] * H
        res = linprog(cvec, A_ub=A_ub, b_ub=cap, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs-ipm")
        if res.status != 0:
            raise RuntimeError(res.message)
        x = res.x
        x_dir, ch, dis, E = x[ix(0)], x[ix(1)], x[ix(2)], x[ix(4)]
        status = res.message
    del_dir = x_dir / k_d
    del_dis = dis / k_s if store else np.zeros(H)
    Q_del = del_dir + del_dis
    W_HP = x_dir * w_d + (dis * w_s if store else 0.0)  # W = Q_src / (COP - 1)
    W_pump = p.hp_aux * Q_del
    W_aux = aux * dis
    Q_src = x_dir + ch
    rej = Q_wh - x_dir - ch

    def mon(v):
        return np.bincount(M.MONTH, weights=v, minlength=12)
    out = dict(kind=kind, E_cap=E_cap, V=V, n_units=n_v, m=m, Q_HP=Q_HP, Q_wh=Q_wh, T_b=T_b,
               gen=gen, kappa=kappa, COP_min=COP_min,
               m_Q_del=mon(Q_del), m_W_HP=mon(W_HP), m_W_pump=mon(W_pump), m_W_aux=mon(W_aux),
               m_Q_src=mon(Q_src), m_Q_DH=mon(Q_DH), m_Q_ch=mon(ch), m_Q_dis=mon(dis),
               m_Q_rej=mon(rej), m_Q_dir=mon(x_dir), lp_status=status,
               h_W=W_HP + W_pump + W_aux, h_Q_del=Q_del)
    out.update({"a_" + k[2:]: float(v.sum()) for k, v in list(out.items()) if k.startswith("m_")})
    out["eta_a"] = out["a_Q_dis"] / out["a_Q_ch"] if out["a_Q_ch"] > 0 else float("nan")
    out["cycles"] = out["a_Q_dis"] / E_cap if E_cap > 0 else 0.0
    out["E_min"] = float(E.min()) if store else 0.0
    out["objective"] = float((obj_dir * x_dir).sum() + (obj_dis * dis).sum() + (obj_ch * ch).sum())
    out["h"] = dict(x_dir=x_dir, ch=ch, dis=dis, rej=rej, E=E, cap=cap, k_d=k_d, k_s=k_s,
                    W_HP=W_HP, Q_del=Q_del, Q_src=Q_src, c=c, g=g, aux=aux)
    return out


def bound_in_cell(p, tech, kind, gen, kappa, structure="flat"):
    """Best storage value over the design grid, by the LP and by the merit order."""
    T_b, f = S.tech_params(p, tech)
    Q_wh = f * p.phi * p.P_IT
    Q_DH = M.demand(p, Q_wh * M.H / kappa)
    pts, _, _ = S.grid_points(p, T_b, f, gen, kappa, Q_DH)
    s0 = lp_operate(p, T_b, f, gen, kappa, "none", 0.0, 0.0, structure, Q_DH)
    n_lp = econ.evaluate(p, s0, gen, structure)["NPV"]
    best_lp, best_rule = None, None
    for k, E, m in pts:
        if k != kind:
            continue
        s_lp = lp_operate(p, T_b, f, gen, kappa, k, E, m, structure, Q_DH)
        e_lp = econ.evaluate(p, s_lp, gen, structure)
        s_r = M.simulate(p, T_b, f, gen, kappa, k, E, m, Q_DH=Q_DH, structure=structure)
        e_r = econ.evaluate(p, s_r, gen, structure)
        if best_lp is None or e_lp["NPV"] > best_lp[0]:
            best_lp = (e_lp["NPV"], s_lp["V"], m, s_lp["eta_a"], s_lp["a_Q_dis"])
        if best_rule is None or e_r["NPV"] > best_rule[0]:
            best_rule = (e_r["NPV"], s_r["V"], m)
    s_n = M.simulate(p, T_b, f, gen, kappa, Q_DH=Q_DH, structure=structure)
    n_rule = econ.evaluate(p, s_n, gen, structure)["NPV"]
    return dict(tech=tech, kind=kind, gen=gen, kappa=kappa, structure=structure,
                value_lp=best_lp[0] - n_lp, V_lp=best_lp[1], m_lp=best_lp[2],
                eta_lp=best_lp[3], Q_dis_lp=best_lp[4],
                value_rule=best_rule[0] - n_rule, V_rule=best_rule[1], m_rule=best_rule[2],
                npv_none_lp=n_lp, npv_none_rule=n_rule)


def fixed_design_bound(p, tech, kind, structure="flat"):
    """The same for the fixed designs of sweep.fixed_design()."""
    gen, kappa, _ = S.FIXED_CELL
    V, m = S.fixed_design(p, tech, kind)
    T_b, f = S.tech_params(p, tech)
    Q_wh = f * p.phi * p.P_IT
    Q_DH = M.demand(p, Q_wh * M.H / kappa)
    E = M.energy_from_volume(p, V, T_b, kind)
    e1 = econ.evaluate(p, lp_operate(p, T_b, f, gen, kappa, kind, E, m, structure, Q_DH), gen, structure)
    e0 = econ.evaluate(p, lp_operate(p, T_b, f, gen, kappa, "none", 0.0, 0.0, structure, Q_DH), gen, structure)
    r1 = econ.evaluate(p, M.simulate(p, T_b, f, gen, kappa, kind, E, m, Q_DH=Q_DH, structure=structure), gen, structure)
    r0 = econ.evaluate(p, M.simulate(p, T_b, f, gen, kappa, Q_DH=Q_DH, structure=structure), gen, structure)
    return dict(tech=tech, kind=kind, structure=structure, V=V, m=m,
                value_lp=e1["NPV"] - e0["NPV"], value_rule=r1["NPV"] - r0["NPV"])


# --- Hourly electricity prices ---
SPOT_FILE = Path(__file__).resolve().parent.parent / "data" / "dk1_spot_2024_utc.csv"
FEB29 = slice((31 + 28) * 24, (31 + 29) * 24)  # 29 February


def spot_2025():
    """Hourly DK1 price in model time, EUR2025/MWh."""
    s = np.loadtxt(SPOT_FILE)
    assert s.size == 8784, s.size
    s = np.roll(s, 1)  # UTC to UTC+1
    s = np.delete(s, np.arange(FEB29.start, FEB29.stop))
    return s * I.HICP[2025] / I.HICP[2024]


def price_series(kind, p=None):
    p = p or I.base()
    s = spot_2025()
    if kind == "spot+adder":
        return s + (p.p_el - s.mean())
    if kind == "spot only":
        return s
    if kind == "flat":
        return np.full(M.H, p.p_el)
    raise ValueError(kind)


def _hourly_W(p, s):
    h = s["h"]
    aux = p.ttes_aux if s["kind"] == "TTES" else (p.ptes_aux if s["kind"] == "PTES" else 0.0)
    return h["W_HP"] + p.hp_aux * h["Q_del"] + aux * h["dis"]


def evaluate_priced(p, s, W, gen, price, structure="flat"):
    W_tot = float(W.sum())
    p_eff = float((price * W).sum() / W_tot) if W_tot > 0 else float(price.mean())
    e = econ.evaluate(I.variant(p, p_el=p_eff), s, gen, structure)
    e["p_eff"] = p_eff
    return e


def rule_run(p, tech, gen, kappa, kind, E, m, price, structure="flat", T_b=None, f=None):
    """Merit order, which decides on the mean price, priced hourly."""
    T_b, f = S.tech_params(p, tech, T_b, f)
    q = I.variant(p, p_el=float(np.mean(price)))
    s = M.simulate(q, T_b, f, gen, kappa, kind, E, m, keep_hourly=True, structure=structure)
    return s, evaluate_priced(p, s, _hourly_W(p, s), gen, price, structure)


def lp_run(p, tech, gen, kappa, kind, E, m, price, structure="flat"):
    """Linear programme, which sees the hourly prices."""
    T_b, f = S.tech_params(p, tech)
    s = lp_operate(p, T_b, f, gen, kappa, kind, E, m, structure, price=price)
    return s, evaluate_priced(p, s, s["h_W"], gen, price, structure)


def grid(p, tech, gen, kappa):
    T_b, f = S.tech_params(p, tech)
    Q_wh = f * p.phi * p.P_IT
    Q_DH = M.demand(p, Q_wh * M.H / kappa)
    pts, _, _ = S.grid_points(p, T_b, f, gen, kappa, Q_DH)
    return pts


def cell_values(p, tech, gen, kappa, price_kind, structure="flat"):
    """Best storage value per kind, by the merit order and by the LP."""
    price = price_series(price_kind, p)
    out = {}
    _, r_none = rule_run(p, tech, gen, kappa, "none", 0.0, 0.0, price, structure)
    _, l_none = lp_run(p, tech, gen, kappa, "none", 0.0, 0.0, price, structure)
    out["none"] = dict(rule_NPV=r_none["NPV"], rule_LCOH=r_none["LCOH"], rule_p_eff=r_none["p_eff"],
                       lp_NPV=l_none["NPV"], lp_LCOH=l_none["LCOH"], lp_p_eff=l_none["p_eff"])
    for kind in ("TTES", "PTES"):
        br, bl = None, None
        for k, E, m in grid(p, tech, gen, kappa):
            if k != kind:
                continue
            sr, er = rule_run(p, tech, gen, kappa, k, E, m, price, structure)
            sl, el = lp_run(p, tech, gen, kappa, k, E, m, price, structure)
            if br is None or er["NPV"] > br[0]:
                br = (er["NPV"], sr["V"], m)
            if bl is None or el["NPV"] > bl[0]:
                bl = (el["NPV"], sl["V"], m, sl["a_Q_dis"], el["p_eff"])
        out[kind] = dict(rule_value=br[0] - r_none["NPV"], rule_V=br[1], rule_m=br[2],
                         lp_value=bl[0] - l_none["NPV"], lp_V=bl[1], lp_m=bl[2],
                         lp_Q_dis=bl[3], lp_p_eff=bl[4])
    return out


def fixed_values(p, tech, kind, price_kind, structure="flat"):
    gen, kappa, _ = S.FIXED_CELL
    price = price_series(price_kind, p)
    V, m = S.fixed_design(p, tech, kind)
    T_b, _ = S.tech_params(p, tech)
    E = M.energy_from_volume(p, V, T_b, kind)
    _, r1 = rule_run(p, tech, gen, kappa, kind, E, m, price, structure)
    _, r0 = rule_run(p, tech, gen, kappa, "none", 0.0, 0.0, price, structure)
    _, l1 = lp_run(p, tech, gen, kappa, kind, E, m, price, structure)
    _, l0 = lp_run(p, tech, gen, kappa, "none", 0.0, 0.0, price, structure)
    return dict(V=V, m=m, rule_value=r1["NPV"] - r0["NPV"], lp_value=l1["NPV"] - l0["NPV"],
                lp_p_eff_store=l1["p_eff"], lp_p_eff_none=l0["p_eff"])
