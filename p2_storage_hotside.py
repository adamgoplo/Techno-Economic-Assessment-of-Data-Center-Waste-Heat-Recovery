"""
Storage on the network side of the heat pump (Section 5.6, Table 5.7).

Every open choice favours the store: it charges at the supply temperature of the
hour, uses the widest swing of the year and needs no heat pump margin.

Run: python p2_storage_hotside.py

results/
  p2_storage_hotside.csv        best store per cell
  p2_storage_hotside_fixed.csv  fixed designs at kappa 0.5
  p2_storage_hotside_check.csv  zero volume against the no-storage runs
"""
from __future__ import annotations

import numpy as np

from core import econ
from core import inputs as I
from core import model as M
from core import sweep as S
from core.output import Run, write_csv

RUN = dict(check=True, argmax=True, fixed=True)

T_RET = {"4G": 35.0, "3G": 43.0}


def hot_run(p, tech, gen, kappa, kind="none", V=0.0, structure="flat", Q_DH=None):
    T_b, f = S.tech_params(p, tech)
    Q_wh = f * p.phi * p.P_IT
    T_amb = M.ambient()
    T_s = M.supply_temperature(p, gen, T_amb)
    if Q_DH is None:
        Q_DH = M.demand(p, Q_wh * M.H / kappa, T_amb)
    Q_abs = p.lam * Q_DH

    COP = M.cop(T_s - T_b, p.cop_handover, "thesis", p.cop_blend, p.cop_low, p.dT_app)
    k_d = M.src_per_del(COP)
    inv = np.where(np.isinf(COP), 0.0, 1.0 / np.where(np.isinf(COP), 1.0, COP))
    COP_min = float(np.min(COP))
    Q_HP = Q_wh * COP_min / (COP_min - 1.0)  # Eq. 3.25 with m = 0
    out_full = np.minimum(np.where(k_d > 0, Q_wh / k_d, 0.0), Q_HP)

    c_h = econ.c_av_monthly(p, np.bincount(M.MONTH, weights=Q_DH, minlength=12),
                            structure)[M.MONTH]
    aux_st = p.ttes_aux if kind == "TTES" else (p.ptes_aux if kind == "PTES" else 0.0)
    cost_lift = p.hp_vom + p.p_el * (inv + p.hp_aux) + p.p_DC * k_d
    run = c_h > cost_lift  # Eq. 3.19
    charge_ok = (c_h.max() > cost_lift) if kind != "none" else np.zeros(M.H, bool)
    margin_dis = c_h > p.p_el * (p.hp_aux + aux_st)

    Q_dir_del = np.where(run, np.minimum(out_full, Q_abs), 0.0)
    sur = np.where(charge_ok, out_full - Q_dir_del, 0.0)
    sur = np.where(run | charge_ok, sur, 0.0)
    need = np.where(margin_dis, np.maximum(Q_abs - Q_dir_del, 0.0), 0.0)

    if kind != "none" and V > 0:
        swing = float(T_s.max()) - T_RET[gen]
        a = p.alpha_ttes if kind == "TTES" else p.alpha_ptes
        E_cap = V * a * M.rho_cp() * swing
        n_v = M.n_tanks(p, V) if kind == "TTES" else 1
        sg = M.sigma(p, V / n_v, kind)
        ch, dis, loss, Es, E_start, n_pass = M.store_dispatch(
            sur.tolist(), need.tolist(), E_cap, 1.0 - sg)
    else:
        swing = float(T_s.max()) - T_RET[gen]
        E_cap, n_v, sg, n_pass, E_start = 0.0, 0, 0.0, 0, 0.0
        ch = dis = loss = Es = np.zeros(M.H)

    lifted = Q_dir_del + ch
    Q_del = Q_dir_del + dis
    Q_src = lifted * k_d
    rej = Q_wh - Q_src
    W_HP = lifted * inv
    W_pump = p.hp_aux * Q_del
    W_aux = aux_st * dis

    def mon(x):
        return np.bincount(M.MONTH, weights=x, minlength=12)

    s = dict(kind=kind, E_cap=E_cap, V=V, n_units=n_v, n_pass=n_pass, m=0.0, sigma=sg,
             Q_HP=Q_HP, Q_wh=Q_wh, T_b=T_b, gen=gen, kappa=kappa, COP_min=COP_min,
             swing=swing,
             m_Q_del=mon(Q_del), m_W_HP=mon(W_HP), m_W_pump=mon(W_pump),
             m_W_aux=mon(W_aux), m_Q_src=mon(Q_src), m_Q_DH=mon(Q_DH),
             m_Q_ch=mon(ch), m_Q_dis=mon(dis), m_Q_rej=mon(rej), m_Q_dir=mon(Q_dir_del))
    tot = {k[2:]: float(v.sum()) for k, v in s.items() if k.startswith("m_")}
    s.update({"a_" + k: v for k, v in tot.items()})
    s.update(util=(tot["Q_src"]) / (Q_wh * M.H), curtail=tot["Q_rej"] / (Q_wh * M.H),
             SCOP=tot["Q_del"] / tot["W_HP"] if tot["W_HP"] > 0 else np.inf,
             eta_a=tot["Q_dis"] / tot["Q_ch"] if tot["Q_ch"] > 0 else np.nan,
             cycles=tot["Q_dis"] / E_cap if E_cap > 0 else 0.0,
             loss=float(np.sum(loss)), E_start=E_start,
             E_end=float(Es[-1]) if np.size(Es) else 0.0)
    return s


def cost_breakeven(p, s, gen, st, val, e0):
    """Multiplier on the storage cost at which the store breaks even."""
    key = "ttes_cost_scale" if s["kind"] == "TTES" else "ptes_cost_scale"
    v0 = econ.evaluate(I.variant(p, **{key: 0.0}), s, gen, st)["NPV"] - e0["NPV"]
    return (-v0 / (val - v0) if val != v0 else np.nan), v0 - val


def balance(s, p):
    """Residuals of the source, storage and cyclic-year balances."""
    src = abs(s["a_Q_src"] + s["a_Q_rej"] - s["Q_wh"] * M.H) / (s["Q_wh"] * M.H)
    store = (abs(s["a_Q_ch"] - s["a_Q_dis"] - s["loss"]) / max(s["a_Q_ch"], 1e-12)
             if s["a_Q_ch"] > 0 else 0.0)
    cyc = abs(s["E_end"] - s["E_start"]) / max(s["E_cap"], 1e-12) if s["E_cap"] > 0 else 0.0
    return dict(source=src, store=store, cyclic=cyc)


def grid(p, gen, kappa, kind, st):
    """Volumes: tank up to one week of delivery, pit up to the annual surplus."""
    s0 = hot_run(p, "A", gen, kappa, "none", 0.0, st)
    swing = s0["swing"]
    a = p.alpha_ttes if kind == "TTES" else p.alpha_ptes

    def vol(E):
        return E / (a * M.rho_cp() * swing)

    if kind == "TTES":
        E_week = s0["a_Q_del"] / 52.0
        return np.geomspace(p.ttes_Vmin_fit, max(vol(E_week), p.ttes_Vmin_fit * 1.01), 10)
    E_sur = s0["a_Q_rej"] * s0["a_Q_del"] / max(s0["a_Q_src"], 1e-9)
    V_hi = max(vol(E_sur), p.ptes_Vmin_fit)
    return np.geomspace(p.ptes_Vmin_fit, V_hi, 8 if V_hi > p.ptes_Vmin_fit * 1.001 else 1)


def check(p):
    rows = []
    for gen, kap, st in (("4G", 0.25, "flat"), ("4G", 0.25, "seasonal"),
                         ("4G", 0.5, "flat"), ("3G", 0.25, "flat")):
        s = hot_run(p, "A", gen, kap, "none", 0.0, st)
        e = econ.evaluate(p, s, gen, st)
        s0, e0 = S.best_in_case(p, "A", "none", gen=gen, kappa=kap, structure=st)
        b = balance(s, p)
        rows.append(dict(gen=gen, kappa=kap, structure=st, NPV_hot=e["NPV"], NPV_model=e0["NPV"],
                         NPV_diff=abs(e["NPV"] - e0["NPV"]), Q_del_diff=abs(s["a_Q_del"] - s0["a_Q_del"]),
                         bal_source=b["source"], bal_store=b["store"], bal_cyclic=b["cyclic"]))
        print(f"  check {gen} k{kap:.2f} {st:8s} NPV diff {rows[-1]['NPV_diff']:.2e}  "
              f"Q_del diff {rows[-1]['Q_del_diff']:.2e}")
    write_csv("p2_storage_hotside_check.csv", list(rows[0]), rows)
    return rows


def argmax(p):
    rows = []
    for gen, kappa in (("4G", 0.25), ("4G", 0.5)):
        for st in ("flat", "seasonal"):
            s0 = hot_run(p, "A", gen, kappa, "none", 0.0, st)
            e0 = econ.evaluate(p, s0, gen, st)
            for kind in ("TTES", "PTES"):
                best = None
                for V in grid(p, gen, kappa, kind, st):
                    s = hot_run(p, "A", gen, kappa, kind, float(V), st)
                    e = econ.evaluate(p, s, gen, st)
                    val = e["NPV"] - e0["NPV"]
                    if best is None or val > best[0]:
                        best = (val, V, s, e)
                val, V, s, e = best
                C = econ.store_cost(p, V, kind)
                be, C_npv = cost_breakeven(p, s, gen, st, val, e0)
                b = balance(s, p)
                rows.append(dict(tech="A", gen=gen, kappa=kappa, structure=st, kind=kind, V=V,
                                 value=val, store_capex=C, store_cost_npv=C_npv, breakeven=be,
                                 cycles=s["cycles"], eta_a=s["eta_a"], sigma=s["sigma"],
                                 swing=s["swing"], bal_store=b["store"], bal_cyclic=b["cyclic"]))
                print(f"  argmax A {gen} k{kappa:.2f} {st:8s} {kind}: V {V:8.0f} m3  "
                      f"value {val / 1e3:8.1f} kEUR  break-even {rows[-1]['breakeven']:.3f}")
    write_csv("p2_storage_hotside.csv", list(rows[0]), rows)
    return rows


def fixed(p):
    rows = []
    gen, kappa, st = "4G", 0.5, "flat"
    s0 = hot_run(p, "A", gen, kappa, "none", 0.0, st)
    e0 = econ.evaluate(p, s0, gen, st)
    swing = s0["swing"]
    E_tank = 0.17 * s0["a_Q_del"] / 365.0  # 17 % of daily supply
    E_sur = s0["a_Q_rej"] * s0["a_Q_del"] / max(s0["a_Q_src"], 1e-9)
    for kind, E in (("TTES", E_tank), ("PTES", E_sur)):
        a = p.alpha_ttes if kind == "TTES" else p.alpha_ptes
        V = E / (a * M.rho_cp() * swing)
        V = max(V, p.ptes_Vmin_fit) if kind == "PTES" else max(V, p.ttes_Vmin_fit)
        s = hot_run(p, "A", gen, kappa, kind, float(V), st)
        e = econ.evaluate(p, s, gen, st)
        val = e["NPV"] - e0["NPV"]
        C = econ.store_cost(p, V, kind)
        be, C_npv = cost_breakeven(p, s, gen, st, val, e0)
        rows.append(dict(case="fixed design", kappa=kappa, kind=kind, V=V, E_cap=s["E_cap"],
                         value=val, store_capex=C, store_cost_npv=C_npv, breakeven=be,
                         cycles=s["cycles"],
                         moved=s["a_Q_dis"], curtail_none=s0["curtail"], curtail_store=s["curtail"]))
        print(f"  fixed {kind}: V {V:8.0f} m3  value {val / 1e6:7.3f} MEUR  break-even {be:.3f}")
    for kappa in (0.25, 0.5):
        s0 = hot_run(p, "A", gen, kappa, "none", 0.0, st)
        s = hot_run(p, "A", gen, kappa, "TTES", 900.0, st)
        rows.append(dict(case="900 m3 tank", kappa=kappa, kind="TTES", V=900.0, E_cap=s["E_cap"],
                         value=np.nan, store_capex=np.nan, store_cost_npv=np.nan, breakeven=np.nan,
                         cycles=s["cycles"],
                         moved=s["a_Q_dis"], curtail_none=s0["curtail"], curtail_store=s["curtail"]))
        print(f"  900 m3 tank k{kappa:.2f}: moves {s['a_Q_dis']:.0f} MWh/a, {s['cycles']:.2f} cycles, "
              f"curtailment {100 * s0['curtail']:.1f} -> {100 * s['curtail']:.1f} %")
    write_csv("p2_storage_hotside_fixed.csv", list(rows[0]), rows)
    return rows


if __name__ == "__main__":
    r = Run(__file__)
    p = I.base()
    ctrl = ""
    if RUN["check"]:
        c = check(p)
        ctrl += f"V=0 max NPV diff {max(x['NPV_diff'] for x in c):.1e}; "
    if RUN["argmax"]:
        a = argmax(p)
        ctrl += f"best value {max(x['value'] for x in a) / 1e3:.1f} kEUR; "
    if RUN["fixed"]:
        fixed(p)
    r.done(ctrl.strip())
