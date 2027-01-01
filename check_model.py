"""
Model verification (Section 3.8, Appendix B): energy balance and limiting cases,
storage calibration, dispatch rule, linear programme, economics, hand-over from
Part 1 and the reproduction of Romanov et al. Every test must pass.

Run: python check_model.py   (about 20 s)

results/
  check_model.csv  every test: name, ok (1/0), details
  p2_romanov.csv   reproduction of Romanov et al. (Table B.3)
"""
from __future__ import annotations

import json

import numpy as np
from openpyxl import load_workbook

from core import econ
from core import inputs as I
from core import model as M
from core import sweep as S
from core import bounds as L
from core.output import EXCEL, RESULTS, Run, read_csv, write_csv


def test_energy_balance(p, cases):
    out = []
    for (T_b, f, gen, kappa, kind, E, m) in cases:
        s = M.simulate(p, T_b, f, gen, kappa, kind, E, m, keep_hourly=True)
        h = s["h"]
        Q_wh = s["Q_wh"]
        # source balance
        src = np.abs(Q_wh - (h["Q_dir"] + h["ch"] + h["rej"])).max() / Q_wh
        # storage balance
        E_prev = np.concatenate([[s["E_start"]], h["E"][:-1]])
        st = np.abs(h["E"] - E_prev - (h["ch"] - h["dis"] - h["loss"])).max() / max(Q_wh, 1e-9)
        # cyclic year
        cyc = abs(h["E"][-1] - s["E_start"]) / max(E, 1e-9) if E > 0 else 0.0
        # heat pump balance
        hp = np.abs(h["Q_del"] - (h["Q_dir"] + h["dis"] + h["W_HP"])).max() / Q_wh
        # annual balance and limits
        ann = abs(s["a_Q_dir"] + s["a_Q_ch"] + s["a_Q_rej"] - Q_wh * M.H) / (Q_wh * M.H)
        over = float(max((h["Q_del"] - h["Q_abs"]).max(), (h["Q_del"] - s["Q_HP"]).max()))
        out.append(dict(case=(T_b, gen, kappa, kind, round(E), m), passes=s["n_pass"],
                        src=src, store=st, cyclic=cyc, hp=hp, annual=ann,
                        max_over_limit=over,
                        ok=max(src, st, hp, ann) < 1e-3 and cyc < 1e-6 and over < 1e-9))
    return out


def test_limits(p):
    res = {}
    # (a) vanishing storage returns the no-storage run
    s0 = M.simulate(p, 45.1, 0.95, "4G", 0.5)
    s1 = M.simulate(p, 45.1, 0.95, "4G", 0.5, "TTES", 1e-6, 0.0)
    d = max(abs(s1["a_Q_del"] - s0["a_Q_del"]), abs(s1["a_Q_rej"] - s0["a_Q_rej"]))
    res["zero_store"] = dict(ch=s1["a_Q_ch"], diff=d, ok=d < 1e-3 and s1["a_Q_ch"] < 1e-2)
    # (b) source above supply by the approach: no electricity
    Ts = np.full(M.H, 45.1 - p.dT_app)
    s = M.simulate(p, 45.1, 0.95, "4G", 0.25, T_s=Ts)
    s2 = M.simulate(p, 45.1, 0.95, "4G", 0.25, T_s=Ts + 0.01)
    res["zero_lift"] = dict(W=s["a_W_HP"], dQ=s["a_Q_del"] - s["a_Q_dir"], W_inside=s2["a_W_HP"],
                            ok=s["a_W_HP"] == 0 and abs(s["a_Q_del"] - s["a_Q_dir"]) < 1e-6
                            and s2["a_W_HP"] > 0)
    # (c) zero avoided cost: NPV equals the discounted cost stream
    q = I.variant(p, c_av=0.0)
    s = M.simulate(q, 45.1, 0.95, "4G", 0.25)
    e = econ.evaluate(q, s, "4G")
    W = s["a_W_HP"] + s["a_W_pump"] + s["a_W_aux"]
    C = e["capex"]
    cost_t = (q.p_el * W + q.hp_fom * s["Q_HP"] + q.hp_vom * s["a_Q_del"]
              + q.int_fom * (C["hx"] + C["pipe"]) + q.p_DC * s["a_Q_src"])
    pv = sum(cost_t / (1 + q.r) ** t for t in range(1, q.N + 1))
    rv = sum(c * (L - q.N) / L for c, L in ((C["hx"], q.life_hx), (C["pipe"], q.life_pipe),
                                            (C["hp"], q.life_hp)) if L > q.N)
    expect = -C["total"] - pv + rv / (1 + q.r) ** q.N
    res["zero_value"] = dict(NPV=e["NPV"], expect=expect,
                             ok=abs(e["NPV"] - expect) < 1e-6 * abs(expect))
    return res


def reference_cycle(p, kind, V):
    """Retention over half a year of charge and half a year of discharge."""
    return (1.0 - M.sigma(p, V, kind)) ** (M.H // 2)


def _duty_eta(sg, period_h, E_cap=100.0):
    """Annual efficiency of a store on a regular charge-discharge duty."""
    rate = E_cap / (period_h / 2.0)
    t = np.arange(M.H)
    charging = (t % period_h) < period_h / 2
    sur = np.where(charging, rate, 0.0).tolist()
    need = np.where(charging, 0.0, rate).tolist()
    ch, dis, *_ = M.store_dispatch(sur, need, E_cap, 1.0 - sg)
    return float(dis.sum() / ch.sum())


def test_storage(p):
    out = {}
    out["tank_at_ref"] = reference_cycle(p, "TTES", p.V_ref_ttes)
    out["pit_at_ref"] = reference_cycle(p, "PTES", p.V_ref_ptes)
    s_t = M.sigma(p, p.V_ref_ttes, "TTES")
    out["tank_loss_day_at_ref"] = 1.0 - (1.0 - s_t) ** 24
    out["calibration_ok"] = (abs(out["tank_loss_day_at_ref"] - p.loss_ttes_day) < 1e-9
                             and abs(out["pit_at_ref"] - p.rte_ptes) < 1e-9
                             and abs(M._rte_reference(M.sigma_ref(p.rte_ptes)) - p.rte_ptes) < 1e-9)
    # at fixed size, efficiency falls as the store cycles less often
    sg = M.sigma(p, p.V_ref_ttes, "TTES")
    periods = (24, 168, 720, 8760)
    etas = [_duty_eta(sg, P) for P in periods]
    out["eta_vs_period"] = list(zip(periods, etas))
    # at fixed duty, efficiency rises with size
    sizes = (1000.0, 3000.0, 12000.0)
    etas_v = [_duty_eta(M.sigma(p, V, "TTES"), 168) for V in sizes]
    out["eta_vs_size"] = list(zip(sizes, etas_v))
    out["direction_ok"] = bool(np.all(np.diff(etas) < 0) and np.all(np.diff(etas_v) > 0))
    T_b = 45.1
    out["ttes_rows"] = []
    for V in (2000.0, 8000.0, 30000.0):
        E = M.energy_from_volume(p, V, T_b, "TTES")
        s = M.simulate(p, T_b, 0.95, "4G", 0.5, "TTES", E, 0.3)
        out["ttes_rows"].append((V, s["cycles"], s["eta_a"]))
    out["ok"] = out["calibration_ok"] and out["direction_ok"]
    return out


def test_cop(p):
    L = np.linspace(1e-3, 140.0, 140001)
    c = M.cop(L, p.cop_handover, "thesis", p.cop_blend, p.cop_low)
    d = np.diff(c)
    flat = (L[1:] <= M.LIFT_FIT_MIN) if p.cop_low == "clip15" else np.zeros(d.size, bool)
    mono = bool(np.all(d[~flat] < 0) and np.all(np.abs(d[flat]) < 1e-12))
    jump = float(np.abs(d).max())
    m = p.dT_app
    edge = M.cop(np.array([-m - 1e-9, -m + 1e-9, 0.0]), p.cop_handover, "thesis", p.cop_blend,
                 p.cop_low, direct_margin=m)
    zero_val = M.cop_ruhnau(M.LIFT_FIT_MIN if p.cop_low == "clip15" else 0.0)
    return dict(monotone=mono, max_step_per_mK=jump, at_25=float(M.cop(np.array(25.0))),
                direct_edge=edge.tolist(),
                ok=bool(mono and jump < 0.01 and np.isinf(edge[0]) and np.isfinite(edge[1])
                        and abs(edge[1] - zero_val) < 1e-12))


def test_cop_cycle(p):
    """COP correlation against the cycle table of p2_cop_cycle.py: the cycle obeys the
    second law, its COP falls with lift, and the correlation is bracketed at every
    catalogue machine."""
    name = "p2_cop_cycle.csv"
    if not (RESULTS / name).exists():
        return dict(ok=False, missing=name, hint="run p2_cop_cycle.py first")
    rows = read_csv(name)
    grid = [r for r in rows if r["block"] == "grid" and r["COP_cycle"] is not None]
    dea = [r for r in rows if r["block"] == "dea"]

    # second law
    eta_max = max(r["eta_C_cycle"] for r in grid + dea)

    # COP falls with lift
    mono = True
    series = {}
    for r in grid:
        series.setdefault((r["fluid"], r["glide_K"], r["pinch_K"], r["eta_is"]), []).append(
            (r["lift_K"], r["COP_cycle"]))
    for s in series.values():
        s.sort()
        mono &= all(b[1] < a[1] for a, b in zip(s, s[1:]))

    # bracketed at every catalogue machine
    bracket = []
    for w in sorted({r["window"] for r in dea}):
        c = [r for r in dea if r["window"] == w]
        lo = min(min(r["COP_cycle"] for r in c), c[0]["COP_dea"])
        hi = max(max(r["COP_cycle"] for r in c), c[0]["COP_dea"])
        bracket.append((w, lo <= c[0]["COP_model"] <= hi))

    # deviation in the operating windows, reported only
    T_b = I.SCEN["A"]["T_b"]
    dev = {}
    for gen in ("4G", "3G"):
        T_s = M.supply_temperature(p, gen)
        lo, hi = float(T_s.min()) - T_b, float(T_s.max()) - T_b
        q = [r["ratio_model_cycle"] for r in grid
             if r["suited"] and r["glide_K"] == 3.0 and lo <= r["lift_K"] <= hi]
        dev[gen] = dict(lift=(round(lo, 1), round(hi, 1)),
                        pct_min=round(100 * (min(q) - 1), 1),
                        pct_max=round(100 * (max(q) - 1), 1))
    return dict(rows=len(rows), max_eta_carnot=eta_max, monotone=mono,
                bracketed=bracket, deviation_3K_glide_pct=dev,
                ok=bool(eta_max < 1.0 and mono and all(b for _, b in bracket)))


def test_hx_area(p):
    """Exchanger area: ratio 1 at the reference approach, falling as the approach
    widens, effectiveness below 1."""
    ref = econ.hx_area_ratio(I.variant(p, dT_app=I.DT_APP_REF))
    lo, hi = I.RANGES["dT_app"]
    grid = np.linspace(lo, hi, 61)
    a = np.array([econ.hx_area_ratio(I.variant(p, dT_app=float(d))) for d in grid])
    falls = bool(np.all(np.diff(a) < 0))
    eps_max = float(max(p.cool_dT, p.pipe_dT) / (grid.min() + p.pipe_dT))
    no_cross = bool(p.cool_dT < grid.min() + p.pipe_dT)
    Q = I.SCEN["A"]["f_liq"] * p.phi * p.P_IT
    cost = {d: econ.hx_cost(I.variant(p, dT_app=d), Q) for d in (lo, I.DT_APP_REF, hi)}
    return dict(ratio_at_ref=ref, falls_with_approach=falls, eps_max=eps_max,
                no_temperature_cross=no_cross,
                ratio_lo=float(a[0]), ratio_hi=float(a[-1]),
                cost_EUR={str(k): round(v) for k, v in cost.items()},
                ok=bool(abs(ref - 1.0) < 1e-12 and falls and eps_max < 1.0 and no_cross))


def test_hand_hour(p):
    """Every hourly flow of one store run, recomputed from its inputs."""
    T_b, f, kappa = 45.1, 0.95, 0.5
    V = 15000.0  # two tanks
    E = M.energy_from_volume(p, V, T_b, "TTES")
    s = M.simulate(p, T_b, f, "4G", kappa, "TTES", E, 0.3, keep_hourly=True)
    h = s["h"]
    n = int(np.ceil(V / p.ttes_Vmax_unit))
    s0 = 1.0 - (1.0 - p.loss_ttes_day) ** (1.0 / 24.0)
    sig = s0 * (p.V_ref_ttes / (V / n)) ** (1.0 / 3.0)
    Tdis = T_b - p.dT_ch
    kw = dict(handover=p.cop_handover, blend=p.cop_blend, low=p.cop_low, direct_margin=p.dT_app)
    cd = M.cop(h["T_s"] - T_b, **kw)
    cs = M.cop(h["T_s"] - Tdis, **kw)
    kd, ks = (cd - 1) / cd, (cs - 1) / cs
    Qwh = f * p.phi * p.P_IT
    cap = np.minimum(p.lam * h["Q_DH"], s["Q_HP"])
    Qdir = np.minimum(Qwh, cap * kd)
    ddir = Qdir / kd
    Qdel = ddir + h["dis"] / ks
    W = ddir / cd + (h["dis"] / ks) / cs
    err = dict(
        sigma=abs(s["sigma"] - sig) / sig,
        n_units=s["n_units"] - n,
        Q_dir=float(np.abs(Qdir - h["Q_dir"]).max()),
        Q_del=float(np.abs(Qdel - h["Q_del"]).max()),
        W_HP=float(np.abs(W - h["W_HP"]).max()),
        dis_le_headroom=float((h["dis"] / ks - np.maximum(cap - ddir, 0)).max()),
        W_aux=abs(s["a_W_aux"] - p.ttes_aux * s["a_Q_dis"]),
        Q_src=abs(s["a_Q_src"] - (s["a_Q_dir"] + s["a_Q_ch"])),
        COP_s_differs=float(np.abs(cs - cd).min()),
    )
    ok = (err["sigma"] < 1e-12 and err["n_units"] == 0 and max(
        err["Q_dir"], err["Q_del"], err["W_HP"], err["W_aux"], err["Q_src"]) < 1e-9
        and err["dis_le_headroom"] < 1e-9 and err["COP_s_differs"] > 0.1 and s["a_Q_dis"] > 0)
    return dict(err, ok=bool(ok))


def test_economics(p):
    """Replacement, residual value, payback, LCOH and p_DC^max, rebuilt year by year."""
    out = {}
    q = I.variant(p, life_ptes=15.0, c_av=52.0)
    T_b = 45.1
    E = M.energy_from_volume(q, 60000.0, T_b, "PTES")
    # smallest pit: positive in year 14, replaced in 15, recovers by 20
    s = M.simulate(q, T_b, 0.95, "4G", 0.25, "PTES", E, 0.0)
    e = econ.evaluate(q, s, "4G")
    C = e["capex"]
    r, N = q.r, q.N
    W = s["a_W_HP"] + s["a_W_pump"] + s["a_W_aux"]
    cost = (q.p_el * W + q.hp_fom * s["Q_HP"] + q.hp_vom * s["a_Q_del"] + q.ptes_fom_m3 * s["V"]
            + q.int_fom * (C["hx"] + C["pipe"]) + q.p_DC * s["a_Q_src"])
    rev = q.c_av * s["a_Q_del"]
    flows = [-C["total"]] + [rev - cost for _ in range(N)]
    flows[15] -= C["store"]  # pit replaced in year 15
    rv = (C["store"] * (30 - 20) / 15 + C["hp"] * 5 / 25 + C["hx"] * 5 / 25 + C["pipe"] * 20 / 40)
    npv = sum(f / (1 + r) ** t for t, f in enumerate(flows)) + rv / (1 + r) ** N
    pv_q = sum(s["a_Q_del"] / (1 + r) ** t for t in range(1, N + 1))
    pv_cost = C["total"] + C["store"] / (1 + r) ** 15 + sum(cost / (1 + r) ** t for t in range(1, N + 1)) \
        - rv / (1 + r) ** N
    lcoh = pv_cost / pv_q
    npv0 = npv + sum(q.p_DC * s["a_Q_src"] / (1 + r) ** t for t in range(1, N + 1))
    pdc = npv0 / sum(s["a_Q_src"] / (1 + r) ** t for t in range(1, N + 1))
    cum = np.cumsum(flows)[1:]
    neg = [t for t, c in enumerate(cum, start=1) if c < 0]
    pb = (neg[-1] + 1) if neg and neg[-1] < N else (1 if not neg else float("nan"))
    out.update(NPV=(e["NPV"], npv), LCOH=(e["LCOH"], lcoh), pdc=(e["pdc_max"], pdc),
               payback=(e["payback"], pb), RV=(e["RV"], rv), cum=[round(float(x)) for x in cum])
    mach = []
    for Q, tot, mp in ((0.8, 1.13e6, 0.55e6), (2.0, 1.04e6, 0.455e6), (4.0, 0.95e6, 0.36e6)):
        got = econ.hp_specific(I.variant(q, hp_machine=500e3), Q, "4G")
        mach.append((Q, got, tot - mp + 500e3))
    out["machine"] = mach
    close = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))
    ok = all(close(*out[k]) for k in ("NPV", "LCOH", "pdc", "RV")) \
        and (out["payback"][0] == out["payback"][1]
             or (np.isnan(out["payback"][0]) and np.isnan(out["payback"][1]))) \
        and all(abs(g - x) < 1e-6 for _, g, x in mach)
    out["ok"] = bool(ok)
    return out


def _margin(p, c, h, W, aux):
    """Annual operating margin of an hourly dispatch, independent of the LP objective."""
    Q_del, Q_src = h["Q_del"], h["x_dir"] + h["ch"]
    return float((c * Q_del - p.hp_vom * Q_del
                  - p.p_el * (W + p.hp_aux * Q_del + aux * h["dis"])
                  - p.p_DC * Q_src).sum())


def test_lp(p):
    """The linear programme: (1) obeys the physics of the simulation, (2) its objective
    equals the recomputed margin, (3) the merit order is never better, (4) without
    storage it equals the simulation."""
    T_b, f = S.tech_params(p, "A")
    gen, kappa = "4G", 0.5
    q = I.variant(p, p_DC=5.0)
    E_cap = M.energy_from_volume(q, 3000.0, T_b, "TTES")
    out, ok = {}, True
    for st in ("flat", "seasonal"):
        sl = L.lp_operate(q, T_b, f, gen, kappa, "TTES", E_cap, 0.3, st)
        h = sl["h"]
        g, aux = h["g"], h["aux"]
        Q_wh = f * q.phi * q.P_IT
        T_s = M.supply_temperature(q, gen)
        kw = dict(handover=q.cop_handover, blend=q.cop_blend, low=q.cop_low, direct_margin=q.dT_app)
        cd = M.cop(T_s - T_b, **kw)
        cs = M.cop(T_s - (T_b - q.dT_ch), **kw)
        kd, ks = M.src_per_del(cd), M.src_per_del(cs)
        V = M.volume(q, E_cap, T_b, "TTES")
        g_ind = 1.0 - M.sigma(q, V / M.n_tanks(q, V), "TTES")
        W = h["x_dir"] / np.where(np.isinf(cd), np.inf, cd - 1) + h["dis"] / np.where(np.isinf(cs), np.inf, cs - 1)
        Ep = np.roll(h["E"], 1)
        feas = dict(
            dynamics=float(np.abs(h["E"] - g_ind * Ep - h["ch"] + h["dis"]).max()),
            capacity=float((h["E"] - E_cap).max()),
            nonneg=float(-min(h["x_dir"].min(), h["ch"].min(), h["dis"].min(), h["rej"].min(), h["E"].min())),
            delivery=float((h["x_dir"] / kd + h["dis"] / ks - h["cap"]).max()),
            balance=float(np.abs(h["x_dir"] + h["ch"] + h["rej"] - Q_wh).max()),
            W_reported=abs(sl["a_W_HP"] - W.sum()),
            Q_src_reported=abs(sl["a_Q_src"] - (h["x_dir"] + h["ch"]).sum()),
            Q_del_reported=abs(sl["a_Q_del"] - (h["x_dir"] / kd + h["dis"] / ks).sum()),
            loss_used=abs(g - g_ind),
        )
        m_lp = _margin(q, h["c"], h, W, aux)
        sr = M.simulate(q, T_b, f, gen, kappa, "TTES", E_cap, 0.3, keep_hourly=True, structure=st)
        hr = sr["h"]
        hr = dict(Q_del=hr["Q_del"], x_dir=hr["Q_dir"], ch=hr["ch"], dis=hr["dis"])
        m_rule = _margin(q, h["c"], hr, sr["h"]["W_HP"], aux)
        o = dict(feas=feas, objective=sl["objective"], margin_lp=m_lp, margin_rule=m_rule)
        tol = 1e-6
        ok_st = (feas["dynamics"] < tol and feas["capacity"] < tol and feas["nonneg"] < tol
                 and feas["delivery"] < tol and feas["balance"] < tol and feas["W_reported"] < 1e-6
                 and feas["Q_src_reported"] < 1e-6 and feas["Q_del_reported"] < 1e-6
                 and feas["loss_used"] < 1e-12
                 and abs(sl["objective"] - m_lp) < 1e-6 * max(1.0, abs(m_lp))
                 and m_lp >= m_rule - 1e-6)
        o["ok"] = bool(ok_st)
        ok = ok and ok_st
        out[st] = o
    # (4) no storage: identical to the simulation
    for st in ("flat", "seasonal"):
        n_l = econ.evaluate(p, L.lp_operate(p, T_b, f, gen, kappa, "none", 0.0, 0.0, st), gen, st)["NPV"]
        n_r = econ.evaluate(p, M.simulate(p, T_b, f, gen, kappa, structure=st), gen, st)["NPV"]
        out["none_" + st] = (n_l, n_r)
        ok = ok and abs(n_l - n_r) <= 1e-6 * max(1.0, abs(n_r))
    out["ok"] = bool(ok)
    return out


def test_dispatch(p):
    """Dispatch rule (Eq. 3.19): (1) the heat pump runs exactly where the margin is
    positive, (2) the store discharges only where both margins are, (3) the rule is
    never worse than must-run, (4) the balance closes with stopped hours, (5-7) the
    store charges only if a discharge can follow."""
    out, ok = {}, True
    T_b, f = S.tech_params(p, "A")
    q = I.variant(p, p_DC=5.0)
    tol = 1e-9
    for gen in ("4G", "3G"):
        for st in ("flat", "seasonal"):
            s = M.simulate(q, T_b, f, gen, 0.25, "TTES", M.energy_from_volume(q, 2000.0, T_b, "TTES"), 0.3,
                           keep_hourly=True, structure=st)
            h = s["h"]
            T_s = M.supply_temperature(q, gen)
            kw = dict(handover=q.cop_handover, blend=q.cop_blend, low=q.cop_low, direct_margin=q.dT_app)
            cd = M.cop(T_s - T_b, **kw)
            cs = M.cop(T_s - (T_b - q.dT_ch), **kw)
            inv = lambda c: np.where(np.isinf(c), 0.0, 1.0 / np.where(np.isinf(c), 1.0, c))
            c_m = econ.c_av_monthly(q, s["m_Q_DH"], st)[M.MONTH]
            md = c_m - q.hp_vom - q.p_el * (inv(cd) + q.hp_aux) - q.p_DC * M.src_per_del(cd)
            ms = c_m - q.hp_vom - q.p_el * (inv(cs) + q.hp_aux + q.ttes_aux * M.src_per_del(cs))
            runs = h["Q_dir"] > 0
            E_prev = np.concatenate([[s["E_start"]], h["E"][:-1]])
            del_dir = h["Q_dir"] / M.src_per_del(cd)
            room = np.maximum(h["cap"] - del_dir, 0.0)
            should = (md > 0) & (ms > 0) & (room > 1e-6) & (E_prev > 1e-6)
            o = dict(h_stop=s["h_stop"],
                     run_margin_min=float(md[runs].min()) if runs.any() else float("nan"),
                     pos_not_run=int(((md > 0) & ~runs).sum()),
                     stop_dir=float(h["Q_dir"][md <= 0].sum()), stop_dis=float(h["dis"][md <= 0].sum()),
                     dis_bad=float(h["dis"][ms <= 0].sum()),
                     dis_missing=int((should & (h["dis"] <= tol)).sum()),
                     h_should_dis=int(should.sum()),
                     margin_match=float(max(np.abs(md - h["margin_d"]).max(), np.abs(ms - h["margin_s"]).max())))
            mr = I.variant(q, dispatch="must-run")
            for qq, tag in ((q, "econ"), (mr, "must")):
                o["npv_none_" + tag] = econ.evaluate(qq, M.simulate(qq, T_b, f, gen, 0.25, structure=st), gen, st)["NPV"]
            ok_ = ((not runs.any() or o["run_margin_min"] > 0) and o["pos_not_run"] == 0
                   and o["stop_dir"] == 0 and o["stop_dis"] == 0
                   and o["dis_bad"] == 0 and o["dis_missing"] == 0 and o["margin_match"] < 1e-9
                   and o["npv_none_econ"] >= o["npv_none_must"] - 1e-6)
            o["ok"] = bool(ok_)
            ok = ok and ok_
            out[f"{gen}|{st}"] = o
    ok = ok and any(out[k]["h_should_dis"] > 0 for k in out)
    # (3) base, flat: identical to must-run
    s_e = M.simulate(p, T_b, f, "4G", 0.25)
    s_m = M.simulate(I.variant(p, dispatch="must-run"), T_b, f, "4G", 0.25)
    out["base_flat"] = dict(h_stop=s_e["h_stop"], dQ=abs(s_e["a_Q_del"] - s_m["a_Q_del"]))
    ok = ok and s_e["h_stop"] == 0 and out["base_flat"]["dQ"] == 0.0
    # (4) balance with stopped hours
    s = M.simulate(q, T_b, f, "3G", 0.25, "PTES", 3000.0, 1.0, keep_hourly=True, structure="seasonal")
    h = s["h"]
    E_prev = np.concatenate([[s["E_start"]], h["E"][:-1]])
    bal = max(float(np.abs(s["Q_wh"] - (h["Q_dir"] + h["ch"] + h["rej"])).max()),
              float(np.abs(h["E"] - E_prev - (h["ch"] - h["dis"] - h["loss"])).max()),
              float(np.abs(h["Q_del"] - (h["Q_dir"] + h["dis"] + h["W_HP"])).max()))
    out["balance_stopped"] = dict(h_stop=s["h_stop"], max_err=bal)
    ok = ok and bal < 1e-6 and s["h_stop"] > 0
    # (5) no discharge possible: no charge
    q25 = I.variant(p, p_DC=25.0)
    s = M.simulate(q25, T_b, f, "4G", 0.25, "PTES", 1000.0, 0.0, keep_hourly=True)
    out["no_dis_no_ch"] = dict(h_stop=s["h_stop"], ch=float(s["h"]["ch"].sum()), dis=float(s["h"]["dis"].sum()))
    ok = ok and s["h_stop"] == M.H and out["no_dis_no_ch"]["ch"] == 0.0
    # (6) direct running alone does not open the charge gate
    s = M.simulate(q, T_b, f, "3G", 0.25, "PTES", 3000.0, 1.0, keep_hourly=True, structure="seasonal")
    hh = s["h"]
    out["gate_both"] = dict(h_run=int((hh["Q_dir"] > 0).sum()),
                            h_both=int(((hh["margin_d"] > 0) & (hh["margin_s"] > 0)).sum()),
                            ch=float(hh["ch"].sum()))
    ok = ok and out["gate_both"]["h_run"] > 0 and out["gate_both"]["h_both"] == 0 and out["gate_both"]["ch"] == 0.0
    # (7) open gate: the surplus of a stopped hour is charged
    s = M.simulate(q, T_b, f, "4G", 0.25, "TTES", M.energy_from_volume(q, 2000.0, T_b, "TTES"), 0.3,
                   keep_hourly=True, structure="seasonal")
    stop = s["h"]["Q_dir"] <= 0
    out["charge_stopped"] = dict(h_stop=int(stop.sum()), ch_stopped=float(s["h"]["ch"][stop].sum()),
                                 dis=float(s["h"]["dis"].sum()))
    ok = ok and out["charge_stopped"]["h_stop"] > 0 and out["charge_stopped"]["ch_stopped"] > 0 \
        and out["charge_stopped"]["dis"] > 0
    out["ok"] = bool(ok)
    return out


def test_sensitivity_code(p):
    """Fixed designs, break-even multiplier, machine price band and payback status."""
    out = {}
    gen, kappa, st = S.FIXED_CELL
    T_b, f = S.tech_params(p, "A")
    Q_wh = f * p.phi * p.P_IT
    # fixed volumes
    V_t, m_t = S.fixed_design(p, "A", "TTES")
    E_t = 0.17 * (Q_wh * M.H / kappa) / 365.0
    out["tank"] = (V_t, E_t / (p.alpha_ttes * M.rho_cp() * (T_b - p.dT_ch - p.T_st_min)), m_t)
    V_p, m_p = S.fixed_design(p, "A", "PTES")
    s0 = M.simulate(p, T_b, f, gen, kappa)
    V_cur = s0["a_Q_rej"] / (p.alpha_ptes * M.rho_cp() * (T_b - p.dT_ch - p.T_st_min))
    out["pit"] = (V_p, max(V_cur, p.ptes_Vmin_fit), m_p)
    # the value splits into store and margin
    v = S._fixed_value(p, "A", "TTES", V_t, m_t, gen, kappa, st)
    e1 = econ.evaluate(p, M.simulate(p, T_b, f, gen, kappa, "TTES", E_t, m_t), gen, st)
    e0 = econ.evaluate(p, s0, gen, st)
    out["value"] = (v["value"], e1["NPV"] - e0["NPV"], v["value_store"] + v["value_margin"])
    # zero value at the break-even multiplier
    b = S._cost_breakeven(p, "A", "TTES", V_t, m_t, gen, kappa, st)
    vb = S._fixed_value(I.variant(p, ttes_cost_scale=b), "A", "TTES", V_t, m_t, gen, kappa, st)["value"]
    out["breakeven"] = (b, vb)
    # machine price band, 2018 to 2025
    k = I.CEPCI[I.BASE_YEAR] / I.CEPCI[2018]
    out["machine"] = (I.RANGES["hp_machine"], (250e3 * k, 700e3 * k))
    # payback status 'never'
    q = I.variant(p, c_av=0.0)
    out["never"] = econ.evaluate(q, s0, gen, st)["payback_status"]
    q = I.variant(p, c_av=200.0)
    ev = econ.evaluate(q, s0, gen, st)
    out["pays"] = (ev["payback"], ev["payback_status"], int(np.ceil(ev["C0"] / ev["cf"])))
    close = lambda a, c: abs(a - c) <= 1e-9 * max(1.0, abs(c))
    ok = (close(out["tank"][0], out["tank"][1]) and out["tank"][2] == 0.3
          and close(out["pit"][0], out["pit"][1]) and out["pit"][2] == 1.0
          and close(out["value"][0], out["value"][1]) and close(out["value"][0], out["value"][2])
          and abs(vb) < 1e-3
          and all(close(a, c) for a, c in zip(*out["machine"]))
          and out["never"] == "never"
          and out["pays"][1] == "ok" and out["pays"][0] == out["pays"][2])
    out["ok"] = bool(ok)
    return out


ROMANOV = {  # supply degC: (demand GWh, floor degC, LCOH, COP, peak MW)
    120: (12.0, 70.0, 124.0, 3.4, 1.93),
    95: (11.0, 70.0, 119.0, 3.6, 0.78),
    70: (9.0, 48.0, 94.0, 6.9, 0.33),
    48: (8.0, 48.0, 88.0, 7.5, 0.24),
}


def test_romanov(p):
    """Reproduction of Romanov et al. with their inputs (Section 3.8). Weather, demand
    model and heat pump cost line are this thesis's own; the cooling term is bounded."""
    T_amb = M.ambient()
    rows = []
    for Td, (Qd, Tfl, L_pub, COP_pub, Wmax_pub) in ROMANOV.items():
        x = np.clip((10.0 - T_amb) / 25.0, 0.0, 1.0)
        T_s = Tfl + (Td - Tfl) * x
        # their heat pump runs whenever there is demand
        q = I.variant(p, lam=1.0, dispatch="must-run")
        Q_DH = M.demand(q, Qd * 1000.0, T_amb)
        s = M.simulate(q, 30.7, 1.0, "4G", 0.25, T_s=T_s, cop_model="romanov_eq6",
                       Q_wh_override=0.79, Q_DH=Q_DH, keep_hourly=True)
        h = s["h"]
        Q_HP = s["Q_HP"]
        hp_cost = econ.hp_specific(q, Q_HP, "4G") * Q_HP
        capex = (hp_cost + 0.05 * 1e6) * 1.1 * 1.1
        r, L = 0.07, 25
        an = capex * (1 + r) ** L * r / ((1 + r) ** L - 1)
        Q_rest = Qd * 1000.0 - s["a_Q_del"]
        om = q.hp_fom * Q_HP + q.hp_vom * s["a_Q_del"]
        el = 244.6 * s["a_W_HP"]
        not_taken = 0.79 * M.H - s["a_Q_dir"]
        cool_free = 0.02 * not_taken * 244.6
        warm = T_amb > 15.0
        rest_h = 0.79 - h["Q_dir"]
        cool_conv = float((rest_h[warm]).sum()) * 180.0 + 0.02 * float(rest_h[~warm].sum()) * 244.6
        AE_lo = an + om + el + 145.2 * Q_rest + cool_free
        AE_hi = an + om + el + 145.2 * Q_rest + cool_conv
        L_lo, L_hi = AE_lo / (Qd * 1000.0), AE_hi / (Qd * 1000.0)
        COP_mean = s["a_Q_del"] / s["a_W_HP"]
        rows.append(dict(T_design=Td, LCOH_pub=L_pub, LCOH_lo=L_lo, LCOH_hi=L_hi,
                         inside=bool(L_lo <= L_pub <= L_hi),
                         dev_lo=100 * (L_lo - L_pub) / L_pub,
                         dev_hi=100 * (L_hi - L_pub) / L_pub,
                         COP=COP_mean, COP_pub=COP_pub,
                         Wmax=float(h["W_HP"].max()), Wmax_pub=Wmax_pub,
                         coverage=s["coverage"], capex=capex / 1e6))
    return rows


def test_cav_seasonal(p):
    """Seasonal avoided cost (Eqs. 3.2-3.4), rebuilt from hourly demand."""
    T_b, f = S.tech_params(p, "A")
    Q_DH = M.demand(p, f * p.phi * p.P_IT * M.H / 0.25)
    E = np.array([Q_DH[M.MONTH == m].sum() for m in range(12)])
    P = np.array([Q_DH[M.MONTH == m].mean() for m in range(12)])
    shape = 1.0 + (p.rho - 1.0) * (P - P.min()) / (P.max() - P.min())
    c_ref = p.c_av * E.sum() / (E * shape).sum() * shape
    c = econ.c_av_monthly(p, E, "seasonal")
    # equal mean load in months of 28 and 31 days
    E2 = E.copy()
    E2[1] = E2[0] / 31.0 * 28.0
    c2 = econ.c_av_monthly(p, E2, "seasonal")
    out = dict(max_diff=float(np.abs(c - c_ref).max()),
               weighted_mean=float((c * E).sum() / E.sum()),
               jan_feb_equal_load=(float(c2[0]), float(c2[1])),
               flat=float(np.abs(econ.c_av_monthly(p, E, "flat") - p.c_av).max()))
    out["ok"] = bool(out["max_diff"] < 1e-9 and abs(out["weighted_mean"] - p.c_av) < 1e-9
                     and abs(c2[0] - c2[1]) < 1e-9 and out["flat"] == 0.0)
    return out


def test_air_reference(p):
    """Air reference: no storage point, and the must-run LCOH lies on the air line."""
    T_b, f = S.tech_params(p, "Air")
    Q_DH = M.demand(p, f * p.phi * p.P_IT * M.H / 0.25)
    pts, _, _ = S.grid_points(p, T_b, f, "4G", 0.25, Q_DH)
    air = S.air_reference(p)
    q = I.variant(p, dispatch="must-run")
    ge = []
    for gen in S.GENS:
        for kappa in S.KAPPAS:
            n_mr = S.best_in_case(q, "Air", "none", gen, kappa, "flat")[1]["NPV"]
            ge.append(air[f"{gen}|{kappa}|flat"]["NPV"] - n_mr)
    line = {}
    for gen in S.GENS:
        a, b = S.mustrun_line(p, "Air", gen, 0.25)
        line[gen] = (a + b * p.p_el, air[f"{gen}|0.25|must-run"]["LCOH"])
    out = dict(points=[k for k, _, _ in pts], min_econ_minus_mustrun=float(min(ge)),
               line_vs_lcoh={g: (float(x), float(y)) for g, (x, y) in line.items()})
    out["ok"] = bool(out["points"] == ["none"] and out["min_econ_minus_mustrun"] >= -1e-6
                     and all(abs(x - y) <= 1e-9 * max(1.0, abs(y)) for x, y in line.values()))
    return out


MCDA_BOOK = EXCEL / "Ch4_MCDA.xlsx"
MCDA_ROWS = {"Air": "Air cooling", "B": "Cold plate", "A": "Single-phase immersion"}


def _mcda_inputs(path=MCDA_BOOK):
    """Boundary temperatures, capture fractions and ranges from sheet Inputs."""
    ws = load_workbook(path, data_only=True)["Inputs"]
    rows = [list(r) for r in ws.iter_rows(values_only=True)]
    out = {}
    for i, r in enumerate(rows):
        if r[0] == "Technology" and r[1] == "C1":
            for rr in rows[i + 1:i + 5]:
                out.setdefault(rr[0], {}).update(T_b=rr[1], f_liq=rr[2])
        if r[0] == "Technology" and r[1] == "T_b low":
            col = {name: j for j, name in enumerate(r) if name}
            for rr in rows[i + 1:i + 4]:
                out.setdefault(rr[0], {}).update(
                    T_b_rng=(rr[col["T_b low"]], rr[col["T_b high"]]),
                    f_rng=(rr[col["f_liq low"]], rr[col["f_liq high"]]))
        if isinstance(r[0], str) and r[0].startswith("Separation case"):
            out["shared_loop"] = r[1]
        if isinstance(r[0], str) and r[0].startswith("Interface approach"):
            out["dT_app"] = r[1]
    return out


def test_mcda_handover(p=None):
    """Scenario values in core/inputs.py equal excel/Ch4_MCDA.xlsx."""
    if not MCDA_BOOK.exists():
        import warnings
        warnings.warn(f"{MCDA_BOOK} not found: MCDA hand-over not checked")
        return dict(ok=False, note="MCDA workbook not found")
    x = _mcda_inputs()
    diffs = []

    def cmp(label, u, v):
        if u is None or abs(float(u) - float(v)) > 1e-9:
            diffs.append(f"{label}: workbook {u} vs inputs.py {v}")

    for key, name in MCDA_ROWS.items():
        sc = I.AIR_REF if key == "Air" else I.SCEN[key]
        cmp(f"{key} T_b", x[name]["T_b"], sc["T_b"])
        cmp(f"{key} f_liq", x[name]["f_liq"], sc["f_liq"])
        if key != "Air":
            for k in ("T_b_rng", "f_rng"):
                cmp(f"{key} {k} low", x[name][k][0], sc[k][0])
                cmp(f"{key} {k} high", x[name][k][1], sc[k][1])
    cmp("shared-loop temperature", x.get("shared_loop"), I.T_C_SHARED)
    cmp("interface approach", x.get("dT_app"), I.DT_APP_REF)
    return dict(diffs=diffs, ok=not diffs)


def run_all(p=None):
    p = p or I.base()
    cases = [(45.1, 0.95, "4G", 0.25, "none", 0.0, 0.0),
             (45.1, 0.95, "4G", 0.5, "TTES", 300.0, 0.5),
             (44.0, 0.90, "3G", 0.5, "PTES", 3000.0, 1.0),
             (45.1, 0.95, "3G", 0.25, "PTES", 1500.0, 2.0),
             (45.1, 0.95, "4G", 0.5, "PTES", 1880.0, 0.0),
             (45.1, 0.95, "4G", 0.5, "TTES", 400.0, 0.3)]
    out = dict(balance=test_energy_balance(p, cases), limits=test_limits(p),
               storage=test_storage(p), cop=test_cop(p), cop_cycle=test_cop_cycle(p),
               hx_area=test_hx_area(p),
               hand_hour=test_hand_hour(p),
               economics=test_economics(p), sensitivity_code=test_sensitivity_code(p),
               lp=test_lp(p), dispatch=test_dispatch(p),
               cav=test_cav_seasonal(p), air=test_air_reference(p), romanov=test_romanov(p),
               mcda=test_mcda_handover(p))
    out["romanov_inside"] = sum(r["inside"] for r in out["romanov"])
    out["all_ok"] = (all(b["ok"] for b in out["balance"])
                     and all(v["ok"] for v in out["limits"].values())
                     and out["storage"]["ok"] and out["cop"]["ok"]
                     and out["cop_cycle"]["ok"] and out["hx_area"]["ok"]
                     and out["hand_hour"]["ok"] and out["economics"]["ok"]
                     and out["sensitivity_code"]["ok"] and out["lp"]["ok"]
                     and out["dispatch"]["ok"] and out["cav"]["ok"] and out["air"]["ok"]
                     and out["mcda"]["ok"])
    return out


def _flat(out):
    """One row per test for check_model.csv."""
    rows = []

    def add(name, d):
        ok = d.get("ok") if isinstance(d, dict) else None
        det = {k: v for k, v in d.items() if k != "ok"} if isinstance(d, dict) else d
        rows.append([name, 1 if ok else 0, json.dumps(det, default=float)[:2000]])
    for i, b in enumerate(out["balance"]):
        add(f"balance case {i + 1}", b)
    for k, v in out["limits"].items():
        add(f"limits {k}", v)
    for k in ("storage", "cop", "cop_cycle", "hx_area", "hand_hour", "economics", "sensitivity_code", "lp", "dispatch", "cav", "air",
              "mcda"):
        add(k, out[k])
    rows.append(["romanov (reported)", 1, f"{out['romanov_inside']} of {len(out['romanov'])} design "
                                           f"temperatures inside the bound"])
    return rows


def main():
    run = Run(__file__)
    p = I.base()
    out = run_all(p)
    clip = run_all(I.variant(p, cop_low="clip15"))
    rows = _flat(out) + [[f"clip15: {r[0]}", r[1], r[2]] for r in _flat(clip)]
    write_csv("check_model.csv", ["test", "ok", "details"], rows)
    write_csv("p2_romanov.csv", list(out["romanov"][0]), out["romanov"])
    failed = [r[0] for r in rows if not r[1]]
    run.done(f"{len(rows)} tests, {len(failed)} failed" + (f": {failed}" if failed else ""))
    assert not failed, f"verification failed: {failed}"


if __name__ == "__main__":
    main()
