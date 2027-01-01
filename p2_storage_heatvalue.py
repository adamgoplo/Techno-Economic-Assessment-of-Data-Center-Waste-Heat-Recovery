"""
Storage when the value of heat follows the hourly spot price (Section 5.6, Table 5.8):

    c_av(t) = c_av + beta * (spot(t) - mean(spot))        (Eq. 3.45, theta there)

beta = 0 is the base case, 1/3 a heat pump of COP 3 at the network's margin,
1 an electric boiler buying at spot. Operation is by the linear programme.

Run from a terminal: python p2_storage_heatvalue.py   (about 30 min, several processes)

results/p2_storage_heatvalue.csv and p2_storage_heatvalue_points.csv
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np

from core import bounds as B
from core import inputs as I
from core import sweep as S
from core.output import Run, read_csv, write_csv

WORKERS = 2
TECH, GEN = "A", "4G"
KAPPAS = (0.25, 0.5)
BETAS = (0.0, 1.0 / 3.0, 0.5, 0.75, 1.0)
PRICE = "spot+adder"


@contextmanager
def heat_value(c_h):
    """Replace the hourly avoided cost seen by the LP for one run."""
    old = B._c_hourly
    B._c_hourly = lambda p, Q_DH, structure: c_h
    try:
        yield
    finally:
        B._c_hourly = old


def c_hourly(p, beta):
    spot = B.spot_2025()
    return p.c_av + beta * (spot - spot.mean())


def run_point(task):
    beta, kappa, kind, E, m = task
    p = I.base()
    price = B.price_series(PRICE, p)
    c_h = c_hourly(p, beta)
    T_b, f = S.tech_params(p, TECH)
    with heat_value(c_h):
        s = B.lp_operate(p, T_b, f, GEN, kappa, kind, E, m, "flat", price=price)
    e = B.evaluate_priced(p, s, s["h_W"], GEN, price, "flat")
    dR = float(((c_h - p.c_av) * s["h"]["Q_del"]).sum())
    return dict(beta=beta, kappa=kappa, kind=kind, E=E, m=m, V=s["V"],
                NPV=e["NPV"] + dR * e["AF"], dR=dR, p_eff=e["p_eff"],
                Q_del=s["a_Q_del"], Q_dis=s["a_Q_dis"], cycles=s["cycles"],
                eta_a=s["eta_a"], hours_on=int((s["h"]["Q_del"] > 1e-9).sum()),
                neg_hours=int((c_h < 0).sum()))


def tasks(p):
    out = []
    for kappa in KAPPAS:
        pts = [pt for pt in B.grid(p, TECH, GEN, kappa) if pt[0] != "none"]
        for beta in BETAS:
            out.append((beta, kappa, "none", 0.0, 0.0))
            out += [(beta, kappa, k, E, m) for k, E, m in pts]
    return out


def summarise(rows):
    out = []
    for kappa in KAPPAS:
        for beta in BETAS:
            sel = [r for r in rows if r["kappa"] == kappa and r["beta"] == beta]
            n0 = [r for r in sel if r["kind"] == "none"][0]
            row = dict(tech=TECH, gen=GEN, kappa=kappa, beta=beta, none_NPV=n0["NPV"],
                       none_hours_on=n0["hours_on"], negative_value_hours=n0["neg_hours"])
            for kind in ("TTES", "PTES"):
                b = max((r for r in sel if r["kind"] == kind), key=lambda r: r["NPV"])
                row.update({f"{kind}_value": b["NPV"] - n0["NPV"], f"{kind}_V": b["V"],
                            f"{kind}_m": b["m"], f"{kind}_Q_dis": b["Q_dis"],
                            f"{kind}_cycles": b["cycles"]})
            out.append(row)
    return out


def check_beta0(summary):
    """beta = 0 must reproduce p2_storage_bounds.py."""
    ref = [r for r in read_csv("p2_hourly_cells.csv")
           if r["tech"] == TECH and r["gen"] == GEN and r["price"] == PRICE]
    diff = 0.0
    for s in summary:
        if s["beta"] != 0.0:
            continue
        r = [x for x in ref if abs(x["kappa"] - s["kappa"]) < 1e-9][0]
        diff = max(diff, abs(s["none_NPV"] - r["none_lp_NPV"]),
                   abs(s["TTES_value"] - r["TTES_lp_value"]),
                   abs(s["PTES_value"] - r["PTES_lp_value"]))
    return diff


def main():
    run = Run(__file__)
    p = I.base()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        rows = list(ex.map(run_point, tasks(p), chunksize=4))
    write_csv("p2_storage_heatvalue_points.csv", list(rows[0]), rows)
    summary = summarise(rows)
    write_csv("p2_storage_heatvalue.csv", list(summary[0]), summary)
    d0 = check_beta0(summary)
    best = max(summary, key=lambda s: s["TTES_value"] if s["kappa"] == 0.25 else -np.inf)
    run.done(f"beta=0 vs p2_hourly_cells max diff {d0:.1e} EUR; kappa 0.25 best tank "
             f"{best['TTES_value'] / 1e3:.1f} kEUR at beta {best['beta']:.2f}")


if __name__ == "__main__":
    main()
