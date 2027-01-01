"""
Perfect-foresight bound and hourly electricity prices (Section 5.5, Table 5.6).

Run from a terminal: python p2_storage_bounds.py   (about 50 min, several processes)

results/
  p2_lp_bound.csv, p2_lp_fixed.csv         LP against the merit order
  p2_hourly_cells.csv, p2_hourly_fixed.csv  storage value under hourly prices
  p2_hourly_stats.csv                      statistics of the price series
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from core import bounds as B
from core import inputs as I
from core.output import Run, write_csv

RUN = dict(lp=True, hourly=True)
WORKERS = 2

LP_CELLS = [(t, k, g, kap, st) for t in ("A", "B") for k in ("TTES", "PTES")
            for (g, kap, st) in (("4G", 0.25, "flat"), ("4G", 0.5, "flat"), ("4G", 0.5, "seasonal"))]
LP_FIXED = [(t, k, st) for t in ("A", "B") for k in ("TTES", "PTES") for st in ("flat", "seasonal")]
H_CELLS = [("A", "4G", kap, pk) for kap in (0.25, 0.5) for pk in ("spot+adder", "spot only")]
H_FIXED = [("A", k, pk) for k in ("TTES", "PTES") for pk in ("spot+adder", "spot only")]


def _lp_cell(c):
    return B.bound_in_cell(I.base(), *c)


def _lp_fixed(c):
    return B.fixed_design_bound(I.base(), *c)


def _h_cell(c):
    t, g, k, pk = c
    return dict(tech=t, gen=g, kappa=k, price=pk, **B.cell_values(I.base(), t, g, k, pk))


def _h_fixed(c):
    t, k, pk = c
    return dict(tech=t, kind=k, price=pk, **B.fixed_values(I.base(), t, k, pk))


def lp(ex):
    cells = list(ex.map(_lp_cell, LP_CELLS))
    fixed = list(ex.map(_lp_fixed, LP_FIXED))
    write_csv("p2_lp_bound.csv", ["tech", "kind", "gen", "kappa", "structure", "value_rule", "value_lp",
                                  "npv_none_rule", "npv_none_lp", "V_rule", "m_rule", "V_lp", "m_lp", "eta_lp",
                                  "Q_dis_lp"], cells)
    write_csv("p2_lp_fixed.csv", ["tech", "kind", "structure", "V", "m", "value_rule", "value_lp"], fixed)
    return cells


def hourly(ex):
    p = I.base()
    stats = []
    for pk in ("flat", "spot+adder", "spot only"):
        s = B.price_series(pk, p)
        stats.append([pk, s.mean(), np.percentile(s, 10), np.percentile(s, 90), s.min(), s.max(),
                      int((s < 0).sum())])
    write_csv("p2_hourly_stats.csv", ["series", "mean", "P10", "P90", "min", "max", "negative_hours"], stats)
    cells = list(ex.map(_h_cell, H_CELLS))
    fixed = list(ex.map(_h_fixed, H_FIXED))
    head = ["tech", "gen", "kappa", "price", "none_rule_NPV", "none_lp_NPV", "none_rule_p_eff", "none_lp_p_eff"]
    for kind in ("TTES", "PTES"):
        head += [f"{kind}_{k}" for k in ("rule_value", "rule_V", "rule_m", "lp_value", "lp_V", "lp_m",
                                          "lp_Q_dis", "lp_p_eff")]
    rows = []
    for c in cells:
        r = [c["tech"], c["gen"], c["kappa"], c["price"], c["none"]["rule_NPV"], c["none"]["lp_NPV"],
             c["none"]["rule_p_eff"], c["none"]["lp_p_eff"]]
        for kind in ("TTES", "PTES"):
            r += [c[kind][k] for k in ("rule_value", "rule_V", "rule_m", "lp_value", "lp_V", "lp_m",
                                       "lp_Q_dis", "lp_p_eff")]
        rows.append(r)
    write_csv("p2_hourly_cells.csv", head, rows)
    write_csv("p2_hourly_fixed.csv", ["tech", "kind", "price", "V", "m", "rule_value", "lp_value",
                                      "lp_p_eff_store", "lp_p_eff_none"], fixed)
    return cells


def main():
    run = Run(__file__)
    control = []
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        if RUN["lp"]:
            c = lp(ex)
            control.append("LP best gain over the rule with storage {:.0f} EUR".format(
                max(r["value_lp"] - r["value_rule"] for r in c)))
        if RUN["hourly"]:
            c = hourly(ex)
            control.append("spot only, no storage, rule NPV {:.3f} MEUR".format(
                [r for r in c if r["price"] == "spot only" and r["kappa"] == 0.25][0]["none"]["rule_NPV"] / 1e6))
    run.done("; ".join(control))


if __name__ == "__main__":
    main()
