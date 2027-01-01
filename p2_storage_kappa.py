"""
Storage for sources that are large next to their network, kappa up to 1
(Section 5.6), on both sides of the heat pump.

Run: python p2_storage_kappa.py   (about 10 s)

results/p2_storage_kappa.csv
"""
from __future__ import annotations

from core import econ
from core import inputs as I
from core import sweep as S
from core.output import Run, write_csv

import p2_storage_hotside as H
from core import model as M

KAPPAS = (0.25, 0.5, 0.75, 1.0)
GEN = "4G"
TECH = "A"


def util(s):
    """Share of the source stream not rejected to ambient."""
    return 1.0 - s["a_Q_rej"] / (s["Q_wh"] * M.H)


def source_side(p, rows):
    for kappa in KAPPAS:
        c = S.run_cell(p, TECH, GEN, kappa, keep_points=False)
        for st in S.STRUCTS:
            sk = "s" if st == "flat" else "s_" + st
            n = c["best"][(st, "none")]
            s0, e0 = n[sk], n[st]
            for kind in ("TTES", "PTES"):
                b = c["best"][(st, kind)]
                s, e = b[sk], b[st]
                val = e["NPV"] - e0["NPV"]
                be = S._cost_breakeven(p, TECH, kind, s["V"], s["m"], GEN, kappa, st)
                rows.append(dict(side="source", kappa=kappa, structure=st, kind=kind,
                                 u_none=util(s0), Q_rej_none=s0["a_Q_rej"], NPV_none=e0["NPV"],
                                 LCOH_none=e0["LCOH"], V=s["V"], m=s["m"], NPV_store=e["NPV"],
                                 value=val, breakeven=be, u_store=util(s), eta_a=s["eta_a"],
                                 cycles=s["cycles"], dQ_del=s["a_Q_del"] - s0["a_Q_del"]))
                print(f"  source k{kappa:.2f} {st:8s} {kind}: V {s['V']:9.0f} m3 m {s['m']:.2f} "
                      f"value {val / 1e6:7.3f} MEUR  u {util(s0):.3f} -> {util(s):.3f}  "
                      f"break-even {be:.3f}")


def network_side(p, rows):
    for kappa in KAPPAS:
        for st in ("flat", "seasonal"):
            s0 = H.hot_run(p, TECH, GEN, kappa, "none", 0.0, st)
            e0 = econ.evaluate(p, s0, GEN, st)
            for kind in ("TTES", "PTES"):
                best = None
                for V in H.grid(p, GEN, kappa, kind, st):
                    s = H.hot_run(p, TECH, GEN, kappa, kind, float(V), st)
                    e = econ.evaluate(p, s, GEN, st)
                    val = e["NPV"] - e0["NPV"]
                    if best is None or val > best[0]:
                        best = (val, V, s, e)
                val, V, s, e = best
                be, _ = H.cost_breakeven(p, s, GEN, st, val, e0)
                rows.append(dict(side="network", kappa=kappa, structure=st, kind=kind,
                                 u_none=util(s0), Q_rej_none=s0["a_Q_rej"], NPV_none=e0["NPV"],
                                 LCOH_none=e0["LCOH"], V=V, m=0.0, NPV_store=e["NPV"], value=val,
                                 breakeven=be, u_store=util(s), eta_a=s["eta_a"], cycles=s["cycles"],
                                 dQ_del=s["a_Q_del"] - s0["a_Q_del"]))
                print(f"  network k{kappa:.2f} {st:8s} {kind}: V {V:9.0f} m3 "
                      f"value {val / 1e6:7.3f} MEUR  break-even {be:.3f}")


def main():
    run = Run(__file__)
    p = I.base()
    rows = []
    source_side(p, rows)
    network_side(p, rows)
    write_csv("p2_storage_kappa.csv", list(rows[0]), rows)
    best = max(rows, key=lambda r: r["value"])
    run.done("best storage value {:.3f} MEUR ({} side, kappa {:.2f}, {}, {})".format(
        best["value"] / 1e6, best["side"], best["kappa"], best["structure"], best["kind"]))


if __name__ == "__main__":
    main()
