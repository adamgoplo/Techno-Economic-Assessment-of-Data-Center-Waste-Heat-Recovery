"""
Field factor of the COP fit (Section 3.4.3, Table 6.1): the base cell with every
COP multiplied by 0.85, and with the electricity price raised by 1/0.85 instead.

Run: python p2_cop_scale.py

results/p2_cop_scale.csv
"""
from __future__ import annotations

import numpy as np

from core import inputs as I
from core import model as M
from core import sweep as S
from core.output import Run, write_csv

SCALE = 0.85
_COP = M.cop


def _scaled(f):
    def cop(*a, **k):
        v = _COP(*a, **k)
        return np.where(np.isinf(v), v, f * v)   # direct exchange stays direct
    return cop


def run(p, tech, f, case):
    M.cop = _scaled(f)
    try:
        s, e = S.best_in_case(p, tech, "none")
    finally:
        M.cop = _COP
    return dict(tech=tech, case=case, scale=f, p_el=p.p_el, NPV=e["NPV"], LCOH=e["LCOH"],
                pdc_max=e["pdc_max"], Q_del=s["a_Q_del"], W_HP=s["a_W_HP"], SCOP=s["SCOP"],
                h_stop=s["h_stop"])


if __name__ == "__main__":
    r = Run(__file__)
    base = I.base()
    rows = []
    for tech in ("A", "B"):
        rows.append(run(base, tech, 1.0, "model"))
        rows.append(run(base, tech, SCALE, "COP x scale"))
        rows.append(run(I.variant(base, p_el=base.p_el / SCALE), tech, 1.0, "p_el / scale"))
    head = ["tech", "case", "scale", "p_el", "NPV", "LCOH", "pdc_max", "Q_del", "W_HP", "SCOP", "h_stop"]
    write_csv("p2_cop_scale.csv", head, rows)
    for x in rows:
        print(f"{x['tech']} {x['case']:12s} NPV {x['NPV'] / 1e6:7.3f} MEUR  LCOH {x['LCOH']:6.2f}  "
              f"SCOP {x['SCOP']:5.2f}  stopped {x['h_stop']} h")
    a = rows[0]
    r.done(f"A base NPV {a['NPV'] / 1e6:.4f} MEUR, LCOH {a['LCOH']:.2f}")
