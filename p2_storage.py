"""
Value of storage (Section 5.5): the best store of the base cell and two fixed
designs at kappa 0.5, with one-at-a-time ranges.

Run: python p2_storage.py   (about 1 min)

results/
  p2_storage_value_base.csv, p2_storage_value.csv   best store of the base cell (Table 5.6)
  p2_storage_fixed_base.csv, p2_storage_fixed.csv   fixed designs (Tables 5.5 and 5.6)
"""
from __future__ import annotations

from core import inputs as I
from core import sweep as S
from core.output import Run, write_csv

RUN = dict(value=True, fixed=True)
CASES = [(t, k) for t in ("A", "B") for k in ("TTES", "PTES")]


def value(p):
    hb = ["tech", "kind", "value", "NPV_store", "NPV_none", "V", "m", "eta_a", "cycles", "cost_breakeven"]
    hr = ["tech", "kind", "key", "lo", "hi", "value_lo", "value_hi", "V_lo", "V_hi", "span"]
    base_rows, rows = [], []
    for tech, kind in CASES:
        b, rr = S.storage_value_oat(p, tech, kind)
        b["cost_breakeven"] = S.argmax_breakeven(p, tech, kind)
        base_rows.append(dict(tech=tech, kind=kind, **b))
        rows += [dict(tech=tech, kind=kind, **r) for r in rr]
    write_csv("p2_storage_value_base.csv", hb, base_rows)
    write_csv("p2_storage_value.csv", hr, rows)
    return base_rows


def fixed(p):
    hb = ["tech", "kind", "V", "m", "E", "value", "value_store", "value_margin", "eta_a", "cycles",
          "Q_dis", "dQ_del", "cost_breakeven"]
    hr = ["tech", "kind", "key", "lo", "hi", "value_lo", "value_hi", "store_lo", "store_hi", "eta_lo",
          "eta_hi", "span"]
    base_rows, rows = [], []
    for tech, kind in CASES:
        b, rr = S.storage_fixed_oat(p, tech, kind)
        base_rows.append(dict(tech=tech, kind=kind, **b))
        rows += [dict(tech=tech, kind=kind, **r) for r in rr]
    write_csv("p2_storage_fixed_base.csv", hb, base_rows)
    write_csv("p2_storage_fixed.csv", hr, rows)
    return base_rows


def main():
    run = Run(__file__)
    p = I.base()
    control = []
    if RUN["value"]:
        b = value(p)
        control.append("best storage A, base cell: tank {:.3f}, pit {:.3f} MEUR".format(
            b[0]["value"] / 1e6, b[1]["value"] / 1e6))
    if RUN["fixed"]:
        b = fixed(p)
        control.append("fixed A: tank {:.3f}, pit {:.3f} MEUR".format(b[0]["value"] / 1e6, b[1]["value"] / 1e6))
    run.done("; ".join(control))


if __name__ == "__main__":
    main()
