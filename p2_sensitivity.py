"""
Sensitivity in the base cell (Sections 5.3, 5.4, 5.7 and 5.9): one-at-a-time
ranges, COP held at 15 K, hydraulic separation and the break-even lines.

Run: python p2_sensitivity.py   (about 10 s)

results/
  p2_oat.csv             one-at-a-time ranges (Figures 5.3 and 5.4)
  p2_cop_clip15.csv      COP below 15 K: extrapolated or held (Section 5.9)
  p2_separation.csv      dedicated against shared loop (Section 5.7)
  p2_threshold_*.csv     break-even lines, their checks and map labels (Table 5.3)
"""
from __future__ import annotations

from scipy.optimize import brentq

from core import inputs as I
from core import sweep as S
from core.output import Run, write_csv

RUN = dict(oat=True, clip15=True, separation=True, threshold=True)

GEN, KAPPA, ST = S.BASE_CELL


def best_kind(p, tech):
    """Best storage case of the base cell."""
    c = S.run_cell(p, tech, GEN, KAPPA, keep_points=False)
    return c["best"][(ST, "any")]["kind"]


def oat(p, kinds):
    head = ["tech", "case", "key", "lo", "hi", "NPV_lo_EUR", "NPV_hi_EUR", "LCOH_lo", "LCOH_hi",
            "NPV_span_EUR", "LCOH_span"]
    rows = []
    for tech in ("A", "B"):
        base, rr = S.oat(p, tech, kinds[tech])
        rows.append([tech, kinds[tech], "(base)", None, None, base["NPV"], base["NPV"], base["LCOH"],
                     base["LCOH"], 0.0, 0.0])
        rows += [[tech, kinds[tech], r["key"], r["lo"], r["hi"], r["NPV_lo"], r["NPV_hi"], r["LCOH_lo"],
                  r["LCOH_hi"], r["NPV_span"], r["LCOH_span"]] for r in rr]
    write_csv("p2_oat.csv", head, rows)


def clip15(p):
    head = ["tech", "gen", "treatment", "NPV_EUR", "LCOH", "SCOP", "h_lift_below_15", "h_direct",
            "T_b_OAT_span_EUR"]
    rows = []
    for tech in ("A", "B"):
        for gen in ("4G", "3G"):
            for low in ("extrapolate", "clip15"):
                s, e = S.best_in_case(I.variant(p, cop_low=low), tech, "none", gen, KAPPA, ST)
                rows.append([tech, gen, low, e["NPV"], e["LCOH"], s["SCOP"], s["h_lift_below_15"],
                             s["h_direct"], None])
        for low in ("extrapolate", "clip15"):
            q = I.variant(p, cop_low=low)
            lo, hi = I.SCEN[tech]["T_b_rng"]
            n_lo = S.best_in_case(q, tech, "none", GEN, KAPPA, ST, T_b=lo)[1]["NPV"]
            n_hi = S.best_in_case(q, tech, "none", GEN, KAPPA, ST, T_b=hi)[1]["NPV"]
            rows.append([tech, GEN, low, None, None, None, None, None, abs(n_hi - n_lo)])
    write_csv("p2_cop_clip15.csv", head, rows)


def separation(p, kinds):
    head = ["tech", "a_dedicated", "b_dedicated", "a_shared", "b_shared", "c_star_dedicated",
            "c_star_shared", "price_of_separation_EUR_per_MWh", "NPV_dedicated_at_shared_breakeven",
            "NPV_shared_at_breakeven", "h_stop_shared_at_breakeven", "NPV_dedicated", "LCOH_dedicated",
            "NPV_shared_idle", "h_stop_shared_base"]
    rows = []
    for tech in ("A", "B"):
        sc = S.separation_case(p, tech, kinds[tech])
        rows.append([tech, *sc["line_dedicated"], *sc["line_shared"], sc["c_star_dedicated"],
                     sc["c_star_shared"], sc["value_of_separation"], sc["NPV_dedicated_at_shared_breakeven"],
                     sc["NPV_shared_at_breakeven"], sc["h_stop_shared_at_breakeven"],
                     sc["dedicated"][1]["NPV"], sc["dedicated"][1]["LCOH"], sc["NPV_shared_idle"],
                     sc["h_stop_shared_base"]])
    write_csv("p2_separation.csv", head, rows)


# --- Break-even lines (Eq. 3.42) ---
P1, P2 = 100.0, 200.0
VARIANTS = {
    "base": {},
    "fav": dict(L_pipe=I.RANGES["L_pipe"][0], hp_machine=I.RANGES["hp_machine"][0], pipe_curve="min"),
    "unf": dict(L_pipe=I.RANGES["L_pipe"][1], hp_machine=I.RANGES["hp_machine"][1], pipe_curve="max"),
}
LINES = [("A", k, VARIANTS[k]) for k in VARIANTS] + [("B", "B", {}), ("Air", "Air", {}),
                                                ("Air27", "Air27", {})]
COUNTRIES = {"FI": 67.4, "SE": 85.2, "DK": 123.2, "EU-27": 159.6, "PL": 173.5, "DE": 192.2}


def line(p, tech, gen):
    """Break-even line: LCOH of the plant running whenever there is demand."""
    assert ST == "flat"
    return S.mustrun_line(p, tech, gen, KAPPA, P1=P1, P2=P2)


def threshold():
    lines = {}
    for gen in ("4G", "3G"):
        for tech, key, var in LINES:
            lines[(gen, key)] = line(I.variant(I.P(), **var), tech, gen)
    checks = []
    # (1) no storage enters the optimum on any line
    for gen in ("4G", "3G"):
        for tech, key, var in LINES:
            a, b = lines[(gen, key)]
            for pe in (50.0, 220.0):
                q = I.variant(I.P(), **var, p_el=pe, c_av=a + b * pe)
                n = S.best_in_case(q, tech, "none", gen, KAPPA, ST)[1]["NPV"]
                for kind in ("TTES", "PTES"):
                    try:
                        v = S.best_in_case(q, tech, kind, gen, KAPPA, ST)[1]["NPV"] - n
                    except S.NoPointsError:
                        continue
                    checks.append(["store_value_EUR", f"{gen}|{key}|{pe:.0f}|{kind}", v])
    # (2) hours stopped by the dispatch rule, and the gap to the true break-even
    for gen in ("4G", "3G"):
        for tech, key, var in LINES:
            a, b = lines[(gen, key)]
            for pe in (50.0, 100.0, 160.0, 220.0):
                q = I.variant(I.P(), **var, p_el=pe, c_av=a + b * pe)
                h = S.best_in_case(q, tech, "none", gen, KAPPA, ST)[0]["h_stop"]
                checks.append(["h_stop", f"{gen}|{key}|{pe:.0f}", h])
                if h:
                    f = lambda c: S.best_in_case(I.variant(I.P(), **var, p_el=pe, c_av=c), tech, "none",
                                                 gen, KAPPA, ST)[1]["NPV"]
                    c_line = a + b * pe
                    gap = c_line - brentq(f, c_line - 5.0, c_line + 1.0, xtol=1e-5)
                    checks.append(["gap_to_true_breakeven_EUR_per_MWh", f"{gen}|{key}|{pe:.0f}", gap])
    store_max = max(v for t, _, v in checks if t == "store_value_EUR")
    gap_max = max((v for t, _, v in checks if t.startswith("gap")), default=0.0)
    assert store_max < 0, "a storage enters the optimum on a drawn line"
    assert gap_max < 0.5, "a line is more than 0.5 EUR/MWh above the true break-even"
    xs = [50.0 + i for i in range(171)]
    b_minus_a = max(abs((lines[(g, "B")][0] + lines[(g, "B")][1] * x) - (lines[(g, "base")][0]
                                                                           + lines[(g, "base")][1] * x))
                    for g in ("4G", "3G") for x in xs)
    # reference bands: CHP marginal cost and Danish cost of new capacity
    k = I.HICP[2025] / I.HICP[2016] / I.FX[("SEK", 2016)]
    chp = (100 * k, 150 * k)
    cap = (95 * 3.6 / I.FX[("DKK", 2025)], 110 * 3.6 / I.FX[("DKK", 2024)] * I.HICP[2025] / I.HICP[2024])
    meta = [["band_chp_lo", chp[0]], ["band_chp_hi", chp[1]], ["band_cap_lo", cap[0]],
            ["band_cap_hi", cap[1]], ["machine_lo_EUR_per_kW", I.RANGES["hp_machine"][0] / 1e3],
            ["machine_hi_EUR_per_kW", I.RANGES["hp_machine"][1] / 1e3], ["B_minus_A_max", b_minus_a],
            ["store_value_max_EUR", store_max], ["gap_max_EUR_per_MWh", gap_max]]
    meta += [[f"country_{c}", v] for c, v in COUNTRIES.items()]
    write_csv("p2_threshold_lines.csv", ["gen", "line", "a", "b"],
              [[g, key, a, b] for (g, key), (a, b) in lines.items()])
    write_csv("p2_threshold_checks.csv", ["check", "case", "value"], checks)
    write_csv("p2_threshold_meta.csv", ["key", "value"], meta)
    return lines


def main():
    run = Run(__file__)
    p = I.base()
    control = []
    if RUN["oat"] or RUN["separation"]:
        kinds = {t: best_kind(p, t) for t in ("A", "B")}
    if RUN["oat"]:
        oat(p, kinds)
    if RUN["clip15"]:
        clip15(p)
    if RUN["separation"]:
        separation(p, kinds)
    if RUN["threshold"]:
        a, b = threshold()[("4G", "base")]
        control.append(f"4GDH line {a:.2f} + {b:.4f} p_el")
    run.done("; ".join(control))


if __name__ == "__main__":
    main()
