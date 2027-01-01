"""
Numbers quoted in the thesis that no other CSV holds (Tables 5.4 and 5.5, single
results in Chapters 5 and 6). Each is compared with its printed value.

Run: python p2_text_numbers.py

results/p2_text_numbers.csv
"""
from __future__ import annotations

import numpy as np

from core import econ
from core import inputs as I
from core import model as M
from core import sweep as S
from core.output import Run, read_csv, write_csv

ROWS = []


def row(where, quantity, unit, value, printed):
    """printed: the number as text; its decimals set the rounding."""
    dec = len(printed.split(".")[1]) if "." in printed else 0
    ok = abs(value - float(printed)) <= 0.5 * 10 ** -dec + 1e-9
    ROWS.append(dict(where=where, quantity=quantity, unit=unit, computed=value,
                     printed=printed, ok=ok))


def best(tech="A", case="none", gen="4G", kappa=0.25, structure="flat", **changes):
    return S.best_in_case(I.variant(I.base(), **changes), tech, case, gen, kappa, structure)


def years(e):
    """C0 / cf, also beyond the accounting period."""
    return e["C0"] / e["cf"]


def indicators():
    a, b = best("A"), best("B")
    row("5.2, 7.1", "payback A, C0/cf", "a", years(a[1]), "38")
    row("5.2", "payback B, C0/cf", "a", years(b[1]), "44")
    row("5.2", "investment A", "MEUR", a[1]["C0"] / 1e6, "4.9")
    row("5.2", "net cash flow A", "MEUR/a", a[1]["cf"] / 1e6, "0.13")
    s, e = best("A", structure="seasonal")
    row("5.2", "revenue over heat delivered, seasonal", "EUR/MWh", e["R"] / s["a_Q_del"], "36.9")
    # 3GDH against 4GDH, split at the idle 4GDH plant
    idle, g3 = best("A", c_av=15.0)[1]["NPV"], best("A", gen="3G")[1]["NPV"]
    row("5.2", "3GDH below 4GDH, plant earns nothing", "MEUR", (a[1]["NPV"] - idle) / 1e6, "2.2")
    row("5.2", "3GDH below 4GDH, rating and premium", "MEUR", (idle - g3) / 1e6, "0.7")


def operation():
    p = I.base()
    T_b, f = S.tech_params(p, "A")
    # COP at which the margin of Eq. 3.19 is zero
    row("5.1", "COP needed at base prices", "-",
        p.p_el / (p.c_av - p.hp_vom - p.p_el * p.hp_aux), "5.26")
    for kappa, low, rej, hours in ((0.25, "2.3", "92", "457"), (0.5, "1.2", "1960", None)):
        h = M.simulate(p, T_b, f, "4G", kappa, keep_hourly=True)["h"]
        row("5.1", f"lowest hourly demand, kappa {kappa}", "MW", h["Q_DH"].min(), low)
        row("5.1", f"heat rejected, kappa {kappa}", "MWh/a",
            round(h["rej"].sum(), 0 if kappa == 0.25 else -1), rej)
        if hours:
            row("5.1", "hours with rejection", "h", float((h["rej"] > 1e-9).sum()), hours)
        if kappa == 0.25:
            s = M.simulate(p, T_b, f, "4G", kappa)
            load = h["Q_del"] / s["Q_HP"]
            row("Table 6.1", "lowest part load, 4GDH flat", "%", 100 * load.min(), "79")
    h3 = M.simulate(p, T_b, f, "3G", 0.25, keep_hourly=True)["h"]
    margin = M.simulate(p, T_b, f, "4G", 0.25, keep_hourly=True)["h"]
    k = (margin["COP_d"] - 1.0) / margin["COP_d"]
    row("5.4", "smallest hourly margin, 4GDH flat (text: under 0.1)", "EUR/MWh",
        margin["margin_d"].min(), "0.08")
    row("5.4", "heat price above which the plant never runs", "EUR/MWh source",
        (margin["margin_d"] / k).max(), "9.1")
    row("5.1", "highest COP on 3GDH", "-", h3["COP_d"].max(), "4.6")
    lift = h3["T_s"] - T_b
    row("5.1", "lowest lift on 3GDH", "K", lift.min(), "35")
    row("5.1", "highest lift on 3GDH", "K", lift.max(), "53")
    row("6.1", "COP at 27 to 70 degC", "-", float(M.cop(np.array([43.0]))[0]), "3.9")


def varying_source(amplitude=0.3):
    """Source varying by 30 % around the same annual energy, rating unchanged (Table 6.1)."""
    p = I.base()
    T_b, f = S.tech_params(p, "A")
    s = M.simulate(p, T_b, f, "4G", 0.25, keep_hourly=True)
    h, t = s["h"], np.arange(M.H)
    k = (h["COP_d"] - 1.0) / h["COP_d"]
    base = econ.evaluate(p, s, "4G")["NPV"]
    day = np.sin(2 * np.pi * (t % 24 - 8) / 24)  # high in the afternoon
    week = np.where(t // 24 % 7 < 5, 1.0, -1.0)  # high on five days of seven
    year = np.cos(2 * np.pi * (t - 360) / M.H)  # high in January
    shapes = {"daily": day, "weekly": week, "daily and weekly": 0.7 * day + 0.3 * week,
              "winter peak": year, "summer peak": -year}
    change = {}
    for name, x in shapes.items():
        x = x - x.mean()
        q = s["Q_wh"] * (1.0 + amplitude * x / np.abs(x).max())
        src = np.where(h["run_d"], np.minimum(q, h["cap"] * k), 0.0)
        out = src / k
        v = dict(s)
        v["m_Q_del"] = np.bincount(M.MONTH, weights=out, minlength=12)
        v.update(a_Q_del=out.sum(), a_Q_src=src.sum(), a_W_HP=(out / h["COP_d"]).sum(),
                 a_W_pump=p.hp_aux * out.sum())
        change[name] = (econ.evaluate(p, v, "4G")["NPV"] - base) / 1e6
        ROWS.append(dict(where="Table 6.1", quantity=f"NPV change, source +/-30 %, {name}",
                         unit="MEUR", computed=change[name], printed="", ok=True))
    row("Table 6.1", "NPV change, source +/-30 %, smallest", "MEUR", max(change.values()), "-0.07")
    row("Table 6.1", "NPV change, source +/-30 %, largest", "MEUR", min(change.values()), "-0.20")


def cop_clip():
    """Bar ends that move when the COP is held at 15 K (Section 5.9)."""
    c = dict(cop_low="clip15")
    for tech, T_b, npv, lcoh in (("B", 50.0, "-1.47", "39.6"), ("A", 45.0, "-1.56", "39.6")):
        e = S.best_in_case(I.variant(I.base(), **c), tech, "none", T_b=T_b)[1]
        row("5.9", f"NPV {tech} at T_b {T_b:.0f}, COP held", "MEUR", e["NPV"] / 1e6, npv)
        row("5.9", f"LCOH {tech} at T_b {T_b:.0f}, COP held", "EUR/MWh", e["LCOH"], lcoh)
    row("5.9", "LCOH A at approach 3 K, COP held", "EUR/MWh",
        best("A", dT_app=3.0, **c)[1]["LCOH"], "41.7")


def table_5_4():
    printed = {("A", "4G"): ("-4.56", "-2.31", "2.88", "5.99"),
               ("B", "4G"): ("-4.43", "-2.50", "2.44", "5.41"),
               ("A", "3G"): ("-5.23", "-5.23", "-2.15", "1.28")}
    for (tech, gen), text in printed.items():
        for c, t in zip((17.0, 35.0, 50.0, 59.0), text):
            e = best(tech, gen=gen, c_av=c)[1]
            row("Table 5.4", f"NPV {tech} {gen} at c_av {c:.0f}", "MEUR", e["NPV"] / 1e6, t)
    for c, t in ((50.0, "10"), (59.0, "7")):
        row("Table 5.4", f"payback A 4G at c_av {c:.0f}", "a", best("A", c_av=c)[1]["payback"], t)


def table_5_5():
    p = I.base()
    T_b, f = S.tech_params(p, "A")
    printed = {
        (0.25, "none"): ("2.93", "24353", "0.996", "6.69", "4.90", "-2.31", "41.7", "-7.9", "4064"),
        (0.25, "TTES"): ("2.93", "24462", "1.000", "6.69", "5.24", "-2.57", "42.4", "-8.7", "4082"),
        (0.25, "PTES"): ("2.93", "24462", "1.000", "6.69", "10.82", "-7.66", "57.0", "-25.9", "4082"),
        (0.5, "none"): ("2.93", "22177", "0.906", "6.66", "4.90", "-2.55", "43.1", "-9.5", "3698"),
        (0.5, "TTES"): ("3.81", "22334", "0.912", "6.65", "6.10", "-3.60", "46.3", "-13.4", "3724"),
        (0.5, "PTES"): ("5.86", "24336", "1.000", "6.60", "15.78", "-12.54", "71.2", "-42.4", "4046")}
    for (kappa, kind), text in printed.items():
        if kappa == 0.25 or kind == "none":
            s, e = best("A", kind, kappa=kappa)
        else:
            V, m = S.fixed_design(p, "A", kind)
            s = M.simulate(p, T_b, f, "4G", kappa, kind, M.energy_from_volume(p, V, T_b, kind), m)
            e = econ.evaluate(p, s, "4G")
        got = (s["Q_HP"], s["a_Q_del"], s["util"], s["SCOP"], e["C0"] / 1e6, e["NPV"] / 1e6,
               e["LCOH"], e["pdc_max"], e["em"]["net_vs_gas_t"])
        names = ("rating, MW", "delivered, MWh/a", "utilisation", "SCOP", "investment, MEUR",
                 "NPV, MEUR", "LCOH, EUR/MWh", "p_DC^max, EUR/MWh", "emissions avoided, t/a")
        for n, v, t in zip(names, got, text):
            row("Table 5.5", f"{kind}, kappa {kappa}: {n.split(',')[0]}", n.split(", ")[-1], v, t)


def costs():
    p = I.base()
    Q = S.tech_params(p, "A")[1] * p.phi * p.P_IT
    row("5.4", "interface exchanger at 10 K", "MEUR", econ.hx_cost(p, Q) / 1e6, "0.5")
    row("5.4", "interface exchanger at 3 K", "MEUR",
        econ.hx_cost(I.variant(p, dT_app=3.0), Q) / 1e6, "1.2")
    row("3.3.3", "exchanger area at 3 K against 10 K", "-",
        econ.hx_area_ratio(I.variant(p, dT_app=3.0)), "2.6")
    for P_IT, t in ((1.0, "1.0"), (10.0, "1.9")):
        row("5.4", f"pipeline at {P_IT:.0f} MW", "MEUR", best("A", P_IT=P_IT)[1]["capex"]["pipe"] / 1e6, t)


def crossings():
    """Value of electric heat against the break-even lines (Figure 5.2)."""
    line = {r["gen"]: (r["a"], r["b"]) for r in read_csv("p2_threshold_lines.csv") if r["line"] == "base"}
    for gen, boiler, hp in (("4G", "19", "93"), ("3G", "22", "187")):
        a, b = line[gen]
        row("6.1", f"electric boiler, {gen}", "EUR/MWh el", a / (1.0 - b), boiler)
        row("6.1", f"heat pump of COP 3, {gen}", "EUR/MWh el", a / (1.0 / 3.0 - b), hp)
    p_el = I.base().p_el
    row("5.3", "electricity per MWh of heat", "EUR/MWh", line["4G"][1] * p_el, "25.4")
    row("6.1", "heat of a COP 3 heat pump at the EU price", "EUR/MWh", p_el / 3.0, "53")
    row("6.1", "that heat above the 4GDH line", "EUR/MWh",
        p_el / 3.0 - line["4G"][0] - line["4G"][1] * p_el, "11.5")


def carbon_price(ets2=55.15):
    """ETS2 at its price-containment level (Section 6.5)."""
    extra = ets2 * I.base().ef_heat_gas
    row("6.5", "gas heat dearer by", "EUR/MWh", extra, "10.8")
    row("6.5", "base case NPV with that increment", "MEUR",
        best("A", c_av=I.base().c_av + extra)[1]["NPV"] / 1e6, "1.43")


if __name__ == "__main__":
    r = Run(__file__)
    for part in (indicators, operation, varying_source, cop_clip, table_5_4, table_5_5, costs, crossings,
                 carbon_price):
        part()
    write_csv("p2_text_numbers.csv", ["where", "quantity", "unit", "computed", "printed", "ok"], ROWS)
    bad = [x for x in ROWS if not x["ok"]]
    for x in bad:
        print("DIFFERS", x)
    r.done(f"{len(ROWS)} numbers, {len(bad)} differ from the thesis")
