"""
Scenario matrix (Chapter 5): every design of the 24 cells, the best of each
storage case, the air-cooling reference and the emissions.

Run: python p2_matrix.py   (about 20 s)

results/
  p2_points.csv, p2_cells.csv,          pasted into excel/Part2_Economics.xlsx
  p2_points_py.csv, p2_inputs_check.csv
  p2_kpi.csv            best design per cell and storage case (Tables 5.1 and 5.2)
  p2_npv_capacity.csv   NPV of every design (Figure 5.5)
  p2_air_reference.csv  air cooling (Tables 5.1 and 5.2)
  p2_emissions.csv      emissions by grid intensity (Section 5.8)
"""
from __future__ import annotations

import math

from core import econ
from core import inputs as I
from core import sweep as S
from core.output import Run, write_csv

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def cell_id(tech, gen, kappa):
    return f"{tech}|{gen}|{kappa}"


def points_blocks(res):
    """Blocks for the sheets Points and Python points, in the same row order."""
    head = (["Cell", "Tech", "Gen", "kappa", "Case", "E_TES_MWh", "V_m3", "m", "Q_wh_MW", "Q_HP_MW"]
            + [f"Q_del_{m}_MWh" for m in MONTHS] + ["W_HP_MWh", "W_pump_MWh", "W_aux_MWh", "Q_src_MWh"]
            + [f"Q_del_s_{m}_MWh" for m in MONTHS] + ["W_HP_s_MWh", "W_pump_s_MWh", "W_aux_s_MWh", "Q_src_s_MWh"]
            + ["h_stop", "h_stop_s"])
    head_py = ["Cell", "Case", "E_TES_MWh", "m", "NPV_flat_EUR", "NPV_seasonal_EUR", "LCOH_flat_EUR_per_MWh",
               "LCOH_seasonal_EUR_per_MWh", "pDCmax_flat_EUR_per_MWh", "pDCmax_seasonal_EUR_per_MWh",
               "payback_flat_a", "payback_flat_status", "payback_seasonal_a", "payback_seasonal_status"]
    rows, rows_py = [], []
    for (tech, gen, kappa), c in res.items():
        cid = cell_id(tech, gen, kappa)
        for r in c["rows"]:
            s, ss = r["s"], r["s_seasonal"]
            rows.append([cid, tech, gen, kappa, r["kind"], r["E"], s["V"], r["m"], s["Q_wh"], s["Q_HP"]]
                        + [float(x) for x in s["m_Q_del"]]
                        + [s["a_W_HP"], s["a_W_pump"], s["a_W_aux"], s["a_Q_src"]]
                        + [float(x) for x in ss["m_Q_del"]]
                        + [ss["a_W_HP"], ss["a_W_pump"], ss["a_W_aux"], ss["a_Q_src"]]
                        + [s["h_stop"], ss["h_stop"]])
            f, se = r["flat"], r["seasonal"]
            rows_py.append([cid, r["kind"], r["E"], r["m"], f["NPV"], se["NPV"], f["LCOH"], se["LCOH"],
                            f["pdc_max"], se["pdc_max"], f["payback"], f["payback_status"],
                            se["payback"], se["payback_status"]])
    return (head, rows), (head_py, rows_py)


def cells_block(res):
    head = ["Cell", "Tech", "Gen", "kappa"] + [f"P_DH_{m}_MW" for m in MONTHS]
    rows = []
    for (tech, gen, kappa), c in res.items():
        s0 = c["best"][("flat", "none")]["s"]
        rows.append([cell_id(tech, gen, kappa), tech, gen, kappa]
                    + [float(s0["m_Q_DH"][k] / econ.HOURS_M[k]) for k in range(12)])
    return head, rows


def inputs_check(p):
    """Every economic input as Python uses it, for the sheet Check."""
    mach = 0.0 if math.isnan(p.hp_machine) else p.hp_machine
    rows = [("c_av", p.c_av), ("rho", p.rho), ("p_DC", p.p_DC), ("p_el", p.p_el),
            ("hp_1", p.hp_spec_1MW), ("hp_3", p.hp_spec_3MW), ("hp_m1", p.hp_mach_1MW),
            ("hp_m3", p.hp_mach_3MW), ("hp_mach", mach), ("prem3", p.hp_premium_3G),
            ("prem4", p.hp_premium_4G), ("hp_fom", p.hp_fom), ("hp_vom", p.hp_vom), ("life_hp", p.life_hp),
            ("ttes_c", p.ttes_c), ("ttes_m", p.ttes_m), ("ttes_vmax", p.ttes_Vmax_unit),
            ("ttes_scale", p.ttes_cost_scale), ("ptes_a", p.ptes_a), ("ptes_b", p.ptes_b),
            ("ptes_scale", p.ptes_cost_scale), ("ttes_fom", p.ttes_fom_m3), ("ptes_fom", p.ptes_fom_m3),
            ("life_ttes", p.life_ttes), ("life_ptes", p.life_ptes), ("int_fom", p.int_fom),
            ("life_hx", p.life_hx), ("life_pipe", p.life_pipe), ("r", p.r), ("N", p.N)]
    for tech in ("A", "B"):
        _, f = S.tech_params(p, tech)
        Q_wh = f * p.phi * p.P_IT
        d = econ.pipe_diameter_mm(p, Q_wh)
        rows.append((f"pipe_capex_{tech}", p.L_pipe * 1000.0 * econ.pipe_cost_per_m(p, d)))
        rows.append((f"hx_capex_{tech}", econ.hx_cost(p, Q_wh)))
    return ["Key", "Python_EUR2025"], rows


def kpi_rows(res):
    out = []
    for (tech, gen, kappa), c in res.items():
        for kind in ("none", "TTES", "PTES"):
            b = c["best"][("flat", kind)]
            s, e = b["s"], b["flat"]
            out.append(dict(cell=cell_id(tech, gen, kappa), case=kind, V=s["V"], E=s["E_cap"], m=s["m"],
                            Q_HP=s["Q_HP"], util=s["util"], curtail=s["curtail"], SCOP=s["SCOP"],
                            W_HP_MWh=s["a_W_HP"], eta_a=s["eta_a"], cycles=s["cycles"],
                            coverage=s["coverage"], Q_del_MWh=s["a_Q_del"],
                            NPV=e["NPV"], LCOH=e["LCOH"], payback=e["payback"],
                            payback_status=e["payback_status"], pdc_max=e["pdc_max"],
                            C0=e["C0"], hp=e["capex"]["hp"], hx=e["capex"]["hx"], pipe=e["capex"]["pipe"],
                            store=e["capex"]["store"], E_surplus=c["E_surplus"], V_surplus=c["V_surplus"],
                            h_lift_below_15=s["h_lift_below_15"], h_direct=s["h_direct"],
                            store_units=s["n_units"], passes=s["n_pass"], h_stop=s["h_stop"],
                            W_el_MWh=e["em"]["W_MWh"], em_el_t=e["em"]["E_el_t"],
                            em_net_vs_gas_t=e["em"]["net_vs_gas_t"],
                            em_net_vs_zero_t=e["em"]["net_vs_zero_t"],
                            ef_el_breakeven=e["em"]["ef_el_breakeven"]))
    return out


def npv_capacity_rows(res):
    return [dict(cell=cell_id(tech, gen, kappa), case=r["kind"], V=r["s"]["V"], E=r["E"], m=r["m"],
                 NPV_flat=r["flat"]["NPV"], NPV_seasonal=r["seasonal"]["NPV"], util=r["s"]["util"],
                 eta_a=r["s"]["eta_a"], cycles=r["s"]["cycles"])
            for (tech, gen, kappa), c in res.items() for r in c["rows"]]


def air_rows(p):
    air = S.air_reference(p)
    head = ["gen", "kappa", "run", "NPV_EUR", "LCOH_EUR_per_MWh", "pDCmax_EUR_per_MWh", "payback_status",
            "h_stop", "util", "coverage", "SCOP", "W_HP_MWh", "Q_del_MWh", "C0_EUR", "margin_max_EUR_per_MWh"]
    rows = []
    for k, v in air.items():
        gen, kappa, run = k.split("|")
        rows.append([gen, float(kappa), run] + [v.get(h) for h in
                    ("NPV", "LCOH", "pdc_max", "payback_status", "h_stop", "util", "coverage", "SCOP",
                     "W_HP_MWh", "Q_del_MWh", "C0", "margin_max")])
    return head, rows


def emission_rows(p):
    head = ["tech", "gen", "grid", "ef_el_t_per_MWh", "W_MWh", "Q_del_MWh", "E_el_t", "net_vs_gas_t",
            "net_vs_zero_t", "ef_el_breakeven_t_per_MWh"]
    rows = []
    for tech in ("A", "B", "Air"):
        for gen in ("4G", "3G"):
            s, _ = S.best_in_case(p, tech, "none", gen, 0.25, "flat")
            for ctry, ef in I.EF_EL.items():
                em = econ.emissions(p, s, ef_el=ef)
                rows.append([tech, gen, ctry, ef, em["W_MWh"], s["a_Q_del"], em["E_el_t"],
                             em["net_vs_gas_t"], em["net_vs_zero_t"], em["ef_el_breakeven"]])
    return head, rows


def main():
    run = Run(__file__)
    p = I.base()
    res = S.matrix(p)
    (h, rows), (h_py, rows_py) = points_blocks(res)
    write_csv("p2_points.csv", h, rows)
    write_csv("p2_points_py.csv", h_py, rows_py)
    write_csv("p2_cells.csv", *cells_block(res))
    write_csv("p2_inputs_check.csv", *inputs_check(p))
    kpi = kpi_rows(res)
    write_csv("p2_kpi.csv", list(kpi[0]), kpi)
    cap = npv_capacity_rows(res)
    write_csv("p2_npv_capacity.csv", list(cap[0]), cap)
    write_csv("p2_air_reference.csv", *air_rows(p))
    write_csv("p2_emissions.csv", *emission_rows(p))
    b = res[("A", "4G", 0.25)]["best"][("flat", "any")]
    run.done(f"{len(rows)} points; base A|4G|0.25 flat: best case {b['kind']}, "
             f"NPV {b['flat']['NPV'] / 1e6:.3f} MEUR, LCOH {b['flat']['LCOH']:.1f} EUR/MWh")


if __name__ == "__main__":
    main()
