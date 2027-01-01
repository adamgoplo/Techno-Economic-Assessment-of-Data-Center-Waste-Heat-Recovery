"""
What-if runs on the base cell. Change the lines at the bottom: every field of
core.inputs.P can be varied by name.

Run: python whatif.py
"""
from core import inputs as I
from core import sweep as S


def show(label, tech="A", case="none", **changes):
    p = I.variant(I.base(), **changes)
    s, e = S.best_in_case(p, tech, case)
    if e["payback_status"] == "ok":
        pb = f"payback {e['payback']:.0f} a"
    elif e["cf"] > 0:
        pb = f"payback {e['C0'] / e['cf']:4.1f} a (> N)"
    else:
        pb = "payback never"
    print(f"{label:14s} NPV {e['NPV'] / 1e6:6.2f} MEUR  LCOH {e['LCOH']:5.1f} EUR/MWh  "
          f"{pb}  heat pump stopped {s['h_stop']} h")


def details(label, tech="A", case="none", **changes):
    """Design, operation and cash flow behind one show() line."""
    p = I.variant(I.base(), **changes)
    s, e = S.best_in_case(p, tech, case)
    T_b, f = S.tech_params(p, tech)
    c = e["capex"]
    print(f"--- {label}: scenario {tech}, {s['gen']}, kappa {s['kappa']}, flat avoided cost")
    print(f"source     T_b {T_b:.1f} degC, f_liq {f:.2f}, Q_wh {s['Q_wh']:.3f} MW "
          f"(P_IT {p.P_IT} MW, phi {p.phi})")
    print(f"design     storage {s['kind']}, V {s['V']:.0f} m3, E {s['E_cap']:.1f} MWh, "
          f"m {s['m']}, heat pump {s['Q_HP']:.2f} MW")
    print(f"operation  COP min {s['COP_min']:.2f}, SCOP {s['SCOP']:.2f}, "
          f"source used {s['util']:.1%}, heat pump stopped {s['h_stop']} h")
    print(f"prices     c_av {p.c_av}, p_el {p.p_el:.1f}, p_DC {p.p_DC} EUR/MWh; r {p.r}, N {p.N} a")
    print(f"capex      heat pump {c['hp'] / 1e6:.2f} + pipe {c['pipe'] / 1e6:.2f} (DN {c['d_mm']:.0f}) "
          f"+ exchanger {c['hx'] / 1e6:.2f} + store {c['store'] / 1e6:.2f} = {e['C0'] / 1e6:.2f} MEUR")
    print(f"cash flow  revenue {e['R'] / 1e6:.3f} - costs {e['C_t'] / 1e6:.3f} "
          f"(electricity {e['E_el'] / 1e6:.3f}, O&M {e['OM'] / 1e6:.3f}) = {e['cf'] / 1e6:.3f} MEUR/a; "
          f"AF {e['AF']:.2f}; residual {e['RV'] / 1e6:.2f} MEUR")
    print(f"result     NPV {e['NPV'] / 1e6:.2f} MEUR, LCOH {e['LCOH']:.1f} EUR/MWh, "
          f"p_DC max {e['pdc_max']:.1f} EUR/MWh")
    if changes:
        print("changed    " + ", ".join(f"{k} = {v}" for k, v in changes.items()))


if __name__ == "__main__":
    show("base")
    show("c_av 45", c_av=45.0)
    show("c_av 30", c_av=30.0)
    show("p_el 120", p_el=120.0)
    show("p_el 170", p_el=170.0)
    show("pipe 2 km", L_pipe=2.0)
    show("cold plate", tech="B")
    show("Odense", L_pipe=0.6, p_el=123.2)    # shorter pipe, Danish electricity price
    show("p_DC 10", p_DC=10.0)                # the operator pays the data center 10 EUR/MWh
    show("approach 5 K", dT_app=5.0)          # warmer T_b, dearer exchanger
    show("r 7 %", r=0.07)                     # higher discount rate
    show("10 MW IT", P_IT=10.0)               # larger data center
    show("best tank", case="TTES")            # best tank in the base cell
    show("Air 20C", tech="Air")
    show("Air 27C", tech="Air27")
    details("base")
    details("c_av 45")
