"""
All inputs of Part 2, in the order of Table 3.4, which gives the sources.
Values are entered in the money of their source and converted once to EUR2025
(Eq. 3.36): CEPCI for equipment, HICP for operation and prices.

Flags: [S] from a source, [C] constructed for the thesis (Section 3.7).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

# --- Deflators and exchange rates ---
BASE_YEAR = 2025
HICP = {  # euro area, all items, 2015 = 100 (Eurostat)
    2015: 100.00, 2016: 100.23, 2019: 104.80, 2020: 105.06,
    2023: 123.15, 2024: 126.07, 2025: 128.75,
}
CEPCI = {  # composite, annual average
    2015: 556.8, 2016: 541.7, 2018: 603.1, 2019: 607.5, 2020: 596.2,
    2023: 797.9, 2024: 796.16, 2025: 809.29,
}
FX = {  # ECB annual average, currency units per EUR
    ("SEK", 2016): 9.4689, ("DKK", 2024): 7.4589, ("DKK", 2025): 7.4633,
}

RHO_W = 1000.0   # kg/m3
CP_W = 4.186     # kJ/(kg K)


def to_base(value, year, index="HICP"):
    I = HICP if index == "HICP" else CEPCI
    return value * I[BASE_YEAR] / I[year]


# --- Parameters ---
@dataclass
class P:
    """Base-case parameters in EUR2025. Ranges are in RANGES."""
    # facility (Section 3.2.1)
    P_IT: float = 5.0  # MW, rated IT load [S]
    phi: float = 0.50  # IT load factor [S]

    # network (Section 3.2.3)
    lam: float = 1.0  # largest share of network demand covered [C]
    G_a: float = 0.045  # annual relative daily variation [S]
    base_share: float = 0.30  # share of demand that does not follow the weather [C]
    T_ref_heat: float = 17.0  # degC, heating limit [C]
    T_design_amb: float = -12.0  # degC, design outdoor temperature [S]
    T_floor_amb: float = 10.0  # degC, supply curve is flat above this [C]
    gen3_design: float = 95.0  # degC, 3GDH supply [C]
    gen3_floor: float = 73.0  # degC, set so that the annual mean is the Danish 78 degC [C]
    gen4_design: float = 70.0  # degC, 4GDH supply [S]
    gen4_floor: float = 55.0  # degC [S]

    # interface and storage temperatures
    dT_app: float = 10.0  # K, approach at the hot end [C]
    cool_dT: float = 6.8  # K, coolant drop across the exchanger [S]
    dT_ch: float = 6.0  # K, lost between charging and discharging [C]
    T_st_min: float = 15.0  # degC, storage floor [C]

    # storage (Table 3.3, Danish Energy Agency catalogue)
    loss_ttes_day: float = 0.0015  # daily loss at 5,000 m3 [S]
    rte_ptes: float = 0.80  # round trip over one annual cycle [S]
    alpha_ttes: float = 0.90  # usable share of the volume [S]
    alpha_ptes: float = 1.00
    V_ref_ttes: float = 5000.0  # m3 [S]
    V_ref_ptes: float = 70000.0  # m3 [S]
    ttes_c: float = to_base(3055.0, 2025, "CEPCI")  # EUR/m3 = c V^-m [S]
    ttes_m: float = 0.309
    ttes_Vmin_fit: float = 900.0  # m3, range of the cost relation
    ttes_Vmax_unit: float = 12000.0  # m3, larger stores are split into tanks
    ptes_a: float = to_base(1.84e6, 2020, "CEPCI")  # EUR = a + b V [S]
    ptes_b: float = to_base(42.0, 2020, "CEPCI")  # EUR/m3
    ptes_Vmin_fit: float = 60000.0  # m3, smallest plant in the cost relation
    ttes_fom_m3: float = to_base(3000.0 / 5000.0, 2025)  # EUR/m3/a [S]
    ptes_fom_m3: float = to_base(28000.0 / 70000.0, 2020)  # EUR/m3/a [S]
    ttes_aux: float = 0.004  # electricity, share of discharged heat [S]
    ptes_aux: float = 0.02  # [S]
    ttes_cost_scale: float = 1.0  # multiplier used by the sensitivity analysis
    ptes_cost_scale: float = 1.0
    life_ttes: float = 40.0  # years [S]
    life_ptes: float = 30.0  # years [S]

    # heat pump (Section 3.4.3, Danish Energy Agency catalogue)
    hp_spec_1MW: float = to_base(1.13e6, 2025, "CEPCI")  # EUR/MW of heat [S]
    hp_spec_3MW: float = to_base(0.95e6, 2025, "CEPCI")
    hp_mach_1MW: float = to_base(0.55e6, 2025, "CEPCI")  # machine part of that cost [S]
    hp_mach_3MW: float = to_base(0.36e6, 2025, "CEPCI")
    hp_machine: float = float("nan")  # EUR/MW, nan = catalogue value
    hp_premium_3G: float = 0.10  # extra investment on 3GDH [S]
    hp_premium_4G: float = 0.0
    hp_fom: float = to_base(2126.745, 2025)  # EUR/MW/a [S]
    hp_vom: float = to_base(3.07, 2025)  # EUR/MWh [S]
    hp_aux: float = 0.01  # circulation pumps, share of delivered heat [S]
    life_hp: float = 25.0  # years [S]
    cop_handover: float = 25.0  # K, switch between the two COP fits
    cop_blend: float = 5.0  # K, half-width of the blend
    cop_low: str = "extrapolate"  # below 15 K lift: 'extrapolate' or 'clip15'
    dispatch: str = "economic"  # 'economic' (Eq. 3.19) or 'must-run'

    # interface exchanger and pipeline (Section 3.5.1)
    hx_ref_cost: float = 35000.0  # EUR for 108.5 kW [C]
    hx_ref_MW: float = 0.1085
    hx_exp: float = 1.0 - 0.1234  # cost ~ capacity^0.88 [S]
    L_pipe: float = 1.0  # km [C]
    pipe_dT: float = 10.0  # K [C]
    pipe_v: float = 2.0  # m/s [C]
    pipe_curve: str = "median"  # 'median', 'min' or 'max' of PIPE_CURVES
    int_fom: float = 0.01  # O&M, share of investment a year [C]
    life_hx: float = 25.0  # years [C]
    life_pipe: float = 40.0  # years [C]

    # prices
    c_av: float = 35.0  # EUR/MWh, avoided cost, annual mean [C]
    rho: float = 3.0  # winter/summer ratio of the avoided cost [C]
    p_DC: float = 0.0  # EUR/MWh paid to the data center [C]
    p_el: float = to_base(159.6, 2025)  # EUR/MWh, EU-27 non-household, 2025-S2 [S]

    # emissions (Section 3.2.2), reported and not priced
    ef_el: float = 0.183  # t CO2e/MWh, EU-27 grid 2024 [S]
    ef_heat_gas: float = 56.1 * 0.0036 / 1.03  # t CO2/MWh of heat, gas boiler [S]

    # accounting (Section 3.5.2)
    r: float = 0.035  # real discount rate [S]
    N: int = 20  # years


# National pipe cost curves, EUR2020: cost per metre = C1 + C2 * d (mm)
PIPE_CURVES = {
    "FR (AGFW)": (664.0, 2.610), "ES": (354.0, 4.314), "IT": (540.0, 2.087),
    "LT": (71.0, 3.262), "NL": (549.0, 3.370), "SE": (439.0, 4.073),
    "UK": (549.0, 2.236),
}

# grid emission intensity 2024, t CO2e/MWh_el
EF_EL = {"EU-27": 0.183, "SE": 0.006, "FI": 0.027, "DK": 0.064, "DE": 0.291, "PL": 0.566}

# Scenarios handed over by Part 1 (Table 4.4), at the reference approach.
# They must equal sheet Inputs of excel/Ch4_MCDA.xlsx (checked in check_model.py).
DT_APP_REF = 10.0
SCEN = {
    "A": dict(name="single-phase immersion", T_b=38.1, f_liq=0.95,
              T_b_rng=(34.9, 45.0), f_rng=(0.90, 0.97)),
    "B": dict(name="cold plate", T_b=37.0, f_liq=0.90,
              T_b_rng=(32.0, 50.0), f_rng=(0.70, 0.94)),
}
T_C_SHARED = 30.7  # degC, coolant on a loop shared with the air side
# Air cooling, reference runs only: as scored in Chapter 4, and as in Odense
AIR_REF = dict(name="air cooling (reference)", T_b=20.0, f_liq=0.97)
AIR_REF_WARM = dict(name="air cooling, Odense hand-over (reference)", T_b=27.0, f_liq=0.97)

# One-at-a-time ranges (low, high), Table 3.4
RANGES = {
    "P_IT": (1.0, 10.0),
    "phi": (0.46, 0.61),
    "dT_app": (3.0, 15.0),
    "dT_ch": (0.0, 20.0),
    "lam": (0.5, 1.0),
    "G_a": (0.026, 0.057),
    "base_share": (0.20, 0.40),
    "c_av": (15.0, 55.0),
    "p_DC": (0.0, 25.0),
    "p_el": (to_base(116.7, 2025), to_base(193.2, 2025)),
    "hp_machine": (to_base(250e3, 2018, "CEPCI"), to_base(700e3, 2018, "CEPCI")),
    "hp_premium_4G": (0.0, 0.5),
    "L_pipe": (0.5, 3.0),
    "pipe_curve": ("min", "max"),
    "T_st_min": (10.0, 20.0),
    "loss_ttes_day": (0.0014, 0.0021),
    "rte_ptes": (0.75, 0.90),
    "life_ttes": (30.0, 50.0),
    "life_ptes": (20.0, 40.0),
    "ttes_cost_scale": (3.1429 / 3.7931, 7.4643 / 3.7931),
    "ptes_cost_scale": (0.9029 / 1.0622, 1.2216 / 1.0622),
    "int_fom": (0.005, 0.02),
    "r": (0.02, 0.07),
}


def base():
    return P()


def variant(p: P, **kw) -> P:
    q = deepcopy(p)
    for k, v in kw.items():
        if not hasattr(q, k):
            raise KeyError(k)
        setattr(q, k, v)
    return q
