"""
COP correlation against a single-stage vapour-compression cycle (Section 3.4.3).

The cycle is built from the water temperatures with CoolProp, over a band of
pinch and compressor efficiency, and also run at the temperatures of the
catalogue machines of the Danish Energy Agency:

    T_evap = T_source - glide - pinch
    T_cond = T_supply + pinch

Run: python p2_cop_cycle.py   (needs CoolProp; check_model.py only reads the CSV)

results/p2_cop_cycle.csv, figures/cop_cycle.pdf and .png
"""
from __future__ import annotations

import numpy as np

from core import inputs as I
from core import model as M
from core.output import FIGURES, Run, write_csv

# --- Cycle assumptions ---
DT_SUPERHEAT = 5.0  # K, superheat [C]
DT_SUBCOOL = 5.0  # K, subcooling [C]
ETA_MOT = 0.96  # motor and drive efficiency [C]
CRIT_MARGIN = 15.0  # K, margin to the critical temperature [C]

GLIDES = (3.0, 10.0)  # K, source side: rating convention, and this installation
PINCHES = (3.0, 5.0)  # K
ETA_IS = (0.65, 0.70, 0.75)  # compressor efficiency

LIFTS = np.arange(15.0, 58.5, 1.0)

# refrigerants per network; the pairing is thermodynamic only
FLUIDS_4G = ("R1234ze(E)", "n-Butane")
FLUIDS_3G = ("R1233zd(E)", "n-Butane")

# catalogue machines: size, source in and out (degC), catalogue COP
DEA_CASES = (("1 MW", 13.0, 8.0, 3.1),
             ("3 MW", 15.0, 8.0, 3.6),
             ("10 MW", 27.0, 15.0, 4.7))
DEA_T_S = 70.0  # degC, catalogue supply temperature
DEA_FLUID = "Ammonia"


_PS = None


def props():
    """PropsSI of CoolProp, imported on first use."""
    global _PS
    if _PS is None:
        try:
            from CoolProp.CoolProp import PropsSI
        except ImportError:
            raise SystemExit(
                "p2_cop_cycle.py needs CoolProp, which no other part of the model uses.\n"
                "  pip install CoolProp\n"
                "Nothing else needs it: check_model.py reads results/p2_cop_cycle.csv.")
        _PS = PropsSI
    return _PS


def cop_cycle(fluid, T_src_in, T_s, glide, pinch, eta_is):
    """COP of the cycle including motor losses, and its states. None where the
    condenser would come too close to the critical point."""
    PS = props()

    T_e = T_src_in - glide - pinch + 273.15
    T_c = T_s + pinch + 273.15
    if T_c > PS("Tcrit", fluid) - CRIT_MARGIN:
        return None
    p_e = PS("P", "T", T_e, "Q", 1, fluid)
    p_c = PS("P", "T", T_c, "Q", 1, fluid)
    h1 = PS("H", "T", T_e + DT_SUPERHEAT, "P", p_e, fluid)
    s1 = PS("S", "T", T_e + DT_SUPERHEAT, "P", p_e, fluid)
    h2s = PS("H", "P", p_c, "S", s1, fluid)
    h2 = h1 + (h2s - h1) / eta_is
    h3 = PS("H", "T", T_c - DT_SUBCOOL, "P", p_c, fluid)
    w = h2 - h1
    return dict(COP=(h2 - h3) / w * ETA_MOT, T_evap=T_e - 273.15, T_cond=T_c - 273.15,
                p_evap=p_e / 1e5, p_cond=p_c / 1e5, p_ratio=p_c / p_e,
                T_dis=PS("T", "H", h2, "P", p_c, fluid) - 273.15)


def windows(p):
    """Supply temperatures each network reaches over the year."""
    return {g: (float(M.supply_temperature(p, g).min()),
                float(M.supply_temperature(p, g).max())) for g in ("4G", "3G")}


def grid_rows(p, T_b, win):
    rows = []
    for lift in LIFTS:
        T_s = T_b + lift
        gen = next((g for g, (lo, hi) in win.items() if lo <= T_s <= hi), "")
        fluids = sorted(set(FLUIDS_4G + FLUIDS_3G))
        cop_m = float(M.cop(np.array(lift), p.cop_handover, "thesis", p.cop_blend, p.cop_low))
        cop_r = float(M.cop(np.array(lift), p.cop_handover, "romanov_eq6"))
        carnot = (T_s + 273.15) / lift
        for fluid in fluids:
            suited = ((fluid in FLUIDS_4G and T_s <= p.gen4_design)
                      or (fluid in FLUIDS_3G and T_s > p.gen4_design))
            for glide in GLIDES:
                for pinch in PINCHES:
                    for eta in ETA_IS:
                        c = cop_cycle(fluid, T_b, T_s, glide, pinch, eta)
                        rows.append(dict(
                            block="grid", fluid=fluid, suited=suited, window=gen,
                            lift_K=lift, T_source_C=T_b, T_DH_s_C=T_s,
                            glide_K=glide, pinch_K=pinch, eta_is=eta,
                            COP_cycle=c["COP"] if c else float("nan"),
                            COP_model=cop_m, COP_romanov=cop_r,
                            ratio_model_cycle=cop_m / c["COP"] if c else float("nan"),
                            eta_C_cycle=c["COP"] / carnot if c else float("nan"),
                            eta_C_model=cop_m / carnot,
                            T_evap_C=c["T_evap"] if c else float("nan"),
                            T_cond_C=c["T_cond"] if c else float("nan"),
                            T_dis_C=c["T_dis"] if c else float("nan"),
                            p_evap_bar=c["p_evap"] if c else float("nan"),
                            p_cond_bar=c["p_cond"] if c else float("nan"),
                            p_ratio=c["p_ratio"] if c else float("nan")))
    return rows


def dea_rows(p):
    """Catalogue machines against the same cycle."""
    rows = []
    for size, T_in, T_out, cop_dea in DEA_CASES:
        glide = T_in - T_out
        lift = DEA_T_S - T_in
        cop_m = float(M.cop(np.array(lift), p.cop_handover, "thesis", p.cop_blend, p.cop_low))
        carnot = (DEA_T_S + 273.15) / lift
        for pinch in PINCHES:
            for eta in ETA_IS:
                c = cop_cycle(DEA_FLUID, T_in, DEA_T_S, glide, pinch, eta)
                rows.append(dict(
                    block="dea", fluid=DEA_FLUID, suited=True, window=size,
                    lift_K=lift, T_source_C=T_in, T_DH_s_C=DEA_T_S,
                    glide_K=glide, pinch_K=pinch, eta_is=eta,
                    COP_cycle=c["COP"], COP_model=cop_m, COP_dea=cop_dea,
                    ratio_model_cycle=cop_m / c["COP"],
                    ratio_dea_cycle=cop_dea / c["COP"],
                    ratio_dea_model=cop_dea / cop_m,
                    eta_C_cycle=c["COP"] / carnot, eta_C_model=cop_m / carnot,
                    eta_C_dea=cop_dea / carnot,
                    T_evap_C=c["T_evap"], T_cond_C=c["T_cond"], T_dis_C=c["T_dis"],
                    p_evap_bar=c["p_evap"], p_cond_bar=c["p_cond"], p_ratio=c["p_ratio"]))
    return rows


BAND_FLUID = "n-Butane"


def band(rows, glide, fluid=BAND_FLUID):
    """Lift -> (min, max) cycle COP."""
    out = {}
    for r in rows:
        if r["block"] != "grid" or r["glide_K"] != glide or r["fluid"] != fluid:
            continue
        v = r["COP_cycle"]
        if not np.isfinite(v):
            continue
        lo, hi = out.get(r["lift_K"], (v, v))
        out[r["lift_K"]] = (min(lo, v), max(hi, v))
    return out


def figure(rows, win, T_b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.3, 3.9))
    ax.set_xlim(LIFTS[0], LIFTS[-1])
    ax.set_ylim(2.0, 8.0)

    for gen, colour in (("4G", "#4878a8"), ("3G", "#a85050")):
        lo, hi = win[gen]
        ax.axvspan(lo - T_b, hi - T_b, color=colour, alpha=0.07, lw=0)
        ax.text((lo + hi) / 2 - T_b, 2.12, gen, ha="center", va="bottom",
                fontsize=8, color=colour)

    for glide, colour in ((3.0, "#4878a8"), (10.0, "#a85050")):
        b = band(rows, glide)
        L = np.array(sorted(b))
        lo = np.array([b[x][0] for x in L])
        hi = np.array([b[x][1] for x in L])
        ax.fill_between(L, lo, hi, color=colour, alpha=0.22, lw=0)
        ax.plot(L, (lo + hi) / 2, color=colour, lw=1.3,
                label=f"R600 cycle, {glide:.0f} K source glide")

    central = {}
    for r in rows:
        if (r["block"] == "grid" and r["glide_K"] == 3.0 and r["pinch_K"] == 5.0
                and r["eta_is"] == 0.70 and r["suited"] and np.isfinite(r["COP_cycle"])):
            central.setdefault(r["fluid"], []).append((r["lift_K"], r["COP_cycle"]))
    for fluid, dash in (("R1234ze(E)", (4, 2)), ("R1233zd(E)", (1, 1.5))):
        s = sorted(central.get(fluid, []))
        if s:
            ax.plot([x for x, _ in s], [y for _, y in s], color="#2d4f70", lw=1.0,
                    dashes=dash, label=f"{fluid}, 3 K glide")

    ref = sorted({(r["lift_K"], r["COP_model"], r["COP_romanov"]) for r in rows
                  if r["block"] == "grid"})
    ax.plot([r[0] for r in ref], [r[1] for r in ref], "k-", lw=1.8,
            label="correlation (model)")
    ax.plot([r[0] for r in ref], [r[2] for r in ref], color="#555555", ls=":", lw=1.4,
            label="Romanov et al. Eq. (6)")

    d = sorted({(r["lift_K"], r["COP_dea"]) for r in rows if r["block"] == "dea"})
    ax.plot([x for x, _ in d], [y for _, y in d], "s", ms=6, mfc="none",
            mec="#2a7a2a", mew=1.5, label="DEA ch. 40 (two-stage)")

    ax.set_xlabel("lift $\\Delta T$ [K]")
    ax.set_ylabel("COP [--]")
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES / f"cop_cycle.{ext}", dpi=200)
    plt.close(fig)


def main():
    run = Run(__file__)
    p = I.base()
    T_b = I.SCEN["A"]["T_b"]
    win = windows(p)
    rows = grid_rows(p, T_b, win) + dea_rows(p)
    header = ["block", "fluid", "suited", "window", "lift_K", "T_source_C", "T_DH_s_C",
              "glide_K", "pinch_K", "eta_is", "COP_cycle", "COP_model", "COP_romanov",
              "COP_dea", "ratio_model_cycle", "ratio_dea_cycle", "ratio_dea_model",
              "eta_C_cycle", "eta_C_model", "eta_C_dea", "T_evap_C", "T_cond_C",
              "T_dis_C", "p_evap_bar", "p_cond_bar", "p_ratio"]
    write_csv("p2_cop_cycle.csv", header, rows)
    figure(rows, win, T_b)

    worst = 0.0
    for gen in ("4G", "3G"):
        lo, hi = (x - T_b for x in win[gen])
        for r in rows:
            if (r["block"] == "grid" and r["suited"] and r["glide_K"] == 3.0
                    and lo <= r["lift_K"] <= hi and np.isfinite(r["ratio_model_cycle"])):
                worst = max(worst, r["ratio_model_cycle"])
    run.done(f"{len(rows)} rows, correlation at most {100 * (worst - 1):.0f} % above the "
             f"3 K-glide cycle inside the windows")


if __name__ == "__main__":
    main()
