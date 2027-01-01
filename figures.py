"""
Figures of Chapter 5, drawn from the CSV files in results/.

Run: python figures.py   (after p2_matrix.py and p2_sensitivity.py)

figures/  annual_profile (5.1), threshold_map (5.2, also as pgfplots .tex),
          tornado (5.3), tornado_lcoh (5.4), capacity (5.5)
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from matplotlib.patches import Patch     # noqa: E402

from core import inputs as I             # noqa: E402
from core import model as M              # noqa: E402
from core import sweep as S              # noqa: E402
from core.output import FIGURES, Run, read_csv, write_csv   # noqa: E402

RUN = dict(annual_profile=True, threshold_map=True, tornado=True, tornado_lcoh=True, capacity=True)

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e6e5e1", "#b5b4af"


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=INK2)


# --- Figure 5.1 ---
def annual_profile():
    p = I.P()
    T_b, f = S.tech_params(p, "A")
    Q_wh = f * p.phi * p.P_IT
    day = lambda x: np.asarray(x, float).reshape(365, 24).mean(1)
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 4.6), dpi=200, sharex=True)
    rows = []
    for ax, kappa in zip(axes, (0.25, 0.5)):
        Q_DH = M.demand(p, Q_wh * M.H / kappa)
        h = M.simulate(p, T_b, f, "4G", kappa, Q_DH=Q_DH, keep_hourly=True)["h"]
        avail = Q_wh / M.src_per_del(h["COP_d"])
        a, d, q = day(avail), day(h["Q_abs"]), day(h["Q_del"])
        x = np.arange(365) + 0.5
        ax.fill_between(x, 0, q, color=BLUE, alpha=0.22, lw=0, label="heat delivered")
        ax.fill_between(x, q, a, where=a > q + 1e-6, color=ORANGE, alpha=0.55, lw=0,
                        label="deliverable, not taken")
        ax.plot(x, a, color=BLUE, lw=1.6, label="heat the data center can deliver")
        ax.plot(x, d, color=INK2, lw=1.0, label="network demand")
        ax.set_ylim(0, np.ceil(d.max() * 1.05))
        ax.set_xlim(0, 365)
        ax.set_title(rf"$\kappa = {kappa}$", loc="left", fontsize=8.5, color=INK, pad=3)
        ax.set_ylabel("MW (daily mean)", fontsize=8.5, color=INK)
        style(ax)
        ax.tick_params(labelsize=7.5)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        rows.append([kappa, float(h["rej"].sum()), float(h["rej"].sum() / (Q_wh * M.H)),
                     int((h["rej"] > 1e-9).sum()), float(h["Q_abs"].min()), float(avail.mean()),
                     float(np.clip(avail - h["Q_del"], 0, None).sum()), float((a - q).max())])
    starts = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])
    axes[1].set_xticks(starts + 15)
    axes[1].set_xticklabels(list("JFMAMJJASOND"))
    axes[1].tick_params(axis="x", length=0)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", ncol=4, fontsize=7.2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "annual_profile")
    write_csv("fig_annual_profile.csv", ["kappa", "rej_MWh", "rej_share", "h_rej", "dem_min_MW", "avail_mean_MW",
                                         "surplus_del_MWh", "max_daily_gap_MW"], rows)


# --- Figure 5.2 ---
X0, X1, Y0, Y1 = 50, 220, 0, 80


def threshold_map():
    L = {}
    for r in read_csv("p2_threshold_lines.csv"):
        L.setdefault(r["gen"], {})[r["line"]] = (r["a"], r["b"])
    meta = {r["key"]: r["value"] for r in read_csv("p2_threshold_meta.csv")}
    countries = {k[8:]: v for k, v in meta.items() if k.startswith("country_")}
    CHP = (meta["band_chp_lo"], meta["band_chp_hi"])
    CAP = (meta["band_cap_lo"], meta["band_cap_hi"])
    # base case and its distance below the 4GDH line
    x_b, C_AV0 = countries["EU-27"], 35.0
    y_line = L["4G"]["base"][0] + L["4G"]["base"][1] * x_b
    gap = y_line - C_AV0

    # PNG preview
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    x = np.array([X0, X1])
    ax.axhspan(*CHP, color="#d9d8d4", alpha=0.55, lw=0, zorder=0)
    ax.text(X1 - 2, sum(CHP) / 2, "CHP marginal cost (Sun et al.)", ha="right", va="center", fontsize=7.5, color=INK2)
    ax.axhspan(*CAP, color="#d9d8d4", alpha=0.55, lw=0, zorder=0)
    ax.text(X0 + 2, sum(CAP) / 2, "Danish cost of new capacity", ha="left", va="center", fontsize=7.5,
            color=INK2)
    ax.axhline(C_AV0, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax.text(X0 + 2, C_AV0 + 1.2, f"base avoided cost {C_AV0:.0f}", fontsize=7.5, color=INK2)
    for name, xv in countries.items():
        ax.axvline(xv, color=GRID, lw=0.8, zorder=0)
        ax.text(xv, Y1 - 1.5, name, ha="center", va="top", fontsize=7.5, color=INK2)
    for gen, col, ls, lab in (("4G", BLUE, "-", "4GDH"), ("3G", ORANGE, (0, (6, 2)), "3GDH")):
        a, b = L[gen]["base"]
        af, bf = L[gen]["fav"]
        au, bu = L[gen]["unf"]
        ax.fill_between(x, af + bf * x, au + bu * x, color=col, alpha=0.13, lw=0, zorder=1)
        ax.plot(x, a + b * x, color=col, lw=2, ls=ls, zorder=3, solid_capstyle="round")
        aa, ba = L[gen]["Air"]
        ax.plot(x, aa + ba * x, color=col, lw=1.1, ls=(0, (1, 2)), zorder=3)
        if gen == "4G":
            aw, bw = L[gen]["Air27"]
            ax.plot(x, aw + bw * x, color=col, lw=1.0, ls=(0, (5, 2, 1, 2)), zorder=3)
        xa = 150 if gen == "4G" else 160
        ax.text(xa, aa + ba * xa + (-3.4 if gen == "4G" else 2.6), f"air cooling, {lab}", color=INK2,
                fontsize=7, ha="center")
        xl = 205 if gen == "4G" else 175
        ax.text(xl, a + b * xl + (-3.2 if gen == "4G" else 2.6), lab, color=INK, fontsize=8.5,
                ha="center", fontweight="bold")
    ax.annotate("", xy=(x_b, y_line), xytext=(x_b, C_AV0),
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.9), zorder=4)
    ax.plot([x_b], [C_AV0], "o", color=INK, ms=5, zorder=5)
    ax.text(x_b - 2, C_AV0 - 1.5, "base case", fontsize=7.5, color=INK, ha="right", va="top")
    ax.text(x_b + 2, (C_AV0 + y_line) / 2, f"{gap:.1f}", fontsize=7.5, color=INK, va="center")
    ax.text(62, 70, "recovery pays above its line (NPV > 0)", fontsize=8, color=INK)
    ax.text(150, 6, "loses below", fontsize=8, color=INK)
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_xlabel("Electricity price for the heat pump (EUR/MWh)", fontsize=9, color=INK)
    ax.set_ylabel("Avoided heat cost $c_{av}$ (EUR/MWh)", fontsize=9, color=INK)
    style(ax)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "threshold_map.png")
    plt.close(fig)

    # pgfplots version for LaTeX
    def ln(a, b):
        return f"({X0},{a + b * X0:.2f}) ({X1},{a + b * X1:.2f})"

    def band(gen):
        af, bf = L[gen]["fav"]
        au, bu = L[gen]["unf"]
        return (f"({X0},{af + bf * X0:.2f}) ({X1},{af + bf * X1:.2f}) "
                f"({X1},{au + bu * X1:.2f}) ({X0},{au + bu * X0:.2f})")

    tex = r"""%% Figure: break-even map (Chapter 5). Generated by figures.py
%% Requires \usepackage{pgfplots}\pgfplotsset{compat=1.18}
\begin{figure}[htbp]
\centering
\definecolor{g4}{HTML}{2A78D6}\definecolor{g3}{HTML}{EB6834}
\definecolor{refband}{HTML}{D9D8D4}\definecolor{inktwo}{HTML}{52514E}
\begin{tikzpicture}
\begin{axis}[
  width=0.95\textwidth, height=10.2cm,
  xmin=%(X0)d, xmax=%(X1)d, ymin=%(Y0)d, ymax=%(Y1)d,
  xlabel={Electricity price for the heat pump (\texteuro/MWh)},
  ylabel={Avoided heat cost $c_\mathrm{av}$ (\texteuro/MWh)},
  xtick={60,80,...,220}, axis lines=left, tick label style={font=\scriptsize}, label style={font=\small},
  ymajorgrids, grid style={black!10}, clip=true]
%% reference bands
\addplot[draw=none, fill=refband, fill opacity=0.6, forget plot] coordinates {(%(X0)d,%(c0).1f) (%(X1)d,%(c0).1f) (%(X1)d,%(c1).1f) (%(X0)d,%(c1).1f)} -- cycle;
\addplot[draw=none, fill=refband, fill opacity=0.6, forget plot] coordinates {(%(X0)d,%(d0).1f) (%(X1)d,%(d0).1f) (%(X1)d,%(d1).1f) (%(X0)d,%(d1).1f)} -- cycle;
\node[font=\scriptsize, text=inktwo, anchor=east] at (axis cs:218,%(cm).1f) {CHP marginal cost \cite{sun2016marginal}};
\node[font=\scriptsize, text=inktwo, anchor=west] at (axis cs:52,%(dm).1f) {Danish cost of new capacity};
\addplot[inktwo, densely dashed, forget plot] coordinates {(%(X0)d,%(cb).0f) (%(X1)d,%(cb).0f)};
\node[font=\scriptsize, text=inktwo, anchor=south west] at (axis cs:52,%(cb).0f) {base avoided cost};
%% country electricity prices, band ID, 2025-S2 (2025 money = price base)
""" % dict(X0=X0, X1=X1, Y0=Y0, Y1=Y1, c0=CHP[0], c1=CHP[1], d0=CAP[0], d1=CAP[1],
           cm=sum(CHP) / 2, dm=sum(CAP) / 2, cb=C_AV0)
    for name, xv in countries.items():
        tex += (f"\\addplot[black!15, forget plot] coordinates {{({xv},0) ({xv},76)}};\n"
                f"\\node[font=\\scriptsize, text=inktwo, anchor=north] at (axis cs:{xv},{Y1}) {{{name}}};\n")
    tex += f"""%% capital-cost bands and break-even lines, Scenario A, kappa = 0.25
\\addplot[draw=none, fill=g4, fill opacity=0.13, forget plot] coordinates {{{band('4G')}}} -- cycle;
\\addplot[draw=none, fill=g3, fill opacity=0.13, forget plot] coordinates {{{band('3G')}}} -- cycle;
\\addplot[g4, very thick] coordinates {{{ln(*L['4G']['base'])}}};
\\addplot[g3, very thick, dashed] coordinates {{{ln(*L['3G']['base'])}}};
%% reference lines: air cooling as scored in Chapter 4 (not a scenario)
\\addplot[g4, thin, densely dotted] coordinates {{{ln(*L['4G']['Air'])}}};
\\addplot[g3, thin, densely dotted] coordinates {{{ln(*L['3G']['Air'])}}};
\\node[font=\\scriptsize, text=inktwo] at (axis cs:150,{L['4G']['Air'][0] + L['4G']['Air'][1]*150 - 3.0:.1f}) {{air cooling, 4GDH}};
\\node[font=\\scriptsize, text=inktwo] at (axis cs:160,{L['3G']['Air'][0] + L['3G']['Air'][1]*160 + 2.8:.1f}) {{air cooling, 3GDH}};
%% air cooling at the 27 degC hand-over reported for Odense (M2), 4GDH only
\\addplot[g4, thin, dashdotted] coordinates {{{ln(*L['4G']['Air27'])}}};
\\node[font=\\scriptsize, text=inktwo, anchor=west] at (axis cs:182,{L['4G']['Air27'][0] + L['4G']['Air27'][1]*182 - 2.6:.1f}) {{air, 27\\,\\textdegree C}};
\\node[font=\\small\\bfseries] at (axis cs:205,{L['4G']['base'][0] + L['4G']['base'][1]*205 - 3.2:.1f}) {{4GDH}};
\\node[font=\\small\\bfseries] at (axis cs:175,{L['3G']['base'][0] + L['3G']['base'][1]*175 + 2.6:.1f}) {{3GDH}};
%% base case: EU-27 price, base avoided cost, and its distance to the 4GDH line
\\draw[-stealth, thin] (axis cs:{x_b},{C_AV0:.1f}) -- (axis cs:{x_b},{y_line:.2f});
\\node[font=\\scriptsize, anchor=west] at (axis cs:{x_b + 1.5},{(C_AV0 + y_line) / 2:.1f}) {{{gap:.1f}}};
\\addplot[only marks, mark=*, mark size=1.8pt, forget plot] coordinates {{({x_b},{C_AV0:.1f})}};
\\node[font=\\scriptsize, anchor=north east] at (axis cs:{x_b - 1},{C_AV0 - 0.8:.1f}) {{base case}};
\\node[font=\\scriptsize, anchor=west] at (axis cs:88,74) {{recovery pays above its line (NPV $>0$)}};
%% value of heat tied to the electricity price: heat displaced
%% from an electric boiler (c_av = p_el) or a heat pump of COP 3 (c_av = p_el/3)
\\addplot[black, thin, loosely dashed] coordinates {{({X0},{X0}) ({Y1},{Y1})}}
  node[pos=0.55, sloped, above, font=\\scriptsize] {{electric boiler}};
\\addplot[black, thin, loosely dashed] coordinates {{({X0},{X0 / 3:.2f}) ({X1},{X1 / 3:.2f})}}
  node[pos=0.1, sloped, below, font=\\scriptsize] {{heat pump, COP 3}};
\\end{{axis}}
\\end{{tikzpicture}}
\\caption{{Break-even map. Read it at the local electricity price: recovery pays where the
network's avoided cost lies above the line for its generation, and on the line
$c_\\mathrm{{av}}$ equals the levelised cost of heat. The base case (dot) lies
{gap:.1f}\\,\\texteuro/MWh below the 4GDH line.
Lines: Scenario~A, $\\kappa = 0.25$, no storage, all other inputs at base value.
Shaded: capital range (pipeline 0.5--3\\,km, heat pump machine {meta['machine_lo_EUR_per_kW']:.0f}--{meta['machine_hi_EUR_per_kW']:.0f}\\,\\texteuro/kW,
cheapest to dearest national pipe curve). Scenario~B lies within
{meta['B_minus_A_max']:.1f}\\,\\texteuro/MWh of Scenario~A and is not drawn. Dotted: air cooling as scored in
Chapter~\\ref{{chap:technology}} (20\\,\\textdegree C), a reference and not a scenario; dash-dotted: the same
on 4GDH at the 27\\,\\textdegree C{{}} the air-cooled facility in Odense hands over \\cite{{nguyen2020odense}}. Black dashed: an avoided cost that moves
with the electricity price, for heat that would otherwise come from an electric boiler
($c_\\mathrm{{av}} = p_\\mathrm{{el}}$) or a heat pump of COP~3 ($c_\\mathrm{{av}} = p_\\mathrm{{el}}/3$). Vertical lines: national electricity prices
\\cite{{eurostat_nrgpc205}}. All values in 2025 euro.}}
\\label{{fig:threshold-map}}
\\end{{figure}}
"""
    (FIGURES / "fig_threshold_map.tex").write_text(tex, encoding="utf-8")


# --- Figures 5.3 and 5.4 ---
NAME = {"c_av": r"avoided cost $c_\mathrm{av}$ (15–55)", "p_el": r"electricity $p_\mathrm{el}$ (117–193)",
        "L_pipe": "pipeline length (0.5–3 km)", "dT_app": r"interface approach (3–15 K)",
        "p_DC": r"heat price $p_\mathrm{DC}$ (0–25)", "P_IT": r"IT load (1–10 MW)",
        "hp_machine": "heat pump machine (335–939 €/kW)", "r": "discount rate (2–7 %)",
        "hp_premium_4G": "4GDH heat pump premium (0–50 %)", "T_b": r"boundary temperature $T_\mathrm{b}$",
        "pipe_curve": "pipe cost curve (min–max)", "int_fom": "interface and pipe O&M (0.5–2 %)",
        "phi": r"load factor $\varphi$ (0.46–0.61)", "f_liq": r"capture fraction $f_\mathrm{liq}$",
        "lam": r"absorption limit $\lambda$ (0.5–1)", "base_share": "base-load share (0.2–0.4)"}


def tornado(lcoh=False):
    """NPV or LCOH; the LCOH figure leaves out c_av and p_DC, which do not enter it."""
    rows = read_csv("p2_oat.csv")
    M_, SC, UNIT, col = ("LCOH", 1.0, "LCOH, €/MWh", "LCOH") if lcoh else ("NPV", 1e6, "NPV, M€", "NPV")
    lo_k, hi_k, sp_k = (f"{col}_lo", f"{col}_hi", "LCOH_span") if lcoh else ("NPV_lo_EUR", "NPV_hi_EUR",
                                                                               "NPV_span_EUR")
    thr = 1e-3 if lcoh else 1e3
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 4.0), dpi=200, sharex=True)
    for ax, t in zip(axes, "AB"):
        mine = [r for r in rows if r["tech"] == t]
        base = mine[0][lo_k] / SC
        cand = [r for r in mine[1:] if r[sp_k] is not None and r[sp_k] > thr]
        sel = sorted(cand, key=lambda r: -r[sp_k])[:12][::-1]
        for i, r in enumerate(sel):
            lo, hi = r[lo_k] / SC, r[hi_k] / SC
            ax.barh(i, lo - base, left=base, color=BLUE, height=0.62, lw=0)
            ax.barh(i, hi - base, left=base, color=ORANGE, height=0.62, lw=0)
        ax.set_yticks(range(len(sel)))
        ax.set_yticklabels([NAME.get(r["key"], r["key"]) for r in sel], fontsize=6.3, color=INK)
        ax.axvline(base, color=INK, lw=0.8)
        ax.axvline(35.0 if lcoh else 0, color=INK2, lw=0.6, ls=(0, (3, 2)))
        ax.set_title(f"Scenario {t} (base {base:.2f})", fontsize=8, color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        style(ax)
        ax.tick_params(labelsize=7)
        ax.set_xlabel(UNIT, fontsize=7.5, color=INK)
    axes[1].tick_params(labelleft=True)
    fig.legend(handles=[Patch(color=BLUE, label="parameter at low end of range"),
                        Patch(color=ORANGE, label="parameter at high end")],
               loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "tornado_lcoh" if lcoh else "tornado")


# --- Figure 5.5 ---
def capacity():
    """Storage value against volume at kappa 0.5, best margin at each volume."""
    d = [r for r in read_csv("p2_npv_capacity.csv") if r["cell"] == "A|4G|0.5"]
    n = [r["NPV_flat"] for r in d if r["case"] == "none"][0]
    V_gw = S.fixed_design(I.P(), "A", "TTES")[0]
    fig, ax = plt.subplots(figsize=(6.0, 3.0), dpi=200)
    for k, col, lab in (("TTES", BLUE, "tank"), ("PTES", ORANGE, "pit")):
        best = {}
        for r in d:
            if r["case"] == k:
                best[r["V"]] = max(best.get(r["V"], -np.inf), r["NPV_flat"])
        V = sorted(best)
        ax.plot(V, [(best[v] - n) / 1e6 for v in V], color=col, lw=1.8, marker="o", ms=3.5, label=lab)
    ax.axhline(0, color=INK2, lw=0.7)
    ax.axvline(V_gw, color=BLUE, lw=0.9, ls=":")
    label = f"Gadd–Werner 17 %\n({V_gw:,.0f} m³)".replace(",", "\u2009")
    ax.annotate(label, (V_gw, -1.45), xytext=(4, 0), textcoords="offset points",
                fontsize=6.8, color=INK2, va="top")
    ax.set_xscale("log")
    ax.set_xlabel("Storage volume, m³", fontsize=8, color=INK)
    ax.set_ylabel("NPV with storage − without, M€", fontsize=8, color=INK)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    style(ax)
    ax.tick_params(labelsize=7.5)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "capacity")


def main():
    run = Run(__file__)
    done = []
    if RUN["annual_profile"]:
        annual_profile(); done.append("annual_profile")
    if RUN["threshold_map"]:
        threshold_map(); done.append("threshold_map")
    if RUN["tornado"]:
        tornado(); done.append("tornado")
    if RUN["tornado_lcoh"]:
        tornado(lcoh=True); done.append("tornado_lcoh")
    if RUN["capacity"]:
        capacity(); done.append("capacity")
    run.done("figures: " + ", ".join(done))


if __name__ == "__main__":
    main()
