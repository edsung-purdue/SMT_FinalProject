#!/usr/bin/env python3
"""Workbooks and graphs for Ed's proposal models (Planar, A, B, C, D) from proposal_assumptions_fixed_bits.py.

Runs Ed's evaluate() unchanged and writes:
  results/v2_proposal_models/proposal_models_upset_rates.xlsx / .png
  results/v2_proposal_models/proposal_models_ecc_success_scrub60min.xlsx / .png
Layer weights and f values are HYPOTHETICAL (Ed's proposal assumptions), not measured 3D-DRAM data.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from proposal_assumptions_fixed_bits import MODELS, evaluate          # noqa: E402
from v2_rates_and_ecc import LBL, SCRUB_H, TAG, planar_sources, write_chart_data         # noqa: E402
from eccmc.report import write_workbook                               # noqa: E402

OUT = os.path.join(HERE, "..", "..", "results", "v2_proposal_models")
ORDER = list(MODELS)
HYP = "HYPOTHETICAL: layer weights and f are proposal assumptions, not measured 3D-DRAM data."
COLORS = {"SBU events/bit/day": "#257de0", "MBU events/bit/day": "#f47230", "raw bit upsets/bit/day": "#00b894"}
CODE_COLORS = {"(72,64) SEC-DED": "#257de0", "(79,64) DEC-TED": "#f47230"}


def model_table():
    rows = []
    for m, (w, f) in MODELS.items():
        rows.append({"model": m, "layers": len(w), "layer weights (hypothetical)": str(w),
                     "MBU event fraction f (hypothetical)": f, "mean sensitivity": float(np.mean(w)),
                     "description": {"Planar": "planar reference, 1 layer",
                                     "A": "3 equal layers, same f as planar (must equal Planar)",
                                     "B": "3 equal layers, f = 7% (same raw upsets as Planar)",
                                     "C": "3 layers, middle layer 0.6x",
                                     "D": "6 layers, inner layers 0.6x / 0.4x"}[m]})
    return pd.DataFrame(rows)


def layer_table():
    base = planar_sources()[0]["Micron DDR4 (Petersen)"]
    rows = []
    for m, (w, f) in MODELS.items():
        for i, wi in enumerate(w, 1):
            for orbit in ("LEO", "GEO"):
                R = base[orbit] * wi
                rows.append({"model": m, "layer": i, "weight (hypothetical)": wi, "orbit": orbit,
                             "f (hypothetical)": f, "raw bit upsets/bit/day": R,
                             "SBU events/bit/day": R * (1 - f) / (1 + f), "MBU events/bit/day": R * f / (1 + f),
                             "raw bit upsets/bit/hr": R / 24})
    return pd.DataFrame(rows)


def plot_rates(rates, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    x = np.arange(len(ORDER))
    wd = 0.27
    for ax, orbit in zip(axes[:2], ("LEO", "GEO")):
        d = rates[rates.orbit == orbit].set_index("model").reindex(ORDER)
        top = 0
        for j, (col, c) in enumerate(COLORS.items()):
            v = d[col].values
            bars = ax.bar(x + (j - 1) * wd, v, wd * 0.92, color=c, label=col)
            for b_, vv in zip(bars, v):
                ax.text(b_.get_x() + b_.get_width() / 2, vv, f"{vv:.2g}", ha="center", va="bottom", fontsize=6.5,
                        rotation=90)
            top = max(top, v.max())
        ax.set_ylim(0, top * 1.3)
        ax.set_xticks(x, ORDER)
        ax.set_ylabel("per bit per day")
        ax.set_title(f"{orbit}: upsets/bit/day (layer-averaged)", fontsize=10)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
    ax = axes[2]
    for i, m in enumerate(ORDER):
        w = MODELS[m][0]
        ax.plot(np.arange(1, len(w) + 1), w, marker="o", linewidth=2, label=f"{m} (f = {MODELS[m][1]:g})")
    ax.set_xlabel("layer")
    ax.set_ylabel("sensitivity weight x planar")
    ax.set_ylim(0, 1.2)
    ax.set_title("Layer weights (hypothetical)", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False)
    for a in axes:
        for s_ in ("top", "right"):
            a.spines[s_].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.36, 0.93))
    fig.suptitle("Proposal models: upset rates (Micron DDR4 Petersen base rate x layer weight)", fontsize=11)
    fig.text(0.5, 0.01, HYP + " raw bit upsets = SBU + 2 x MBU.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.88))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_ecc(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    x = np.arange(len(ORDER))
    wd = 0.38
    for row, orbit in enumerate(("LEO", "GEO")):
        o = df[df.orbit == orbit]
        for col, (ycol, logy) in enumerate((("corrected words/day", False), ("uncorrectable words/day", True))):
            ax = axes[row, col]
            allv = []
            for j, (code, c) in enumerate(CODE_COLORS.items()):
                v = o[o.ECC == code].set_index("model").reindex(ORDER)[ycol].values
                bars = ax.bar(x + (j - 0.5) * wd, v, wd * 0.92, color=c, label=code)
                allv += list(v)
                for b_, vv in zip(bars, v):
                    ax.text(b_.get_x() + b_.get_width() / 2, vv * (1.3 if logy else 1), f"{vv:.2g}", ha="center",
                            va="bottom", fontsize=7)
            if logy:
                ax.set_yscale("log")
                ax.set_ylim(min(allv) / 20, max(allv) * 200)
            else:
                ax.set_ylim(0, max(allv) * 1.2)
            ax.set_title(f"{orbit}: " + ("ECC success (corrected words/day)" if col == 0 else "uncorrectable words/day (log)"),
                         fontsize=10)
            ax.set_xticks(x, [f"{m}\nf = {MODELS[m][1]:g}" for m in ORDER], fontsize=8)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.95))
    fig.suptitle(f"Proposal models: ECC success, Planar vs 3D models A-D (32 GB, 64-bit words, {LBL} scrub)", fontsize=11)
    fig.text(0.5, 0.008, HYP, ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    df = evaluate()
    models = model_table()
    layers = layer_table()
    if SCRUB_H == 1:      # rates do not depend on the scrub interval
        write_rates(df, models, layers)
    write_ecc(df, models)


def write_rates(df, models, layers):
    rate_cols = ["SBU events/bit/day", "MBU events/bit/day", "raw bit upsets/bit/day"]
    rates = df[df.ECC == "(72,64) SEC-DED"][["model", "orbit", "layers", "weights", "MBU event fraction",
                                              "mean sensitivity"] + rate_cols].copy()
    for c in rate_cols:
        rates[c.replace("/day", "/hr")] = rates[c] / 24
    p1 = os.path.join(OUT, "proposal_models_upset_rates.xlsx")
    write_workbook(p1, {"Upset_rates": rates, "Per_layer": layers, "Models": models},
                   {"Upset_rates": "Layer-averaged rates per model and orbit. Base = Micron DDR4 Petersen rate. "
                                   "SBU = R(1-f)/(1+f), MBU = R f/(1+f), so SBU + 2 MBU = R. " + HYP,
                    "Per_layer": "Rates per layer = base x weight. " + HYP,
                    "Models": "Model definitions from proposal_assumptions_fixed_bits.py. " + HYP},
                   title="Proposal models Planar, A-D: upsets/bit/day, LEO and GEO (hypothetical layer weights and f)")
    blocks = []
    for orbit in ("LEO", "GEO"):
        t = rates[rates.orbit == orbit].set_index("model").reindex(ORDER)[rate_cols]
        t.index.name = "model"
        blocks.append((f"{orbit} upsets/bit/day (linear y)", t))
    t = pd.DataFrame({m: pd.Series(MODELS[m][0], index=range(1, len(MODELS[m][0]) + 1)) for m in ORDER})
    t.index.name = "layer"
    blocks.append(("Layer weights (hypothetical), line chart", t))
    write_chart_data(p1, blocks, "Chart data: proposal models upset rates. " + HYP)
    plot_rates(rates, os.path.join(OUT, "proposal_models_upset_rates.png"))


def write_ecc(df, models):
    p2 = os.path.join(OUT, f"proposal_models_ecc_success_scrub{TAG}.xlsx")
    summ = df.pivot_table(index=["orbit", "model"], columns="ECC",
                          values=["corrected words/day", "uncorrectable words/day"], sort=False)
    summ.columns = [f"{e} | {v}" for v, e in summ.columns]
    summ = summ.reset_index()
    summ["model"] = pd.Categorical(summ["model"], ORDER)
    summ = summ.sort_values(["orbit", "model"], ascending=[False, True])
    write_workbook(p2, {"Summary": summ, "ECC_all": df, "Models": models},
                   {"Summary": f"Corrected (ECC success) and uncorrectable words/day, 32 GB, 64-bit words, {LBL} scrub, "
                               "no interleaving. " + HYP,
                    "ECC_all": "Full output of proposal_assumptions_fixed_bits.evaluate(), unchanged.",
                    "Models": "Model definitions. " + HYP},
                   title=f"Proposal models Planar, A-D: ECC success, LEO and GEO, scrub interval {LBL} (hypothetical layer weights and f)")
    blocks = []
    for orbit in ("LEO", "GEO"):
        for ycol, scale in (("corrected words/day", "linear"), ("uncorrectable words/day", "log")):
            t = df[df.orbit == orbit].pivot_table(index="model", columns="ECC", values=ycol).reindex(ORDER)
            t.index.name = "model"
            blocks.append((f"{orbit} {ycol} ({scale} y)", t))
    write_chart_data(p2, blocks, f"Chart data: proposal models ECC success, {LBL} scrub. " + HYP)
    plot_ecc(df, os.path.join(OUT, f"proposal_models_ecc_success_scrub{TAG}.png"))
    print(summ.to_string())


if __name__ == "__main__":
    main()
