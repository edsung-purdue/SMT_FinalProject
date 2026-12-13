#!/usr/bin/env python3
"""ECC success for planar vs 3D DRAM in LEO and GEO, from the Petersen orbit upset rates.

Input: results/orbit_upset_rates.xlsx (copy of /mnt/project-files/ecc-mc/orbit_upset_rates.xlsx),
sheet "Rates": R total LEO / GEO in upsets/bit/day from R = C x FOM (Petersen 1998), with
C_LEO = 23 (protons) + 35 (heavy ions), C_GEO = 350 (heavy ions).

ECC success definition (same as the planar-DDR4 and Compendium runs)
  * 32 GB of data (2^38 bits) in 64-bit words: L_A = 2^32 words
  * simple ECC = (72,64) SEC-DED (t = 1), advanced ECC = (79,64) DEC-TED (t = 2)
  * every cell (data and check bits) is exposed: L = L_A * n
  * scrub every T (1 h, 24 h, 7 d, 30 d): errors are cleared at each scrub
  * corrected words/day  = words holding 1..t errors at scrub time / T
  * uncorrectable words/day = words holding >= t+1 errors at scrub time / T

Error model per word, per scrub interval (events Poisson over the L_A words)
  E = R * L * T particle events.  A fraction f of events flips 2 bits of the same word
  (multi-cell upset that interleaving does not separate); the rest flip 1 bit.
  Singles per word ~ Poisson((1-f) E / L_A), doubles per word ~ Poisson(f E / L_A),
  errors per word = singles + 2 * doubles.
  f = 0 is paper 1's assumption (bit-interleaved, one bit per word per particle) and
  reproduces analytic.nfm_poisson.  f > 0 is the 3D-DRAM adaptation (vertically stacked
  cells: one track can cross two cells of the same word).  f = 0.06 is the DDR5 double-cell
  share (neutrons), f = 0.10 the DDR2 MBU/SEU ratio above LET 37 (heavy ions).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eccmc import analytic as A                       # noqa: E402
from eccmc.codes import DECTED, SECDED                # noqa: E402
from eccmc.report import write_workbook               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RATES_XLSX = os.path.join(HERE, "..", "results", "orbit_upset_rates.xlsx")

DATA_BITS = 32 * 2 ** 30 * 8
LA = DATA_BITS // 64
SIMPLE, ADVANCED = SECDED(72, 64), DECTED(79, 64)
CODES = {"simple": SIMPLE, "advanced": ADVANCED}
T_OF = {SIMPLE.name: 1, ADVANCED.name: 2}
SCRUB_HOURS = [1, 24, 24 * 7, 24 * 30]
F_MBU = [0.0, 0.01, 0.06, 0.10]

MEMORIES = {   # label: row name in the Rates sheet
    "Planar DDR4 (Micron)": "Micron DDR4 (partner values)",
    "3D DRAM low": "3D DRAM, low bound",
    "3D DRAM baseline": "3D DRAM (monolithic 1T1C / Raptor), baseline",
    "3D DRAM high": "3D DRAM, high bound",
    "GDDR6 (reference)": "GDDR6 16 GiB (RTX A4000), ~70 MeV neutrons",
}


def load_rates(path=RATES_XLSX):
    df = pd.read_excel(path, sheet_name="Rates")
    df = df[df["dataset"].isin(MEMORIES.values())].set_index("dataset")
    return {lab: {"LEO": float(df.loc[row, "R total LEO"]), "GEO": float(df.loc[row, "R total GEO"])}
            for lab, row in MEMORIES.items()}


def word_error_pmf(E, f, W, xmax=40):
    """P(errors per word = x), x = 0..xmax, singles + 2*doubles."""
    a = (1 - f) * E / LA
    b = f * E / LA
    x = np.arange(xmax + 1)
    ps = poisson.pmf(x, a)
    pd_ = poisson.pmf(np.arange(xmax // 2 + 1), b)
    out = np.zeros(xmax + 1)
    for d, p in enumerate(pd_):
        out[2 * d:] += p * ps[:xmax + 1 - 2 * d]
    return out


def ecc_row(mem, orbit, R, code, scrub_h, f):
    W = code.n
    L = LA * W
    t = T_OF[code.name]
    days = scrub_h / 24.0
    E = R * L * days
    pmf = word_error_pmf(E, f, W)
    corrected = LA * pmf[1:t + 1].sum()
    uncorr = LA * pmf[t + 1:].sum()
    return {"memory": mem, "type": "planar" if mem.startswith("Planar") else ("GDDR6" if "GDDR6" in mem else "3D"),
            "orbit": orbit, "ECC": "simple" if code is SIMPLE else "advanced", "code": code.name,
            "scrub interval (h)": scrub_h, "same-word 2-bit fraction f": f,
            "upsets/bit/day R": R, "events per scrub interval E": E,
            "ECC success: corrected words/day": corrected / days,
            "uncorrectable words/day": uncorr / days,
            "P(>=1 uncorrectable word per day)": -np.expm1(-uncorr / days),
            "mean days between uncorrectable words": days / uncorr if uncorr > 0 else np.inf}


def build(rates, scrub_hours=SCRUB_HOURS, interleaved=True):
    """interleaved=True: multi-cell upsets only reach one word in 3D DRAM (planar f = 0).
    interleaved=False: no bit interleaving, so a multi-cell upset lands in one word for
    every memory, planar included (f sweep applied to all)."""
    rows = []
    for mem, r in rates.items():
        fs = F_MBU if (not interleaved or not mem.startswith("Planar")) else [0.0]
        for orbit in ("LEO", "GEO"):
            for code in (SIMPLE, ADVANCED):
                for h in scrub_hours:
                    for f in fs:
                        rows.append(ecc_row(mem, orbit, r[orbit], code, h, f))
    return pd.DataFrame(rows)


def check_against_nfm_poisson(rates):
    """f = 0 must reproduce paper 1's Poisson word-occupancy model."""
    R = rates["3D DRAM high"]["GEO"]
    out = []
    for code in (SIMPLE, ADVANCED):
        t = T_OF[code.name]
        for h in SCRUB_HOURS:
            E = R * LA * code.n * h / 24
            ours = LA * word_error_pmf(E, 0.0, code.n)[t + 1:].sum()
            ref = sum(A.nfm_poisson(k, E, LA, code.n) for k in range(t + 1, t + 12))
            out.append({"code": code.name, "scrub (h)": h, "E": E, "this model": ours,
                        "analytic.nfm_poisson (paper 1)": ref, "ratio": ours / ref})
    return pd.DataFrame(out)


def plot(df, path, scrub_h=24, f3d=0.10, interleaved=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mems = ["Planar DDR4 (Micron)", "3D DRAM low", "3D DRAM baseline", "3D DRAM high"]
    colors = {"simple": "#b5179e", "advanced": "#e63946"}
    labels = {"simple": "(1) Simple ECC, (72,64) SEC-DED", "advanced": "(2) Advanced ECC, (79,64) DEC-TED"}
    d = df[df["scrub interval (h)"] == scrub_h]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    x = np.arange(len(mems))
    wd = 0.36
    for row, orbit in enumerate(("LEO", "GEO")):
        o = d[d.orbit == orbit]
        for col, ycol in enumerate(("ECC success: corrected words/day", "uncorrectable words/day")):
            ax = axes[row, col]
            allv = []
            for j, ecc in enumerate(("simple", "advanced")):
                base = [float(o[(o.memory == m) & (o.ECC == ecc) & (o["same-word 2-bit fraction f"] == 0)][ycol].iloc[0])
                        for m in mems]
                allv += base
                bars = ax.bar(x + (j - 0.5) * wd, base, wd * 0.9, color="none", edgecolor=colors[ecc],
                              linewidth=2.2, label=labels[ecc] + (" (independent upsets)" if interleaved else " (single-bit upsets only)"))
                for bb, v in zip(bars, base):
                    ax.text(bb.get_x() + bb.get_width() / 2, v * (1.3 if col else 1.0), f"{v:.2g}",
                            ha="center", va="bottom", fontsize=7.5)
                if col == 1:
                    mb = [float(o[(o.memory == m) & (o.ECC == ecc) & (o["same-word 2-bit fraction f"] == f3d)][ycol].iloc[0])
                          if (not interleaved or not m.startswith("Planar")) else np.nan for m in mems]
                    allv += [v for v in mb if v == v]
                    ax.scatter(x + (j - 0.5) * wd, mb, marker="D", s=46, color=colors[ecc], zorder=3,
                               label=f"{'Simple' if ecc == 'simple' else 'Advanced'}: {'3D with ' if interleaved else ''}{int(f3d*100)}% same-word 2-bit upsets")
                    for xi, v in zip(x + (j - 0.5) * wd, mb):
                        if v == v:
                            ax.text(xi + 0.03, v * 1.6, f"{v:.1g}", fontsize=7, color=colors[ecc], ha="left")
            if col == 1:
                ax.set_yscale("log")
                pos = [v for v in allv if v > 0]
                ax.set_ylim(min(pos) / 20, max(pos) * 1e9)
                ax.set_title(f"{orbit}: uncorrectable words/day (log)", fontsize=10)
            else:
                ax.set_ylim(0, max(allv) * 1.2)
                ax.set_title(f"{orbit}: ECC success # (corrected words/day)", fontsize=10)
            ax.set_xticks(x, ["Planar DDR4", "3D DRAM\nlow", "3D DRAM\nbaseline", "3D DRAM\nhigh"])
            ax.legend(fontsize=7, loc="upper left")
    lab = f"{scrub_h} h" if scrub_h >= 2 else f"{int(round(scrub_h * 60))} min"
    il = "bit-interleaved" if interleaved else "no interleaving"
    fig.suptitle(f"ECC success, planar vs 3D DRAM: 32 GB in 64-bit words, scrub every {lab}, {il}", fontsize=11)
    fig.text(0.5, 0.004, "Rates from orbit_upset_rates.xlsx (Petersen R = C x FOM; LEO C = 23 p + 35 HI, GEO C = 350 HI). " +
             ("Bars: independent upsets, one bit per word per particle. Diamonds: 3D DRAM with a share of events "
              "flipping 2 bits of one word." if interleaved else
              "No interleaving. Bars: every particle flips one bit (no multi-cell upsets). Diamonds: a share of particle "
              "events flips 2 adjacent cells, which land in the same word for planar and 3D alike."), ha="center", fontsize=7.5, wrap=True)
    fig.tight_layout(rect=(0, 0.025, 1, 0.965))
    fig.savefig(path, dpi=130)
    plt.close(fig)


NOTES = {
    "Rates": "Upset rates used (upsets/bit/day), copied as values from orbit_upset_rates.xlsx (Rates sheet, R total LEO / GEO).",
    "ECC_success": ("Full table. 32 GB of data in 64-bit words (2^32 words); simple = (72,64) SEC-DED, advanced = (79,64) "
                    "DEC-TED; scrub interval T. f = share of particle events that flip 2 bits of the same word (0 = paper 1's "
                    "interleaved assumption; 0.06 = DDR5 double-cell share; 0.10 = DDR2 heavy-ion MBU/SEU). Planar uses f = 0 only."),
    "Summary_24h": "Pivot of ECC_success at a 24 h scrub: corrected and uncorrectable words/day per memory, orbit, code and f.",
    "Check_f0": "Check: with f = 0 this per-word model reproduces paper 1's Poisson word-occupancy result (analytic.nfm_poisson).",
}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scrub-min", type=float, default=None,
                    help="single scrub interval in minutes (default: 1 h, 24 h, 7 d, 30 d)")
    ap.add_argument("--no-interleave", action="store_true")
    args = ap.parse_args()
    interleaved = not args.no_interleave
    out = os.path.join(HERE, "..", "results")
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    rates = load_rates()
    if args.scrub_min is None:
        hours, plot_h, tag = SCRUB_HOURS, 24, ""
    else:
        hours = [args.scrub_min / 60.0]
        plot_h = hours[0]
        tag = f"_scrub{args.scrub_min / 60:g}h" if args.scrub_min >= 120 else f"_scrub{args.scrub_min:g}min"
    if not interleaved:
        tag += "_nointerleave"
    df = build(rates, hours, interleaved)
    rates_df = pd.DataFrame([{"memory": m, "source row": MEMORIES[m], "R LEO (upsets/bit/day)": r["LEO"],
                              "R GEO (upsets/bit/day)": r["GEO"]} for m, r in rates.items()])
    s = df[df["scrub interval (h)"] == plot_h]
    summ = s.pivot_table(index=["memory", "same-word 2-bit fraction f"], columns=["orbit", "ECC"],
                         values=["ECC success: corrected words/day", "uncorrectable words/day"])
    summ.columns = [f"{a} | {b} | {c}" for a, b, c in summ.columns]
    summ = summ.reset_index()
    chk = check_against_nfm_poisson(rates)
    path = os.path.join(out, f"orbit_ecc_success{tag}.xlsx")
    sumname = "Summary_24h" if not tag.startswith("_scrub") else f"Summary{tag.split('_')[1].replace('scrub', '_')}"
    notes = dict(NOTES)
    notes[sumname] = NOTES["Summary_24h"].replace("24 h", f"{plot_h * 60:g} min" if plot_h < 2 else f"{plot_h:g} h")
    if not interleaved:
        notes["ECC_success"] = NOTES["ECC_success"].replace(
            "Planar uses f = 0 only.", "No interleaving: the f sweep applies to planar as well as 3D.")
    il = "bit-interleaved" if interleaved else "no interleaving"
    lab = f"{plot_h:g} h" if plot_h >= 2 else f"{plot_h * 60:g} min"
    write_workbook(path, {"Rates": rates_df, "ECC_success": df, sumname: summ, "Check_f0": chk}, notes,
                   title=f"ECC success, planar vs 3D DRAM, LEO and GEO: 64-bit words, scrub every {lab}, {il}")
    plot(df, os.path.join(out, "figures", f"orbit_ecc_success{tag}.png"), scrub_h=plot_h, interleaved=interleaved)
    pd.set_option("display.width", 250)
    print(chk.to_string())
    print(s[["memory", "orbit", "ECC", "same-word 2-bit fraction f", "events per scrub interval E",
             "ECC success: corrected words/day", "uncorrectable words/day"]].to_string())
    print("wrote", os.path.abspath(path))


if __name__ == "__main__":
    main()
