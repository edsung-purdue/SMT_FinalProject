#!/usr/bin/env python3
"""ECC success for planar DDR4 vs 3D DRAM in LEO and GEO, using the 3D-DRAM orbit rate model.

Inputs (copies of the files in /mnt/project-files/ecc-mc/):
  results/orbit_upset_rates.xlsx        planar rates (Rates sheet, Micron DDR4)
  results/dram3d_orbit_upset_rates.xlsx 3D DRAM: R_3D = k x R_planar (3D_DRAM_rates sheet),
                                        vertical-track multiplicity M (Multi_layer_events),
                                        SEFI per die (SEFI_per_die)

ECC set-up (Ed, Dec 9): 32 GB of data in 64-bit words (L_A = 2^32 words), no bit interleaving,
scrub every 60 min (sweep 1 h / 24 h / 7 d / 30 d in the full table).
  simple ECC = (72,64) SEC-DED (t = 1), advanced ECC = (79,64) DEC-TED (t = 2)
  corrected words/day      = words holding 1..t errors at scrub time / T
  uncorrectable words/day  = words holding >= t+1 errors at scrub time / T

Error scenarios (per-bit rate R is conserved in every scenario: bit upsets/day = R x L)
  independent      : every particle flips 1 bit (paper 1).
  angle MBU f      : a share f of particle events flips 2 cells of the same word (grazing tracks
                     along a layer / row; no interleaving, so planar gets the same f).
  vertical M, in-layer words  : every event is a column-aligned burst of M bits across M layers.
                     A word sits in one row of one layer, so the M bits land in M different
                     words: per-word statistics are the same as independent upsets.
  vertical M, words across layers : worst-case mapping, a word's bits are spread over the
                     layers along one vertical bit line, so one burst puts M bits in one word.
  SEFI             : per-die functional interrupts (3D NAND periphery proxy), counted per day
                     for the module; not correctable by SEC-DED / DEC-TED.
Per word per scrub interval: errors = S + 2 D + M B, S ~ Poisson((1-f) E / L_A),
D ~ Poisson(f E / L_A), B ~ Poisson(E_burst / L_A), with E = R L T the bit upsets per interval.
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
RES = os.path.join(HERE, "..", "results")
PLANAR_XLSX = os.path.join(RES, "orbit_upset_rates.xlsx")
D3_XLSX = os.path.join(RES, "dram3d_orbit_upset_rates.xlsx")

DATA_BITS = 32 * 2 ** 30 * 8
LA = DATA_BITS // 64
SIMPLE, ADVANCED = SECDED(72, 64), DECTED(79, 64)
T_OF = {SIMPLE.name: 1, ADVANCED.name: 2}
SCRUB_HOURS = [1, 24, 24 * 7, 24 * 30]
F_MBU = [0.01, 0.06, 0.10]
M_BURST = [4, 32, 64]
BITS_PER_DIE = 16 * 2 ** 30          # 16 Gbit die (Multi_layer_events assumption)
SCRUB_H = float(os.environ.get("SCRUB_H", "1"))   # headline scrub interval in hours (env SCRUB_H, default 1 = 60 min)
LBL = "60 min" if SCRUB_H == 1 else f"{SCRUB_H:g} h"
TAG = "60min" if SCRUB_H == 1 else f"{SCRUB_H:g}h"

MEMORIES = {   # label: row in 3D_DRAM_rates (planar row cross-checked against orbit_upset_rates.xlsx)
    "Planar DDR4 (Micron)": "Planar Micron DDR4 (teammate), reference",
    "3D DRAM k = 0.6": "3D DRAM, NAND-analog low (k = 0.6)",
    "3D DRAM k = 1 (default)": "3D DRAM, MC default (k from Inputs!B12)",
    "3D DRAM k = 1.8": "3D DRAM, NAND-analog high (k = 1.8)",
    "3D DRAM k = 14 (4 fF)": "3D DRAM, charge-scaled 4 fF (k = 14)",
}


def load_inputs():
    r = pd.read_excel(D3_XLSX, sheet_name="3D_DRAM_rates").dropna(subset=["k (x planar FOM)"]).set_index("scenario")
    rates = {lab: {"k": float(r.loc[row, "k (x planar FOM)"]),
                   "LEO": float(r.loc[row, "R total LEO (upsets/bit/day)"]),
                   "GEO": float(r.loc[row, "R total GEO (upsets/bit/day)"])} for lab, row in MEMORIES.items()}
    p = pd.read_excel(PLANAR_XLSX, sheet_name="Rates").set_index("dataset").loc["Micron DDR4 (partner values)"]
    for o in ("LEO", "GEO"):
        assert abs(rates["Planar DDR4 (Micron)"][o] / float(p[f"R total {o}"]) - 1) < 1e-6, "planar rate mismatch"
    s = pd.read_excel(D3_XLSX, sheet_name="SEFI_per_die", header=None)
    s = s.set_index(0)[1]
    sefi = {"LEO": float(s["SEFI rate LEO"]), "GEO": float(s["SEFI rate GEO"])}
    return rates, sefi


def word_error_pmf(E, f, M, burst, xmax=80):
    """P(errors per word = x). burst=True: all E bit upsets come as M-bit bursts into one word."""
    x = np.arange(xmax + 1)
    if burst:
        out = np.zeros(xmax + 1)
        pb = poisson.pmf(np.arange(xmax // M + 1), E / M / LA)
        out[::M][:len(pb)] = pb[:len(out[::M])]
        return out
    a, b = (1 - f) * E / LA, f * E / LA
    ps = poisson.pmf(x, a)
    out = np.zeros(xmax + 1)
    for d, p in enumerate(poisson.pmf(np.arange(xmax // 2 + 1), b)):
        out[2 * d:] += p * ps[:xmax + 1 - 2 * d]
    return out


def scenarios(mem):
    out = [("independent upsets", 0.0, 1, False)]
    out += [(f"angle MBU, f = {f:g}", f, 1, False) for f in F_MBU]
    if not mem.startswith("Planar"):
        out += [(f"vertical burst M = {m}, words in one layer", 0.0, m, False) for m in M_BURST]
        out += [(f"vertical burst M = {m}, words across layers (worst case)", 0.0, m, True) for m in M_BURST]
    return out


def ecc_row(mem, orbit, R, code, scrub_h, scen, f, M, burst, sefi_day):
    t = T_OF[code.name]
    L = LA * code.n
    days = scrub_h / 24.0
    E = R * L * days
    pmf = word_error_pmf(E, f, M, burst)
    corr, unc = LA * pmf[1:t + 1].sum(), LA * pmf[t + 1:].sum()
    dies = L / BITS_PER_DIE
    return {"memory": mem, "type": "planar" if mem.startswith("Planar") else "3D",
            "orbit": orbit, "ECC": "simple" if code is SIMPLE else "advanced", "code": code.name,
            "scrub interval (h)": scrub_h, "error scenario": scen, "same-word 2-bit fraction f": f,
            "burst multiplicity M": M, "upsets/bit/day R": R, "bit upsets per scrub interval E": E,
            "ECC success: corrected words/day": corr / days,
            "uncorrectable words/day": unc / days,
            "P(>=1 uncorrectable word per day)": -np.expm1(-unc / days),
            "mean days between uncorrectable words": days / unc if unc > 0 else np.inf,
            "dies (16 Gbit, data + check)": dies,
            "SEFI/day for the module (3D NAND proxy)": sefi_day * dies if sefi_day is not None else np.nan}


def build(rates, sefi, scrub_hours=SCRUB_HOURS):
    rows = []
    for mem, r in rates.items():
        for orbit in ("LEO", "GEO"):
            s = None if mem.startswith("Planar") else sefi[orbit]
            for code in (SIMPLE, ADVANCED):
                for h in scrub_hours:
                    for scen, f, M, burst in scenarios(mem):
                        rows.append(ecc_row(mem, orbit, r[orbit], code, h, scen, f, M, burst, s))
    return pd.DataFrame(rows)


def check_against_nfm_poisson(rates):
    R = rates["3D DRAM k = 14 (4 fF)"]["GEO"]
    out = []
    for code in (SIMPLE, ADVANCED):
        t = T_OF[code.name]
        for h in SCRUB_HOURS:
            E = R * LA * code.n * h / 24
            ours = LA * word_error_pmf(E, 0.0, 1, False)[t + 1:].sum()
            ref = sum(A.nfm_poisson(k, E, LA, code.n) for k in range(t + 1, t + 12))
            out.append({"code": code.name, "scrub (h)": h, "E": E, "this model": ours,
                        "analytic.nfm_poisson (paper 1)": ref, "ratio": ours / ref})
    return pd.DataFrame(out)


HEADLINE = "vertical burst M = 4, words across layers (worst case)"
SHOW = [(HEADLINE, "Headline: 4-bit vertical bursts, word spread across layers (3D)", "#00b894"),
        ("independent upsets", "Independent upsets (planar baseline)", "#257de0"),
        ("angle MBU, f = 0.1", "Angle MBU, 10% of events 2-bit in one word", "#f47230")]


def plot(df, path, scrub_h):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mems = list(MEMORIES)
    ticks = ["Planar\nDDR4", "3D\nk = 0.6", "3D\nk = 1", "3D\nk = 1.8", "3D\nk = 14"]
    d = df[df["scrub interval (h)"] == scrub_h]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    x = np.arange(len(mems))
    for row, orbit in enumerate(("LEO", "GEO")):
        o = d[d.orbit == orbit]
        ax = axes[row, 0]
        wd = 0.38
        allc = []
        for j, (scen, lab, c) in enumerate(SHOW[:2]):
            v = []
            for m in mems:
                sc = scen if not m.startswith("Planar") else "independent upsets"
                q = o[(o.memory == m) & (o.ECC == "simple") & (o["error scenario"] == sc)]
                v.append(float(q["ECC success: corrected words/day"].iloc[0]))
            if j == 0:
                v[0] = np.nan                      # planar has no vertical bursts
            bars = ax.bar(x + (j - 0.5) * wd, v, wd * 0.92, color=c)
            for b_, vv in zip(bars, v):
                if vv == vv:
                    ax.text(b_.get_x() + b_.get_width() / 2, vv, f"{vv:.2g}", ha="center", va="bottom", fontsize=7.5)
            allc += [vv for vv in v if vv == vv]
        ax.set_ylim(0, max(allc) * 1.18)
        ax.set_title(f"{orbit}: ECC success, SEC-DED (corrected words/day)", fontsize=10)
        ax.set_xticks(x, ticks, fontsize=8)
        for col, ecc in ((1, "simple"), (2, "advanced")):
            ax = axes[row, col]
            wd = 0.26
            allv = []
            for j, (scen, lab, c) in enumerate(SHOW):
                vals = []
                for m in mems:
                    q = o[(o.memory == m) & (o.ECC == ecc) & (o["error scenario"] == scen)]
                    vals.append(float(q["uncorrectable words/day"].iloc[0]) if len(q) else np.nan)
                xs = x + ([0, -1, 1][j]) * wd
                ax.bar(xs, vals, wd * 0.92, color=c, label=lab)
                allv += [vv for vv in vals if vv == vv and vv > 0]
            sefi = [float(o[(o.memory == m) & (o.ECC == ecc)]["SEFI/day for the module (3D NAND proxy)"].iloc[0])
                    for m in mems]
            ax.scatter(x, sefi, marker="_", s=900, color="#222222", linewidths=2, zorder=4,
                       label="SEFI/day, 3D only (NAND proxy, not ECC-correctable)")
            allv += [vv for vv in sefi if vv == vv]
            ax.set_yscale("log")
            ax.set_ylim(min(allv) / 30, max(allv) * 30)
            name = "(1) Simple ECC, (72,64) SEC-DED" if ecc == "simple" else "(2) Advanced ECC, (79,64) DEC-TED"
            ax.set_title(f"{orbit}: uncorrectable words/day, {name}", fontsize=9.5)
            ax.set_xticks(x, ticks, fontsize=8)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
            ax.set_axisbelow(True)
            if row == 0 and col == 1:
                h, l = ax.get_legend_handles_labels()
                fig.legend(h, l, loc="upper center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.955))
    for ax in axes.flat:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    lab = f"{scrub_h:g} h" if scrub_h >= 2 else f"{int(round(scrub_h * 60))} min"
    fig.suptitle(f"ECC success, planar DDR4 vs 3D DRAM: 32 GB in 64-bit words, scrub every {lab}, no interleaving",
                 fontsize=11)
    fig.text(0.5, 0.004, "Planar rate: orbit_upset_rates.xlsx (Micron DDR4, Petersen R = C x FOM). 3D DRAM: R_3D = k x R_planar "
             "(dram3d_orbit_upset_rates.xlsx).\nHeadline for 3D: every upset arrives as a 4-bit vertical burst and a word's bits are "
             "spread across layers, so each burst lands in one word (green). Planar has no vertical-burst or SEFI entry.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


NOTES = {
    "Rates": "Upset rates (upsets/bit/day) and SEFI/die/day used, copied as values from dram3d_orbit_upset_rates.xlsx "
             "(planar row checked against orbit_upset_rates.xlsx).",
    "ECC_success": "Full table: every memory x orbit x code x scrub interval x error scenario. 32 GB data, 64-bit words, "
                   "no interleaving. Per-bit rate is the same in every scenario; only how the upsets group into words changes.",
    f"Summary_{TAG}": f"{LBL} scrub: corrected and uncorrectable words/day per memory, orbit, code and error scenario.",
    "SEFI": "SEFI/day for the 32 GB module (18 dies of 16 Gbit with ECC bits), 3D DRAM only, from the 3D NAND per-die "
            "SEFI rate. A SEFI is a functional interrupt (reset / power cycle), outside what SEC-DED or DEC-TED can fix.",
    "Headline_3D": "Headline per Ed (Dec 11): 3D DRAM words spread across layers, so a vertical burst of M bits lands in one "
                   f"word. {LBL} scrub. Planar row = independent upsets. M = 4 is the headline; M = 32 and 64 shown too.",
    "Check_f0": "Check: the independent-upset case reproduces paper 1's Poisson word-occupancy result (analytic.nfm_poisson).",
}


def main():
    rates, sefi = load_inputs()
    df = build(rates, sefi)
    chk = check_against_nfm_poisson(rates)
    print(chk.to_string())
    tag = f"_scrub{TAG}_nointerleave"
    out = os.path.join(RES, f"dram3d_ecc_success{tag}.xlsx")
    s = df[df["scrub interval (h)"] == SCRUB_H]
    summ = s.pivot_table(index=["orbit", "error scenario"], columns=["memory", "ECC"],
                         values="uncorrectable words/day", sort=False)
    summ.columns = [f"{m} | {e} | uncorrectable/day" for m, e in summ.columns]
    corr = s[s["error scenario"] == "independent upsets"].pivot_table(
        index="orbit", columns=["memory", "ECC"], values="ECC success: corrected words/day", sort=False)
    corr.columns = [f"{m} | {e} | corrected/day" for m, e in corr.columns]
    summ = summ.reset_index().merge(corr.reset_index(), on="orbit", how="left")
    rates_df = pd.DataFrame([{"memory": k, "k": v["k"], "R LEO (upsets/bit/day)": v["LEO"],
                              "R GEO (upsets/bit/day)": v["GEO"]} for k, v in rates.items()])
    sefi_df = (df[(df.type == "3D") & (df["scrub interval (h)"] == SCRUB_H) & (df.ECC == "simple")
                  & (df["error scenario"] == "independent upsets")]
               [["memory", "orbit", "dies (16 Gbit, data + check)", "SEFI/day for the module (3D NAND proxy)"]])
    sefi_df = sefi_df.assign(**{"SEFI/die/day": sefi_df["orbit"].map(sefi),
                                "mean days between SEFIs (module)": 1 / sefi_df["SEFI/day for the module (3D NAND proxy)"]})
    hl = s[((s.type == "3D") & s["error scenario"].str.contains("across layers"))
           | ((s.type == "planar") & (s["error scenario"] == "independent upsets"))]
    hl = hl[["memory", "orbit", "ECC", "code", "error scenario", "burst multiplicity M", "upsets/bit/day R",
             "ECC success: corrected words/day", "uncorrectable words/day", "mean days between uncorrectable words",
             "SEFI/day for the module (3D NAND proxy)"]].sort_values(["orbit", "ECC", "burst multiplicity M", "memory"])
    write_workbook(out, {"Headline_3D": hl, "Rates": rates_df, "ECC_success": df, f"Summary_{TAG}": summ, "SEFI": sefi_df,
    "Check_f0": chk}, NOTES,
                   title=f"ECC success, planar DDR4 vs 3D DRAM (LEO, GEO), scrub interval {LBL}, 64-bit words, no interleaving, 3D words spread across layers")
    plot(df, os.path.join(RES, f"dram3d_ecc_success{tag}.png"), scrub_h=SCRUB_H)
    print("wrote", out)
    pd.set_option("display.width", 250)
    print(s[s.memory.isin(["Planar DDR4 (Micron)", "3D DRAM k = 1 (default)", "3D DRAM k = 14 (4 fF)"])]
          [["memory", "orbit", "ECC", "error scenario", "ECC success: corrected words/day", "uncorrectable words/day",
            "SEFI/day for the module (3D NAND proxy)"]].to_string())


if __name__ == "__main__":
    main()
