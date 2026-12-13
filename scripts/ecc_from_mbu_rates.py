#!/usr/bin/env python3
"""ECC success driven by the orbital MBU rates (accumulated_mbu_rates_scrub60min_nointerleave.xlsx).

Inputs per memory and orbit, read from the MBU workbook (All sheet, 60 min scrub row):
  R            upsets/bit/day (particle events)
  MBU_direct   direct MBU events/bit/day: 10% 2-bit case = 0.1 R; 3D headline = R/4 bursts of 4 bits
The accumulated MBUs in that workbook are NOT fed back in: they are what the Poisson word model
produces from the single-bit events, so adding them as input would count them twice.
Per word per scrub interval T (no interleaving, 64-bit data words, codeword n bits):
  singles ~ Poisson(SBU_rate * n * T), MBU events ~ Poisson(MBU_direct * n * T), each MBU puts m bits
  (m = 2 for the 10% case, m = 4 for the 3D burst case) in the word; accumulation comes out of the sum.
  SBU_rate = R - MBU_direct (10% case: events conserved) or 0 (3D burst case: all upsets come as bursts).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dram3d_ecc_success import ADVANCED, LA, MEMORIES, RES, SIMPLE, T_OF   # noqa: E402
from eccmc.report import write_workbook                                    # noqa: E402

SCRUB_H = float(os.environ.get("SCRUB_H", "1"))   # headline scrub interval in hours (env SCRUB_H, default 1 = 60 min)
LBL = "60 min" if SCRUB_H == 1 else f"{SCRUB_H:g} h"
TAG = "60min" if SCRUB_H == 1 else f"{SCRUB_H:g}h"
MBU_XLSX = os.path.join(RES, f"accumulated_mbu_rates_scrub{TAG}_nointerleave.xlsx")
CASES = {  # case in MBU workbook: (label, bits per MBU, singles remain?)
    "accumulation only (independent upsets)": ("No direct MBU (accumulation only)", None, True),
    "accumulation + 10% direct 2-bit MBU events": ("Direct MBU: 10% of events 2-bit", 2, True),
    "3D headline: 4-bit vertical bursts, word across layers": ("Direct MBU: 3D 4-bit bursts, word across layers", 4, False),
}


def load():
    df = pd.read_excel(MBU_XLSX, sheet_name="All", header=2)
    return df[df["scrub interval (h)"] == SCRUB_H]


def pmf_word(sbu_lam, mbu_lam, m, xmax=80):
    x = np.arange(xmax + 1)
    ps = poisson.pmf(x, sbu_lam) if sbu_lam > 0 else (x == 0).astype(float)
    out = np.zeros(xmax + 1)
    if m is None or mbu_lam == 0:
        return ps
    for d, p in enumerate(poisson.pmf(np.arange(xmax // m + 1), mbu_lam)):
        out[m * d:] += p * ps[:xmax + 1 - m * d]
    return out


def main():
    src = load()
    rows = []
    for _, r in src.iterrows():
        label, m, singles = CASES[r["case"]]
        R = r["upsets/bit/day R"]
        if m is None:
            mbu_direct = 0.0
        elif m == 2:
            mbu_direct = 0.1 * R
        else:
            mbu_direct = R / m
        sbu = R - mbu_direct if singles else 0.0
        days = SCRUB_H / 24
        for code in (SIMPLE, ADVANCED):
            t, n = T_OF[code.name], code.n
            pmf = pmf_word(sbu * n * days, mbu_direct * n * days, m)
            corr, unc = LA * pmf[1:t + 1].sum(), LA * pmf[t + 1:].sum()
            rows.append({"memory": r["memory"], "orbit": r["orbit"], "MBU input": label,
                         "ECC": "simple" if code is SIMPLE else "advanced", "code": code.name,
                         "scrub interval (h)": SCRUB_H, "upsets/bit/day R": R,
                         "SBU events/bit/day (input)": sbu, "direct MBU events/bit/day (input)": mbu_direct,
                         "bits per MBU": m if m else 0,
                         "MBU/bit/hr (input)": mbu_direct / 24,
                         "ECC success: corrected words/day": corr / days,
                         "uncorrectable words/day": unc / days,
                         "mean days between uncorrectable words": days / unc if unc > 0 else np.inf})
    df = pd.DataFrame(rows)
    # cross-check vs dram3d_ecc_success (same physics, other input route)
    ref = pd.read_excel(os.path.join(RES, f"dram3d_ecc_success_scrub{TAG}_nointerleave.xlsx"), sheet_name="ECC_success", header=2)
    ref = ref[ref["scrub interval (h)"] == SCRUB_H]
    mapref = {"No direct MBU (accumulation only)": "independent upsets",
              "Direct MBU: 10% of events 2-bit": "angle MBU, f = 0.1",
              "Direct MBU: 3D 4-bit bursts, word across layers": "vertical burst M = 4, words across layers (worst case)"}
    m_ = df.merge(ref[["memory", "orbit", "ECC", "error scenario", "uncorrectable words/day"]].rename(
        columns={"uncorrectable words/day": "previous run"}),
        left_on=["memory", "orbit", "ECC", df["MBU input"].map(mapref)],
        right_on=["memory", "orbit", "ECC", "error scenario"], how="left")
    chk = m_[["memory", "orbit", "ECC", "MBU input", "uncorrectable words/day", "previous run"]].copy()
    chk["ratio"] = chk["uncorrectable words/day"] / chk["previous run"]
    print("ratio range vs previous run:", chk["ratio"].min(), chk["ratio"].max())
    summ = df.pivot_table(index=["orbit", "MBU input"], columns=["memory", "ECC"], values="uncorrectable words/day", sort=False)
    summ.columns = [f"{a} | {b} | uncorrectable/day" for a, b in summ.columns]
    corr = df.pivot_table(index=["orbit", "MBU input"], columns=["memory", "ECC"],
                          values="ECC success: corrected words/day", sort=False)
    corr.columns = [f"{a} | {b} | corrected/day" for a, b in corr.columns]
    summ = summ.join(corr).reset_index()
    out = os.path.join(RES, f"ecc_success_from_mbu_rates_scrub{TAG}_nointerleave.xlsx")
    acc_geo = float(src[(src.memory == "Planar DDR4 (Micron)") & (src.orbit == "GEO") & (src.case == "accumulation only (independent upsets)")]["MBU/bit/day"].iloc[0])
    notes = {
        "Summary": f"{LBL} scrub, 64-bit data words, no interleaving. Uncorrectable and corrected words/day for 32 GB, per "
                   "MBU input case. Planar has no 3D-burst case.",
        "ECC_success": "Full table with the SBU and direct-MBU input rates (events/bit/day and MBU/bit/hr).",
        "Check": "Same numbers via the earlier route (dram3d_ecc_success): ratio 1 means the MBU-rate input reproduces it.",
        "Why_not_accumulated": "Accumulated MBUs are an output of the Poisson word model. Feeding them in as input would count "
                               f"them twice; at {LBL} they are ~{acc_geo:.0e} MBU/bit/day, so they would not change the totals anyway.",
    }
    why = pd.DataFrame({"point": [
        f"Accumulated MBU/bit/day (planar GEO, {LBL}) = {acc_geo:.1e}, from two independent hits in one word",
        "Direct MBU/bit/day (planar GEO, 10% 2-bit events) = 8.3e-14",
        "The ECC model already produces the accumulated MBUs from the SBU input; only direct MBUs are new inputs"]})
    write_workbook(out, {"Summary": summ, "ECC_success": df, "Check": chk, "Why_not_accumulated": why}, notes,
                   title=f"ECC success from orbital MBU rates, planar DDR4 vs 3D DRAM (LEO, GEO), scrub interval {LBL}, "
                         "64-bit words, no interleaving")
    plot(df, os.path.join(RES, f"ecc_success_from_mbu_rates_scrub{TAG}_nointerleave.png"))
    for orbit in ("LEO", "GEO"):
        plot_orbit(df, orbit, os.path.join(RES, f"ecc_success_from_mbu_rates_{orbit}_scrub{TAG}_nointerleave.png"))
    add_chart_data(df, out)
    print("wrote", out)
    pd.set_option("display.width", 250)
    print(df[df.memory.isin(["Planar DDR4 (Micron)", "3D DRAM k = 1 (default)"])][
        ["memory", "orbit", "MBU input", "ECC", "direct MBU events/bit/day (input)",
         "ECC success: corrected words/day", "uncorrectable words/day"]].to_string())


SHORT = {"Planar DDR4 (Micron)": "Planar DDR4", "3D DRAM k = 0.6": "3D DRAM k=0.6", "3D DRAM k = 1 (default)": "3D DRAM k=1",
         "3D DRAM k = 1.8": "3D DRAM k=1.8", "3D DRAM k = 14 (4 fF)": "3D DRAM k=14"}
CASE_ORDER = ["No direct MBU (accumulation only)", "Direct MBU: 10% of events 2-bit",
              "Direct MBU: 3D 4-bit bursts, word across layers"]
METRICS = [("simple", "ECC success: corrected words/day", "ECC success (corrected words/day), (72,64) SEC-DED"),
           ("advanced", "ECC success: corrected words/day", "ECC success (corrected words/day), (79,64) DEC-TED"),
           ("simple", "uncorrectable words/day", "Uncorrectable words/day, (72,64) SEC-DED"),
           ("advanced", "uncorrectable words/day", "Uncorrectable words/day, (79,64) DEC-TED")]


def chart_block(df, orbit, ecc, ycol):
    o = df[(df.orbit == orbit) & (df.ECC == ecc)]
    t = o.pivot_table(index="memory", columns="MBU input", values=ycol, sort=False)
    return t.reindex(index=list(MEMORIES), columns=CASE_ORDER).rename(index=SHORT)


def add_chart_data(df, path):
    """Chart_data sheet: one small table per chart (rows = memory = x axis, columns = series)."""
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill
    wb = load_workbook(path)
    ws = wb.create_sheet("Chart_data", 0)
    ws["A1"] = "Chart data for manual graphs: one table per chart. Rows = x axis (memory), columns = series (MBU input). " \
               f"32 GB, 64-bit words, {LBL} scrub, no interleaving. Blank = not applicable (planar has no 3D bursts)."
    ws["A1"].font = Font(bold=True)
    ws["A2"] = "Uncorrectable charts: use a log y axis. Corrected charts: linear."
    r = 4
    n = 0
    for orbit in ("LEO", "GEO"):
        for ecc, ycol, title in METRICS:
            n += 1
            t = chart_block(df, orbit, ecc, ycol)
            ws.cell(r, 1, f"Chart {n}: {orbit}, {title}").font = Font(bold=True, color="FFFFFF")
            for c in range(1, 5):
                ws.cell(r, c).fill = PatternFill("solid", fgColor="2370CD")
            r += 1
            ws.cell(r, 1, "memory").font = Font(bold=True)
            for j, c in enumerate(CASE_ORDER):
                ws.cell(r, 2 + j, c).font = Font(bold=True)
            r += 1
            for mem, vals in t.iterrows():
                ws.cell(r, 1, mem)
                for j, v in enumerate(vals):
                    if v == v:
                        ws.cell(r, 2 + j, float(v)).number_format = "0.000E+00"
                r += 1
            r += 1
    ws.column_dimensions["A"].width = 22
    for col in "BCD":
        ws.column_dimensions[col].width = 34
    wb.save(path)


def plot_orbit(df, orbit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = ["#257de0", "#f47230", "#00b894"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    x = np.arange(len(MEMORIES))
    wd = 0.27
    for ax, (ecc, ycol, title) in zip(axes.flat, METRICS):
        t = chart_block(df, orbit, ecc, ycol)
        logy = ycol.startswith("uncorrectable")
        allv = []
        for j, case in enumerate(CASE_ORDER):
            v = t[case].values
            bars = ax.bar(x + (j - 1) * wd, v, wd * 0.92, color=colors[j], label=case)
            allv += [vv for vv in v if vv == vv and vv > 0]
            for b_, vv in zip(bars, v):
                if vv == vv:
                    ax.text(b_.get_x() + b_.get_width() / 2, vv * (1.15 if logy else 1) if vv > 0 else 0,
                            f"{vv:.1g}" if logy else f"{vv:.2g}", ha="center", va="bottom", fontsize=6.5, rotation=90 if logy else 0)
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(min(allv) / 30, max(allv) * 3e3)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
            ax.set_axisbelow(True)
        else:
            ax.set_ylim(0, max(allv) * 1.2)
        ax.set_title(f"{orbit}: {title}", fontsize=10)
        ax.set_xticks(x, [m.replace("3D DRAM ", "3D DRAM\n") for m in t.index], fontsize=8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"{orbit}: ECC success vs planar and 3D DRAM from orbital MBU rates "
                 f"(32 GB, 64-bit words, {LBL} scrub, no interleaving)", fontsize=11)
    fig.text(0.5, 0.006, "Planar has no 3D-burst case. 3D 4-bit bursts with the word spread across layers: no word is "
             "correctable (corrected = 0). Data: Chart_data sheet.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mems = list(MEMORIES)
    ticks = ["Planar\nDDR4", "3D\nk = 0.6", "3D\nk = 1", "3D\nk = 1.8", "3D\nk = 14"]
    cases = [("No direct MBU (accumulation only)", "#257de0"), ("Direct MBU: 10% of events 2-bit", "#f47230"),
             ("Direct MBU: 3D 4-bit bursts, word across layers", "#00b894")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    x = np.arange(len(mems))
    wd = 0.27
    for row, orbit in enumerate(("LEO", "GEO")):
        o = df[df.orbit == orbit]
        panels = [("simple", "ECC success: corrected words/day", "ECC success, SEC-DED (corrected words/day)", False),
                  ("simple", "uncorrectable words/day", "uncorrectable words/day, (72,64) SEC-DED", True),
                  ("advanced", "uncorrectable words/day", "uncorrectable words/day, (79,64) DEC-TED", True)]
        for col, (ecc, ycol, title, logy) in enumerate(panels):
            ax = axes[row, col]
            allv = []
            for j, (case, c) in enumerate(cases):
                v = []
                for mm in mems:
                    q = o[(o.memory == mm) & (o.ECC == ecc) & (o["MBU input"] == case)]
                    v.append(float(q[ycol].iloc[0]) if len(q) else np.nan)
                bars = ax.bar(x + (j - 1) * wd, v, wd * 0.92, color=c, label=case)
                allv += [vv for vv in v if vv == vv and vv > 0]
                if not logy:
                    for b_, vv in zip(bars, v):
                        if vv == vv:
                            ax.text(b_.get_x() + b_.get_width() / 2, vv, f"{vv:.2g}", ha="center", va="bottom", fontsize=7)
            if logy:
                ax.set_yscale("log")
                ax.set_ylim(min(allv) / 30, max(allv) * 30)
                ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
                ax.set_axisbelow(True)
            else:
                ax.set_ylim(0, max(allv) * 1.18)
            ax.set_title(f"{orbit}: {title}", fontsize=9.5)
            ax.set_xticks(x, ticks, fontsize=8)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if row == 0 and col == 1:
                h, l = ax.get_legend_handles_labels()
                fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"ECC success from orbital MBU rates: 32 GB in 64-bit words, scrub every {LBL}, no interleaving", fontsize=11)
    fig.text(0.5, 0.006, f"Inputs: accumulated_mbu_rates_scrub{TAG}_nointerleave.xlsx. Direct MBU rate = 0.1 R (2-bit) or R/4 (3D 4-bit "
             "bursts). Accumulated MBUs come out of the word model and are not fed back in.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
