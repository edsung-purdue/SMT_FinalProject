#!/usr/bin/env python3
"""v2: upset rates and ECC success, planar DDR4 vs 3D DRAM, LEO and GEO, with the Dec 11 paper review added.

New inputs vs v1 (v1 is preserved on branch v1-snapshot-2026-12-11):
  * Dirkes et al., "Error Rate Estimation of DDR4-SDRAM Buffers in Space Mass Memories", Table I
    (750 km, 92 deg LEO): SEU, SEFI and weak-cell rates for two DDR4 devices, split into GCR quiet,
    GCR flare and trapped protons. Nominal LEO = protons + GCR quiet; flare is a worst-case row.
    No GEO numbers in the paper.
  * SEAKR "Trends in radiation susceptibility of commercial DRAMs": on-orbit MBU share 1% to 7%
    -> direct MBU fraction f = 0.01, 0.04, 0.07 (v1 used 0.01 / 0.06 / 0.10).
  * Dirkes SEFI per device -> planar SEFI/day for the module (v1 had SEFI only for 3D, NAND proxy).
  * Lee et al., TID degradation of DDR4: reference table (threshold 337 Gy = 33.7 krad, etc.). Not
    turned into an error rate: no orbit dose in the project.
Unchanged: Micron DDR4 Petersen rates (orbit_upset_rates.xlsx), 3D DRAM R_3D = k x R_planar
(k = 0.6, 1, 1.8, 14), 3D 4-bit vertical bursts with the word spread across layers (Ed's choice),
32 GB of data in 64-bit words, (72,64) SEC-DED and (79,64) DEC-TED, no interleaving, 60 min scrub.
Weak cells are NOT in the ECC numbers (Dirkes Device A's 3.6e-4/bit/day GCR-quiet value is
implausibly high; see Weak_cells sheet).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import poisson

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from dram3d_ecc_success import ADVANCED, LA, SIMPLE, T_OF, load_inputs   # noqa: E402  (v1 helpers, unchanged)
from eccmc.report import write_workbook                                  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "results", "v2")
SCRUB_H = float(os.environ.get("SCRUB_H", "1"))   # headline scrub interval in hours (env SCRUB_H, default 1 = 60 min)
LBL = "60 min" if SCRUB_H == 1 else f"{SCRUB_H:g} h"
TAG = "60min" if SCRUB_H == 1 else f"{SCRUB_H:g}h"
SCRUB_SWEEP = [1, 24, 24 * 7, 24 * 30]
K3D = [0.6, 1.0, 1.8, 14.0]
K_EXACT = {0.6: 0.596491228070175, 1.0: 1.0, 1.8: 1.77358490566038, 14.0: 14.0625}   # dram3d workbook values
F_SEAKR = [0.01, 0.04, 0.07]
M_BURST = 4
BITS_PER_DIE = 16 * 2 ** 30

# Dirkes Table I (per bit per day / per device per day)
DIRKES = {
    "A": {"SEU": {"GCR quiet": 4.89e-17, "GCR flare": 5.12e-15, "Protons": 4.69e-14},
          "SEFI": {"GCR quiet": 1.36e-4, "GCR flare": 2.12e-2, "Protons": 5.98e-1},
          "WK": {"GCR quiet": 3.62e-4, "GCR flare": 3.27e-2, "Protons": 1.99e-5}},
    "B": {"SEU": {"GCR quiet": 2.43e-16, "GCR flare": 2.53e-14, "Protons": 1.99e-12},
          "SEFI": {"GCR quiet": 1.08e-4, "GCR flare": 1.07e-2, "Protons": 1.42e-3},
          "WK": {"GCR quiet": 3.57e-24, "GCR flare": 1.10e-22, "Protons": 1.88e-17}},
}
# Dirkes Tables II / III, proton column, for the validation check
DIRKES_VAL = {"A": {"SEU-SEU (SEC, RS[6,4])": 1.47e-26, "SEU-SEU-SEU (DEC, RS[8,4])": 2.14e-40}}


def planar_sources():
    rates, sefi3d = load_inputs()
    mic = rates["Planar DDR4 (Micron)"]
    src = {
        "Micron DDR4 (Petersen)": {"LEO": mic["LEO"], "GEO": mic["GEO"], "SEFI LEO": np.nan, "SEFI GEO": np.nan,
                                   "basis": "orbit_upset_rates.xlsx, R = C x FOM (teammate)"},
    }
    for d in ("A", "B"):
        t = DIRKES[d]
        src[f"Dirkes DDR4 Device {d}"] = {
            "LEO": t["SEU"]["Protons"] + t["SEU"]["GCR quiet"], "GEO": np.nan,
            "SEFI LEO": t["SEFI"]["Protons"] + t["SEFI"]["GCR quiet"], "SEFI GEO": np.nan,
            "LEO flare": t["SEU"]["Protons"] + t["SEU"]["GCR flare"],
            "basis": "Dirkes Table I, 750 km / 92 deg LEO, protons + GCR quiet"}
    return src, sefi3d


def rates_table(src):
    rows = []
    for name, s in src.items():
        rows.append({"memory": f"Planar: {name}", "type": "planar", "source": name, "k": 1.0,
                     "R LEO (upsets/bit/day)": s["LEO"], "R GEO (upsets/bit/day)": s["GEO"],
                     "R LEO, solar flare (upsets/bit/day)": s.get("LEO flare", np.nan), "basis": s["basis"]})
        for k in K3D:
            kk = K_EXACT[k]
            rows.append({"memory": f"3D DRAM k = {k:g} from {name}", "type": "3D", "source": name, "k": kk,
                         "R LEO (upsets/bit/day)": kk * s["LEO"], "R GEO (upsets/bit/day)": kk * s["GEO"],
                         "R LEO, solar flare (upsets/bit/day)": kk * s.get("LEO flare", np.nan),
                         "basis": f"R_3D = k x R_planar ({name})"})
    df = pd.DataFrame(rows)
    df["R LEO (upsets/bit/hr)"] = df["R LEO (upsets/bit/day)"] / 24
    df["R GEO (upsets/bit/hr)"] = df["R GEO (upsets/bit/day)"] / 24
    return df


def pmf_word(sbu_lam, mbu_lam, m, xmax=80):
    x = np.arange(xmax + 1)
    ps = poisson.pmf(x, sbu_lam) if sbu_lam > 0 else (x == 0).astype(float)
    if not m or mbu_lam == 0:
        return ps
    out = np.zeros(xmax + 1)
    for d, p in enumerate(poisson.pmf(np.arange(xmax // m + 1), mbu_lam)):
        out[m * d:] += p * ps[:xmax + 1 - m * d]
    return out


def cases(is3d):
    out = [("Independent upsets", 0.0, None)] + [(f"Direct MBU {int(f*100)}% (SEAKR)", f, 2) for f in F_SEAKR]
    if is3d:
        out.append(("3D 4-bit bursts, word across layers", None, M_BURST))
    return out


def ecc_table(rates, src, sefi3d, scrub_hours):
    rows = []
    for _, r in rates.iterrows():
        for orbit in ("LEO", "GEO"):
            R = r[f"R {orbit} (upsets/bit/day)"]
            if not R == R:
                continue
            is3d = r["type"] == "3D"
            for code in (SIMPLE, ADVANCED):
                t, n = T_OF[code.name], code.n
                dies = LA * n / BITS_PER_DIE
                if is3d:
                    sefi_day, sefi_src = sefi3d[orbit] * dies, "3D NAND per-die proxy"
                else:
                    s = src[r["source"]][f"SEFI {orbit}"]
                    sefi_day, sefi_src = (s * dies, "Dirkes Table I per device") if s == s else (np.nan, "not available")
                for h in scrub_hours:
                    days = h / 24
                    for case, f, m in cases(is3d):
                        if f is None:                       # bursts: all upsets come as M-bit bursts
                            sbu, mbu = 0.0, R / m
                        else:                               # events conserved, share f are 2-bit
                            sbu, mbu = (1 - f) * R, f * R
                        pmf = pmf_word(sbu * n * days, mbu * n * days, m)
                        corr, unc = LA * pmf[1:t + 1].sum(), LA * pmf[t + 1:].sum()
                        rows.append({"memory": r["memory"], "type": r["type"], "source": r["source"], "k": r["k"],
                                     "orbit": orbit, "ECC": "simple" if code is SIMPLE else "advanced",
                                     "code": code.name, "scrub interval (h)": h, "case": case,
                                     "upsets/bit/day R": R, "SBU events/bit/day": sbu, "direct MBU events/bit/day": mbu,
                                     "MBU/bit/hr": mbu / 24,
                                     "ECC success: corrected words/day": corr / days,
                                     "uncorrectable words/day": unc / days,
                                     "mean days between uncorrectable words": days / unc if unc > 0 else np.inf,
                                     "SEFI/day for the module": sefi_day, "SEFI source": sefi_src})
    return pd.DataFrame(rows)


def dirkes_validation():
    """Our per-word Poisson model on Dirkes' RS symbols (m = 8 bits), proton SEU of Device A, T_Stor = 1 day."""
    lam = DIRKES["A"]["SEU"]["Protons"] * 8          # symbol error rate / day
    mt = 5 / 60 / 24                                 # MT_Scrub = 5 min = half the scrub period
    T = 2 * mt
    out = []
    for name, n, k in (("SEU-SEU (SEC, RS[6,4])", 6, 2), ("SEU-SEU-SEU (DEC, RS[8,4])", 8, 3)):
        p_sym = -np.expm1(-lam * T)
        from scipy.stats import binom
        per_interval = binom.sf(k - 1, n, p_sym)
        ours = per_interval * (1.0 / T)              # intervals in T_Stor = 1 day
        out.append({"term": name, "Dirkes Table II/III (Device A, protons)": DIRKES_VAL["A"][name],
                    "this model (Poisson per scrub interval)": ours,
                    "ratio": ours / DIRKES_VAL["A"][name],
                    "note": "Dirkes uses exponential scrub (mean MT_Scrub); a fixed 10 min scrub gives the same "
                            "2-error term and 2/3 of the 3-error term"})
    return pd.DataFrame(out)


def weak_cells():
    rows = []
    for d in ("A", "B"):
        for src_, v in DIRKES[d]["WK"].items():
            rows.append({"device": f"Dirkes Device {d}", "origin": src_, "weak-cell rate (per bit per day)": v,
                         "same-origin SEU rate (per bit per day)": DIRKES[d]["SEU"][src_],
                         "weak cell / SEU": v / DIRKES[d]["SEU"][src_],
                         "weak-cell errors/day in 32 GB (x 2^38 x 72/64 bits)": v * 2 ** 38 * 72 / 64})
    return pd.DataFrame(rows)


def lee_tid():
    return pd.DataFrame([
        ("Dose where errors start", "337 Gy (33.7 krad)", "55 Gy/h, operated, room temperature"),
        ("Exponential growth in error density from", "~600 Gy (60 krad)", ""),
        ("Low vs high dose rate", "~30x more errors at 25 Gy/h than 200 Gy/h", "2e-5 vs 6.8e-7 error density at 800 Gy"),
        ("Temperature during irradiation", "~5000x: 1.8e-4 at 353 K vs 3.4e-8 at 243 K", "25 Gy/h, 800 Gy"),
        ("Room-temperature re-test after irradiation", "1.3e-6 (243 K), 4.2e-5 (300 K), 2.4e-5 (353 K)", ""),
        ("Annealing", "55% to 84% of failed bits recover after 168 h", ""),
        ("Spatial pattern", "Errors uniform across banks", "-> independent bit errors, no MBU clustering"),
        ("How used here", "Not converted to an error rate", "Needs the mission dose (krad/yr behind shielding), "
                                                            "which no project file gives"),
    ], columns=["Lee et al. (TID, DDR4)", "value", "note"])


SHORT = lambda m: (m.replace("Planar: ", "Planar ").replace(" from Micron DDR4 (Petersen)", "")
                   .replace(" from Dirkes DDR4 Device A", "").replace(" from Dirkes DDR4 Device B", "")
                   .replace("Micron DDR4 (Petersen)", "DDR4").replace("Dirkes DDR4 Device ", "DDR4 Dev "))
CASE_COLORS = {"Independent upsets": "#257de0", "Direct MBU 1% (SEAKR)": "#84b9f3",
               "Direct MBU 4% (SEAKR)": "#f2a600", "Direct MBU 7% (SEAKR)": "#f47230",
               "3D 4-bit bursts, word across layers": "#00b894"}
SRC_COLORS = {"Micron DDR4 (Petersen)": "#257de0", "Dirkes DDR4 Device A": "#f47230", "Dirkes DDR4 Device B": "#00b894"}
METRICS = [("simple", "ECC success: corrected words/day", "ECC success (corrected words/day), (72,64) SEC-DED", False),
           ("advanced", "ECC success: corrected words/day", "ECC success (corrected words/day), (79,64) DEC-TED", False),
           ("simple", "uncorrectable words/day", "Uncorrectable words/day, (72,64) SEC-DED", True),
           ("advanced", "uncorrectable words/day", "Uncorrectable words/day, (79,64) DEC-TED", True)]


def mem_order(source):
    return [f"Planar: {source}"] + [f"3D DRAM k = {k:g} from {source}" for k in K3D]


def plot_rates(rates, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Planar", "3D k = 0.6", "3D k = 1", "3D k = 1.8", "3D k = 14"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    x = np.arange(len(labels))
    wd = 0.27
    for ax, orbit in zip(axes, ("LEO", "GEO")):
        allv = []
        for j, (s, c) in enumerate(SRC_COLORS.items()):
            sub = rates[rates.source == s].set_index("memory").reindex(mem_order(s))
            v = sub[f"R {orbit} (upsets/bit/day)"].values
            bars = ax.bar(x + (j - 1) * wd, v, wd * 0.92, color=c, label=s)
            for b_, vv in zip(bars, v):
                if vv == vv:
                    ax.text(b_.get_x() + b_.get_width() / 2, vv * 1.15, f"{vv:.1e}", ha="center", va="bottom",
                            fontsize=6.5, rotation=90)
                    allv.append(vv)
        ax.set_yscale("log")
        ax.set_ylim(min(allv) / 5, max(allv) * 60)
        ax.set_xticks(x, labels)
        ax.set_ylabel("upsets/bit/day")
        ax.set_title(f"{orbit}" + ("" if orbit == "LEO" else "  (Dirkes gives LEO only)"), fontsize=10)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("v2 upset rates, planar DDR4 vs 3D DRAM (R_3D = k x R_planar)", fontsize=11)
    fig.text(0.5, 0.01, "Micron: Petersen FOM (teammate). Dirkes: Table I, 750 km / 92 deg LEO, protons + GCR quiet. "
             "Data: Chart_data sheet.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_block(ecc_df, source, orbit, ecc, ycol, is_unc):
    d = ecc_df[(ecc_df.source == source) & (ecc_df.orbit == orbit) & (ecc_df.ECC == ecc)
               & (ecc_df["scrub interval (h)"] == SCRUB_H)]
    t = d.pivot_table(index="memory", columns="case", values=ycol, sort=False)
    cols = [c for c in CASE_COLORS if c in t.columns]
    return t.reindex(index=mem_order(source), columns=cols)


def plot_ecc(ecc_df, source, orbit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
    labels = ["Planar\nDDR4", "3D\nk = 0.6", "3D\nk = 1", "3D\nk = 1.8", "3D\nk = 14"]
    x = np.arange(len(labels))
    for ax, (ecc, ycol, title, logy) in zip(axes.flat, METRICS):
        t = chart_block(ecc_df, source, orbit, ecc, ycol, logy)
        nc = len(t.columns)
        wd = 0.8 / nc
        allv = []
        for j, c in enumerate(t.columns):
            v = t[c].values
            ax.bar(x + (j - (nc - 1) / 2) * wd, v, wd * 0.92, color=CASE_COLORS[c], label=c)
            allv += [vv for vv in v if vv == vv and vv > 0]
        if logy:
            sefi = ecc_df[(ecc_df.source == source) & (ecc_df.orbit == orbit) & (ecc_df.ECC == ecc)
                          & (ecc_df["scrub interval (h)"] == SCRUB_H) & (ecc_df.case == "Independent upsets")]
            sv = sefi.set_index("memory").reindex(mem_order(source))["SEFI/day for the module"].values
            ax.scatter(x, sv, marker="_", s=1100, color="#222222", linewidths=2, zorder=4,
                       label="SEFI/day, module (not ECC-correctable)")
            allv += [vv for vv in sv if vv == vv and vv > 0]
            ax.set_yscale("log")
            ax.set_ylim(min(allv) / 30, max(allv) * 30)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
            ax.set_axisbelow(True)
        else:
            ax.set_ylim(0, max(allv) * 1.15)
        ax.set_title(f"{orbit}: {title}", fontsize=9.5)
        ax.set_xticks(x, labels, fontsize=8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    h, l = axes[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"v2 ECC success, planar vs 3D DRAM, {orbit}, rates from {source} "
                 f"(32 GB, 64-bit words, {LBL} scrub, no interleaving)", fontsize=10.5)
    fig.text(0.5, 0.006, "Direct MBU share 1-7% from SEAKR on-orbit data. 3D 4-bit bursts: word spread across layers, so "
             "no burst is correctable. SEFI: planar from Dirkes Table I, 3D from 3D NAND proxy.", ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_chart_data(path, blocks, title):
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill
    wb = load_workbook(path)
    ws = wb.create_sheet("Chart_data", 0)
    ws["A1"] = title
    ws["A1"].font = Font(bold=True)
    ws["A2"] = "One table per chart: rows = x axis, columns = series. Blank = not applicable. Log y axis for rates and " \
               "uncorrectable words; linear for corrected words."
    r = 4
    for n, (name, t) in enumerate(blocks, 1):
        ws.cell(r, 1, f"Chart {n}: {name}").font = Font(bold=True, color="FFFFFF")
        for c in range(1, len(t.columns) + 2):
            ws.cell(r, c).fill = PatternFill("solid", fgColor="2370CD")
        r += 1
        ws.cell(r, 1, t.index.name or "memory").font = Font(bold=True)
        for j, c in enumerate(t.columns):
            ws.cell(r, 2 + j, str(c)).font = Font(bold=True)
        r += 1
        for idx, vals in t.iterrows():
            ws.cell(r, 1, str(idx))
            for j, v in enumerate(vals):
                if v == v:
                    ws.cell(r, 2 + j, float(v)).number_format = "0.000E+00"
            r += 1
        r += 1
    ws.column_dimensions["A"].width = 30
    for col in "BCDEFG":
        ws.column_dimensions[col].width = 30
    wb.save(path)


def main():
    os.makedirs(OUT, exist_ok=True)
    src, sefi3d = planar_sources()
    rates = rates_table(src)
    ecc = ecc_table(rates, src, sefi3d, SCRUB_SWEEP)
    val = dirkes_validation()
    print(val.to_string())

    if SCRUB_H == 1:      # rates do not depend on the scrub interval: written by the default run only
        write_rates(rates, src, sefi3d)
    write_ecc(ecc, val)


def write_rates(rates, src, sefi3d):
    p1 = os.path.join(OUT, "v2_upset_rates_planar_vs_3d_LEO_GEO.xlsx")
    seu_tab = pd.DataFrame([{"device": f"Dirkes Device {d}", "SEE": see, **DIRKES[d][see]}
                            for d in ("A", "B") for see in ("SEU", "SEFI", "WK")])
    seu_tab["unit"] = seu_tab["SEE"].map({"SEU": "per bit per day", "SEFI": "per device per day", "WK": "per bit per day"})
    sefi_tab = pd.DataFrame([{"memory": "Planar DDR4 Dirkes Device A", "SEFI/device/day LEO": src["Dirkes DDR4 Device A"]["SEFI LEO"],
                              "SEFI/device/day GEO": np.nan, "source": "Dirkes Table I, protons + GCR quiet"},
                             {"memory": "Planar DDR4 Dirkes Device B", "SEFI/device/day LEO": src["Dirkes DDR4 Device B"]["SEFI LEO"],
                              "SEFI/device/day GEO": np.nan, "source": "Dirkes Table I, protons + GCR quiet"},
                             {"memory": "3D DRAM (all k)", "SEFI/device/day LEO": sefi3d["LEO"], "SEFI/device/day GEO": sefi3d["GEO"],
                              "source": "dram3d_orbit_upset_rates.xlsx, 3D NAND per-die proxy"}])
    mbu_tab = rates[["memory", "R LEO (upsets/bit/day)", "R GEO (upsets/bit/day)"]].copy()
    for f in F_SEAKR:
        mbu_tab[f"MBU/bit/day LEO, {int(f*100)}%"] = f * mbu_tab["R LEO (upsets/bit/day)"]
        mbu_tab[f"MBU/bit/day GEO, {int(f*100)}%"] = f * mbu_tab["R GEO (upsets/bit/day)"]
    mbu_tab["3D burst MBU/bit/day LEO (R/4)"] = np.where(rates.type == "3D", rates["R LEO (upsets/bit/day)"] / 4, np.nan)
    mbu_tab["3D burst MBU/bit/day GEO (R/4)"] = np.where(rates.type == "3D", rates["R GEO (upsets/bit/day)"] / 4, np.nan)
    write_workbook(p1, {"Upset_rates": rates, "MBU_rates": mbu_tab, "SEFI_rates": sefi_tab, "Dirkes_TableI": seu_tab,
                        "Weak_cells": weak_cells(), "TID_Lee": lee_tid()},
                   {"Upset_rates": "SBU rates per bit per day and per hour. 3D = k x planar for each planar source. "
                                   "GEO blank for Dirkes (LEO-only paper).",
                    "MBU_rates": "Direct MBU events per bit per day: SEAKR 1/4/7% of upsets, and the 3D 4-bit burst case (R/4).",
                    "SEFI_rates": "SEFI per device (die) per day.",
                    "Dirkes_TableI": "Dirkes Table I as published (750 km, 92 deg).",
                    "Weak_cells": "Weak cells (retention, anneal ~10 min). Device A GCR-quiet value is 7 million x its "
                                  "SEU rate and higher than its proton value: likely a units/typo issue; left out of ECC.",
                    "TID_Lee": "TID reference values from Lee et al.; not converted to an error rate."},
                   title="v2 upset rates: planar DDR4 vs 3D DRAM, LEO and GEO (Micron/Petersen, Dirkes Table I, SEAKR MBU share)")
    rate_blocks = []
    for orbit in ("LEO", "GEO"):
        t = pd.DataFrame({s: rates[rates.source == s].set_index("memory").reindex(mem_order(s))[f"R {orbit} (upsets/bit/day)"].values
                          for s in SRC_COLORS}, index=["Planar", "3D k = 0.6", "3D k = 1", "3D k = 1.8", "3D k = 14"])
        t.index.name = "memory"
        rate_blocks.append((f"{orbit} upsets/bit/day (log y)", t))
    write_chart_data(p1, rate_blocks, "Chart data: v2 upset rates, planar vs 3D DRAM")
    plot_rates(rates, os.path.join(OUT, "v2_upset_rates_planar_vs_3d_LEO_GEO.png"))


def write_ecc(ecc, val):
    p2 = os.path.join(OUT, f"v2_ecc_success_planar_vs_3d_scrub{TAG}_nointerleave.xlsx")
    s60 = ecc[ecc["scrub interval (h)"] == SCRUB_H]
    summ = s60.pivot_table(index=["source", "memory", "orbit", "case"], columns="ECC",
                           values=["ECC success: corrected words/day", "uncorrectable words/day"], sort=False)
    summ.columns = [f"{e} | {v}" for v, e in summ.columns]
    summ = summ.reset_index()
    write_workbook(p2, {f"Summary_{TAG}": summ, "ECC_success_all": ecc, "Validation_Dirkes": val},
                   {f"Summary_{TAG}": f"{LBL} scrub. Corrected (ECC success) and uncorrectable words/day for 32 GB, "
                                     "per source, memory, orbit and error case.",
                    "ECC_success_all": "Full table incl. scrub sweep 1 h / 24 h / 7 d / 30 d, input SBU and MBU rates, SEFI/day.",
                    "Validation_Dirkes": "Our per-word Poisson model vs Dirkes Tables II/III on his RS words and Device A protons."},
                   title=f"v2 ECC success: planar DDR4 vs 3D DRAM, LEO and GEO, scrub interval {LBL}, 64-bit words, no interleaving")
    blocks = []
    for source in SRC_COLORS:
        for orbit in ("LEO", "GEO"):
            if source.startswith("Dirkes") and orbit == "GEO":
                continue
            tag = source.replace(" (Petersen)", "").replace("Dirkes DDR4 Device ", "Dirkes").replace(" ", "_")
            plot_ecc(ecc, source, orbit, os.path.join(OUT, f"v2_ecc_success_{tag}_{orbit}_scrub{TAG}.png"))
            for ecc_, ycol, title, logy in METRICS:
                t = chart_block(ecc, source, orbit, ecc_, ycol, logy)
                t.index = [SHORT(i) for i in t.index]
                t.index.name = "memory"
                blocks.append((f"{orbit}, {source}: {title}", t))
    write_chart_data(p2, blocks, f"Chart data: v2 ECC success, planar vs 3D DRAM, {LBL} scrub")
    pd.set_option("display.width", 250)
    show = s60[(s60.k.isin([1.0])) & (s60.case.isin(["Independent upsets", "Direct MBU 7% (SEAKR)",
                                                     "3D 4-bit bursts, word across layers"]))]
    print(show[["memory", "orbit", "ECC", "case", "ECC success: corrected words/day", "uncorrectable words/day",
                "SEFI/day for the module"]].to_string())


if __name__ == "__main__":
    main()
