#!/usr/bin/env python3
"""Paper 1's figures and the ECC-success comparison, rerun with the parameters of the
DDR4 Compendium (heavy-ion SEE/TID tests of five x16 DDR4 parts, RADEF).

Paper 1     = Clemente et al., IEEE TNS 69(2), 2022 (equations and Monte Carlo)
Compendium  = "Compendium of SEE and TID Test Results for DDR4 SDRAM memories"
Petersen    = "The SEU Figure of Merit and Proton Upset Rate Calculations", IEEE TNS 1998

Parts used (Hynix 8Gb is left out: no plotted cross section at Xe was read for it)
  Micron MT40A256M16 4Gb, Nanya NT5AD256M16D4 4Gb, Samsung K4A4G165WF 4Gb,
  Micron MT40A512M16 8Gb; all x16, L = 2^32 (4Gb) or 2^33 (8Gb) bits per chip.

Per-part numbers (static mode)
  sigma_Xe   cross section per bit at Xe, LET ~62 MeV cm^2/mg, read by eye from the
             Compendium's sigma(LET) plots
  fluence_Xe Xe fluence of the static logic-error run (Compendium tables)
  Lth, sigma_sat  Weibull fit tables
  FOM_A = sigma_sat / L0.25^2 with L0.25 = 2.77 * Lth^0.88 (Petersen's fallback for
          tabulated data) -> conservative upper bound
  FOM_B = sigma_L / L0.25^2 with L0.25 read off the plotted curves -> best estimate
  R = C * FOM upsets/bit/day, C: GEO 360, LEO 51.6deg/500km 62, LEO 63deg/1111km 574
  (Petersen 1998, 100 mil Al; the proton term in LEO is taken from the same heavy-ion
  FOM, which Petersen supports - the Compendium has no proton data)

Geometry
  Figs 1-4, 6, 10: one x16 chip, words of W = 16 bits (what the tester compares), so
    m is tied to the Xe test runs.
  Figs 7-9, Table II, ECC success: 32 GB of data (2^38 bits) built from each part, in
    64-bit words protected by (72,64) SEC-DED or (79,64) DEC-TED, the same memory as
    the paper-2 planar run so the two workbooks compare directly.

Outputs
  results/compendium_ddr4_paper1_figs.xlsx
  results/figures/compendium_ddr4_ecc_success.png
  results/figures/compendium_ddr4_<sheet>.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from eccmc import analytic as A                                         # noqa: E402
from eccmc import montecarlo as MC                                      # noqa: E402
from eccmc.codes import DAEC, DECTED, SECDED, SNCDND, TAEC, TEC          # noqa: E402
from eccmc.report import plot_sheet, write_workbook                     # noqa: E402

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

PARTS = {
    # name: L bits/chip, sigma at Xe (cm^2/bit, plot), Xe fluence (static run), Lth, sigma_sat, FOM_A, FOM_B
    "Micron 4Gb": dict(pn="MT40A256M16", L=2 ** 32, sigma_xe=2.19e-12, fluence_xe=1.36e5,
                       Lth=0.5, sigma_sat=2.6e-11, L025_A=1.5, L025_B=31.0, sigma_L_B=2.2e-12),
    "Nanya 4Gb": dict(pn="NT5AD256M16D4", L=2 ** 32, sigma_xe=1.79e-12, fluence_xe=2.0e5,
                      Lth=1.45, sigma_sat=4.4e-12, L025_A=3.84, L025_B=30.0, sigma_L_B=1.8e-12),
    "Samsung 4Gb": dict(pn="K4A4G165WF", L=2 ** 32, sigma_xe=2.8e-11, fluence_xe=4.6e5,
                        Lth=2.5, sigma_sat=3.1e-11, L025_A=6.2, L025_B=30.0, sigma_L_B=2.8e-11),
    "Micron 8Gb": dict(pn="MT40A512M16", L=2 ** 33, sigma_xe=7.0e-12, fluence_xe=9.71e5,
                       Lth=0.5, sigma_sat=1.14e-10, L025_A=1.5, L025_B=43.0, sigma_L_B=7.0e-12),
}
for p in PARTS.values():
    p["FOM_A"] = p["sigma_sat"] / p["L025_A"] ** 2
    p["FOM_B"] = p["sigma_L_B"] / p["L025_B"] ** 2

METHODS = {"B": "best estimate (L0.25 from plots)", "A": "upper bound (tables + Rudie L0.25)"}
ORBIT_C = {"GEO": 360.0, "LEO 51.6deg/500km": 62.0, "LEO 63deg/1111km": 574.0}
BASE_ORBIT, BASE_SCRUB_H = "GEO", 24
SCRUB_HOURS = [1, 24, 24 * 7, 24 * 30]
NOMINAL_FLUENCE = 1e6                 # ions/cm^2 per run (Compendium text)

W_CHIP = 16
LA_CHIP = {"4Gb": 2 ** 32 // W_CHIP, "8Gb": 2 ** 33 // W_CHIP}
GEOM_PARTS = {"4Gb": ["Micron 4Gb", "Nanya 4Gb", "Samsung 4Gb"], "8Gb": ["Micron 8Gb"]}

DATA_BITS = 32 * 2 ** 30 * 8          # 32 GB, as in the paper-2 run
LA = DATA_BITS // 64
SIMPLE, ADVANCED = SECDED(72, 64), DECTED(79, 64)

BUDGET = 4e7


def rate(part, method="B", orbit=BASE_ORBIT):
    return ORBIT_C[orbit] * PARTS[part][f"FOM_{method}"]


def grid(lo, hi, n, extra=()):
    return np.unique(np.concatenate([np.logspace(np.log10(lo), np.log10(hi), n).round(), list(extra)]))


def mc_points(la, W, ms, codes=(), nibbles=(), n_scrubs=0, seed=7):
    rows = []
    for i, m in enumerate(ms):
        n = MC.trials_for(m, BUDGET, lo=40, hi=20000)
        r = MC.simulate(la, W, int(m), n, codes=codes, nibbles=nibbles, n_scrubs=n_scrubs, kmax=9, seed=seed + i)
        row = {"m": int(m), "trials": n}
        for k in range(2, 8):
            row[f"MC NFM{k}"], row[f"MC NFM{k}_ci"] = r.nfm(k)
            row[f"MC NFM{k}_NA"], row[f"MC NFM{k}_NA_ci"] = r.nfm_na(k)
        row["MC NFM+2"], row["MC NFM+2_ci"] = r.nfm_plus(2)
        for b in nibbles:
            row[f"MC NFMDN b={b}"], row[f"MC NFMDN b={b}_ci"] = r.nfm_dn(b)
        for c in codes:
            p, lo, hi = r.p_failure(c.name)
            row[f"MC {c.name}"], row[f"MC {c.name} lo95"], row[f"MC {c.name} hi95"] = p, lo, hi
        rows.append(row)
        print(f"  LA={la} W={W} m={m} trials={n}", flush=True)
    return pd.DataFrame(rows)


def fluence_cols(m, geom):
    """Xe fluence (ions/cm^2) at which each part of this geometry reaches m flips per chip."""
    return {f"Xe fluence {p}": m / (PARTS[p]["sigma_xe"] * PARTS[p]["L"]) for p in GEOM_PARTS[geom]}


# ---------------------------------------------------------------------------
# Sheets
# ---------------------------------------------------------------------------

def sheet_inputs():
    rows = []
    for name, p in PARTS.items():
        rows += [(name, "part number", p["pn"], ""),
                 (name, "bits per chip L (x16)", p["L"], "bits"),
                 (name, "words per chip L_A (W = 16)", p["L"] // 16, "words"),
                 (name, "sigma at Xe, LET ~62 (read from plot)", p["sigma_xe"], "cm^2/bit"),
                 (name, "Xe fluence, static logic-error run (table)", p["fluence_xe"], "ions/cm^2"),
                 (name, "m per chip at that fluence", p["sigma_xe"] * p["fluence_xe"] * p["L"], "bitflips"),
                 (name, "m per chip at 1e6 ions/cm^2", p["sigma_xe"] * NOMINAL_FLUENCE * p["L"], "bitflips"),
                 (name, "Weibull LETth, static (table)", p["Lth"], "MeV cm^2/mg"),
                 (name, "Weibull saturation, static (table)", p["sigma_sat"], "cm^2/bit"),
                 (name, "L0.25 method A = 2.77*Lth^0.88", p["L025_A"], "MeV cm^2/mg"),
                 (name, "FOM A = sigma_sat / L0.25^2", p["FOM_A"], ""),
                 (name, "L0.25 method B (read from plot)", p["L025_B"], "MeV cm^2/mg"),
                 (name, "sigma_L method B (highest measured point)", p["sigma_L_B"], "cm^2/bit"),
                 (name, "FOM B = sigma_L / L0.25^2", p["FOM_B"], "")]
        for o in ORBIT_C:
            for mth in METHODS:
                rows.append((name, f"R {o}, method {mth}", rate(name, mth, o), "upsets/bit/day"))
    for o, c in ORBIT_C.items():
        rows.append(("orbit", f"C {o} (Petersen 1998, 100 mil Al)", c, "upsets/bit/day per FOM"))
    rows += [("memory for Figs 7-9, Table II, ECC success", "32 GB of data", DATA_BITS, "data bits"),
             ("memory for Figs 7-9, Table II, ECC success", "64-bit words L_A", LA, "words")]
    return pd.DataFrame(rows, columns=["part", "parameter", "value", "unit"])


def sheet_fig1(geom, mc, lo=10, hi=1e7):
    la = LA_CHIP[geom]
    m = grid(lo, hi, 121, mc.m)
    df = pd.DataFrame({"m": m})
    for k, eq in ((2, "3"), (3, "4"), (4, "5")):
        df[f"NFM{k} eq({eq})"] = A.nfm(k, m, la, W_CHIP)
        df[f"NFM{k} eq(6)"] = A.nfm_eq6(k, m, la, W_CHIP)
    df = df.assign(**fluence_cols(m, geom))
    cols = ["m", "trials"] + [c for k in (2, 3, 4) for c in (f"MC NFM{k}", f"MC NFM{k}_ci")]
    return df.merge(mc[cols], on="m", how="left")


def sheet_fig2(geom, mc):
    la = LA_CHIP[geom]
    m = np.unique(np.concatenate([np.linspace(3e6, 1e7, 71).round(), mc.m[mc.m >= 3e6]]))
    df = pd.DataFrame({"m": m})
    for k, eq in ((2, "3"), (3, "4"), (4, "5")):
        df[f"NFM{k} eq({eq})"] = A.nfm(k, m, la, W_CHIP)
        df[f"NFM{k} eq(6)"] = A.nfm_eq6(k, m, la, W_CHIP)
    cols = ["m", "trials"] + [c for k in (2, 3, 4) for c in (f"MC NFM{k}", f"MC NFM{k}_ci")]
    return df.merge(mc[mc.m >= 3e6][cols], on="m", how="left")


def sheet_fig3(geom, mc):
    la = LA_CHIP[geom]
    m = grid(10, 1e7, 121, mc.m)
    df = pd.DataFrame({"m": m})
    df["NFM2 eq(3)"] = A.nfm(2, m, la, W_CHIP)
    df["NFM2_NA eq(8)"] = A.nfm_na(2, m, la, W_CHIP)
    df["NFM3 eq(4)"] = A.nfm(3, m, la, W_CHIP)
    df["NFM3_NA eq(10)"] = A.nfm_na(3, m, la, W_CHIP)
    for k in range(4, 8):
        df[f"NFM{k}_NA eq(11)"] = A.nfm_na(k, m, la, W_CHIP)
    cols = ["m", "trials", "MC NFM2", "MC NFM2_ci", "MC NFM3", "MC NFM3_ci"]
    for k in range(2, 8):
        cols += [f"MC NFM{k}_NA", f"MC NFM{k}_NA_ci"]
    return df.merge(mc[cols], on="m", how="left")


def sheet_fig4(geom, mc):
    la = LA_CHIP[geom]
    m = grid(10, 1e7, 121, mc.m)
    df = pd.DataFrame({"m": m})
    for b in (4, 8):
        df[f"NFMDN b={b} eq(12)"] = A.nfm_dn(m, la, W_CHIP, b)
    df = df.assign(**fluence_cols(m, geom))
    cols = ["m", "trials", "MC NFMDN b=4", "MC NFMDN b=4_ci", "MC NFMDN b=8", "MC NFMDN b=8_ci"]
    return df.merge(mc[cols], on="m", how="left")


def sheet_fig6():
    """Poisson PMF/CDF of false MBUs per chip in each part's static Xe run."""
    i = np.arange(0, 8)
    df = pd.DataFrame({"i (false MBUs)": i})
    lams = {}
    for name, p in PARTS.items():
        la = p["L"] // W_CHIP
        for lab, flu in (("table fluence", p["fluence_xe"]), ("1e6 ions/cm^2", NOMINAL_FLUENCE)):
            m = p["sigma_xe"] * flu * p["L"]
            lam = float(A.nfm_plus(2, m, la, W_CHIP))
            lams[(name, lab)] = (m, lam)
            df[f"{name} {lab} PMF lambda={lam:.3g}"] = A.poisson_pmf(lam, i)
            df[f"{name} {lab} CDF lambda={lam:.3g}"] = [A.poisson_cdf(lam, j) for j in i]
    return df, lams


def pfail_sheet(codes, la_of, mlo, mhi, mc_by_code):
    extra = np.concatenate([d.m.values for d in mc_by_code.values()]) if mc_by_code else []
    m = grid(mlo, mhi, 121, extra)
    df = pd.DataFrame({"m": m})
    for c in codes:
        df[f"{c.name} analytic"] = A.p_failure(c, m, la_of(c))
    for p in PARTS:
        df[f"GEO days {p} (B), (72,64) memory"] = m / (rate(p, "B") * LA * 72)
    for c, d in mc_by_code.items():
        df = df.merge(d[["m", f"MC {c.name}", f"MC {c.name} lo95", f"MC {c.name} hi95"]], on="m", how="left")
    return df


def la_for(code):
    return DATA_BITS // code.n if code.kind == "TEC" else DATA_BITS // code.k


NINES = [0.99, 0.999, 0.9999, 0.99999, 0.999999, 0.9999999, 0.99999999]
TABLE2_CODES = [SECDED(22, 16), SECDED(39, 32), SECDED(72, 64), SECDED(137, 128),
                DECTED(27, 16), DECTED(45, 32), DECTED(79, 64), DECTED(145, 128),
                SNCDND(144, 128, 4), SNCDND(152, 128, 8), TEC(64, 45)]


def sheet_table2():
    rows = []
    for c in TABLE2_CODES:
        la = la_for(c)
        L = la * c.n
        for x in NINES:
            m = A.max_bitflips_for_reliability(c, la, x)
            row = {"code": c.name, "LA (words)": la, "reliability": f"{x*100:.8g}%", "m (bitflips)": m}
            for p in PARTS:
                for mth in METHODS:
                    row[f"GEO days {p} ({mth})"] = m / (rate(p, mth) * L)
            rows.append(row)
    return pd.DataFrame(rows)


def sheet_fig10(geom, mmax, mc):
    la = LA_CHIP[geom]
    m = np.linspace(0, mmax, 101).round()
    df = pd.DataFrame({"m": m})
    for s in range(8):
        lab = "no scrubbing" if s == 0 else f"{s} scrub" + ("s" if s > 1 else "")
        df[f"NFM+(2) {lab}"] = A.nfm_plus_scrubbed(2, m, la, W_CHIP, s)
    df = df.assign(**fluence_cols(m, geom))
    for s, d in mc.items():
        d = d[["m", "MC NFM+2", "MC NFM+2_ci"]].rename(columns={"MC NFM+2": f"MC {s} scrubs",
                                                               "MC NFM+2_ci": f"MC {s} scrubs_ci"})
        df = df.merge(d, on="m", how="left")
    return df


# ---------------------------------------------------------------------------
# ECC success
# ---------------------------------------------------------------------------

def ecc_per_day(code, part, method, orbit, scrub_h):
    W = code.n
    L = LA * W
    t_days = scrub_h / 24.0
    r = rate(part, method, orbit)
    m_T = r * L * t_days
    t = 1 if code.kind == "SEC-DED" else 2
    corrected = sum(A.nfm_poisson(k, m_T, LA, W) for k in range(1, t + 1))
    uncorr = sum(A.nfm_poisson(k, m_T, LA, W) for k in range(t + 1, t + 12))
    return dict(part=part, method=method, code=code.name, ECC="simple" if code is SIMPLE else "advanced",
                orbit=orbit, scrub_interval_h=scrub_h,
                **{"upsets/bit/day": r, "upsets per scrub interval m_T": m_T,
                   "ECC success: corrected words/day": corrected / t_days,
                   "uncorrectable words/day": uncorr / t_days,
                   "P(>=1 uncorrectable word per day)": -np.expm1(-uncorr / t_days)})


def sheet_ecc_success():
    rows = [ecc_per_day(code, p, mth, o, h)
            for mth in METHODS for p in PARTS for code in (SIMPLE, ADVANCED) for o in ORBIT_C for h in SCRUB_HOURS]
    return pd.DataFrame(rows)


def plot_ecc_success(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = df[(df.orbit == BASE_ORBIT) & (df.scrub_interval_h == BASE_SCRUB_H)]
    parts = list(PARTS)
    colors = {"simple": "#b5179e", "advanced": "#e63946"}
    labels = {"simple": "(1) Simple ECC, (72,64) SEC-DED", "advanced": "(2) Advanced ECC, (79,64) DEC-TED"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    x = np.arange(len(parts))
    wd = 0.36
    for row, mth in enumerate(("B", "A")):
        d = base[base.method == mth]
        for col, (ycol, logy, title) in enumerate((
                ("ECC success: corrected words/day", mth == "A", "ECC success #: corrected words/day"),
                ("uncorrectable words/day", True, "ECC failures: uncorrectable words/day"))):
            ax = axes[row, col]
            vals_all = []
            for j, ecc in enumerate(("simple", "advanced")):
                v = [float(d[(d.part == p) & (d.ECC == ecc)][ycol].iloc[0]) for p in parts]
                vals_all += v
                bars = ax.bar(x + (j - 0.5) * wd, v, wd * 0.9, color="none", edgecolor=colors[ecc],
                              linewidth=2.2, label=labels[ecc])
                for b, val in zip(bars, v):
                    txt = f"{val:.2g}" if (logy or val < 10) else f"{val:.0f}"
                    ax.text(b.get_x() + b.get_width() / 2, val * (1.25 if logy else 1.0), txt,
                            ha="center", va="bottom", fontsize=7.5)
            if logy:
                ax.set_yscale("log")
                pos = [v for v in vals_all if v > 0]
                ax.set_ylim(min(pos) / 10, max(pos) * 300)
            else:
                ax.set_ylim(0, max(vals_all) * 1.18)
            ax.set_xticks(x, parts)
            ax.set_title(f"{title}\nmethod {mth}: {METHODS[mth]}", fontsize=9.5)
            if row == 0 and col == 0:
                ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"DDR4 Compendium parts: 32 GB of data in 64-bit words, {BASE_ORBIT}, scrub every "
                 f"{BASE_SCRUB_H} h", fontsize=11)
    fig.text(0.5, 0.005, "R = C x FOM (Petersen 1998, GEO C = 360, 100 mil Al) from the Compendium's heavy-ion "
             "Weibull data; bit-interleaved: one bit per word per particle", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return base


NOTES = {
    "Inputs": ("Per-part inputs from the DDR4 Compendium and the Petersen (1998) conversion. sigma at Xe and the "
               "method-B L0.25 / sigma_L values were read by eye from the Compendium's plots (rough). Method A "
               "uses the tabulated Weibull LETth and saturation with Petersen's tabulated-data fallback "
               "L0.25 = 2.77*Lth^0.88; it is a conservative upper bound because these DDR4 curves rise slowly "
               "over decades. Samsung's dynamic saturation of 8.9e-13 in the Compendium looks like a typo; "
               "static values are used for every part. Hynix 8Gb is left out (no plot reading)."),
    "Fig1_4Gb": "Paper 1 Fig. 1 for one 4Gb x16 chip (L_A = 2^28 words of W = 16). Extra columns give the Xe fluence at which each 4Gb part reaches m.",
    "Fig1_8Gb": "Paper 1 Fig. 1 for one 8Gb x16 chip (L_A = 2^29 words of W = 16), Micron 8Gb.",
    "Fig2_4Gb": "Zoom of Fig1_4Gb for m in [3e6, 1e7].",
    "Fig3_4Gb": "Non-adjacent false MBUs, Eqs. (8), (10), (11), 4Gb x16 chip.",
    "Fig4_4Gb": "Words with flips in >= 2 different b-bit symbols, Eq. (12), 4Gb x16 chip (b = 4, 8).",
    "Fig4_8Gb": "As Fig4_4Gb for the 8Gb x16 chip.",
    "Fig5": "Not regenerated: the Compendium reports no per-run MBU counts or bit positions.",
    "Fig6": "Poisson PMF / CDF of false MBUs per chip (lambda = N_FM^+(2), W = 16) in each part's static Xe run, at the tabulated Xe fluence and at the nominal 1e6 ions/cm^2.",
    "Fig7": "P(data integrity loss) for 32 GB of data: (72,64) SEC-DED, (72,64) DAEC, (79,64) DEC-TED. Extra columns give the GEO days (method B) for each part.",
    "Fig8": "P(data integrity loss) for 32 GB with SEC-DED and DEC-TED from (22,16) to (275,256).",
    "Fig9": "P(data integrity loss) for 32 GB: SNC-DND, SEC-DED, TAEC, DEC-TED, TEC.",
    "Fig10_4Gb": "Expected false MBUs (k >= 2) with 0-7 equally spaced scrubs, 4Gb x16 chip, m up to the Samsung 1e6 ions/cm^2 run.",
    "TableII": "Bitflips m at which each code first misses each reliability level for 32 GB of data, with the GEO days (no scrubbing) for each part and method.",
    "ECC_success": ("ECC success definition: 32 GB of data in words of 64 bits, (72,64) SEC-DED (simple, corrects 1) "
                    "or (79,64) DEC-TED (advanced, corrects 2); bit-interleaved so each particle flips at most one "
                    "bit of a word (paper 1); memory scrubbed every T_scrub. Success # = words corrected per day; "
                    "failure = uncorrectable words per day = N_FM^+(t+1)(m_T)/T_scrub, m_T = R*L*T_scrub, Poisson hits."),
}


def main():
    global BUDGET
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    args = ap.parse_args()
    if args.quick:
        BUDGET = 3e6
    figdir = os.path.join(args.out, "figures")
    os.makedirs(figdir, exist_ok=True)

    print("MC: Figs 1-4 (chip, W=16)", flush=True)
    mc4 = mc_points(LA_CHIP["4Gb"], W_CHIP, [1000, 3000, 10_000, 30_000, 120_000, 1_000_000, 3_000_000,
                                              6_000_000, 10_000_000], nibbles=(4, 8))
    mc8 = mc_points(LA_CHIP["8Gb"], W_CHIP, [3000, 10_000, 60_000, 300_000, 1_000_000, 3_000_000],
                    nibbles=(4, 8), seed=50)
    print("MC: Fig 7 (32 GB)", flush=True)
    mc7 = {}
    for code in (SECDED(72, 64), DAEC(72, 64), DECTED(79, 64)):
        ms = [20_000, 60_000, 120_000, 250_000] if code.kind != "DEC-TED" else [2e6, 4e6, 6e6, 1e7]
        mc7[code] = mc_points(LA, code.n, [int(x) for x in ms], codes=(code,), seed=100)
    print("MC: Fig 10 (chip)", flush=True)
    mc10 = {s: mc_points(LA_CHIP["4Gb"], W_CHIP, [60_000, 120_000], n_scrubs=s, seed=200 + s) for s in (0, 1, 3, 7)}

    fig6, lams = sheet_fig6()
    sheets = {
        "Inputs": sheet_inputs(),
        "Fig1_4Gb": sheet_fig1("4Gb", mc4),
        "Fig1_8Gb": sheet_fig1("8Gb", mc8),
        "Fig2_4Gb": sheet_fig2("4Gb", mc4),
        "Fig3_4Gb": sheet_fig3("4Gb", mc4),
        "Fig4_4Gb": sheet_fig4("4Gb", mc4),
        "Fig4_8Gb": sheet_fig4("8Gb", mc8),
        "Fig6": fig6,
        "Fig7": pfail_sheet([SECDED(72, 64), DAEC(72, 64), DECTED(79, 64)], lambda c: LA, 1000, 3e7, mc7),
        "Fig8": pfail_sheet([SECDED(266, 256), DECTED(275, 256), SECDED(137, 128), DECTED(145, 128),
                             SECDED(72, 64), DECTED(79, 64), SECDED(39, 32), DECTED(45, 32),
                             SECDED(22, 16), DECTED(27, 16)], la_for, 1000, 1e8, {}),
        "Fig9": pfail_sheet([SECDED(137, 128), TAEC(138, 128), SNCDND(144, 128, 4), SNCDND(152, 128, 8),
                             SNCDND(80, 64, 4), DECTED(145, 128), TEC(64, 45)], la_for, 1000, 3e8, {}),
        "Fig10_4Gb": sheet_fig10("4Gb", 120_000, mc10),
        "TableII": sheet_table2(),
        "ECC_success": sheet_ecc_success(),
    }
    path = os.path.join(args.out, "compendium_ddr4_paper1_figs.xlsx")
    write_workbook(path, sheets, NOTES, title="Paper 1 figures with DDR4 Compendium parameters + ECC success")
    for name in ("Fig1_4Gb", "Fig1_8Gb", "Fig3_4Gb", "Fig4_4Gb", "Fig4_8Gb", "Fig7", "Fig8", "Fig9", "Fig10_4Gb"):
        d = sheets[name]
        d = d[[c for c in d.columns if "fluence" not in c and "days" not in c]]
        base = name.split("_")[0]
        plot_sheet(name, d, os.path.join(figdir, f"compendium_ddr4_{name}.png"),
                   logx=base in ("Fig1", "Fig3", "Fig4", "Fig7", "Fig8", "Fig9"),
                   logy=base in ("Fig1", "Fig3", "Fig4"))
    base = plot_ecc_success(sheets["ECC_success"], os.path.join(figdir, "compendium_ddr4_ecc_success.png"))
    for k, v in lams.items():
        print("Fig6", k, "m=%.0f lambda=%.3g" % v)
    print(base[["part", "method", "ECC", "upsets/bit/day", "upsets per scrub interval m_T",
                "ECC success: corrected words/day", "uncorrectable words/day"]].to_string())
    print("wrote", os.path.abspath(path))


if __name__ == "__main__":
    main()
