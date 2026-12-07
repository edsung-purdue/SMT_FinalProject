#!/usr/bin/env python3
"""Paper 1's figures regenerated for the planar DDR4 DRAM of paper 2, plus the
"ECC success" comparison (simple vs advanced ECC) in uncorrectable words per day.

Paper 1 = Clemente et al., IEEE TNS 69(2), 2022  (equations and Monte Carlo)
Paper 2 = Ryu et al., IEEE TED 72(9), 2025      (planar DDR4 parameters)

Planar DDR4 parameters taken from paper 2
  * DUT: 32 GB DDR4 module (M471AG43CB1) -> 2^38 data bits
  * SEU error density after 3e10 p/cm^2 of 48 MeV protons (Fig. 2, SEFI steps
    removed): 153 K 9.77e-10, 300 K 1.45e-7 (64 ms) / 1.34e-7 (32 ms),
    373 K ~2.1e-6 (64 ms) / ~1.0e-7 (32 ms) errors per bit
  * per-bit proton cross section sigma_p = density / fluence (300 K, 64 ms baseline)

The memory is organised as words of 64 data bits protected by
(72,64) SEC-DED ("simple ECC") or (79,64) DEC-TED ("advanced ECC"), so
LA = 2^38 / 64 = 2^32 words and L = LA * n cells (check bits can upset too).

Orbit conversion (Petersen, "The SEU Figure of Merit and Proton Upset Rate
Calculations", IEEE TNS 45(6), 1998):
    FOM = 4.5e4 * sigma_p          (proton saturation cross section -> FOM)
    R   = C * FOM  upsets/bit/day  (C: GEO 360, LEO 51.6deg/500 km 62,
                                    LEO 63deg/1111 km 574; 100 mil Al)

Outputs
  results/planar_ddr4_paper1_figs.xlsx   one sheet per figure/table + inputs + ECC success
  results/figures/planar_ddr4_ecc_success.png
  results/figures/planar_ddr4_<sheet>.png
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
from eccmc import radiation as R                                        # noqa: E402
from eccmc.codes import DAEC, DECTED, SECDED, SNCDND, TAEC, TEC          # noqa: E402
from eccmc.report import plot_sheet, write_workbook                     # noqa: E402

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

DATA_BITS = 32 * 2 ** 30 * 8          # 32 GB module, paper 2
K = 64                                # data bits per word
LA = DATA_BITS // K                   # 2^32 words
SIMPLE = SECDED(72, 64)
ADVANCED = DECTED(79, 64)
BASE_T, BASE_REF = 300, 64
FLUENCE_TEST = R.PAPER2_FLUENCE       # 3e10 p/cm^2 at 48 MeV

PETERSEN_FOM_PER_SIGMA_P = 4.5e4
ORBIT_C = {"GEO": 360.0, "LEO 51.6deg/500km": 62.0, "LEO 63deg/1111km": 574.0}
BASE_ORBIT = "GEO"
SCRUB_HOURS = [1, 24, 24 * 7, 24 * 30]
BASE_SCRUB_H = 24

BUDGET = 4e7


def sigma_p(T=BASE_T, ref=BASE_REF):
    return R.seu_cross_section(T, ref)


def rate_per_bit_day(orbit=BASE_ORBIT, T=BASE_T, ref=BASE_REF):
    return ORBIT_C[orbit] * PETERSEN_FOM_PER_SIGMA_P * sigma_p(T, ref)


def axes_cols(m, W, la=LA):
    """Extra x-axis columns: the 48 MeV proton fluence and the GEO days that give m."""
    L = la * W
    return {"fluence 48MeV p/cm^2 (300K)": m / (sigma_p() * L),
            "GEO days (300K, no scrub)": m / (rate_per_bit_day() * L)}


def mc_points(W, ms, codes=(), nibbles=(), n_scrubs=0, la=LA, seed=7):
    rows = []
    for i, m in enumerate(ms):
        n = MC.trials_for(m, BUDGET, lo=40, hi=20000)
        r = MC.simulate(la, W, int(m), n, codes=codes, nibbles=nibbles, n_scrubs=n_scrubs,
                        kmax=9, seed=seed + i)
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
        print(f"  W={W} m={m} trials={n}", flush=True)
    return pd.DataFrame(rows)


def grid(lo, hi, n, extra=()):
    return np.unique(np.concatenate([np.logspace(np.log10(lo), np.log10(hi), n).round(), list(extra)]))


# ---------------------------------------------------------------------------
# Sheets
# ---------------------------------------------------------------------------

def sheet_inputs():
    rows = [("Memory", "32 GB DDR4 module (paper 2 DUT, M471AG43CB1)", DATA_BITS, "data bits"),
            ("Data bits per word", "k", K, "bits"),
            ("Words LA", "2^38 / 64", LA, "words"),
            ("Simple ECC", SIMPLE.name, SIMPLE.n, "codeword bits"),
            ("Advanced ECC", ADVANCED.name, ADVANCED.n, "codeword bits"),
            ("Test fluence", "48 MeV protons, paper 2", FLUENCE_TEST, "p/cm^2")]
    for (T, ref), d in R.SEU_ERROR_DENSITY_NO_SEFI.items():
        rows.append((f"SEU error density {T} K, {ref} ms", "paper 2 Fig. 2 (SEFI steps removed)", d, "errors/bit"))
        rows.append((f"sigma_p {T} K, {ref} ms", "density / 3e10", d / FLUENCE_TEST, "cm^2/bit"))
    rows.append(("FOM (300 K, 64 ms)", "4.5e4 * sigma_p (Petersen 1998)",
                 PETERSEN_FOM_PER_SIGMA_P * sigma_p(), "upsets/bit/day per C"))
    for o, c in ORBIT_C.items():
        rows.append((f"C {o}", "Petersen 1998, 100 mil Al", c, ""))
        rows.append((f"R {o} (300 K, 64 ms)", "C * FOM", rate_per_bit_day(o), "upsets/bit/day"))
    return pd.DataFrame(rows, columns=["parameter", "source / formula", "value", "unit"])


def sheet_fig1(W, mc):
    m = grid(100, 1e8, 121, mc.m)
    df = pd.DataFrame({"m": m})
    for k, eq in ((2, "3"), (3, "4"), (4, "5")):
        df[f"NFM{k} eq({eq})"] = A.nfm(k, m, LA, W)
        df[f"NFM{k} eq(6)"] = A.nfm_eq6(k, m, LA, W)
    for c, v in axes_cols(m, W).items():
        df[c] = v
    cols = ["m", "trials"] + [c for k in (2, 3, 4) for c in (f"MC NFM{k}", f"MC NFM{k}_ci")]
    return df.merge(mc[cols], on="m", how="left")


def sheet_fig2(W, mc):
    m = np.unique(np.concatenate([np.linspace(3e6, 1e7, 71).round(), mc.m[mc.m >= 3e6]]))
    df = pd.DataFrame({"m": m})
    for k, eq in ((2, "3"), (3, "4"), (4, "5")):
        df[f"NFM{k} eq({eq})"] = A.nfm(k, m, LA, W)
        df[f"NFM{k} eq(6)"] = A.nfm_eq6(k, m, LA, W)
    cols = ["m", "trials"] + [c for k in (2, 3, 4) for c in (f"MC NFM{k}", f"MC NFM{k}_ci")]
    return df.merge(mc[mc.m >= 3e6][cols], on="m", how="left")


def sheet_fig3(W, mc):
    m = grid(100, 1e8, 121, mc.m)
    df = pd.DataFrame({"m": m})
    df["NFM2 eq(3)"] = A.nfm(2, m, LA, W)
    df["NFM2_NA eq(8)"] = A.nfm_na(2, m, LA, W)
    df["NFM3 eq(4)"] = A.nfm(3, m, LA, W)
    df["NFM3_NA eq(10)"] = A.nfm_na(3, m, LA, W)
    for k in range(4, 8):
        df[f"NFM{k}_NA eq(11)"] = A.nfm_na(k, m, LA, W)
    cols = ["m", "trials", "MC NFM2", "MC NFM2_ci", "MC NFM3", "MC NFM3_ci"]
    for k in range(2, 8):
        cols += [f"MC NFM{k}_NA", f"MC NFM{k}_NA_ci"]
    return df.merge(mc[cols], on="m", how="left")


def sheet_fig4(W, mc):
    m = grid(100, 1e8, 121, mc.m)
    df = pd.DataFrame({"m": m})
    for b in (4, 8):
        df[f"NFMDN b={b} eq(12)"] = A.nfm_dn(m, LA, W, b)
    for c, v in axes_cols(m, W).items():
        df[c] = v
    cols = ["m", "trials", "MC NFMDN b=4", "MC NFMDN b=4_ci", "MC NFMDN b=8", "MC NFMDN b=8_ci"]
    return df.merge(mc[cols], on="m", how="left")


def sheet_fig6():
    m = sigma_p() * FLUENCE_TEST * LA * SIMPLE.n
    lam = float(A.nfm_plus(2, m, LA, SIMPLE.n))
    i = np.arange(0, 8)
    return pd.DataFrame({"i (false MBUs)": i, f"PMF eq(14) lambda={lam:.3f}": A.poisson_pmf(lam, i),
                         f"CDF eq(15) lambda={lam:.3f}": [A.poisson_cdf(lam, j) for j in i]}), lam, m


def pfail_sheet(codes, la_of, mlo, mhi, mc_by_code):
    extra = np.concatenate([d.m.values for d in mc_by_code.values()]) if mc_by_code else []
    m = grid(mlo, mhi, 121, extra)
    df = pd.DataFrame({"m": m})
    for c in codes:
        df[f"{c.name} analytic"] = A.p_failure(c, m, la_of(c))
    df["GEO days for (72,64) memory"] = m / (rate_per_bit_day() * LA * 72)
    for c, d in mc_by_code.items():
        cols = {"m": "m", f"MC {c.name}": f"MC {c.name}", f"MC {c.name} lo95": f"MC {c.name} lo95",
                f"MC {c.name} hi95": f"MC {c.name} hi95"}
        df = df.merge(d[list(cols)], on="m", how="left")
    return df


def la_for(code):
    if code.kind == "TEC":           # paper 1 convention: 256 MB incl. check bits
        return DATA_BITS // code.n
    return DATA_BITS // code.k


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
            rows.append({"code": c.name, "LA (words)": la, "reliability": f"{x*100:.8g}%",
                         "m (bitflips)": m,
                         "fluence 48MeV p/cm^2 (300K)": m / (sigma_p() * L),
                         **{f"days in {o} (no scrub)": m / (rate_per_bit_day(o) * L) for o in ORBIT_C}})
    return pd.DataFrame(rows)


def sheet_fig10(W, mmax, mc):
    m = np.linspace(0, mmax, 101).round()
    df = pd.DataFrame({"m": m})
    for s in range(8):
        lab = "no scrubbing" if s == 0 else f"{s} scrub" + ("s" if s > 1 else "")
        df[f"NFM+(2) {lab}"] = A.nfm_plus_scrubbed(2, m, LA, W, s)
    for c, v in axes_cols(m, W).items():
        df[c] = v
    for s, d in mc.items():
        d = d[["m", "MC NFM+2", "MC NFM+2_ci"]].rename(columns={"MC NFM+2": f"MC {s} scrubs",
                                                               "MC NFM+2_ci": f"MC {s} scrubs_ci"})
        df = df.merge(d, on="m", how="left")
    return df


# ---------------------------------------------------------------------------
# ECC success
# ---------------------------------------------------------------------------

def ecc_per_day(code, orbit, T, ref, scrub_h):
    """Per-day counts for one code, orbit, temperature and scrub interval.

    m_T  = R * L * T_scrub        upsets per scrub interval (Poisson mean)
    corrected/day     = words holding 1..t errors at the scrub / T_scrub
    uncorrectable/day = N_FM^+(t+1)(m_T) / T_scrub
    (N_FM taken with Poisson-distributed hits, analytic.nfm_poisson)
    """
    W = code.n
    L = LA * W
    t_days = scrub_h / 24.0
    r = rate_per_bit_day(orbit, T, ref)
    m_T = r * L * t_days
    t = 1 if code.kind == "SEC-DED" else 2
    # m_T is a Poisson mean, so use the Poisson form of paper 1's word-occupancy
    # model (identical to Eqs. (3)-(5) for large m_T, still valid when m_T < 2)
    corrected = sum(A.nfm_poisson(k, m_T, LA, W) for k in range(1, t + 1))
    uncorr = sum(A.nfm_poisson(k, m_T, LA, W) for k in range(t + 1, t + 12))
    return dict(code=code.name, ECC="simple" if code is SIMPLE else "advanced", orbit=orbit,
                temperature_K=T, refresh_ms=ref, scrub_interval_h=scrub_h,
                **{"upsets/bit/day": r, "upsets per scrub interval m_T": m_T,
                   "ECC success: corrected words/day": corrected / t_days,
                   "uncorrectable words/day": uncorr / t_days,
                   "P(>=1 uncorrectable word per day)": -np.expm1(-uncorr / t_days)})


def sheet_ecc_success():
    rows = []
    for code in (SIMPLE, ADVANCED):
        for orbit in ORBIT_C:
            for (T, ref) in ((153, 64), (300, 64), (300, 32), (373, 64), (373, 32)):
                for h in SCRUB_HOURS:
                    rows.append(ecc_per_day(code, orbit, T, ref, h))
    return pd.DataFrame(rows)


def plot_ecc_success(df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = df[(df.orbit == BASE_ORBIT) & (df.temperature_K == BASE_T) & (df.refresh_ms == BASE_REF)
              & (df.scrub_interval_h == BASE_SCRUB_H)].set_index("ECC")
    labels = ["(1) Simple ECC\n(72,64) SEC-DED", "(2) Advanced ECC\n(79,64) DEC-TED"]
    colors = ["#b5179e", "#e63946"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    ok = [base.loc["simple", "ECC success: corrected words/day"], base.loc["advanced", "ECC success: corrected words/day"]]
    bad = [base.loc["simple", "uncorrectable words/day"], base.loc["advanced", "uncorrectable words/day"]]
    ax = axes[0]
    bars = ax.bar([0, 1], ok, color="none", edgecolor=colors, linewidth=2.5, width=0.55)
    for b, v in zip(bars, ok):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom")
    ax.set_xticks([0, 1], labels)
    ax.set_ylabel("ECC success: corrected words / day")
    ax.set_title("ECC success #")
    ax = axes[1]
    bars = ax.bar([0, 1], bad, color="none", edgecolor=colors, linewidth=2.5, width=0.55)
    for b, v in zip(bars, bad):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.3, f"{v:.1e}", ha="center", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(min(bad) / 10, max(bad) * 100)
    ax.set_xticks([0, 1], labels)
    ax.set_ylabel("uncorrectable words / day (log)")
    ax.set_title("ECC failures")
    fig.suptitle(f"Planar DDR4 (paper 2, 32 GB, {BASE_T} K, {BASE_REF} ms refresh), {BASE_ORBIT}, "
                 f"scrub every {BASE_SCRUB_H} h", fontsize=10)
    fig.text(0.5, 0.005, f"R = {base.loc['simple', 'upsets/bit/day']:.2e} upsets/bit/day "
             "(Petersen FOM from paper 2 proton cross section); bit-interleaved: one bit per word per particle",
             ha="center", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return base


NOTES = {
    "Inputs": "Planar DDR4 parameters from paper 2 and the Petersen (1998) orbit conversion used everywhere in this workbook.",
    "Fig1": "Paper 1 Fig. 1 for the 32 GB DDR4 module: LA = 2^32 words of W = 72 bits ((72,64) codeword). False 2/3/4-bit MBUs vs m, Eqs. (3)-(6) and Monte Carlo. Extra columns convert m to 48 MeV proton fluence and to GEO days.",
    "Fig2": "Zoom of Fig1 for m in [3e6, 1e7].",
    "Fig3": "Non-adjacent false MBUs, Eqs. (8), (10), (11), W = 72.",
    "Fig4": "Words with flips in >= 2 different b-bit symbols, Eq. (12), W = 72; b = 4 and 8 are x4 / x8 chip widths.",
    "Fig5": "Not regenerated: paper 2 reports no MBU counts or bit positions.",
    "Fig6": "Poisson PMF / CDF with lambda = N_FM^+(2) of the 32 GB (72,64) module after paper 2's test fluence (3e10 p/cm^2, 300 K, 64 ms).",
    "Fig7": "P(data integrity loss) for the 32 GB module: (72,64) SEC-DED, (72,64) DAEC, (79,64) DEC-TED.",
    "Fig8": "P(data integrity loss) for 32 GB with SEC-DED and DEC-TED from (22,16) to (275,256).",
    "Fig9": "P(data integrity loss) for 32 GB: SNC-DND, SEC-DED, TAEC, DEC-TED, TEC (TEC counts check bits in the 32 GB, as paper 1 does).",
    "Fig10": "Expected false MBUs (k >= 2) with 0-7 equally spaced scrubs, 32 GB (72,64).",
    "TableII": "Bitflips m at which each code first misses each reliability level, for 32 GB of data, with the equivalent 48 MeV fluence and orbit days (no scrubbing).",
    "ECC_success": ("ECC success definition: words of 64 data bits, (72,64) SEC-DED (simple, corrects 1) or (79,64) DEC-TED "
                    "(advanced, corrects 2); bit-interleaved so each particle flips at most one bit of a word (paper 1); "
                    "memory scrubbed every T_scrub. Success # = words corrected per day (1..t errors at scrub time); "
                    "failure = uncorrectable words per day = N_FM^+(t+1)(m_T)/T_scrub with m_T = R*L*T_scrub."),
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

    W = SIMPLE.n
    print("MC: Figs 1-4", flush=True)
    mc14 = mc_points(W, [3000, 10_000, 100_000, 1_000_000, 3_000_000, 6_000_000, 10_000_000], nibbles=(4, 8))
    print("MC: Fig 7", flush=True)
    mc7 = {}
    for code in (SECDED(72, 64), DAEC(72, 64), DECTED(79, 64)):
        ms = [20_000, 60_000, 120_000, 250_000] if code.kind != "DEC-TED" else [2e6, 4e6, 6e6, 1e7]
        mc7[code] = mc_points(code.n, [int(x) for x in ms], codes=(code,), seed=100)
    print("MC: Fig 10", flush=True)
    mc10 = {s: mc_points(W, [200_000, 400_000], n_scrubs=s, seed=200 + s) for s in (0, 1, 3, 7)}

    fig6, lam, m6 = sheet_fig6()
    sheets = {
        "Inputs": sheet_inputs(),
        "Fig1": sheet_fig1(W, mc14),
        "Fig2": sheet_fig2(W, mc14),
        "Fig3": sheet_fig3(W, mc14),
        "Fig4": sheet_fig4(W, mc14),
        "Fig6": fig6,
        "Fig7": pfail_sheet([SECDED(72, 64), DAEC(72, 64), DECTED(79, 64)], lambda c: LA, 1000, 3e7, mc7),
        "Fig8": pfail_sheet([SECDED(266, 256), DECTED(275, 256), SECDED(137, 128), DECTED(145, 128),
                             SECDED(72, 64), DECTED(79, 64), SECDED(39, 32), DECTED(45, 32),
                             SECDED(22, 16), DECTED(27, 16)], la_for, 1000, 1e8, {}),
        "Fig9": pfail_sheet([SECDED(137, 128), TAEC(138, 128), SNCDND(144, 128, 4), SNCDND(152, 128, 8),
                             SNCDND(80, 64, 4), DECTED(145, 128), TEC(64, 45)], la_for, 1000, 3e8, {}),
        "Fig10": sheet_fig10(W, 400_000, mc10),
        "TableII": sheet_table2(),
        "ECC_success": sheet_ecc_success(),
    }
    path = os.path.join(args.out, "planar_ddr4_paper1_figs.xlsx")
    write_workbook(path, sheets, NOTES, title="Paper 1 figures for planar DDR4 (paper 2) + ECC success")
    for name in ("Fig1", "Fig3", "Fig4", "Fig7", "Fig8", "Fig9", "Fig10"):
        d = sheets[name]
        d = d[[c for c in d.columns if "fluence" not in c and "days" not in c]]
        plot_sheet(name, d, os.path.join(figdir, f"planar_ddr4_{name}.png"))
    base = plot_ecc_success(sheets["ECC_success"], os.path.join(figdir, "planar_ddr4_ecc_success.png"))
    print("Fig6 lambda", lam, "m", m6)
    print(base.T.to_string())
    print("wrote", os.path.abspath(path))


if __name__ == "__main__":
    main()
