#!/usr/bin/env python3
"""Accumulated ("false") MBU rates from paper 1's accumulation model, planar DDR4 vs 3D DRAM, LEO/GEO.

An MBU here = a 72-bit codeword ((72,64) SEC-DED word, 64 data bits) that holds >= 2 upset bits when
the scrubber reaches it. With independent single-bit upsets at R upsets/bit/day, a word collects
lambda = R * 72 * T upsets per scrub interval T, Poisson (paper 1, Clemente et al. 2022), so
  MBU per word per interval = P(>=2) = 1 - e^-lambda (1 + lambda)  ~ lambda^2 / 2
  MBU/bit/day = MBU per word per interval / (72 * T[days]);  MBU/bit/hr = MBU/bit/day / 24
The accumulated rate grows linearly with T (~ R^2 * 72 * T / 2 per bit per unit time).
Also listed for comparison: direct MBUs (10% of particle events flip 2 cells of a word) and the
3D-DRAM headline case (4-bit vertical bursts, word spread across layers), where each burst is an MBU.
Inputs and scenarios as in dram3d_ecc_success.py.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dram3d_ecc_success import LA, RES, load_inputs, word_error_pmf   # noqa: E402
from eccmc import analytic as A                                       # noqa: E402
from eccmc.report import write_workbook                               # noqa: E402

N = 72
SCRUB_HOURS = [1, 24, 24 * 7, 24 * 30]
SCRUB_H = float(os.environ.get("SCRUB_H", "1"))   # headline scrub interval in hours (env SCRUB_H, default 1 = 60 min)
LBL = "60 min" if SCRUB_H == 1 else f"{SCRUB_H:g} h"
TAG = "60min" if SCRUB_H == 1 else f"{SCRUB_H:g}h"
CASES = [("accumulation only (independent upsets)", 0.0, 1, False),
         ("accumulation + 10% direct 2-bit MBU events", 0.10, 1, False),
         ("3D headline: 4-bit vertical bursts, word across layers", 0.0, 4, True)]


def row(mem, orbit, R, h, case, f, M, burst):
    days = h / 24
    E = R * LA * N * days
    pmf = word_error_pmf(E, f, M, burst)
    p_mbu, p_sbu = pmf[2:].sum(), pmf[1]
    mbu_bit_day = p_mbu / (N * days)
    return {"memory": mem, "orbit": orbit, "scrub interval (h)": h, "case": case,
            "upsets/bit/day R": R, "upsets per word per interval lambda": R * N * days,
            "P(word holds >=2 upsets at scrub)": p_mbu,
            "MBU/bit/day": mbu_bit_day, "MBU/bit/hr": mbu_bit_day / 24,
            "MBU/Gbit/day": mbu_bit_day * 2 ** 30,
            "MBU words/day, 32 GB": p_mbu * LA / days,
            "SBU words/day, 32 GB": p_sbu * LA / days,
            "MBU / SBU ratio": p_mbu / p_sbu if p_sbu > 0 else np.inf,
            "lambda^2/2 approx (MBU/bit/day)": (R * N * days) ** 2 / 2 / (N * days) if not burst and f == 0 else np.nan}


def main():
    rates, _ = load_inputs()
    rows = []
    for mem, r in rates.items():
        for orbit in ("LEO", "GEO"):
            for h in SCRUB_HOURS:
                for case, f, M, burst in CASES:
                    if burst and mem.startswith("Planar"):
                        continue
                    rows.append(row(mem, orbit, r[orbit], h, case, f, M, burst))
    df = pd.DataFrame(rows)
    # check against paper 1's nfm_poisson (sum over k >= 2)
    chk = []
    for mem in ("Planar DDR4 (Micron)", "3D DRAM k = 14 (4 fF)"):
        for orbit in ("LEO", "GEO"):
            for h in SCRUB_HOURS:
                E = rates[mem][orbit] * LA * N * h / 24
                ref = sum(A.nfm_poisson(k, E, LA, N) for k in range(2, 14)) / LA
                ours = word_error_pmf(E, 0.0, 1, False)[2:].sum()
                chk.append({"memory": mem, "orbit": orbit, "scrub (h)": h, "this model P(>=2)": ours,
                            "analytic.nfm_poisson / L_A": ref, "ratio": ours / ref})
    chk = pd.DataFrame(chk)
    print(chk.to_string())
    acc = df[df.case == CASES[0][0]]
    summ = acc.pivot_table(index=["memory"], columns=["orbit", "scrub interval (h)"], values="MBU/bit/day", sort=False)
    summ.columns = [f"{o} | scrub {h:g} h | MBU/bit/day" for o, h in summ.columns]
    summ_hr = acc.pivot_table(index=["memory"], columns=["orbit", "scrub interval (h)"], values="MBU/bit/hr", sort=False)
    summ_hr.columns = [f"{o} | scrub {h:g} h | MBU/bit/hr" for o, h in summ_hr.columns]
    s60 = df[df["scrub interval (h)"] == SCRUB_H][["memory", "orbit", "case", "upsets/bit/day R", "MBU/bit/day", "MBU/bit/hr",
                                             "MBU words/day, 32 GB", "MBU / SBU ratio"]]
    notes = {
        f"Scrub_{TAG}": f"Headline: {LBL} scrub, 72-bit codewords (64 data bits), no interleaving. MBU = word holding >= 2 "
                       "upsets at scrub time. Rows per memory, orbit and case.",
        "MBU_per_bit_day": "Accumulation only (independent upsets): MBU/bit/day for each scrub interval. Grows ~linearly with T.",
        "MBU_per_bit_hr": "Same as MBU_per_bit_day divided by 24.",
        "All": "Full table: memory x orbit x scrub interval x case.",
        "Check_paper1": "Check: P(>=2) equals paper 1's analytic.nfm_poisson summed over k >= 2, divided by L_A.",
    }
    out = os.path.join(RES, f"accumulated_mbu_rates_scrub{TAG}_nointerleave.xlsx")
    write_workbook(out, {f"Scrub_{TAG}": s60, "MBU_per_bit_day": summ.reset_index(),
                         "MBU_per_bit_hr": summ_hr.reset_index(), "All": df, "Check_paper1": chk}, notes,
                   title="Accumulated MBU rates (paper 1 accumulation model), planar DDR4 vs 3D DRAM, LEO/GEO, "
                         f"scrub interval {LBL}, 72-bit words, no interleaving")
    print("wrote", out)
    pd.set_option("display.width", 250)
    print(s60.to_string())
    print(summ.to_string())


if __name__ == "__main__":
    main()
