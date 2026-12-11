# v2: upset rates and ECC success with Dirkes, Lee and SEAKR added

Run: `python scripts/v2/v2_rates_and_ecc.py` -> outputs in `results/v2/`.

What changed vs v1: Dirkes Table I LEO SEU/SEFI rates for two DDR4 devices (new planar sources, planar SEFI),
SEAKR on-orbit MBU share 1-7% (direct MBU cases 1/4/7%), Lee TID values as a reference table.
Unchanged: Micron/Petersen rates, 3D = k x planar (k = 0.6, 1, 1.8, 14), 3D 4-bit bursts with the word
spread across layers, 64-bit words, SEC-DED / DEC-TED, 60 min scrub, no interleaving.
The core library (`eccmc/`) is not modified; v1 scripts are untouched.

## Using the v1 code as it was on Dec 11

    git fetch origin v1-snapshot-2026-12-11
    git checkout v1-snapshot-2026-12-11

(or browse https://github.com/edsung-purdue/SMT_FinalProject/tree/v1-snapshot-2026-12-11)
