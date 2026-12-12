"""Save in scripts/v2/ beside v2_rates_and_ecc.py and run with Python.
Uses original Micron rates, ECC configurations and compound Poisson PMF.
The Micron SBU-derived rate is used as a proxy for the total bit upset rate;
f is the fraction of
all upset events that cause two distinct errors within one codeword.
Layer weights and f values are hypothetical, not measured 3D DRAM data.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from v2_rates_and_ecc import planar_sources, pmf_word, SIMPLE, ADVANCED, T_OF, LA, SCRUB_H

MODELS = {
    'Planar': ([1.0], 0.01),
    'A': ([1.0, 1.0, 1.0], 0.01),
    'B': ([1.0, 1.0, 1.0], 0.07),
    'C': ([1.0, 0.6, 1.0], 0.01),
    'D': ([1.0, 0.6, 0.4, 0.4, 0.6, 1.0], 0.01),
}


def evaluate():
    sources, _ = planar_sources()
    base = sources['Micron DDR4 (Petersen)']
    days = SCRUB_H / 24
    rows = []
    for model, (weights, f) in MODELS.items():
        # Equal-capacity layers; fractional word counts are expected-value weights.
        words_per_layer = LA / len(weights)
        for orbit in ('LEO', 'GEO'):
            for code in (SIMPLE, ADVANCED):
                n, t = code.n, T_OF[code.name]
                corrected = uncorrectable = 0.0
                sbu_total = mbu_total = 0.0
                for w in weights:
                    R = base[orbit] * w
                    sbu = R * (1 - f) / (1 + f)
                    mbu = R * f / (1 + f)
                    np.testing.assert_allclose(sbu + 2 * mbu, R, rtol=1e-12, atol=0)
                    pmf = pmf_word(sbu * n * days, mbu * n * days, 2)
                    corrected += words_per_layer * pmf[1:t+1].sum() / days
                    uncorrectable += words_per_layer * pmf[t+1:].sum() / days
                    sbu_total += sbu * n * words_per_layer
                    mbu_total += mbu * n * words_per_layer
                rows.append({'model': model, 'orbit': orbit, 'ECC': code.name,
                             'layers': len(weights), 'weights': str(weights),
                             'MBU event fraction': f, 'mean sensitivity': np.mean(weights),
                             'scrub hours': SCRUB_H,
                             'SBU events/bit/day': sbu_total / (LA*n),
                             'MBU events/bit/day': mbu_total / (LA*n),
                             'raw bit upsets/bit/day': (sbu_total+2*mbu_total)/(LA*n),
                             'raw bit upsets/day incl check bits': sbu_total+2*mbu_total,
                             'corrected words/day': corrected,
                             'uncorrectable words/day': uncorrectable})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    df = evaluate()
    metrics = ['raw bit upsets/bit/day', 'corrected words/day', 'uncorrectable words/day']
    p = df[df.model == 'Planar'].set_index(['orbit','ECC'])[metrics]
    a = df[df.model == 'A'].set_index(['orbit','ECC'])[metrics]
    np.testing.assert_allclose(p, a, rtol=1e-12, atol=0)
    b = df[df.model == 'B'].set_index(['orbit','ECC'])
    np.testing.assert_allclose(p[metrics[0]], b[metrics[0]], rtol=1e-12, atol=0)
    out = Path(__file__).resolve().parents[2] / 'results' / 'proposal_assumptions_fixed_bits.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df[['model','orbit','ECC','raw bit upsets/bit/day','uncorrectable words/day']].to_string(index=False))
    print(f'Wrote {out}')
