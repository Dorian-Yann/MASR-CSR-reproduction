"""Paired McNemar analysis: learned (MSAE) versus neighbor-median repair.

Reads prediction-saving runs (results/{ds}_msae_paired_s2.json) that contain
source, repair_all (median estimator) and masr_msae predictions on identical
test samples at severity 2, and reports per-stage McNemar p-values with Holm
correction plus Wilson intervals, mirroring the paper's statistical protocol.
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
records = []
for ds in ['ip', 'salinas']:
    data = json.loads((ROOT / 'results' / f'{ds}_msae_paired_s2.json').read_text())
    median = data['results']['repair_all_s2']
    msae = data['results']['masr_msae_s2']
    y = np.array(median['test_y'])
    for stage, (mp, tp) in enumerate(zip(median['predictions'], msae['predictions'])):
        mp, tp = np.array(mp), np.array(tp)
        b = int(np.sum((mp == y) & (tp != y)))  # median only correct
        cc = int(np.sum((mp != y) & (tp == y)))  # msae only correct
        p = float(binomtest(min(b, cc), b + cc, 0.5).pvalue) if b + cc else 1.0
        n = len(y)
        lo, hi = proportion_confint(int(np.sum(tp == y)), n, alpha=.05, method='wilson')
        records.append({'dataset': ds, 'stage': stage, 'kind': median['rows'][stage]['kind'],
                        'n': n, 'median_only_correct': b, 'msae_only_correct': cc,
                        'oa_difference_pp': 100 * float(np.mean(tp == y) - np.mean(mp == y)),
                        'p_mcnemar': p,
                        'msae_wilson_low': float(lo), 'msae_wilson_high': float(hi)})
order = np.argsort([r['p_mcnemar'] for r in records])
m = len(records)
running = 0.0
for rank, index in enumerate(order, 1):
    running = max(running, (m - rank + 1) * records[index]['p_mcnemar'])
    records[index]['p_holm'] = min(1.0, running)
for r in records:
    r['significant_holm_0_05'] = bool(r['p_holm'] < .05)
(ROOT / 'results' / 'msae_paired_statistics.json').write_text(json.dumps(records, indent=2))
names = {'ip': 'Indian Pines', 'salinas': 'Salinas'}
lines = ['# MSAE versus neighbor-median repair: paired statistics', '',
         'McNemar tests compare masr_msae and repair_all on identical samples at severity 2. '
         'P-values are Holm-adjusted across 12 stage-wise tests. Wilson intervals are 95% intervals for MSAE stage OA.', '',
         '| Dataset | Stage | Median-only correct | MSAE-only correct | dOA (pp) | Holm p | MSAE 95% Wilson OA (%) |',
         '|---|---|---:|---:|---:|---:|---:|']
for r in records:
    lines.append(f"| {names[r['dataset']]} | {r['kind']} | {r['median_only_correct']} | {r['msae_only_correct']} | "
                 f"{r['oa_difference_pp']:.2f} | {r['p_holm']:.3g} | "
                 f"{100*r['msae_wilson_low']:.2f}-{100*r['msae_wilson_high']:.2f} |")
(ROOT / 'paper' / 'msae_paired_statistics.md').write_text('\n'.join(lines) + '\n')
print('significant stages', sum(r['significant_holm_0_05'] for r in records), '/', m)
