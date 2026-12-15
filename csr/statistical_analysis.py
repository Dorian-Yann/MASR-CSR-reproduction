"""Paired per-stage McNemar analysis with Holm correction and Wilson intervals."""
from pathlib import Path
import os
import json
import numpy as np
from scipy.stats import binomtest
from statsmodels.stats.proportion import proportion_confint

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
records = []
for ds in ['ip', 'pavia', 'salinas']:
    data = json.loads((ROOT / 'results' / f'{ds}_paired_s2.json').read_text())
    source = data['results']['source_s2']
    csr = data['results']['repair_confidence_s2']
    y = np.array(source['test_y'])
    for stage, (sp, cp) in enumerate(zip(source['predictions'], csr['predictions'])):
        sp, cp = np.array(sp), np.array(cp)
        b = int(np.sum((sp == y) & (cp != y)))
        c = int(np.sum((sp != y) & (cp == y)))
        p = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
        n = len(y)
        lo, hi = proportion_confint(int(np.sum(cp == y)), n, alpha=.05, method='wilson')
        records.append({'dataset': ds, 'stage': stage, 'kind': source['rows'][stage]['kind'],
                        'n': n, 'source_only_correct': b, 'csr_only_correct': c,
                        'oa_difference_pp': 100 * float(np.mean(cp == y) - np.mean(sp == y)),
                        'p_mcnemar': p, 'csr_wilson_low': float(lo), 'csr_wilson_high': float(hi)})
# Holm correction across all 18 pre-specified stage tests.
order = np.argsort([r['p_mcnemar'] for r in records])
m = len(records)
running = 0.0
for rank, index in enumerate(order, 1):
    running = max(running, (m - rank + 1) * records[index]['p_mcnemar'])
    records[index]['p_holm'] = min(1.0, running)
for r in records:
    r['significant_holm_0_05'] = bool(r['p_holm'] < .05)
(ROOT / 'results' / 'paired_statistics.json').write_text(json.dumps(records, indent=2))
names = {'ip': 'Indian Pines', 'pavia': 'Pavia University', 'salinas': 'Salinas'}
lines = ['# Paired statistical analysis', '',
         'McNemar tests compare Source and CSR on identical samples at severity 2. '
         'P-values are Holm-adjusted across 18 stage-wise tests. Wilson intervals are 95% intervals for CSR stage OA.', '',
         '| Dataset | Stage | Source-only correct | CSR-only correct | ΔOA (pp) | Holm p | CSR 95% Wilson OA (%) |',
         '|---|---|---:|---:|---:|---:|---:|']
for r in records:
    lines.append(f"| {names[r['dataset']]} | {r['kind']} | {r['source_only_correct']} | {r['csr_only_correct']} | {r['oa_difference_pp']:.2f} | {r['p_holm']:.3g} | {100*r['csr_wilson_low']:.2f}–{100*r['csr_wilson_high']:.2f} |")
(ROOT / 'paper' / 'paired_statistics.md').write_text('\n'.join(lines) + '\n')
print('significant stages', sum(r['significant_holm_0_05'] for r in records), '/', m)
