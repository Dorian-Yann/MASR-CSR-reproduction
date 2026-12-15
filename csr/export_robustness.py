"""Export repeated-seed and alternate-order robustness tables from final runs."""
from pathlib import Path
import os
import json
import numpy as np

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
RES = ROOT / 'results'
PAPER = ROOT / 'paper'

def load(name):
    return json.loads((RES/name).read_text())

def metric(data, key):
    oa = np.array([r['oa'] for r in data['results'][key]['rows']])
    return {'mOA':100*oa.mean(), 'worst':100*oa.min(), 'final':100*oa[-1], 'drop':100*(oa[0]-oa[-1])}

seed345 = {
    'ip': {
        'source': load('ip_spatial_pilot1024_s23.json'),
        'repair_confidence': load('ip_default_confidence1024.json')},
    'pavia': {
        'source': load('pavia_spatial_pilot1024_s23.json'),
        'repair_confidence': load('pavia_default_confidence1024.json')},
    'salinas': {
        'source': load('salinas_spatial_safe_repair_s23_1024.json'),
        'repair_confidence': load('salinas_default_confidence_s12_1024.json')},
}
names = {'ip':'Indian Pines','pavia':'Pavia University','salinas':'Salinas'}
lines = ['# Auto-generated robustness tables', '', '## Repeated corruption seeds at severity 2 (1,024 samples per run)', '',
         '| Dataset | Method | mOA mean ± std (%) | Worst-OA mean ± std (%) | Final clean OA mean ± std (%) |',
         '|---|---|---:|---:|---:|']
for ds in seed345:
    for method, label in [('source','Source'),('repair_confidence','CSR')]:
        values = [metric(seed345[ds][method], f'{method}_s2')]
        for seed in [346,347]:
            values.append(metric(load(f'{ds}_repeat_s2_seed{seed}.json'), f'{method}_s2'))
        lines.append(f"| {names[ds]} | {label} | {np.mean([v['mOA'] for v in values]):.2f} ± {np.std([v['mOA'] for v in values],ddof=1):.2f} | {np.mean([v['worst'] for v in values]):.2f} ± {np.std([v['worst'] for v in values],ddof=1):.2f} | {np.mean([v['final'] for v in values]):.2f} ± {np.std([v['final'] for v in values],ddof=1):.2f} |")
lines += ['', '## Alternate order at severity 2 (clean → dead → Gaussian → mixed → stripe → clean)', '',
          '| Dataset | Method | mOA (%) | Worst-OA (%) | Final clean OA (%) | Clean Drop (pp) |', '|---|---|---:|---:|---:|---:|']
for ds in names:
    data = load(f'{ds}_alternate_order_s2.json')
    for method,label in [('source','Source'),('cotta','CoTTA'),('repair_confidence','CSR')]:
        v=metric(data,f'{method}_s2')
        lines.append(f"| {names[ds]} | {label} | {v['mOA']:.2f} | {v['worst']:.2f} | {v['final']:.2f} | {v['drop']:.2f} |")
lines += ['', '## CSR two-cycle stream at severity 1 (1,024 samples)', '',
          '| Dataset | mOA (%) | Worst-OA (%) | Final clean OA (%) | Clean Drop (pp) |', '|---|---:|---:|---:|---:|']
for ds in names:
    v=metric(load(f'{ds}_csr_cycles2.json'),'repair_confidence_s1')
    lines.append(f"| {names[ds]} | {v['mOA']:.2f} | {v['worst']:.2f} | {v['final']:.2f} | {v['drop']:.2f} |")
(PAPER/'robustness_tables.md').write_text('\n'.join(lines)+'\n')
print('Wrote',PAPER/'robustness_tables.md')
