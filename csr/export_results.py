"""Export audit-friendly tables directly from final JSON result files."""
from pathlib import Path
import os
import csv
import json
import numpy as np

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
RES = ROOT / 'results'
PAPER = ROOT / 'paper'
PAPER.mkdir(exist_ok=True)

def read(name):
    return json.loads((RES / name).read_text())

base = {
    'Indian Pines': read('ip_spatial_full_main.json'),
    'Pavia University': {**read('pavia_spatial_full_s1.json'), 'results': {**read('pavia_spatial_full_s1.json')['results'], **read('pavia_spatial_full_s23_key.json')['results']}},
    'Salinas': {**read('salinas_spatial_full_main.json'), 'results': {**read('salinas_spatial_full_main.json')['results'], **read('salinas_spatial_full_s23_key.json')['results']}},
}
masr = {ds: read(f'{short}_spatial_full_masr_safe.json') for ds, short in [('Indian Pines','ip'),('Pavia University','pavia'),('Salinas','salinas')]}
csr = {ds: read(f'{short}_spatial_full_csr.json') for ds, short in [('Indian Pines','ip'),('Pavia University','pavia'),('Salinas','salinas')]}
rows = []
for ds in base:
    for sev in [1,2,3]:
        methods = {
            'Source': (base[ds], 'source'),
            'CELA': (base[ds], 'cela'),
            'Tent': (base[ds], 'tent'),
            'CoTTA': (base[ds], 'cotta'),
            'CELA-Repair': (base[ds], 'cela_repair'),
            'Joint-Repair': (base[ds], 'repair_all'),
            'MASR': (masr[ds], 'repair_batch_local'),
            'CSR': (csr[ds], 'repair_confidence'),
        }
        for method, (data, key) in methods.items():
            result_key = f'{key}_s{sev}'
            if result_key not in data['results']:
                continue
            result = data['results'][result_key]
            oa = np.array([r['oa'] for r in result['rows']])
            stats = result['stats']
            rows.append({
                'dataset': ds, 'severity': sev, 'method': method,
                'mOA_pct': 100*oa.mean(), 'worst_OA_pct': 100*oa.min(),
                'final_clean_OA_pct': 100*oa[-1], 'clean_drop_pp': 100*(oa[0]-oa[-1]),
                'dead_OA_pct': 100*oa[3], 'mixed_OA_pct': 100*oa[4],
                'seconds': stats['seconds'], 'updates': stats['updates'],
                'anomalous': stats['anomalous'], 'fallback': stats['fallback'],
                'num_test': data['num_test'],
            })
with (RES / 'main_metrics.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

lines = ['# Auto-generated result tables', '', 'All values are computed directly from `results/main_metrics.csv`.', '']
for sev in [1,2,3]:
    lines += [f'## Severity {sev}', '', '| Dataset | Method | mOA (%) | Worst-OA (%) | Final clean OA (%) | Clean Drop (pp) |', '|---|---|---:|---:|---:|---:|']
    for ds in base:
        for method in ['Source','CELA','Tent','CoTTA','CELA-Repair','Joint-Repair','MASR','CSR']:
            selected = [r for r in rows if r['dataset']==ds and r['severity']==sev and r['method']==method]
            if selected:
                r = selected[0]
                lines.append(f"| {ds} | {method} | {r['mOA_pct']:.2f} | {r['worst_OA_pct']:.2f} | {r['final_clean_OA_pct']:.2f} | {r['clean_drop_pp']:.2f} |")
    lines.append('')
(PAPER / 'results_tables.md').write_text('\n'.join(lines))
print('Wrote', RES / 'main_metrics.csv', 'and', PAPER / 'results_tables.md')
