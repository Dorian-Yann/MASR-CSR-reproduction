"""Export second-backbone, source-seed and EATA/SAR supplementary tables."""
from pathlib import Path
import os
import json
import numpy as np

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])));RES=ROOT/'results';PAPER=ROOT/'paper'

def load(p):return json.loads((RES/p).read_text())
def metric(data,key):
 o=np.array([r['oa'] for r in data['results'][key]['rows']])*100
 return o.mean(),o.min(),o[-1],o[0]-o[-1]
names={'ip':'Indian Pines','pavia':'Pavia University','salinas':'Salinas'}
lines=['# Supplementary experiment tables','','## 2D-CNN backbone generalization (full streams)','',
       '| Dataset | Severity | Source mOA | MASR mOA | CSR mOA | CSR Worst-OA |','|---|---:|---:|---:|---:|---:|']
for ds in names:
 d=load(f'{ds}_cnn2d_full.json')
 for s in [1,2,3]:
  a=metric(d,f'source_s{s}');b=metric(d,f'repair_batch_local_s{s}');c=metric(d,f'repair_confidence_s{s}')
  lines.append(f'| {names[ds]} | {s} | {a[0]:.2f} | {b[0]:.2f} | {c[0]:.2f} | {c[1]:.2f} |')
lines += ['','## SSFTT source-seed sensitivity at severity 2 (mean ± standard deviation)','',
          '| Dataset | Method | mOA (%) | Worst-OA (%) | Final clean OA (%) |','|---|---|---:|---:|---:|']
for ds in names:
 base_main=load('ip_spatial_full_main.json' if ds=='ip' else f'{ds}_spatial_full_s23_key.json')
 base_csr=load(f'{ds}_spatial_full_csr.json')
 for method,label in [('source','Source'),('repair_confidence','CSR')]:
  values=[metric(base_main if method=='source' else base_csr,f'{method}_s2')]
  for seed in [346,347]:
   values.append(metric(load(f'{ds}_spatial_s{seed}_stream_s2.json'),f'{method}_s2'))
  values=np.array(values)
  lines.append(f'| {names[ds]} | {label} | {values[:,0].mean():.2f} ± {values[:,0].std(ddof=1):.2f} | {values[:,1].mean():.2f} ± {values[:,1].std(ddof=1):.2f} | {values[:,2].mean():.2f} ± {values[:,2].std(ddof=1):.2f} |')
lines += ['','## EATA and SAR full-stream results','',
          '| Dataset | Severity | Method | mOA (%) | Worst-OA (%) | Final clean OA (%) | Clean Drop (pp) |','|---|---:|---|---:|---:|---:|---:|']
for ds in names:
 d=load(f'{ds}_eata_sar_full.json')
 for s in [1,2,3]:
  for method,label in [('eata','EATA'),('sar','SAR')]:
   a=metric(d,f'{method}_s{s}')
   lines.append(f'| {names[ds]} | {s} | {label} | {a[0]:.2f} | {a[1]:.2f} | {a[2]:.2f} | {a[3]:.2f} |')
(PAPER/'supplementary_tables.md').write_text('\n'.join(lines)+'\n')
print('Wrote supplementary tables')
