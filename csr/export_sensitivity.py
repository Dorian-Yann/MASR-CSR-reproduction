"""Export batch-size and PCA-dimension sensitivity tables."""
from pathlib import Path
import os
import json,numpy as np
ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])));RES=ROOT/'results';PAPER=ROOT/'paper'
def load(p):return json.loads((RES/p).read_text())
def metric(d,k):
 o=np.array([r['oa'] for r in d['results'][k]['rows']])*100
 return o.mean(),o.min(),o[-1]
names={'ip':'Indian Pines','pavia':'Pavia University','salinas':'Salinas'}
lines=['# Sensitivity analyses','','## Batch-size sensitivity at default severity 2','',
       '| Dataset | Batch size | Source mOA | MASR mOA | CSR mOA |','|---|---:|---:|---:|---:|']
for ds in names:
 for bs in [16,32,64,128]:
  if bs!=64:
   d=load(f'{ds}_batchsize{bs}_default_s2.json');a=metric(d,'source_s2');b=metric(d,'repair_batch_local_s2');c=metric(d,'repair_confidence_s2')
  else:
   a=metric(load(f'{ds}_spatial_pilot1024_s23.json' if ds!='salinas' else 'salinas_spatial_safe_repair_s23_1024.json'),'source_s2')
   b=metric(load(f'{ds}_spatial_default_batch_local_t1_1024.json' if ds=='ip' else 'pavia_batchsize64_masr_default_s2.json' if ds=='pavia' else 'salinas_spatial_safe_repair_s23_1024.json'),'repair_batch_local_s2')
   c=metric(load(f'{ds}_default_confidence1024.json' if ds!='salinas' else 'salinas_default_confidence_s12_1024.json'),'repair_confidence_s2')
  lines.append(f'| {names[ds]} | {bs} | {a[0]:.2f} | {b[0]:.2f} | {c[0]:.2f} |')
lines += ['','## Batch-size sensitivity on non-zero offset at severity 3','',
          '| Dataset | Batch size | Source offset OA | MASR offset OA | CSR offset OA |','|---|---:|---:|---:|---:|']
for ds in names:
 for bs in [16,32,64,128]:
  if bs!=64:
   d=load(f'{ds}_batchsize{bs}_offset_s3.json');a=metric(d,'source_s3');b=metric(d,'repair_batch_local_s3');c=metric(d,'repair_confidence_s3')
  elif ds=='ip':
   a=metric(load('ip_spatial_offset_ablation1024.json'),'source_s3');b=metric(load('ip_spatial_offset_batch_local_t1_1024.json'),'repair_batch_local_s3');c=metric(load('ip_offset_confidence1024.json'),'repair_confidence_s3')
  else:
   d=load(f'{ds}_batchsize64_offset_s3.json');a=metric(d,'source_s3');b=metric(d,'repair_batch_local_s3');c=metric(d,'repair_confidence_s3')
  lines.append(f'| {names[ds]} | {bs} | {a[1]:.2f} | {b[1]:.2f} | {c[1]:.2f} |')
lines += ['','## PCA-dimension sensitivity at default severity 2 (full streams)','',
          '| Dataset | PCA dimension | Source mOA | MASR mOA | CSR mOA |','|---|---:|---:|---:|---:|']
for ds in names:
 for dim in [15,30,60]:
  if dim!=30:
   d=load(f'{ds}_pca{dim}_full_s2.json');a=metric(d,'source_s2');b=metric(d,'repair_batch_local_s2');c=metric(d,'repair_confidence_s2')
  else:
   a=metric(load(f'{ds}_spatial_full_s23_key.json' if ds!='ip' else 'ip_spatial_full_main.json'),'source_s2')
   b=metric(load(f'{ds}_spatial_full_masr_safe.json'),'repair_batch_local_s2')
   c=metric(load(f'{ds}_spatial_full_csr.json'),'repair_confidence_s2')
  lines.append(f'| {names[ds]} | {dim} | {a[0]:.2f} | {b[0]:.2f} | {c[0]:.2f} |')
(PAPER/'sensitivity_tables.md').write_text('\n'.join(lines)+'\n')
print('Wrote sensitivity tables')
