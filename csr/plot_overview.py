"""Compact summary figure for presentation and manuscript overview."""
from pathlib import Path
import os
import csv,numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
rows=list(csv.DictReader((ROOT/'results/main_metrics.csv').open()))
methods=['Source','CoTTA','MASR','CSR'];labels=['Source','CoTTA','MASR','CSR'];colors=['#666666','#D55E00','#E69F00','#0072B2']
means=[np.mean([float(r['mOA_pct']) for r in rows if r['method']==m]) for m in methods]
fig,ax=plt.subplots(figsize=(8.8,3.8))
x=np.arange(4);bars=ax.bar(x,means,color=colors,width=.58)
ax.set_xticks(x,labels);ax.set_ylabel('Mean mOA over nine SSFTT settings (%)');ax.set_ylim(0,65);ax.grid(axis='y',alpha=.25)
for b,v in zip(bars,means):ax.text(b.get_x()+b.get_width()/2,v+1,f'{v:.2f}',ha='center',fontsize=11)
fig.tight_layout();fig.savefig(ROOT/'figures/overview_moa.pdf',bbox_inches='tight');fig.savefig(ROOT/'figures/overview_moa.png',dpi=400,bbox_inches='tight')
print(means)
