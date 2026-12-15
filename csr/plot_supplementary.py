"""Supplementary backbone, source-seed, adaptation and paired-effect figures."""
from pathlib import Path
import os
import json
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])));RES=ROOT/'results';OUT=ROOT/'figures'
COL={'Source':'#666666','MASR':'#E69F00','CSR':'#0072B2','EATA':'#CC79A7','SAR':'#009E73','CoTTA':'#D55E00'}
names={'ip':'Indian Pines','pavia':'Pavia University','salinas':'Salinas'}
def load(p):return json.loads((RES/p).read_text())
def metric(d,k):
 o=np.array([r['oa'] for r in d['results'][k]['rows']])*100
 return o.mean(),o.min(),o[-1]
# Backbone generalization.
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
for ax,ds in zip(axes,names):
 d=load(f'{ds}_cnn2d_full.json');x=np.arange(3);w=.25
 for j,(method,key) in enumerate([('Source','source'),('MASR','repair_batch_local'),('CSR','repair_confidence')]):
  vals=[metric(d,f'{key}_s{s}')[0] for s in [1,2,3]]
  ax.bar(x+(j-1)*w,vals,w,label=method,color=COL[method])
 ax.set_xticks(x,['Severity 1','Severity 2','Severity 3']);ax.set_title(names[ds]);ax.set_ylim(0,90);ax.grid(axis='y',alpha=.25)
axes[0].set_ylabel('mOA (%)');handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,.1,1,1));fig.savefig(OUT/'backbone_generalization.pdf',bbox_inches='tight');fig.savefig(OUT/'backbone_generalization.png',dpi=400,bbox_inches='tight');plt.close(fig)
# Source-seed sensitivity.
base={}
for ds in names:
 main=load('ip_spatial_full_main.json' if ds=='ip' else f'{ds}_spatial_full_s23_key.json')
 csr=load(f'{ds}_spatial_full_csr.json')
 base[ds]=(main,csr)
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=False)
for ax,ds in zip(axes,names):
 main,csr=base[ds];x=np.arange(2);w=.32
 for j,(method,label) in enumerate([('source','Source'),('repair_confidence','CSR')]):
  vals=[metric(main if method=='source' else csr,f'{method}_s2')[0]]
  for seed in [346,347]:vals.append(metric(load(f'{ds}_spatial_s{seed}_stream_s2.json'),f'{method}_s2')[0])
  mean=np.mean(vals);std=np.std(vals,ddof=1)
  ax.bar(x[j],mean,w,yerr=std,capsize=4,color=COL[label],label=label)
 ax.set_xticks(x,['Source','CSR']);ax.set_title(names[ds]);ax.grid(axis='y',alpha=.25);ax.set_ylim(0,85)
axes[0].set_ylabel('mOA at severity 2 (%)');handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
fig.tight_layout(rect=(0,.1,1,1));fig.savefig(OUT/'source_seed_sensitivity.pdf',bbox_inches='tight');fig.savefig(OUT/'source_seed_sensitivity.png',dpi=400,bbox_inches='tight');plt.close(fig)
# Paired per-stage OA differences.
stats=json.loads((RES/'paired_statistics.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
for ax,ds in zip(axes,names):
 rows=[r for r in stats if r['dataset']==ds];vals=[r['oa_difference_pp'] for r in rows];colors=[COL['CSR'] if r['significant_holm_0_05'] else '#AAAAAA' for r in rows]
 ax.bar(range(6),vals,color=colors)
 ax.axhline(0,color='#333333',linewidth=.7);ax.set_xticks(range(6),['Clean','Gaussian','Stripe','Dead','Mixed','Clean'],rotation=25,ha='right');ax.set_title(names[ds]);ax.grid(axis='y',alpha=.25);ax.set_ylim(-12,60)
 for i,r in enumerate(rows):
  if r['significant_holm_0_05']:ax.text(i,vals[i]+(1.5 if vals[i]>=0 else -3),'*',ha='center',fontsize=13)
axes[0].set_ylabel('CSR − Source OA (pp)')
fig.tight_layout(rect=(0,.02,1,1));fig.savefig(OUT/'paired_stage_effects.pdf',bbox_inches='tight');fig.savefig(OUT/'paired_stage_effects.png',dpi=400,bbox_inches='tight');plt.close(fig)
print('supplementary figures written')
