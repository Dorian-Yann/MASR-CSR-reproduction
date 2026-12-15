"""Plot batch-size and PCA-dimension sensitivity from final JSON results."""
from pathlib import Path
import os
import json,numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])));RES=ROOT/'results';OUT=ROOT/'figures'
names={'ip':'Indian Pines','pavia':'Pavia University','salinas':'Salinas'}
COL={'Source':'#666666','MASR':'#E69F00','CSR':'#0072B2'}
def load(p):return json.loads((RES/p).read_text())
def oa(d,k,stage=1):return 100*d['results'][k]['rows'][stage]['oa']
def get(ds,kind,bs):
 if kind=='default':
  d=load(f'{ds}_batchsize{bs}_default_s2.json');return [oa(d,'source_s2',1).mean() if False else 100*np.mean([r['oa'] for r in d['results']['source_s2']['rows']]),100*np.mean([r['oa'] for r in d['results']['repair_batch_local_s2']['rows']]),100*np.mean([r['oa'] for r in d['results']['repair_confidence_s2']['rows']])]
 if bs==64 and ds=='ip':
  a=load('ip_spatial_offset_ablation1024.json');b=load('ip_spatial_offset_batch_local_t1_1024.json');c=load('ip_offset_confidence1024.json')
  return [oa(a,'source_s3',1),oa(b,'repair_batch_local_s3',1),oa(c,'repair_confidence_s3',1)]
 d=load(f'{ds}_batchsize{bs}_offset_s3.json');return [oa(d,'source_s3',1),oa(d,'repair_batch_local_s3',1),oa(d,'repair_confidence_s3',1)]
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
for ax,ds in zip(axes,names):
 for j,m in enumerate(['Source','MASR','CSR']):
  vals=[get(ds,'offset',bs)[j] for bs in [16,32,64,128]]
  ax.plot([16,32,64,128],vals,marker='o',label=m,color=COL[m])
 ax.set_title(names[ds]);ax.set_xticks([16,32,64,128]);ax.set_xlabel('Batch size');ax.grid(alpha=.25)
axes[0].set_ylabel('Offset-stage OA (%)');handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,.1,1,1));fig.savefig(OUT/'batch_offset_sensitivity.pdf',bbox_inches='tight');fig.savefig(OUT/'batch_offset_sensitivity.png',dpi=400,bbox_inches='tight');plt.close(fig)
# PCA bars
fig,axes=plt.subplots(1,3,figsize=(11,3.8),sharey=True)
for ax,ds in zip(axes,names):
 x=np.arange(3);w=.25
 for j,m in enumerate(['Source','MASR','CSR']):
  vals=[]
  for dim in [15,30,60]:
   if dim==60:d=load(f'{ds}_pca60_full_s2.json');vals.append(100*np.mean([r['oa'] for r in d['results'][{'Source':'source','MASR':'repair_batch_local','CSR':'repair_confidence'}[m]+'_s2']['rows']]))
   elif dim==15:d=load(f'{ds}_pca15_full_s2.json');vals.append(100*np.mean([r['oa'] for r in d['results'][{'Source':'source','MASR':'repair_batch_local','CSR':'repair_confidence'}[m]+'_s2']['rows']]))
   else:
    f={'Source':f'{ds}_spatial_full_s23_key.json' if ds!='ip' else 'ip_spatial_full_main.json','MASR':f'{ds}_spatial_full_masr_safe.json','CSR':f'{ds}_spatial_full_csr.json'}[m];d=load(f);vals.append(100*np.mean([r['oa'] for r in d['results'][{'Source':'source','MASR':'repair_batch_local','CSR':'repair_confidence'}[m]+'_s2']['rows']]))
  ax.bar(x+(j-1)*w,vals,w,label=m,color=COL[m])
 ax.set_xticks(x,['15','30','60']);ax.set_title(names[ds]);ax.set_xlabel('PCA dimension');ax.grid(axis='y',alpha=.25);ax.set_ylim(0,90)
axes[0].set_ylabel('mOA (%)');handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,.1,1,1));fig.savefig(OUT/'pca_sensitivity.pdf',bbox_inches='tight');fig.savefig(OUT/'pca_sensitivity.png',dpi=400,bbox_inches='tight');plt.close(fig)
print('sensitivity figures written')
