"""Generate paper figures only from saved experimental JSON results."""
from pathlib import Path
import os
import json
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
RES = ROOT / 'results'
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
COLORS = {'Source': '#666666', 'CoTTA': '#D55E00', 'MASR': '#E69F00', 'CSR': '#0072B2'}
MARKERS = {'Source': 'o', 'CoTTA': 's', 'MASR': '^', 'CSR': 'D'}

def load(name):
    return json.loads((RES / name).read_text())['results']

def stages(result, method, severity):
    return np.array([r['oa'] for r in result[f'{method}_s{severity}']['rows']]) * 100

# Main stage-wise curves.
base = {
    'ip': load('ip_spatial_full_main.json'),
    'pavia': {**load('pavia_spatial_full_s1.json'), **load('pavia_spatial_full_s23_key.json')},
    'salinas': {**load('salinas_spatial_full_main.json'), **load('salinas_spatial_full_s23_key.json')},
}
csr = {ds: load(f'{ds}_spatial_full_csr.json') for ds in base}
masr = {ds: load(f'{ds}_spatial_full_masr_safe.json') for ds in base}
names = {'ip': 'Indian Pines', 'pavia': 'Pavia University', 'salinas': 'Salinas'}
fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), sharex=True, sharey=True)
for row, ds in enumerate(base):
    for col, sev in enumerate([1, 2, 3]):
        ax = axes[row, col]
        series = {
            'Source': stages(base[ds], 'source', sev),
            'CoTTA': stages(base[ds], 'cotta', sev),
            'MASR': stages(masr[ds], 'repair_batch_local', sev),
            'CSR': stages(csr[ds], 'repair_confidence', sev),
        }
        for method, values in series.items():
            ax.plot(range(6), values, label=method, color=COLORS[method],
                    marker=MARKERS[method], markersize=4, linewidth=1.6 if method == 'CSR' else 1.2)
        ax.set_title(f'{names[ds]} — severity {sev}', fontsize=10)
        ax.set_xticks(range(6), ['Clean', 'Gaussian', 'Stripe', 'Dead', 'Mixed', 'Clean'], rotation=25, ha='right')
        ax.set_ylim(0, 100); ax.grid(axis='y', alpha=.25, linewidth=.5)
        if col == 0: ax.set_ylabel('OA (%)')
        if row == 2: ax.set_xlabel('Continual stage')
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
fig.tight_layout(rect=(0, .04, 1, 1))
fig.savefig(OUT / 'main_stage_oa.pdf', bbox_inches='tight')
fig.savefig(OUT / 'main_stage_oa.png', dpi=400, bbox_inches='tight')
plt.close(fig)

# Detection/reconstruction ablation and the high-severity conservative case.
ab = load('ip_spatial_ablation1024.json')
labels = ['Mask-aware\nmedian', 'Naive\nweighted', 'Mask-aware\nweighted', 'Source\nmean', 'Residual\nonly', 'Shape + zero\nrule']
keys = ['repair_all', 'repair_naive', 'repair_weighted', 'repair_source_mean', 'repair_residual_only', 'repair_shape_only']
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
x = np.arange(len(keys)); width = .25
for j, sev in enumerate([1, 2, 3]):
    values = [stages(ab, k, sev).mean() for k in keys]
    axes[0].bar(x + (j-1)*width, values, width, label=f'Severity {sev}', color=['#56B4E9', '#E69F00', '#CC79A7'][j])
axes[0].set_xticks(x, labels, fontsize=8); axes[0].set_ylabel('mOA (%)'); axes[0].set_ylim(0, 72)
axes[0].set_title('(a) Indian Pines ablation (1,024 samples)', fontsize=10)
axes[0].grid(axis='y', alpha=.25)
risk_methods = ['Source', 'MASR', 'CSR']
risk_values = [stages(base['salinas'], 'source', 3).mean(),
               stages(masr['salinas'], 'repair_batch_local', 3).mean(),
               stages(csr['salinas'], 'repair_confidence', 3).mean()]
risk_worst = [stages(base['salinas'], 'source', 3).min(),
              stages(masr['salinas'], 'repair_batch_local', 3).min(),
              stages(csr['salinas'], 'repair_confidence', 3).min()]
x = np.arange(3); width = .35
axes[1].bar(x-width/2, risk_values, width, label='mOA', color='#56B4E9')
axes[1].bar(x+width/2, risk_worst, width, label='Worst-OA', color='#D55E00')
axes[1].set_xticks(x, risk_methods); axes[1].set_ylim(0, 70); axes[1].set_ylabel('OA (%)')
axes[1].set_title('(b) Salinas severity 3 (full stream)', fontsize=10)
axes[1].grid(axis='y', alpha=.25)
for ax in axes:
    for container in ax.containers:
        ax.bar_label(container, fmt='%.1f', fontsize=6.3, padding=3,
                     rotation=90 if ax is axes[0] else 0)
h1, l1 = axes[0].get_legend_handles_labels()
h2, l2 = axes[1].get_legend_handles_labels()
fig.legend(h1 + h2, l1 + l2, loc='lower center', ncol=5, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, .09, 1, 1))
fig.savefig(OUT / 'ablation_and_risk.pdf', bbox_inches='tight')
fig.savefig(OUT / 'ablation_and_risk.png', dpi=400, bbox_inches='tight')
plt.close(fig)

# Two-cycle drift.
cycle = {'ip': load('ip_spatial_cycles2.json'), 'pavia': load('pavia_spatial_cycles2_merged.json')}
csr_cycle = {ds: load(f'{ds}_csr_cycles2.json') for ds in cycle}
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
for ax, ds in zip(axes, cycle):
    series = {
        'Source': np.array([r['oa'] for r in cycle[ds]['source_s1']['rows']])*100,
        'CoTTA': np.array([r['oa'] for r in cycle[ds]['cotta_s1']['rows']])*100,
        'MASR': np.array([r['oa'] for r in cycle[ds]['repair_all_s1']['rows']])*100,
        'CSR': np.array([r['oa'] for r in csr_cycle[ds]['repair_confidence_s1']['rows']])*100,
    }
    for method, values in series.items():
        ax.plot(range(12), values, label=method, color=COLORS[method], marker=MARKERS[method], markersize=3.5,
                linewidth=1.6 if method == 'CSR' else 1.2)
    ax.axvline(5.5, color='#999999', linestyle='--', linewidth=.8)
    ax.set_xticks(range(12), [str(i+1) for i in range(12)])
    ax.set_xlabel('Stage index (two cycles)'); ax.set_title(names[ds], fontsize=10)
    ax.grid(axis='y', alpha=.25); ax.set_ylim(0, 100)
axes[0].set_ylabel('OA (%)')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
fig.tight_layout(rect=(0, .08, 1, 1))
fig.savefig(OUT / 'long_term_drift.pdf', bbox_inches='tight')
fig.savefig(OUT / 'long_term_drift.png', dpi=400, bbox_inches='tight')
plt.close(fig)
print('Figures written to', OUT)
