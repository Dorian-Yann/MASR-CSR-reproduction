"""Vector overview of source-referenced mask-aware spectral reconstruction."""
from pathlib import Path
import os
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_ROOT = Path(os.environ.get('CSR_OUT_ROOT', str(Path(__file__).resolve().parents[1])))
OUT = OUT_ROOT / 'figures'
OUT.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(10.2, 4.4))
ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis('off')

def box(x, y, w, h, text, color, fontsize=9):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.05',
                       linewidth=0.9, edgecolor='#333333', facecolor=color)
    ax.add_patch(p)
    ax.text(x+w/2, y+h/2, text, ha='center', va='center', fontsize=fontsize)
    return p

def arrow(x1, y1, x2, y2, style='-|>'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=11, linewidth=1.0, color='#333333'))

ax.text(0.15, 5.55, 'Offline source stage', fontsize=11, weight='bold')
box(0.2, 4.25, 2.0, 0.85, 'Spatially isolated\nlabeled source patches', '#E8F1F8')
box(3.0, 4.25, 2.2, 0.85, 'Source band statistics\n+ fixed PCA', '#E8F1F8')
box(6.0, 4.25, 2.0, 0.85, 'Train SSFTT\nsource classifier', '#E8F1F8')
box(9.0, 4.25, 2.5, 0.85, 'Store model, PCA and\ncompact source statistics', '#E8F1F8')
for x in [2.2, 5.2, 8.0]: arrow(x, 4.675, x+0.8, 4.675)

# two lines: the single-line version ran into the vertical arrow at x=4.1
ax.text(0.15, 3.78, 'Continual online stage', fontsize=11, weight='bold')
ax.text(0.15, 3.48, '(each incoming batch)', fontsize=11, weight='bold')
box(0.2, 1.65, 1.65, 0.95, 'Corrupted raw\nHSI patches', '#F7E8E4')
box(2.35, 1.65, 2.0, 0.95, 'Residual + shape\n+ dead-band detection', '#F7E8E4')
box(4.85, 1.65, 1.55, 0.95, 'Band-level\nanomaly mask', '#F7E8E4')
box(6.9, 1.65, 2.05, 0.95, 'Mask-aware neighbor\nmedian reconstruction', '#E5F3EA')
box(9.45, 1.65, 1.15, 0.95, 'Fixed\nPCA', '#E8F1F8')
box(11.0, 1.65, 0.85, 0.95, 'SSFTT\nprediction', '#E5F3EA', fontsize=8)
for a,b in [(1.85,2.35),(4.35,4.85),(6.4,6.9),(8.95,9.45),(10.6,11.0)]:
    arrow(a, 2.125, b, 2.125)
arrow(4.1, 4.25, 4.1, 2.75)
ax.text(4.22, 3.05, 'frozen reference statistics', fontsize=8, color='#444444')
arrow(10.25, 4.25, 10.25, 2.75)
ax.text(10.37, 3.05, 'no target refitting', fontsize=8, color='#444444')
ax.text(6.0, 0.7, 'No target labels or target-statistic fitting; the model state is not reset between degradation stages.',
        ha='center', fontsize=9, color='#333333')
fig.tight_layout()
fig.savefig(OUT / 'method_pipeline.pdf', bbox_inches='tight')
fig.savefig(OUT / 'method_pipeline.png', dpi=400, bbox_inches='tight')
print(OUT / 'method_pipeline.pdf')
