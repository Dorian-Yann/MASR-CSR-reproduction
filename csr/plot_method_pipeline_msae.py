"""Vector pipeline figure for the upgraded manuscript: two repair estimators.

Offline: source statistics + PCA + classifier + MSAE pretraining (source only).
Online: detection -> mask -> two parallel estimators (median baseline / MSAE)
-> frozen inference -> confidence/risk gate -> prediction.
"""
from pathlib import Path
import os
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)

C_SRC = '#E8F1F8'   # frozen / source
C_ONL = '#F7E8E4'   # online spectral domain
C_LRN = '#EFE6F7'   # learned (MSAE)
C_PRED = '#E5F3EA'  # prediction

fig, ax = plt.subplots(figsize=(13.4, 7.0))
ax.set_xlim(0, 13.4)
ax.set_ylim(0, 7.4)
ax.axis('off')


def box(x, y, w, h, text, color, fontsize=9, weight='normal'):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.05',
                       linewidth=0.9, edgecolor='#333333', facecolor=color)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fontsize, weight=weight)
    return p


def arrow(x1, y1, x2, y2, dashed=False, label=None, lx=0.0, ly=0.12, color='#333333'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                                 mutation_scale=11, linewidth=1.0,
                                 linestyle='--' if dashed else '-', color=color))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, fontsize=8,
                color='#444444', ha='center')


# ---------------- offline stage ----------------
ax.text(0.15, 7.05, 'Offline source stage  (source pixels only, before the stream)',
        fontsize=11, weight='bold')
box(0.2, 5.55, 2.3, 1.0, 'Labeled source patches\n(spatially isolated)', C_SRC)
box(3.1, 5.55, 2.4, 1.0, 'Source band statistics\n+ fixed PCA', C_SRC)
box(6.1, 5.55, 2.3, 1.0, 'Train SSFTT\nsource classifier $f_\\theta$', C_SRC)
box(9.0, 5.55, 3.1, 1.0, 'Pretrain MSAE reconstructor\n(unlabeled source pixels,\ndetector-aligned masks)', C_LRN, fontsize=8.5)
arrow(2.5, 6.05, 3.1, 6.05)
arrow(5.5, 6.05, 6.1, 6.05)
arrow(8.4, 6.05, 9.0, 6.05, dashed=True, label='pixels + stats')

bar = FancyBboxPatch((0.2, 4.78), 11.9, 0.5, boxstyle='round,pad=0.04,rounding_size=0.05',
                     linewidth=0.9, edgecolor='#33566C', facecolor='#33566C')
ax.add_patch(bar)
ax.text(6.15, 5.03, 'Frozen source references:  $f_\\theta$  ·  PCA  ·  band statistics  ·  MSAE   —   no target refitting',
        ha='center', va='center', fontsize=9.5, color='white', weight='bold')
arrow(4.3, 5.55, 4.3, 5.30)
arrow(7.25, 5.55, 7.25, 5.30)
arrow(10.55, 5.55, 10.55, 5.30)

# ---------------- online stage ----------------
ax.text(0.15, 4.38, 'Continual online stage  (each incoming batch)', fontsize=11, weight='bold')
box(0.2, 2.6, 1.8, 1.0, 'Corrupted raw\nHSI patches', C_ONL)
box(2.5, 2.6, 2.0, 1.0, 'Source-referenced\ndetection\n(residual + shape + dead)', C_ONL, fontsize=8.5)
box(5.0, 2.6, 1.5, 1.0, 'Anomaly\nmask $M_i$', C_ONL)
box(7.0, 3.25, 2.3, 0.85, 'Neighbor-median estimator\n(baseline, offsets ±1 ±2)', C_ONL, fontsize=8.5)
box(7.0, 2.05, 2.3, 0.85, 'MSAE learned reconstructor\n(mask token; no corrupt inputs)', C_LRN, fontsize=8.5, weight='bold')
box(9.8, 2.6, 1.5, 1.0, 'Repaired patch\n$\\tilde{X}_i$\n(masked entries only)', C_ONL, fontsize=8.5)
box(11.7, 2.6, 1.5, 1.0, 'Frozen\ninference\n(PCA + $f_\\theta$)', C_SRC, fontsize=8.5)

arrow(2.0, 3.1, 2.5, 3.1)
arrow(4.5, 3.1, 5.0, 3.1)
arrow(6.5, 3.3, 7.0, 3.67)
arrow(6.5, 2.9, 7.0, 2.47)
arrow(9.3, 3.67, 9.8, 3.25)
arrow(9.3, 2.47, 9.8, 2.95)
arrow(11.3, 3.1, 11.7, 3.1)

# frozen references down to detection / repair / inference
arrow(4.3, 4.78, 3.5, 3.62, dashed=True, color='#33566C')
arrow(10.55, 4.78, 8.15, 4.12, dashed=True, color='#33566C')
arrow(12.4, 4.78, 12.4, 3.62, dashed=True, color='#33566C')

# gate + prediction
box(8.6, 0.75, 2.4, 0.95, 'Confidence / risk gate\n$q_i \\geq \\bar{q}_i - \\tau$  ?', C_PRED, fontsize=9)
box(11.6, 0.75, 1.6, 0.95, 'Prediction\n$\\hat{y}_i$', C_PRED)
arrow(12.4, 2.6, 12.4, 1.25, label='raw + repaired confidences', lx=-2.15, ly=-0.72)
arrow(11.0, 1.22, 11.6, 1.22)
ax.text(9.8, 0.35, 'MASR: always accept repaired  ·  CSR: $\\tau=0$  ·  CSR$_{risk}$: $\\tau>0$ (cost margin)',
        fontsize=8, color='#444444', ha='center')
ax.text(0.15, 0.35, 'No target labels or target-statistic fitting; model state never reset between degradation stages.',
        fontsize=8.5, color='#555555', style='italic')

# legend
for x, col, lab in [(7.0, C_SRC, 'frozen / source'), (8.35, C_ONL, 'online spectral'),
                    (9.85, C_LRN, 'learned (MSAE)'), (11.35, C_PRED, 'prediction')]:
    ax.add_patch(FancyBboxPatch((x, 7.12), 0.22, 0.16, boxstyle='round,pad=0.02',
                                linewidth=0.7, edgecolor='#333333', facecolor=col))
    ax.text(x + 0.28, 7.2, lab, fontsize=8, va='center')

fig.tight_layout()
fig.savefig(OUT / 'method_pipeline_msae.pdf', bbox_inches='tight')
fig.savefig(OUT / 'method_pipeline_msae.png', dpi=400, bbox_inches='tight')
print(OUT / 'method_pipeline_msae.pdf')
