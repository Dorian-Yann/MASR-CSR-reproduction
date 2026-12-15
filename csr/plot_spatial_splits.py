"""Plot the exact saved spatial splits used in the experiments."""
from pathlib import Path
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / 'csr'))
from spatial_protocol import load_scene

OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
items = [
    ('Indian Pines', 'ip', 'ip_spatial_s345'),
    ('Pavia University', 'pavia', 'pavia_spatial_s345'),
    ('Salinas', 'salinas', 'salinas_spatial_s345'),
]
fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.2))
# 0 background, 1 excluded labeled/buffer, 2 test, 3 source train
cmap = ListedColormap(['#FFFFFF', '#E5E7EB', '#56B4E9', '#D55E00'])
for ax, (title, dataset, run) in zip(axes, items):
    _, labels = load_scene(dataset)
    split = np.load(ROOT / 'runs' / run / 'split.npz')
    coords, y = split['coords'], split['y']
    train_idx, test_idx = split['train_idx'], split['test_idx']
    canvas = np.zeros(labels.shape, dtype=np.uint8)
    labeled = labels > 0
    canvas[labeled] = 1
    canvas[coords[test_idx, 0], coords[test_idx, 1]] = 2
    canvas[coords[train_idx, 0], coords[train_idx, 1]] = 3
    ax.imshow(canvas, cmap=cmap, vmin=0, vmax=3, interpolation='nearest')
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
legend = [
    Patch(facecolor='#FFFFFF', edgecolor='#AAAAAA', label='Background'),
    Patch(facecolor='#E5E7EB', label='Excluded / buffer'),
    Patch(facecolor='#56B4E9', label='Test centers'),
    Patch(facecolor='#D55E00', label='Source centers'),
]
fig.legend(handles=legend, loc='lower center', ncol=4, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(OUT / 'spatial_splits.pdf', bbox_inches='tight')
fig.savefig(OUT / 'spatial_splits.png', dpi=400, bbox_inches='tight')
print(OUT / 'spatial_splits.pdf')
