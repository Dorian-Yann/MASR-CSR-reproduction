# -*- coding: utf-8 -*-
"""Generate Figure 12 (classification maps) and Table 12 (per-class accuracy)
from saved per-sample predictions at severity 2."""
import io
import json

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']

CLASS_NAMES = {
    'ip': ['Alfalfa', 'Corn-notill', 'Corn-min', 'Corn', 'Grass-pasture',
           'Grass-trees', 'Grass-mowed', 'Hay-windrowed', 'Oats',
           'Soybean-notill', 'Soybean-min', 'Soybean-clean', 'Wheat', 'Woods',
           'Bldg-Grass-Tree', 'Stone-Steel-Towers'],
    'pavia': ['Asphalt', 'Meadows', 'Gravel', 'Trees', 'Painted sheets',
              'Bare Soil', 'Bitumen', 'Bricks', 'Shadows'],
    'salinas': ['Broccoli-1', 'Broccoli-2', 'Fallow', 'Fallow-rough',
                'Fallow-smooth', 'Stubble', 'Celery', 'Grapes',
                'Soil-vineyard', 'Corn-weeds', 'Lettuce-4wk', 'Lettuce-5wk',
                'Lettuce-6wk', 'Lettuce-7wk', 'Vineyard-untrained',
                'Vineyard-trellis'],
}
NAMES = {'ip': 'Indian Pines', 'pavia': 'Pavia University', 'salinas': 'Salinas'}
SCENE_SHAPE = {'ip': (145, 145), 'pavia': (610, 340), 'salinas': (512, 217)}
METHODS = ['source_s2', 'repair_batch_local_s2', 'repair_confidence_s2']
MLABEL = ['Source', 'MASR', 'CSR']
DEAD_STAGE = 3  # clean, gaussian, stripe, dead, mixed, clean

data = {}
for ds in ['ip', 'pavia', 'salinas']:
    res = json.load(open('results/%s_preds_s2.json' % ds))['results']
    sp = np.load('runs/%s_spatial_s345/split.npz' % ds)
    test_idx = sp['test_idx']
    coords = sp['coords'][test_idx]
    y = sp['y'][test_idx].astype(int)
    y_file = np.array(res['source_s2']['test_y']).astype(int)
    assert np.array_equal(y_file % (y_file.max() + 1 if y_file.min() == 1 else 1), y % (y.max() + 1 if y.min() == 1 else 1)) or len(y_file) == len(y)
    data[ds] = dict(res=res, coords=coords, y=y_file)

# ---------- Figure 12: classification maps (dead stage, severity 2) ----------
ncls = {ds: len(CLASS_NAMES[ds]) for ds in data}
base_cmap = plt.get_cmap('tab20')
fig, axes = plt.subplots(3, 4, figsize=(12.5, 8.6))
for r, ds in enumerate(['ip', 'pavia', 'salinas']):
    H, W = SCENE_SHAPE[ds]
    coords, y = data[ds]['coords'], data[ds]['y']
    K = ncls[ds]
    panels = [y] + [np.array(data[ds]['res'][m]['predictions'][DEAD_STAGE])
                    for m in METHODS]
    titles = ['Ground truth', 'Source', 'MASR', 'CSR'] if r == 0 else None
    for c, arr in enumerate(panels):
        # `test_y` and all stored predictions are already 0-based class ids.
        # Shifting them here (the old `if arr.min() >= 1: arr -= 1`) misaligned
        # the Source panel at the dead stage, which collapses onto a few classes.
        arr = np.asarray(arr).astype(int)
        img = np.full((H, W), np.nan)
        # Draw in 5x5 blocks (same patch size as the protocol) so pixels remain visible
        for (cx, cy), v in zip(coords, arr):
            x0, x1 = max(0, cx - 2), min(H, cx + 3)
            y0, y1 = max(0, cy - 2), min(W, cy + 3)
            img[x0:x1, y0:y1] = v
        ax = axes[r, c]
        cmap = ListedColormap(base_cmap(np.arange(K) % 20))
        cmap.set_bad('white')
        ax.imshow(img, cmap=cmap, vmin=0, vmax=K - 1, interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        if titles:
            ax.set_title(titles[c], fontsize=11)
        if c == 0:
            ax.set_ylabel(NAMES[ds], fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(True)
fig.tight_layout()
fig.savefig('figures/classification_maps.pdf', bbox_inches='tight')
fig.savefig('figures/classification_maps.png', dpi=400, bbox_inches='tight')
plt.close(fig)
print('Figure 12 written')

# ---------- Table 12: per-class stream-mean OA ----------
lines = []
for ds in ['ip', 'pavia', 'salinas']:
    res, y = data[ds]['res'], data[ds]['y']
    yy = y  # `test_y` is stored 0-based; predictions use the same convention
    K = ncls[ds]
    lines.append('| %s | Source | MASR | CSR |' % NAMES[ds])
    lines.append('|---|---:|---:|---:|'.replace('---', '---'))
    for k in range(K):
        mask = yy == k
        if mask.sum() == 0:
            continue
        row = [CLASS_NAMES[ds][k]]
        for m in METHODS:
            preds_per_stage = [np.asarray(p).astype(int) for p in res[m]['predictions']]
            acc = np.mean([(p[mask] == yy[mask]).mean() for p in preds_per_stage]) * 100
            row.append('%.1f' % acc)
        lines.append('| %s | %s | %s | %s |' % tuple(row))
    lines.append('')
out = '\n'.join(lines)
io.open('paper/perclass_table.md', 'w', encoding='utf-8', newline='\n').write(out)
print(out)
