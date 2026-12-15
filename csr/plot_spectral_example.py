"""Actual first-test-sample spectral reconstruction examples (no cherry-picking).

Median and MSAE (learned) reconstructions are shown side by side under the
same detected zero-band masks."""
from pathlib import Path
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import torch

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / 'csr'))
from spatial_protocol import load_scene, extract
from spatial_experiment import source_statistics, corruption, mask_aware_estimates
from msae import load_msae, reconstruct as msae_reconstruct

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.2), sharex=True)
for ax, dataset, run, title in zip(axes, ['ip', 'pavia', 'salinas'],
                                   ['ip_spatial_s345', 'pavia_spatial_s345', 'salinas_spatial_s345'],
                                   ['Indian Pines', 'Pavia University', 'Salinas']):
    scene, labels = load_scene(dataset)
    split = np.load(ROOT / 'runs' / run / 'split.npz')
    coords = split['coords']
    stats = source_statistics(scene, coords, split['train_idx'])
    corrupted_scene = corruption(scene, 'dead', 1, stats['mean'], stats['std'], 345 + 100 + 3)
    index = split['test_idx'][0]
    clean = extract(scene, coords[index:index+1])[0, 2, 2]
    corrupted = extract(corrupted_scene, coords[index:index+1])[0, 2, 2]
    patch = extract(corrupted_scene, coords[index:index+1])
    mean, std = patch.mean(axis=(1, 2)), patch.std(axis=(1, 2))
    zero = (std < 1e-8) & (np.abs(mean) < 1e-8)
    estimate, _ = mask_aware_estimates(patch, zero.astype(np.float32), stats['mean'])
    repaired = corrupted.copy()
    repaired[zero[0]] = estimate[0, 2, 2, zero[0]]
    # Learned reconstruction under the identical detected mask.
    model, msae_mean, msae_std = load_msae(ROOT / 'runs' / run / 'msae.pth', stats, device=DEVICE)
    repaired_msae_patch = msae_reconstruct(model, msae_mean, msae_std, patch, zero.astype(np.float32))
    repaired_msae = corrupted.copy()
    repaired_msae[zero[0]] = repaired_msae_patch[0, 2, 2, zero[0]]
    bands = np.arange(len(clean))
    ax.plot(bands, clean, color='#333333', linewidth=1.4, label='Clean')
    ax.plot(bands, corrupted, color='#D55E00', linewidth=1.1, label='Dead bands')
    ax.plot(bands, repaired, color='#0072B2', linewidth=1.2, linestyle='--', label='Median reconstruction')
    ax.plot(bands, repaired_msae, color='#009E73', linewidth=1.2, linestyle='-.', label='MSAE reconstruction')
    for b in np.where(zero[0])[0]:
        ax.axvline(b, color='#BBBBBB', linewidth=.5, alpha=.65)
    ax.set_title(f'{title}; first saved test sample; gray lines mark detected zero bands', fontsize=9)
    ax.set_ylabel('Digital number')
    ax.grid(axis='y', alpha=.2)
axes[0].legend(frameon=False, ncol=4, fontsize=8, loc='upper right')
axes[-1].set_xlabel('Band index')
fig.tight_layout()
out = ROOT / 'figures'
fig.savefig(out / 'spectral_reconstruction.pdf', bbox_inches='tight')
fig.savefig(out / 'spectral_reconstruction.png', dpi=400, bbox_inches='tight')
print(out / 'spectral_reconstruction.pdf')
