"""Probe P1: cross-sensor transfer of a single-dataset MSAE.

Demonstrates the structural failure that motivates wavelength-aware
encoding: a Salinas-pretrained MSAE (204 bands) cannot be applied to
Pavia spectra (103 bands).

P1a: direct checkpoint load -> hard shape mismatch (band_embedding).
P1b: naive zero-padding of Pavia spectra to 204 bands -> the network runs
     but reconstruction error explodes relative to the in-sensor baseline,
     because band indices carry no physical meaning across sensors.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'csr'))
from spatial_protocol import load_scene, source_pixels
from spatial_experiment import source_statistics
from msae import MaskedSpectralAutoencoder, load_msae, sample_masks

report = {'probe': 'P1_cross_sensor_transfer'}

# ---------- P1a: structural incompatibility ----------
pav_ckpt = torch.load(ROOT / 'runs/pavia_spatial_s345/msae.pth',
                      map_location='cpu', weights_only=False)
sal_state = torch.load(ROOT / 'runs/salinas_spatial_s345/msae.pth',
                       map_location='cpu', weights_only=False)['state_dict']
model_pav_shape = MaskedSpectralAutoencoder(pav_ckpt['channels'])
try:
    model_pav_shape.load_state_dict(sal_state)
    report['P1a_direct_load'] = 'unexpectedly succeeded'
except RuntimeError as e:
    report['P1a_direct_load'] = f'RuntimeError (expected): {str(e).splitlines()[0]}'
print('P1a:', report['P1a_direct_load'], flush=True)

# ---------- P1b: zero-padded naive transfer ----------
scene, _ = load_scene('pavia')
split = np.load(ROOT / 'runs/pavia_spatial_s345/split.npz')
coords, train_idx = split['coords'], split['train_idx']
stats_pav = source_statistics(scene, coords, train_idx)
pixels, _ = source_pixels(scene, coords, train_idx)
rng = np.random.default_rng(991)
pixels = pixels[rng.choice(len(pixels), 4000, replace=False)]

sal_model, sal_mean, sal_std = load_msae(ROOT / 'runs/salinas_spatial_s345/msae.pth',
                                         device='cuda' if torch.cuda.is_available() else 'cpu')
device = next(sal_model.parameters()).device
C_pav, C_sal = scene.shape[-1], 204

normed = ((pixels - stats_pav['mean']) / stats_pav['std']).astype(np.float32)
mask = sample_masks(rng, len(normed), C_pav, style='aligned')
x = torch.from_numpy(normed).to(device)
m_pav = torch.from_numpy(mask).to(device)

# naive pad: place Pavia's 103 bands at the START of the 204-band grid.
# This is the only alignment-free option; band index i means different
# wavelengths on the two sensors, which is precisely the failure mode.
x_pad = torch.zeros(len(normed), C_sal, device=device)
x_pad[:, :C_pav] = x
m_pad = torch.zeros(len(normed), C_sal, device=device)
m_pad[:, :C_pav] = m_pav

with torch.no_grad():
    out_pad = sal_model(x_pad, m_pad)[:, :C_pav]
err_transfer = float((((out_pad - x) * m_pav) ** 2).sum() / m_pav.sum().clamp_min(1.0))

# in-sensor baseline: the Pavia-pretrained MSAE on the same masks
pav_model, pav_mean, pav_std = load_msae(ROOT / 'runs/pavia_spatial_s345/msae.pth', device=device)
with torch.no_grad():
    out_own = pav_model(x, m_pav)
err_own = float((((out_own - x) * m_pav) ** 2).sum() / m_pav.sum().clamp_min(1.0))

report['P1b_zero_pad_transfer_masked_mse'] = err_transfer
report['P1b_in_sensor_masked_mse'] = err_own
report['P1b_ratio'] = err_transfer / max(err_own, 1e-12)
print(f"P1b: transfer masked-MSE={err_transfer:.4f}  in-sensor={err_own:.4f}  "
      f"ratio={report['P1b_ratio']:.1f}x", flush=True)

out = ROOT / 'results/probe_p1_cross_sensor.json'
out.write_text(json.dumps(report, indent=2))
print('SAVED', out, flush=True)
