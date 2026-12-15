"""Probe P3: INT8 dynamic quantization of the MSAE reconstructor.

Measures accuracy loss, model size, and CPU inference latency of the
IP-pretrained MSAE under FP32 versus INT8 dynamic quantization
(Linear layers). Dynamic quantization is a CPU-inference feature, so all
measurements run on CPU.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'csr'))
from spatial_protocol import load_scene, source_pixels
from spatial_experiment import source_statistics
from msae import MaskedSpectralAutoencoder, load_msae, sample_masks

torch.set_num_threads(8)
dataset = 'ip'
run_dir = ROOT / f'runs/{dataset}_spatial_s345'
scene, _ = load_scene(dataset)
split = np.load(run_dir / 'split.npz')
coords, train_idx = split['coords'], split['train_idx']
stats = source_statistics(scene, coords, train_idx)
pixels, _ = source_pixels(scene, coords, train_idx)
rng = np.random.default_rng(991)
pixels = pixels[rng.choice(len(pixels), min(4000, len(pixels)), replace=False)]
C = scene.shape[-1]
normed = ((pixels - stats['mean']) / stats['std']).astype(np.float32)
mask = sample_masks(rng, len(normed), C, style='aligned')
x = torch.from_numpy(normed)
m = torch.from_numpy(mask)

model, mean, std = load_msae(run_dir / 'msae.pth', device='cpu')
model.eval()
with torch.no_grad():
    for _ in range(5):
        model(x[:512], m[:512])
    t0 = time.time()
    out_fp32 = model(x, m)
    fp32_seconds = time.time() - t0
fp32_mse = float((((out_fp32 - x) * m) ** 2).sum() / m.sum().clamp_min(1.0))

# Correct flow: load FP32 weights first, then convert Linear layers to INT8.
# Quantized linears break the transformer fast path; disable it for the probe.
torch.backends.mha.set_fastpath_enabled(False)
qmodel_fp32 = MaskedSpectralAutoencoder(C)
qmodel_fp32.load_state_dict(torch.load(run_dir / 'msae.pth', map_location='cpu',
                                       weights_only=False)['state_dict'])
qmodel = torch.ao.quantization.quantize_dynamic(
    qmodel_fp32, {nn.Linear}, dtype=torch.qint8)
qmodel.eval()
with torch.no_grad():
    for _ in range(5):
        qmodel(x[:512], m[:512])
    t0 = time.time()
    out_int8 = qmodel(x, m)
    int8_seconds = time.time() - t0
int8_mse = float((((out_int8 - x) * m) ** 2).sum() / m.sum().clamp_min(1.0))

torch.save(model.state_dict(), ROOT / 'results/_probe_fp32.pth')
torch.save(qmodel.state_dict(), ROOT / 'results/_probe_int8.pth')
size_fp32 = (ROOT / 'results/_probe_fp32.pth').stat().st_size / 1024
size_int8 = (ROOT / 'results/_probe_int8.pth').stat().st_size / 1024
(ROOT / 'results/_probe_fp32.pth').unlink()
(ROOT / 'results/_probe_int8.pth').unlink()

report = {
    'probe': 'P3_INT8_dynamic_quantization',
    'dataset': dataset,
    'device': 'cpu (dynamic quantization is CPU-only)',
    'fp32_masked_mse': fp32_mse,
    'int8_masked_mse': int8_mse,
    'mse_degradation_pct': 100 * (int8_mse - fp32_mse) / max(fp32_mse, 1e-12),
    'size_kb_fp32': round(size_fp32, 1),
    'size_kb_int8': round(size_int8, 1),
    'seconds_fp32_4000_spectra': round(fp32_seconds, 3),
    'seconds_int8_4000_spectra': round(int8_seconds, 3),
    'speedup': round(fp32_seconds / max(int8_seconds, 1e-9), 2),
}
out = ROOT / 'results/probe_p3_quant.json'
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
print('SAVED', out, flush=True)
