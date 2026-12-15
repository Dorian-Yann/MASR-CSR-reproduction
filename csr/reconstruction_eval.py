"""Mask-level reconstruction error: MSAE vs neighbor-median estimator.

Applies the stream corruption processes to held-out SOURCE-region pixels,
runs the same detector as the online pipeline, and measures reconstruction
error (MAE/RMSE over masked bands) for the learned MSAE reconstructor and the
neighbor-median estimator. This provides a classifier-independent quality
measure of the two estimators under identical masks.

Leakage control: MSAE is pretrained on source pixels only. The default
evaluation below uses held-out TEST-region patches: corruptions are synthetic
and applied by the protocol, so clean test spectra are available offline as
ground truth while never having been seen by the reconstructor. The optional
--split source mode reproduces the train-set proxy for diagnostics only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'csr'))
from spatial_protocol import load_scene, source_pixels
from spatial_experiment import source_statistics, corruption, mask_aware_estimates, spectral_residual
from msae import load_msae, reconstruct as msae_reconstruct
from ssmae_estimator import load_ssmae, reconstruct as ssmae_reconstruct


def detector_mask(raw, stats):
    """Reproduce the default online detector mask of the pipeline."""
    B, H, W, C = raw.shape
    residual = spectral_residual(raw)
    z_residual = ((residual - stats['residual_median']) /
                  (stats['residual_q99_deviation'] + 1e-6))
    patch_mean = raw.mean(axis=(1, 2))
    patch_std = raw.std(axis=(1, 2))
    mean_median, mean_scale, std_median, std_scale = stats['shape_stats']
    z_mean = np.abs(patch_mean - mean_median) / (mean_scale + 1e-6)
    z_std = np.abs(patch_std - std_median) / (std_scale + 1e-6)
    support = np.maximum(z_mean, z_std)[:, 1:-1]
    score = np.minimum(z_residual, support)
    anomaly = np.zeros((B, C), dtype=np.float32)
    anomaly[:, 1:-1] = (score > 3.0).astype(np.float32)
    zero_band = (patch_std < 1e-8) & (np.abs(patch_mean) < 1e-8)
    zero_detected = np.zeros_like(zero_band)
    zero_detected[:, 1:-1] = zero_band[:, 1:-1] & (z_residual > 3.0)
    zero_detected[:, 0] = zero_band[:, 0]
    zero_detected[:, -1] = zero_band[:, -1]
    anomaly[zero_detected] = 1.0
    return anomaly


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ip', 'pavia', 'salinas'], required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--severities', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--kinds', nargs='+', default=['dead', 'stripe', 'offset', 'mixed'])
    parser.add_argument('--max-patches', type=int, default=2000)
    parser.add_argument('--split', choices=['source', 'test'], default='test',
                        help="Evaluate on held-out test-region patches (default, "
                             "leakage-free) or source patches (train-set proxy).")
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    scene, _ = load_scene(args.dataset)
    split = np.load(Path(args.run_dir) / 'split.npz')
    coords, train_idx = split['coords'], split['train_idx']
    stats = source_statistics(scene, coords, train_idx)
    rng = np.random.default_rng(991)
    # Default: held-out test-region patches. MSAE is pretrained exclusively on
    # source pixels, so test-region evaluation is leakage-free; clean spectra
    # are available offline because the corruptions are synthetic.
    eval_idx = split['test_idx'] if args.split == 'test' else train_idx
    if len(eval_idx) > args.max_patches:
        eval_idx = np.sort(rng.choice(eval_idx, args.max_patches, replace=False))
    eval_coords = coords[eval_idx]
    from spatial_protocol import extract
    clean = extract(scene, eval_coords)
    model, mean, std = load_msae(Path(args.run_dir) / 'msae.pth', stats)
    ssmae_model, sm, ss = load_ssmae(Path(args.run_dir) / 'ssmae.pth', stats,
                                     device='cuda' if torch.cuda.is_available() else 'cpu')
    rows = []
    for kind in args.kinds:
        for severity in args.severities:
            # Corrupt the whole scene exactly as the online protocol does, then
            # extract the same source patches; clean patches are ground truth.
            corrupted = corruption(scene, kind, severity, stats['mean'], stats['std'], 345 + severity)
            raw = extract(corrupted, eval_coords)
            anomaly = detector_mask(raw, stats)
            weights = anomaly[:, None, None, :]
            median_est, _ = mask_aware_estimates(raw, anomaly, stats['mean'])
            repair_median = (1 - weights) * raw + weights * median_est
            repair_msae = msae_reconstruct(model, mean, std, raw, anomaly)
            repair_ssmae = ssmae_reconstruct(ssmae_model, sm, ss, raw, anomaly)
            n_det = float(weights.sum())
            if n_det == 0:
                rows.append({'kind': kind, 'severity': severity, 'masked_entries': 0})
                continue
            err = lambda rec: float(np.abs((rec - clean) * weights).sum() / n_det)
            rms = lambda rec: float(np.sqrt((((rec - clean) * weights) ** 2).sum() / n_det))
            rows.append({
                'kind': kind, 'severity': severity, 'masked_entries': int(n_det),
                'mae_median': err(repair_median), 'mae_msae': err(repair_msae),
                'mae_ssmae': err(repair_ssmae),
                'rmse_median': rms(repair_median), 'rmse_msae': rms(repair_msae),
                'rmse_ssmae': rms(repair_ssmae),
                'corrupted_mae': err(raw),
            })
            print(kind, severity, f"masked={int(n_det)} MAE median={rows[-1]['mae_median']:.4f} "
                  f"msae={rows[-1]['mae_msae']:.4f} ssmae={rows[-1]['mae_ssmae']:.4f} "
                  f"corrupted={rows[-1]['corrupted_mae']:.4f}", flush=True)
    Path(args.out).write_text(json.dumps({'dataset': args.dataset, 'rows': rows}, indent=2))
    print('SAVED', args.out, flush=True)


if __name__ == '__main__':
    main()
