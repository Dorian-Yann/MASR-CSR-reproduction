# -*- coding: utf-8 -*-
"""Real static bad-band experiments on AVIRIS scenes (Indian Pines / Salinas).

Mirrors the HYDICE dc_experiment4 protocol: identify objectively unusable bands
among the KEPT bands of each corrected scene with three criteria
(dead / water-absorption window by wavelength / low SNR by spectral residual),
zero them, and evaluate source / repair_all (MASR) / masr_sga on the archived
source model, plus a detection-replay of the batch-local detector against the
flagged-band ground truth.
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / 'csr'))
from spatial_protocol import load_scene, extract, classification_metrics  # noqa: E402
import spatial_experiment as se  # noqa: E402

# Literature-standard water-absorption bands removed when the corrected
# scenes were published (1-based indices in the original 224-band AVIRIS cube).
REMOVED_1BASED = {
    # IP corrected keeps 200 of 224: 24 bands removed (literature commonly says
    # "20 water bands"; the corrected product additionally drops the four
    # lowest-SNR edge bands 1-4).
    'ip': {1, 2, 3, 4, *range(104, 109), *range(150, 164), 220},
    'salinas': {*range(108, 113), *range(154, 168), 224},
}
WINDOWS_NM = ((1340.0, 1460.0), (1780.0, 1970.0))  # broad water-vapour / absorption windows


def kept_wavelengths(removed_1based, n_kept, n_orig=224, lo_nm=400.0, hi_nm=2500.0):
    """Approximate AVIRIS band-centre wavelengths for the kept bands.

    The classic AVIRIS grating spacing is nearly uniform (~10 nm), so a linear
    table is sufficient for the broad absorption windows used here. kept index
    p (0-based) maps to original 1-based band number kept[p].
    """
    kept_orig = [i for i in range(1, n_orig + 1) if i not in removed_1based]
    assert len(kept_orig) == n_kept, (len(kept_orig), n_kept)
    return np.array([lo_nm + (i - 1) * (hi_nm - lo_nm) / (n_orig - 1) for i in kept_orig])


def band_snr(scene):
    """Per-band SNR: spatial std as signal, spatial high-frequency (Laplacian)
    residual as noise.

    The noise estimator deliberately uses SPATIAL (within-band) high frequency
    rather than the spectral second difference: sharp spectral absorption
    features inflate the spectral residual and would mis-rank physically
    important bands as noisy. The median over all pixels is robust to edges.
    """
    x = scene.astype(np.float64)
    signal = x.reshape(-1, x.shape[-1]).std(axis=0)
    lap = x - 0.25 * (np.roll(x, 1, 0) + np.roll(x, -1, 0) +
                      np.roll(x, 1, 1) + np.roll(x, -1, 1))
    lap[0, :, :] = lap[-1, :, :] = 0
    lap[:, 0, :] = lap[:, -1, :] = 0
    noise = np.median(np.abs(lap).reshape(-1, x.shape[-1]) * 1.48, axis=0)
    return signal / np.maximum(noise, 1e-12), signal


def unusable_bands(scene, removed_1based):
    """Three objective criteria, same spirit as the HYDICE audit."""
    n = scene.shape[-1]
    wl = kept_wavelengths(removed_1based, n)
    snr, signal = band_snr(scene)
    dead = signal < 1e-8
    water = np.zeros(n, bool)
    for lo, hi in WINDOWS_NM:
        water |= (wl >= lo) & (wl <= hi)
    med = float(np.median(snr[~dead])) if (~dead).any() else float(np.median(snr))
    low_snr = (~dead) & (snr < 0.25 * med)
    union = dead | water | low_snr
    return {
        'n_bands': n,
        'dead': np.where(dead)[0].tolist(),
        'water_absorption': np.where(water)[0].tolist(),
        'low_snr': np.where(low_snr)[0].tolist(),
        'union': np.where(union)[0].tolist(),
        'wavelengths_nm': np.round(wl, 1).tolist(),
        'snr_median': med,
    }


def detection_replay(raw, bands_gt, stats, n_bands, coords_te, batch=256):
    hits = np.zeros(n_bands)
    n = 0
    for i in range(0, len(coords_te), batch):
        rawp = extract(raw, coords_te[i:i + batch])
        residual = se.spectral_residual(rawp)
        z_res = (residual - stats['residual_median']) / (stats['residual_q99_deviation'] + 1e-6)
        pm, ps = rawp.mean(axis=(1, 2)), rawp.std(axis=(1, 2))
        mm, ms, sm, ss = stats['shape_stats']
        z_mean = np.abs(pm - mm) / (ms + 1e-6)
        z_std = np.abs(ps - sm) / (ss + 1e-6)
        support = np.maximum(z_mean, z_std)[:, 1:-1]
        score = np.minimum(z_res, support)
        an = np.zeros((rawp.shape[0], n_bands), np.float32)
        an[:, 1:-1] = (score > 3.0)
        residual_mask = np.zeros_like(an)
        residual_mask[:, 1:-1] = (z_res > 3.0)
        freq = residual_mask.mean(axis=0)
        mean_ev = np.median(z_mean[:, 1:-1], axis=0) > 1.0
        cand = np.zeros(n_bands, bool)
        cand[1:-1] = (freq[1:-1] > 0.5) & mean_ev
        an[:] = 0.0
        if 0 < cand.sum() <= 0.20 * (n_bands - 2):
            an[:, 1:-1] = ((residual_mask[:, 1:-1] > 0) & cand[None, 1:-1])
        hits += an.mean(axis=0)
        n += 1
    flagged = (hits / max(n, 1)) > 0.5
    g = np.zeros(n_bands, bool)
    g[bands_gt] = True
    tp = int((flagged & g).sum())
    fp = int((flagged & ~g).sum())
    fn = int((~flagged & g).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {'n_flagged': int(flagged.sum()), 'n_gt': int(g.sum()),
            'precision': p, 'recall': r, 'f1': 2 * p * r / max(p + r, 1e-9),
            'flagged_bands': np.where(flagged)[0].tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ip', 'salinas'], required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(345)

    scene, labels = load_scene(args.dataset)
    n_bands = scene.shape[-1]
    split = np.load(Path(args.run_dir) / 'split.npz')
    coords, y = split['coords'], split['y']
    train_idx, test_idx = split['train_idx'], split['test_idx']
    order = np.random.default_rng(991).permutation(len(test_idx))
    te = test_idx[order]
    test_coords, test_y = coords[te], y[te]
    pca = joblib.load(Path(args.run_dir) / 'pca.joblib')
    state = torch.load(Path(args.run_dir) / 'source.pth', map_location='cpu', weights_only=True)
    stats = se.source_statistics(scene, coords, train_idx)

    audit = unusable_bands(scene, REMOVED_1BASED[args.dataset])
    bands = audit['union']
    print(f"AUDIT {args.dataset}: n={n_bands} dead={len(audit['dead'])} "
          f"water={len(audit['water_absorption'])} lowsnr={len(audit['low_snr'])} "
          f"union={len(bands)} ({100*len(bands)/n_bands:.1f}%)", flush=True)

    raw = scene.copy()
    raw[..., bands] = 0.0
    cube = pca.transform(raw.reshape(-1, n_bands)).reshape(*raw.shape[:2], -1).astype(np.float32)
    stage = {'kind': 'real_bad_bands', 'raw': raw, 'cube': cube}

    out = {'dataset': args.dataset, 'protocol': 'archived source model; source-region PCA; '
           'objectively identified unusable bands zeroed; predict-before-update',
           'audit': audit, 'results': {}}
    for method in ['source', 'repair_all', 'masr_msae', 'masr_sga']:
        msae_path = None
        if method in se.MSAE_METHODS:
            candidate = Path(args.run_dir) / 'msae.pth'
            msae_path = str(candidate) if candidate.exists() else None
        runner = se.Runner(method, copy.deepcopy(state), int(labels.max()), stats,
                           test_coords, test_y, pca, 'ssftt', None, 64, 30,
                           msae_path=msae_path)
        t0 = time.time()
        pred = runner.run_stage(stage)
        m = classification_metrics(test_y, pred, int(labels.max()))
        m.update({'seconds': round(time.time() - t0, 1),
                  'fallback': runner.runtime_stats['fallback'],
                  'updates': runner.runtime_stats['updates']})
        out['results'][method] = m
        print(f"{method:12s} OA={m['oa']*100:6.2f} AA={m['aa']*100:6.2f} "
              f"k={m['kappa']:.4f} fb={m['fallback']:5d} upd={m['updates']:4d}", flush=True)

    out['results']['detection'] = detection_replay(raw, bands, stats, n_bands, test_coords)
    d = out['results']['detection']
    print(f"detection   flagged={d['n_flagged']}/{d['n_gt']} "
          f"P={d['precision']:.3f} R={d['recall']:.3f} F1={d['f1']:.3f}", flush=True)

    Path(args.out).write_text(json.dumps(out, indent=2))
    print('SAVED', args.out)


if __name__ == '__main__':
    main()
