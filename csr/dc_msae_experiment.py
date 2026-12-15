"""HYDICE Washington DC Mall: learned (MSAE) vs neighbor-median repair.

Same protocol as the paper's Section 5.14: measured unusable-band profile
(62 archive-flagged bands zeroed), buffered spatial split (seed 345),
source-only PCA, frozen SSFTT source model. Adds MASR-MSAE to the
source / repair_all comparison and reports the clean reference.
"""
import copy
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import tifffile
import torch
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'csr'))
import spatial_protocol as sp
import spatial_experiment as se
from msae import pretrain as msae_pretrain, load_msae

SEED, EPOCHS, BATCH, NDIM = 345, 100, 32, 30
import os as _os
DEVICE = _os.environ.get('DC_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')


def main():
    torch.manual_seed(SEED)
    scene = tifffile.imread(ROOT / 'work/realdata/ex/Hyperspectral_Project/dc.tif').astype(np.int64)
    scene = np.transpose(np.where(scene < 0, scene + 65536, scene).astype(np.float32), (1, 2, 0))
    labels = np.load(ROOT / 'realdata/dc_labels_project.npy').astype(np.int64)
    audit = json.load(open(ROOT / 'realdata/sensor_audit.json', encoding='utf-8'))
    measured = sorted(set(audit['bad_bands_all']))
    print(f'scene={scene.shape} measured_bad_bands={len(measured)} device={DEVICE}', flush=True)

    coords, y, tr, te = sp.buffered_split(labels, seed=SEED, train_ratio=0.10)
    test_coords, test_y = coords[te], y[te]
    pixels, _ = sp.source_pixels(scene, coords, tr)
    pca = PCA(n_components=NDIM, whiten=True, random_state=SEED).fit(pixels)
    stats = se.source_statistics(scene, coords, tr)

    # ---- source model (same recipe as the archived DC experiment) ----
    tp = sp.extract(pca.transform(scene.reshape(-1, 191)).reshape(1280, 307, NDIM).astype(np.float32),
                    coords[tr])
    model = sp.build_model('ssftt', num_classes=7, pca_dim=NDIM).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = torch.nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(SEED)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(sp.to_tensor(tp),
                                       torch.from_numpy(labels[coords[tr, 0], coords[tr, 1]] - 1)),
        batch_size=BATCH, shuffle=True, generator=gen)
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()
        for data, tgt in loader:
            data, tgt = data.to(DEVICE), tgt.to(DEVICE)
            if torch.rand(()) < 0.5:
                data = torch.flip(data, dims=[-1])
            if torch.rand(()) < 0.5:
                data = torch.flip(data, dims=[-2])
            if torch.rand(()) < 0.5:
                data = data.transpose(-1, -2)
            opt.zero_grad()
            loss = crit(model(data), tgt)
            loss.backward()
            opt.step()
        if (epoch + 1) % 25 == 0:
            print(f'epoch={epoch + 1} loss={float(loss):.4f}', flush=True)
    print(f'source model trained in {time.time() - t0:.0f}s', flush=True)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # ---- MSAE pretraining on DC source pixels ----
    # The measured profile disables 62/191 = 32% of bands, far outside the
    # generic <=20% local-fault mask family. Following the mask-alignment
    # principle (and the paper's static-defect note), pretrain with masks
    # sampled from the archive's known fault profile.
    import argparse as _ap
    _p = _ap.ArgumentParser()
    _p.add_argument('--variant', choices=['generic', 'archive'], default='archive')
    _p.add_argument('--out', default=None)
    _args = _p.parse_args()
    if _args.variant == 'generic':
        msae_path = ROOT / 'work/realdata/dc_msae.pth'
    else:
        msae_path = ROOT / 'work/realdata/dc_msae_archive.pth'
    if not msae_path.exists():
        t0 = time.time()
        msae_pretrain(scene, pixels, stats, msae_path, 191, epochs=100,
                      device=DEVICE, log_every=25,
                      mask_style='archive' if _args.variant == 'archive' else 'aligned',
                      archive_bands=np.array(measured) if _args.variant == 'archive' else None)
        print(f'msae pretrained in {time.time() - t0:.0f}s', flush=True)

    # ---- stages: clean and measured-fault ----
    def make_stage(raw):
        cube = pca.transform(raw.reshape(-1, 191)).reshape(1280, 307, NDIM).astype(np.float32)
        return {'kind': 'eval', 'raw': raw, 'cube': cube}

    degraded = scene.copy()
    degraded[..., measured] = 0.0
    stages = {'clean': make_stage(scene), 'measured_fault': make_stage(degraded)}

    out = {'dataset': 'hydice_dc_mall', 'device': DEVICE, 'measured_bad_bands': measured,
           'num_test': len(test_y), 'results': {}}
    for stage_name, stage in stages.items():
        for method in ['source', 'repair_all', 'repair_confidence', 'masr_msae']:
            runner = se.Runner(method, copy.deepcopy(state), 7, stats,
                               test_coords, test_y, pca, 'ssftt', None, 64, NDIM,
                               msae_path=str(msae_path) if method in se.MSAE_METHODS else None,
                               device=DEVICE)
            t0 = time.time()
            pred = runner.run_stage(stage)
            m = sp.classification_metrics(test_y, pred, 7)
            m = {k: m[k] for k in ('oa', 'aa', 'kappa')}
            m['seconds'] = round(time.time() - t0, 1)
            out['results'][f'{method}@{stage_name}'] = m
            print(f"{stage_name:15s} {method:12s} OA={m['oa']*100:6.2f} "
                  f"AA={m['aa']*100:6.2f} k={m['kappa']:.4f} ({m['seconds']}s)", flush=True)
    out_path = Path(_args.out) if _args.out else ROOT / 'results/dc_mall_msae.json'
    out_path.write_text(json.dumps(out, indent=2))
    print('SAVED', out_path, flush=True)


if __name__ == '__main__':
    main()
