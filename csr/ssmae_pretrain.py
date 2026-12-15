"""Pretrain the SS-MAE spectral-branch estimator on source patches."""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'csr'))
import spatial_protocol as sp
import spatial_experiment as se
from ssmae_estimator import pretrain, patch_to_tokens, SSMAESpectral, sample_uniform_masks
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--epochs', type=int, default=500)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    torch.manual_seed(345)
    run_dir = Path(args.run_dir)
    scene, labels = sp.load_scene(args.dataset)
    split = np.load(run_dir / 'split.npz')
    coords, train_idx = split['coords'], split['train_idx']
    stats = se.source_statistics(scene, coords, train_idx)
    C = scene.shape[-1]
    patches = sp.extract(scene, coords[train_idx])  # (N,5,5,C) source only
    normed = (patches - stats['mean'].reshape(1, 1, 1, C)) / stats['std'].reshape(1, 1, 1, C)
    normed = np.nan_to_num(normed)
    from ssmae_estimator import patch_to_tokens
    tokens = torch.from_numpy(patch_to_tokens(normed.astype(np.float32))).to(args.device)

    rng = np.random.default_rng(345)
    order = rng.permutation(len(tokens))
    n_val = int(len(tokens) * 0.1)
    val_x = tokens[order[:n_val]]
    tr_x = tokens[order[n_val:]]

    from ssmae_estimator import SSMAESpectral, sample_uniform_masks
    model = SSMAESpectral(C, spatial_dim=tokens.shape[-1]).to(args.device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    val_mask = torch.from_numpy(sample_uniform_masks(rng, len(val_x), C)).to(args.device)
    import time
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(tr_x), device=args.device)
        for i in range(0, len(tr_x), 64):
            batch = tr_x[perm[i:i + 64]]
            mask = torch.from_numpy(sample_uniform_masks(rng, len(batch), C)).to(args.device)
            opt.zero_grad()
            out = model(batch, mask)
            loss = (((out - batch) * mask.unsqueeze(-1)) ** 2).sum() / mask.sum().clamp_min(1.0)
            loss.backward()
            opt.step()
        if (epoch + 1) % 50 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                out = model(val_x, val_mask)
                val_mse = float((((out - val_x) * val_mask.unsqueeze(-1)) ** 2).sum() / val_mask.sum().clamp_min(1.0))
            print(f'ssmae epoch={epoch + 1} loss={float(loss):.6f} val={val_mse:.6f}', flush=True)
    model.eval()
    with torch.no_grad():
        out = model(val_x, val_mask)
        val_mse = float((((out - val_x) * val_mask.unsqueeze(-1)) ** 2).sum() / val_mask.sum().clamp_min(1.0))
    out_path = Path(args.out) if args.out else run_dir / 'ssmae.pth'
    torch.save({'channels': C, 'spatial_dim': tokens.shape[-1],
                'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
                'mean': stats['mean'], 'std': stats['std'],
                'val_masked_mse': val_mse, 'seconds': time.time() - t0,
                'architecture': 'SSMAESpectral(dim=256, depth=2, heads=4)',
                'parameter_count': sum(p.numel() for p in model.parameters())}, out_path)
    print(f'SAVED {out_path} params={sum(p.numel() for p in model.parameters())} '
          f'val_masked_mse={val_mse:.6f}', flush=True)


if __name__ == '__main__':
    main()
