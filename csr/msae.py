"""Masked Spectral Autoencoder (MSAE) for anomaly-masked band reconstruction.

Self-supervised pretraining on source-region pixels: random scattered and
contiguous block masks emulate the detector output at deployment time, so the
training and deployment mask families are aligned. Corrupted values are never
fed to the network: masked positions are replaced by a learnable mask token
before encoding. At deployment the detector mask replaces the random mask and
the network reconstructs the masked bands from the intact spectral context.

The module is deliberately small (well under 1M parameters): spectra are
one-dimensional sequences of ~100-200 tokens, and the goal is a reliable
conditional estimate, not a generative model.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / 'csr'))
from spatial_protocol import load_scene, source_pixels


class MaskedSpectralAutoencoder(nn.Module):
    """Transformer encoder over the spectral axis with a learnable mask token."""

    def __init__(self, channels, d_model=128, depth=3, heads=4, mlp_dim=256, dropout=0.1):
        super().__init__()
        self.channels = channels
        self.value_proj = nn.Linear(1, d_model)
        self.band_embedding = nn.Parameter(torch.zeros(1, channels, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=mlp_dim,
            dropout=dropout, batch_first=True, norm_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        nn.init.trunc_normal_(self.band_embedding, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, x, mask):
        """x: (N, C) normalized spectra; mask: (N, C) with 1 at positions to inpaint.

        Returns reconstructed normalized spectra of shape (N, C).
        """
        tokens = self.value_proj(x.unsqueeze(-1)) + self.band_embedding
        mask_tokens = (self.mask_token + self.band_embedding).expand(x.shape[0], -1, -1)
        tokens = torch.where(mask.unsqueeze(-1) > 0, mask_tokens, tokens)
        hidden = self.encoder(tokens)
        return self.head(self.out_norm(hidden)).squeeze(-1)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())


def sample_masks(rng, n, channels, style='aligned', archive_bands=None):
    """Mask sampling. 'aligned' matches the detector output family at
    deployment (scattered faults and contiguous dead-band blocks, at most
    ~15% of bands); 'uniform' is the plain masked-modeling baseline
    (uniform-random bands at a uniform-random ratio), used as the ablation
    for the mask-alignment claim; 'archive' samples masks from a known
    static defect profile (subsets of archive-flagged unusable bands plus
    small scattered extras), matching deployments where the instrument's
    fault profile is known at launch.
    """
    mask = np.zeros((n, channels), dtype=np.float32)
    for i in range(n):
        if style == 'archive' and archive_bands is not None and len(archive_bands) > 0:
            k = int(rng.integers(max(2, int(0.3 * len(archive_bands))),
                                 len(archive_bands) + 1))
            sel = rng.choice(archive_bands, size=min(k, len(archive_bands)), replace=False)
            mask[i, sel] = 1.0
            extra = int(rng.integers(0, max(2, int(0.03 * channels))))
            if extra:
                mask[i, rng.choice(channels, size=extra, replace=False)] = 1.0
            continue
        if style == 'uniform':
            ratio = rng.uniform(0.05, 0.50)
            count = max(1, int(round(ratio * channels)))
            bands = rng.choice(channels, size=min(count, channels), replace=False)
            mask[i, bands] = 1.0
            continue
        if rng.random() < 0.5:
            count = int(rng.integers(2, max(3, int(0.15 * channels))))
            bands = rng.choice(channels, size=min(count, channels), replace=False)
            mask[i, bands] = 1.0
        else:
            for _ in range(int(rng.integers(1, 3))):
                length = int(rng.integers(2, max(3, int(0.10 * channels))))
                start = int(rng.integers(0, channels - length))
                mask[i, start:start + length] = 1.0
    return mask


def pretrain(scene, pixels_mask_coords, stats, out_path, channels,
             epochs=200, batch_size=256, lr=1e-3, seed=345, holdout=0.1,
             device='cpu', log_every=20, mask_style='aligned', archive_bands=None):
    """Self-supervised masked-band reconstruction on source-region pixels."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pixels = pixels_mask_coords  # (N, C) raw source pixels
    mean, std = stats['mean'], stats['std']
    normed = ((pixels - mean) / std).astype(np.float32)
    order = rng.permutation(len(normed))
    n_val = max(1, int(holdout * len(normed)))
    val_x, train_x = normed[order[:n_val]], normed[order[n_val:]]
    model = MaskedSpectralAutoencoder(channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * math.ceil(len(train_x) / batch_size)
    warmup = max(10, int(0.05 * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    history = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = []
        shuffle = rng.permutation(len(train_x))
        for start in range(0, len(train_x), batch_size):
            batch = torch.from_numpy(train_x[shuffle[start:start + batch_size]]).to(device)
            # Linear-mixing augmentation: physically motivated convex spectral mixing.
            if rng.random() < 0.5:
                partner = batch[torch.randperm(batch.shape[0])]
                lam = float(rng.uniform(0.7, 1.0))
                batch = lam * batch + (1 - lam) * partner
            batch = batch + 0.01 * torch.randn_like(batch)  # mild sensor-noise robustness
            mask = torch.from_numpy(sample_masks(rng, batch.shape[0], channels, style=mask_style, archive_bands=archive_bands)).to(device)
            out = model(batch, mask)
            loss = (((out - batch) * mask) ** 2).sum() / mask.sum().clamp_min(1.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            epoch_loss.append(float(loss.detach()))
        history.append(float(np.mean(epoch_loss)))
        if (epoch + 1) % log_every == 0 or epoch == 0:
            print(f'msae epoch={epoch + 1} loss={history[-1]:.6f}', flush=True)
    # Held-out masked-reconstruction error.
    model.eval()
    with torch.no_grad():
        val_t = torch.from_numpy(val_x).to(device)
        val_mask = torch.from_numpy(sample_masks(rng, len(val_x), channels, style=mask_style, archive_bands=archive_bands)).to(device)
        val_out = model(val_t, val_mask)
        val_mse = float((((val_out - val_t) * val_mask) ** 2).sum() / val_mask.sum().clamp_min(1.0))
    payload = {
        'state_dict': model.state_dict(),
        'channels': channels,
        'mean': mean.astype(np.float32),
        'std': std.astype(np.float32),
        'val_masked_mse': val_mse,
        'history': history,
        'mask_style': mask_style,
        'config': {'d_model': 128, 'depth': 3, 'heads': 4, 'mlp_dim': 256, 'dropout': 0.1,
                   'epochs': epochs, 'batch_size': batch_size, 'lr': lr, 'seed': seed},
        'parameter_count': model.parameter_count(),
    }
    torch.save(payload, out_path)
    print(f'SAVED {out_path} params={model.parameter_count()} val_masked_mse={val_mse:.6f}', flush=True)
    return payload


def load_msae(path, stats=None, device='cpu'):
    payload = torch.load(path, map_location=device, weights_only=False)
    model = MaskedSpectralAutoencoder(payload['channels'], **{
        k: payload['config'][k] for k in ('d_model', 'depth', 'heads', 'mlp_dim', 'dropout')})
    model.load_state_dict(payload['state_dict'])
    model.eval().to(device)
    if stats is not None:
        assert np.allclose(payload['mean'], stats['mean'], rtol=1e-4, atol=1e-6), \
            'MSAE normalization stats do not match the pipeline source statistics'
    return model, payload['mean'], payload['std']


@torch.no_grad()
def reconstruct(model, mean, std, raw, anomaly, chunk=4096):
    """Reconstruct masked bands of raw patches.

    raw: (B, H, W, C) float32; anomaly: (B, C) with 1 at anomalous bands.
    Only masked entries are replaced; everything else is returned unchanged.
    """
    B, H, W, C = raw.shape
    if anomaly.max() <= 0:
        return raw.astype(np.float32)
    normed = ((raw - mean) / std).reshape(-1, C).astype(np.float32)
    mask = np.broadcast_to(anomaly[:, None, None, :], raw.shape).reshape(-1, C).astype(np.float32)
    device = next(model.parameters()).device
    out = np.empty_like(normed)
    for start in range(0, len(normed), chunk):
        x = torch.from_numpy(normed[start:start + chunk]).to(device)
        m = torch.from_numpy(mask[start:start + chunk]).to(device)
        out[start:start + chunk] = model(x, m).detach().cpu().numpy()
    repaired = np.where(mask > 0, out * std.reshape(1, -1) + mean.reshape(1, -1),
                        raw.reshape(-1, C))
    return repaired.reshape(B, H, W, C).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ip', 'pavia', 'salinas'], required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--mask-style', choices=['aligned', 'uniform'], default='aligned',
                        help='Training mask family; uniform is the ablation baseline.')
    parser.add_argument('--max-pixels', type=int, default=10000,
                        help='Cap on source pixels used for pretraining (random subset).')
    parser.add_argument('--out', default=None)
    parser.add_argument('--device', default='auto', help="'auto', 'cpu', or 'cuda'")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device={device}', flush=True)
    scene, _ = load_scene(args.dataset)
    split = np.load(Path(args.run_dir) / 'split.npz')
    coords, train_idx = split['coords'], split['train_idx']
    pixels, _ = source_pixels(scene, coords, train_idx)
    if len(pixels) > args.max_pixels:
        rng = np.random.default_rng(345)
        pixels = pixels[rng.choice(len(pixels), args.max_pixels, replace=False)]
        print(f'subsampled source pixels -> {len(pixels)}', flush=True)
    sys.path.insert(0, str(ROOT / 'csr'))
    from spatial_experiment import source_statistics
    stats = source_statistics(scene, coords, train_idx)
    out = args.out or str(Path(args.run_dir) / 'msae.pth')
    started = time.time()
    payload = pretrain(scene, pixels, stats, out, scene.shape[-1], epochs=args.epochs,
                       log_every=args.log_every, mask_style=args.mask_style, device=device)
    summary = {'dataset': args.dataset, 'run_dir': args.run_dir, 'channels': int(scene.shape[-1]),
               'num_source_pixels': int(len(pixels)),
               'parameter_count': payload['parameter_count'],
               'val_masked_mse': payload['val_masked_mse'],
               'seconds': time.time() - started}
    Path(str(out) + '.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
