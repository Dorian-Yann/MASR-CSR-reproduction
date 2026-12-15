"""External estimator baseline: spectral branch of SS-MAE (Lin et al. 2023).

Faithful reimplementation of the spectralwise branch of the official
SS-MAE architecture (github.com/summitgao/SS-MAE), used as the published
estimator baseline in the estimator-positioning comparison:

- channel tokens: each token is the 5x5 spatial content of one channel,
  projected Linear(25 -> 256) (their PatchEmbed_chan);
- cls token + sinusoidal position embedding, ViT encoder and decoder
  (dim 256, depth 2, 4 heads -- their published configuration);
- uniform random channel masking at ratio 0.3 (their default), masked
  channels never enter the encoder; decoder reinserts mask tokens and
  reconstructs the masked channels' spatial content;
- MSE on masked channels only (their masked reconstruction loss).

Pretraining uses source pixels only, with the identical normalization
protocol as the MSAE reconstructor.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_position(num_tokens, dim, device):
    pos = torch.arange(num_tokens, dtype=torch.float32, device=device)
    omega = torch.arange(dim // 2, dtype=torch.float32, device=device) / (dim / 2)
    omega = 1.0 / (10000 ** omega)
    out = torch.outer(pos, omega)
    return torch.stack([torch.sin(out), torch.cos(out)], dim=-1).flatten(1)


class SSMAESpectral(nn.Module):
    """Channel-token masked autoencoder (SS-MAE spectral branch config)."""

    def __init__(self, channels, spatial_dim=25, dim=256, depth=2, heads=4):
        super().__init__()
        self.channels = channels
        self.spatial_dim = spatial_dim
        self.dim = dim
        self.token_proj = nn.Linear(spatial_dim, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0,
                                           batch_first=True, norm_first=True,
                                           activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        dec_layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout=0.0,
                                               batch_first=True, norm_first=True,
                                               activation='gelu')
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, spatial_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def _pos_embed(self, device):
        pos = sinusoidal_position(self.channels + 1, self.dim, device)
        return pos.unsqueeze(0)

    def forward(self, tokens, mask):
        """tokens: (B, C, spatial_dim) normalized spectra;
        mask: (B, C) 1 = masked (reconstruct), 0 = visible."""
        B, C, S = tokens.shape
        emb = self.token_proj(tokens)                    # (B, C, dim)
        pos = self._pos_embed(emb.device)[:, 1:, :]  # (1, C, dim)
        emb = emb + pos
        keep = (mask == 0)
        # encoder only sees visible (unmasked) channels. Sort each sample so
        # visible tokens come first (vectorized, no per-sample python loop).
        lengths = keep.sum(1)  # (B,)
        order = torch.argsort((~keep).long(), dim=1)  # visible first
        gathered = torch.gather(emb, 1, order.unsqueeze(-1).expand(-1, -1, self.dim))
        max_len = int(lengths.max()) if int(lengths.max()) > 0 else 1
        enc_in = gathered[:, :max_len]
        arange = torch.arange(max_len, device=emb.device)
        pad_mask = arange.unsqueeze(0) >= lengths.unsqueeze(1)  # True = padding
        hidden = self.encoder(enc_in, src_key_padding_mask=pad_mask)
        full_sorted = self.mask_token.expand(B, C, self.dim).clone()
        full_sorted[:, :max_len] = hidden
        inv_order = torch.argsort(order, dim=1)
        full = torch.gather(full_sorted, 1, inv_order.unsqueeze(-1).expand(-1, -1, self.dim))
        cls = self.cls_token.expand(B, -1, -1) + self._pos_embed(emb.device)[:, :1, :]
        full = torch.cat([cls, full + pos], dim=1)
        hidden = self.decoder(full)[:, 1:, :]
        hidden = self.norm(hidden)
        return self.out_proj(hidden)                     # (B, C, spatial_dim)


def _pixels_to_tokens(pixels, channels):
    """pixels: (N, channels) center-pixel spectra -> (N, C, 1)? Not used;
    our estimator consumes 5x5 patches. Kept for API symmetry."""
    raise NotImplementedError


def patch_to_tokens(patch):
    """patch: (N,5,5,C) -> tokens (N, C, 25)."""
    return np.transpose(patch.reshape(patch.shape[0], 25, patch.shape[3]),
                        (0, 2, 1)).astype(np.float32)


def tokens_to_patch(tokens, channels):
    """tokens: (N, C, 25) -> patch (N,5,5,C)."""
    n = tokens.shape[0]
    return np.transpose(tokens, (0, 2, 1)).reshape(n, 5, 5, channels)


def sample_uniform_masks(rng, n, channels, ratio=0.3):
    """Their masking: uniform random channels at ratio 0.3 (main.py default)."""
    mask = np.zeros((n, channels), dtype=np.float32)
    k = max(1, int(round(ratio * channels)))
    for i in range(n):
        mask[i, rng.choice(channels, size=k, replace=False)] = 1.0
    return mask


def pretrain(scene, pixels, stats, out_path, channels, epochs=500, batch_size=64,
             lr=1e-4, seed=345, holdout=0.1, device='cpu', log_every=50,
             patch_radius=2):
    """Pretrain on source patch tokens. pixels: (N, C) center spectra from
    source patches; we rebuild 5x5 patch tokens from the scene at the same
    coordinates for spatial-content tokens."""
    from spatial_protocol import extract
    coords = pixels[:, :2].astype(int)  # (N, 2) coordinates
    patches = extract(scene, coords)    # (N, 5, 5, C)
    normed = (patches - stats['mean'].reshape(1, 1, 1, channels)) / \
             stats['std'].reshape(1, 1, 1, channels)
    normed = np.nan_to_num(normed)
    tokens = patch_to_tokens(normed.astype(np.float32))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tokens))
    n_val = int(len(tokens) * holdout)
    val_tokens = torch.from_numpy(tokens[order[:n_val]]).to(device)
    tr_tokens = torch.from_numpy(tokens[order[n_val:]]).to(device)

    model = SSMAESpectral(channels, spatial_dim=tokens.shape[-1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    val_mask = torch.from_numpy(sample_uniform_masks(rng, len(val_tokens), channels)).to(device)
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(tr_tokens), device=device)
        for i in range(0, len(tr_tokens), batch_size):
            idx = perm[i:i + batch_size]
            batch = tr_tokens[idx]
            mask = torch.from_numpy(sample_uniform_masks(rng, len(batch), channels)).to(device)
            opt.zero_grad()
            out = model(batch, mask)
            loss = (((out - batch) * mask) ** 2).sum() / mask.sum().clamp_min(1.0)
            loss.backward()
            opt.step()
        if (epoch + 1) % log_every == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                out = model(val_tokens, val_mask)
                val_mse = float((((out - val_tokens) * val_mask) ** 2).sum()
                                / val_mask.sum().clamp_min(1.0))
            print(f'ssmae epoch={epoch + 1} loss={float(loss):.6f} val={val_mse:.6f}', flush=True)
    model.eval()
    with torch.no_grad():
        out = model(val_tokens, val_mask)
        val_mse = float((((out - val_tokens) * val_mask) ** 2).sum()
                        / val_mask.sum().clamp_min(1.0))
    payload = {'channels': channels, 'spatial_dim': tokens.shape[-1],
               'state_dict': {k: v.cpu() for k, v in model.state_dict().items()},
               'mean': stats['mean'], 'std': stats['std'],
               'val_masked_mse': val_mse, 'seconds': time.time() - t0,
               'architecture': 'SSMAESpectral(dim=256, depth=2, heads=4)',
               'parameter_count': sum(p.numel() for p in model.parameters())}
    torch.save(payload, out_path)
    print(f'SAVED {out_path} params={payload["parameter_count"]} '
          f'val_masked_mse={val_mse:.6f}', flush=True)
    return payload


def load_ssmae(path, stats=None, device='cpu'):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = SSMAESpectral(ckpt['channels'], spatial_dim=ckpt['spatial_dim'])
    model.load_state_dict(ckpt['state_dict'])
    model.to(device).eval()
    if stats is None:
        stats = {'mean': ckpt['mean'], 'std': ckpt['std']}
    return model, stats['mean'], stats['std']


def reconstruct(model, mean, std, patch, anomaly_mask, device=None):
    """Reconstruct masked channels of a 5x5xC patch batch.
    patch: (N,5,5,C) float32; anomaly_mask: (N,C) 1 = reconstruct.
    Only masked entries are replaced (identical acceptance rule to MSAE)."""
    device = device or next(model.parameters()).device
    N, _, _, C = patch.shape
    normed = (patch - mean.reshape(1, 1, 1, C)) / std.reshape(1, 1, 1, C)
    normed = np.nan_to_num(normed).astype(np.float32)
    tokens = torch.from_numpy(patch_to_tokens(normed)).to(device)
    mask = torch.from_numpy(anomaly_mask.astype(np.float32)).to(device)
    with torch.no_grad():
        out = model(tokens, mask).cpu().numpy()
    rec = tokens_to_patch(out, C) * std.reshape(1, 1, 1, C) + mean.reshape(1, 1, 1, C)
    m = anomaly_mask.reshape(N, 1, 1, C)
    return patch * (1 - m) + rec * m
