"""Continual, source-free online adaptation under band-localized corruptions.

Every batch is predicted before any update. Model state is not reset between
stages. All detection and PCA statistics come from the source training region.
"""
import argparse
import os
import copy
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / 'csr'))
from spatial_protocol import load_scene, extract, to_tensor, classification_metrics
from backbones import build_model
from msae import load_msae, reconstruct as msae_reconstruct
from ssmae_estimator import load_ssmae, reconstruct as ssmae_reconstruct

STAGES = ['clean', 'gaussian', 'stripe', 'dead', 'mixed', 'clean']
KNOWN_STAGES = STAGES + ['offset']
NO_REPAIR = ('source', 'cela', 'tent', 'eata', 'sar', 'sga', 'sga_anchor')
SGA_METHODS = ('sga', 'sga_anchor', 'masr_sga', 'masr_sga_anchor')
MSAE_METHODS = ('masr_msae', 'csr_msae', 'csr_msae_risk', 'csr_conf_msae')
SSMAE_METHODS = ('masr_ssmae',)


def corruption(scene, kind, severity, mean, std, seed):
    rng = np.random.default_rng(seed)
    x = scene.copy()
    channels = x.shape[-1]
    if kind == 'clean':
        return x
    if kind == 'offset':
        # Scene-wide band miscalibration: non-zero, band-localized additive faults.
        count = max(2, int(0.03 * channels * severity))
        bands = rng.choice(channels, size=min(count, channels), replace=False)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=len(bands))
        magnitude = rng.uniform(0.5, 1.5, size=len(bands)).astype(np.float32)
        x[:, :, bands] += signs * magnitude * severity * std[bands]
    if kind in ('gaussian', 'mixed'):
        factors = rng.uniform(0.4, 1.6, size=channels).astype(np.float32)
        sigma = (0.15 * severity) * std * factors
        x += rng.normal(size=x.shape).astype(np.float32) * sigma
    if kind in ('stripe', 'mixed'):
        bands = rng.choice(channels, size=max(4, int(0.20 * channels)), replace=False)
        for channel in bands:
            cols = rng.choice(x.shape[1], size=max(2, int(0.15 * x.shape[1])), replace=False)
            offsets = rng.normal(0, 0.35 * severity * std[channel], size=len(cols)).astype(np.float32)
            x[:, cols, channel] += offsets
    if kind in ('dead', 'mixed'):
        count = max(2, int((0.03 if kind == 'dead' else 0.015) * channels * severity))
        bands = rng.choice(channels, size=min(count, channels), replace=False)
        x[:, :, bands] = 0
    return x


def mask_aware_estimates(raw, anomaly, source_mean):
    """Median and inverse-distance estimates using only non-anomalous neighbors."""
    channels = raw.shape[-1]
    offsets = (-2, -1, 1, 2)
    values = []
    valid = []
    weights = []
    for offset in offsets:
        indices = np.clip(np.arange(channels) + offset, 0, channels - 1)
        inside = (np.arange(channels) + offset >= 0) & (np.arange(channels) + offset < channels)
        value = raw[:, :, :, indices]
        is_valid = (1 - anomaly[:, indices]) * inside[None, :]
        values.append(value)
        valid.append(is_valid)
        weights.append(np.full((raw.shape[0], channels), 1 / abs(offset), dtype=np.float32) *
                       is_valid)
    values = np.stack(values, axis=1)  # B,4,H,W,C
    valid = np.stack(valid, axis=1)[:, :, None, None, :]
    weights = np.stack(weights, axis=1)[:, :, None, None, :]
    masked = np.where(valid > 0, values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        median = np.nanmedian(masked, axis=1)
    denominator = weights.sum(axis=1)
    weighted = (np.where(valid > 0, values, 0) * weights).sum(axis=1) / np.maximum(denominator, 1e-12)
    fallback = np.broadcast_to(source_mean, raw.shape)
    median = np.where(np.isfinite(median), median, fallback)
    weighted = np.where(denominator > 0, weighted, fallback)
    return median.astype(np.float32), weighted.astype(np.float32)


def spectral_residual(patches):
    residual = np.abs(patches[:, :, :, 1:-1] -
                      0.5 * (patches[:, :, :, :-2] + patches[:, :, :, 2:]))
    return residual.mean(axis=(1, 2))


def source_statistics(scene, coords, train_idx):
    patches = extract(scene, coords[train_idx])
    residual = spectral_residual(patches)
    patch_mean = patches.mean(axis=(1, 2))
    patch_std = patches.std(axis=(1, 2))
    mean_median = np.median(patch_mean, axis=0)
    std_median = np.median(patch_std, axis=0)
    mean_q99_deviation = np.quantile(np.abs(patch_mean - mean_median), .99, axis=0) + 1e-6
    std_q99_deviation = np.quantile(np.abs(patch_std - std_median), .99, axis=0) + 1e-6
    residual_median = np.median(residual, axis=0)
    residual_q99_deviation = np.quantile(residual, .99, axis=0) - residual_median + 1e-6
    central = scene[coords[train_idx][:, 0], coords[train_idx][:, 1]]
    return {
        'mean': central.mean(axis=0),
        'std': central.std(axis=0) + 1e-6,
        'residual_median': residual_median,
        'residual_q99_deviation': residual_q99_deviation,
        'shape_stats': (mean_median, mean_q99_deviation, std_median, std_q99_deviation),
    }


def source_fishers(state, backbone, num_classes, scene, coords, y, train_idx, pca):
    """Precompute diagonal Fisher importance on at most 2,000 labeled source patches."""
    selected = train_idx
    if len(selected) > 2000:
        selected = np.sort(np.random.default_rng(345).choice(selected, 2000, replace=False))
    transformed = pca.transform(scene.reshape(-1, scene.shape[-1])).reshape(*scene.shape[:2], -1).astype(np.float32)
    patches = to_tensor(extract(transformed, coords[selected]))
    model = build_model(backbone, num_classes)
    model.load_state_dict(copy.deepcopy(state))
    model.train()
    sums = {name: torch.zeros_like(parameter) for name, parameter in model.named_parameters() if 'norm.' in name}
    count = 0
    for start in range(0, len(patches), 64):
        data = patches[start:start + 64]
        # Labels are source training labels, aligned with the selected source centers.
        labels = torch.from_numpy(y[selected[start:start + 64]])
        model.zero_grad()
        loss = F.cross_entropy(model(data), labels)
        loss.backward()
        for name, parameter in model.named_parameters():
            if name in sums and parameter.grad is not None:
                sums[name] += parameter.grad.detach().square()
        count += len(data)
    fishers = {}
    for name, parameter in model.named_parameters():
        if name in sums:
            fishers[name] = (sums[name] / max(count, 1), parameter.detach().clone())
    print(f'COMPUTED_SOURCE_FISHERS samples={count}', flush=True)
    return fishers


def prepare_stages(scene, pca, stats, severity, corruption_seed, stage_names):
    prepared = []
    for stage_index, kind in enumerate(stage_names):
        raw = corruption(scene, kind, severity, stats['mean'], stats['std'],
                         corruption_seed + severity * 100 + stage_index)
        transformed = pca.transform(raw.reshape(-1, raw.shape[-1]))
        cube = transformed.reshape(*raw.shape[:2], -1).astype(np.float32)
        prepared.append({'kind': kind, 'raw': raw, 'cube': cube})
        print(f'PREPARED severity={severity} stage={stage_index} kind={kind}', flush=True)
    return prepared


def sga_ln_sensitivity(model, pca_dim=30):
    """Static first-order sensitivity of the SSFTT token LayerNorm channels to PCA components.

    The front-end convolutions are frozen during adaptation, so their weight
    magnitudes define a fixed linear map from PCA components to the 64-dim token
    feature space on which both LayerNorms operate:
      conv3d: output spectral position s sees components {s, s+1, s+2};
      conv2d: input channel index = conv1_channel * (pca_dim - 2) + s;
      tokens: residual path plus the token_wV mixing.
    Returns a row-normalized (dim, pca_dim) matrix.
    """
    with torch.no_grad():
        w1 = model.conv3d_features[0].weight.detach().abs()  # (8, 1, 3, 3, 3)
        tap = w1.sum(dim=(1, 2, 3)).cpu().numpy()  # (8, 3) per spectral tap
        spec_out = pca_dim - 2
        a1 = np.zeros((tap.shape[0], spec_out, pca_dim), dtype=np.float64)
        for s in range(spec_out):
            for delta in range(3):
                a1[:, s, s + delta] += tap[:, delta]
        w2 = model.conv2d_features[0].weight.detach().abs().sum(dim=(2, 3)).cpu().numpy()  # (64, 224)
        w2 = w2.reshape(w2.shape[0], tap.shape[0], spec_out)  # (64, 8, 28)
        s2 = np.einsum('jks,ksc->jc', w2.astype(np.float64), a1)
        wv = model.token_wV.detach().abs()[0].cpu().numpy().astype(np.float64)  # (64, 64)
        s_ln = s2 + wv.T @ s2  # residual token features plus token mixing
    row_sum = s_ln.sum(axis=1, keepdims=True)
    return (s_ln / np.maximum(row_sum, 1e-12)).astype(np.float32)


class Runner:
    def __init__(self, method, state, num_classes, stats, coords, y, pca, backbone='ssftt', fishers=None, batch_size=64, pca_dim=30,
                 sga_tau1=0.05, sga_tau2=0.05, sga_anchor_lambda=1e-3,
                 msae_path=None, risk_margin=0.05, device='cpu'):
        self.device = device
        self.method = method
        self.batch_size = batch_size
        self.pca_dim = pca_dim
        self.stats_source = stats
        self.pca = pca
        self.coords = coords
        self.y = y
        self.risk_margin = risk_margin
        self.msae_model = None
        if method in MSAE_METHODS:
            if msae_path is None or not Path(msae_path).exists():
                raise FileNotFoundError(f'MSAE checkpoint required for {method}: {msae_path}')
            self.msae_model, self.msae_mean, self.msae_std = load_msae(msae_path, stats, device=self.device)
        if method in SSMAE_METHODS:
            ssmae_path = Path(msae_path).parent / 'ssmae.pth' if msae_path else None
            if ssmae_path is None or not ssmae_path.exists():
                raise FileNotFoundError(f'SS-MAE checkpoint required for {method}: {ssmae_path}')
            self.ssmae_model, self.ssmae_mean, self.ssmae_std = load_ssmae(ssmae_path, stats, device=self.device)
        self.model = build_model(backbone, num_classes=num_classes, pca_dim=self.pca_dim)
        self.model.load_state_dict(copy.deepcopy(state))
        self.model.to(self.device)
        self.ln_params = []
        self.source_ln = []
        for name, parameter in self.model.named_parameters():
            if 'norm.' in name:
                self.ln_params.append(parameter)
                self.source_ln.append(parameter.detach().clone().to(self.device))
        self.optimizer = torch.optim.SGD(self.ln_params, lr=1e-3) if self.ln_params else None
        if method == 'cotta':
            self.teacher = copy.deepcopy(self.model).eval()
            self.source_all = {name: tensor.detach().clone().to(self.device)
                               for name, tensor in self.model.state_dict().items()}
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        if method == 'eata':
            self.fishers = {k: (imp.to(self.device), src.to(self.device))
                            for k, (imp, src) in fishers.items()} if fishers is not None else None
            self.e_margin = 0.4 * np.log(num_classes)
            self.current_model_probs = None
            self.optimizer = torch.optim.SGD(self.ln_params, lr=2.5e-4)
        if method == 'sar':
            self.e_margin = 0.4 * np.log(num_classes)
            self.ema_entropy = None
            self.source_all = {name: tensor.detach().clone().to(self.device)
                               for name, tensor in self.model.state_dict().items()}
            self.optimizer = torch.optim.SGD(self.ln_params, lr=1e-3, momentum=0.9)
        if method in SGA_METHODS:
            if backbone != 'ssftt':
                raise NotImplementedError('sga gating is implemented for the ssftt backbone only')
            self.sga_tau1 = sga_tau1
            self.sga_tau2 = sga_tau2
            self.sga_anchor_lambda = sga_anchor_lambda
            loadings = np.abs(self.pca.components_).astype(np.float32)  # (pca_dim, C)
            self.sga_loading_mass = loadings.sum(axis=1) + 1e-12
            self.sga_loadings = loadings
            self.sga_s_ln = sga_ln_sensitivity(self.model, pca_dim=self.pca_dim)
            self.sga_gates = []
            for parameter in self.ln_params:
                if parameter.ndim == 1 and parameter.numel() == self.sga_s_ln.shape[0]:
                    self.sga_gates.append(None)  # filled per batch with the 64-dim gate
                else:
                    raise NotImplementedError(f'unexpected norm parameter shape {tuple(parameter.shape)}')
        self.runtime_stats = {'accepted': 0, 'anomalous': 0, 'fallback': 0,
                              'total': 0, 'updates': 0, 'seconds': 0.0,
                              'gate_calls': 0, 'gate_active_sum': 0.0}

    def transform(self, patches):
        shape = patches.shape
        transformed = self.pca.transform(patches.reshape(-1, shape[-1]))
        return to_tensor(transformed.reshape(*shape[:-1], -1).astype(np.float32)).to(self.device)

    def cotta_batch(self, x0, adapt=True):
        batch_size = x0.shape[0]
        self.teacher.eval()
        with torch.no_grad():
            teacher_probability = (F.softmax(self.teacher(x0), dim=1) +
                                   F.softmax(self.teacher(torch.flip(x0, dims=[-1])), dim=1)) / 2
        prediction = teacher_probability.argmax(1).cpu().numpy()
        if adapt:
            self.model.train()
            student_log_probability = F.log_softmax(self.model(x0), dim=1)
            loss = F.kl_div(student_log_probability, teacher_probability, reduction='batchmean')
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.model.eval()
            with torch.no_grad():
                for teacher_parameter, student_parameter in zip(self.teacher.parameters(), self.model.parameters()):
                    teacher_parameter.mul_(0.999).add_(student_parameter, alpha=0.001)
                for teacher_buffer, student_buffer in zip(self.teacher.buffers(), self.model.buffers()):
                    if teacher_buffer.dtype.is_floating_point:
                        teacher_buffer.mul_(0.999).add_(student_buffer, alpha=0.001)
                    else:
                        teacher_buffer.copy_(student_buffer)
                # CoTTA stochastic restoration to the source state.
                for name, parameter in self.model.named_parameters():
                    restore = torch.rand_like(parameter) < 0.01
                    parameter.copy_(torch.where(restore, self.source_all[name], parameter))
            self.runtime_stats['updates'] += 1
        self.runtime_stats['total'] += batch_size
        return prediction

    def eata_batch(self, x0):
        """Official EATA filtering, entropy weighting and Fisher regularization."""
        self.model.train()
        outputs = self.model(x0)
        entropy = -(outputs.softmax(1) * outputs.log_softmax(1)).sum(1)
        ids1 = torch.where(entropy < self.e_margin)[0]
        ids2 = ids1
        if self.current_model_probs is not None and len(ids1) > 0:
            cosine = F.cosine_similarity(self.current_model_probs.unsqueeze(0),
                                         outputs[ids1].softmax(1), dim=1)
            ids2 = ids1[torch.where(torch.abs(cosine) < 0.05)[0]]
        updated_probs = self.current_model_probs
        if len(ids2) > 0:
            new_probs = outputs[ids2].softmax(1).mean(0).detach()
            updated_probs = new_probs if updated_probs is None else 0.9 * updated_probs + 0.1 * new_probs
        self.current_model_probs = updated_probs
        if len(ids2) == 0:
            self.optimizer.zero_grad()
            return False
        selected_entropy = entropy[ids2]
        coeff = 1 / torch.exp(selected_entropy.detach() - self.e_margin)
        loss = (selected_entropy * coeff).mean()
        if self.fishers is not None:
            for name, parameter in self.model.named_parameters():
                if name in self.fishers:
                    importance, source = self.fishers[name]
                    loss = loss + 2000.0 * (importance * (parameter - source).square()).sum()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return True

    def sga_batch(self, x0, anomaly):
        """Spectral-gated entropy minimization (Chapter 6 minimal experiment).

        The batch band-anomaly mask is mapped to a gate on the token LayerNorm
        channels via PCA loadings and the frozen front-end weight magnitudes.
        The gate keeps the top-k channels with k proportional to the number of
        anomalous PCA components, so the adapted degrees of freedom track the
        degradation degrees of freedom. Gradients are masked after backward,
        which for SGD without momentum is equivalent to updating only the gated
        channels. The model stays in eval mode (as in the tent path) so the
        front-end BatchNorm running statistics are never contaminated by
        corrupted batches. Batches with no detected anomaly are skipped, so
        clean stages can never drift.
        """
        band_fraction = anomaly.mean(axis=0)  # (C,) fraction of batch flagging each band
        if band_fraction.sum() <= 0:
            return False
        component_mass = (self.sga_loadings @ band_fraction) / self.sga_loading_mass
        # Enrichment gate: a component fires only if its anomalous loading mass
        # exceeds sga_tau1 times the uniform null (fraction of flagged bands).
        null_fraction = band_fraction.sum() / band_fraction.shape[0]
        component_gate = (component_mass > self.sga_tau1 * null_fraction).astype(np.float32)
        num_active = int(component_gate.sum())
        if num_active <= 0:
            return False
        channel_score = self.sga_s_ln @ component_gate
        dim = channel_score.shape[0]
        k = max(1, int(round(dim * num_active / self.pca_dim)))
        top = np.argpartition(channel_score, dim - k)[dim - k:]
        gate = np.zeros(dim, dtype=np.float32)
        gate[top] = 1.0
        gate_tensor = torch.from_numpy(gate).to(self.device)
        outputs = self.model(x0)
        probability = F.softmax(outputs, dim=1)
        loss = -(probability * probability.clamp_min(1e-8).log()).sum(1).mean()
        if self.method.endswith('anchor'):
            anchor = sum(((parameter - source).square() * gate_tensor).sum()
                         for parameter, source in zip(self.ln_params, self.source_ln))
            loss = loss + self.sga_anchor_lambda * anchor
        self.optimizer.zero_grad()
        loss.backward()
        with torch.no_grad():
            for parameter in self.ln_params:
                if parameter.grad is not None:
                    parameter.grad.mul_(gate_tensor)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.runtime_stats['gate_calls'] += 1
        self.runtime_stats['gate_active_sum'] += float(gate.sum())
        return True

    def sar_batch(self, x0):
        """Official two-step sharpness-aware reliable entropy minimization."""
        self.model.train()
        outputs = self.model(x0)
        entropy = -(outputs.softmax(1) * outputs.log_softmax(1)).sum(1)
        ids1 = torch.where(entropy < self.e_margin)[0]
        if len(ids1) == 0:
            return False
        self.optimizer.zero_grad()
        loss = entropy[ids1].mean()
        loss.backward()
        grad_norm = torch.norm(torch.stack([p.grad.norm(2) for p in self.ln_params if p.grad is not None]), p=2)
        old = [p.detach().clone() for p in self.ln_params]
        with torch.no_grad():
            for parameter in self.ln_params:
                if parameter.grad is not None:
                    parameter.add_(0.05 * parameter.grad / (grad_norm + 1e-12))
        self.optimizer.zero_grad()
        outputs2 = self.model(x0)
        entropy2 = -(outputs2.softmax(1) * outputs2.log_softmax(1)).sum(1)
        ids2 = torch.where(entropy2 < self.e_margin)[0]
        if len(ids2) > 0:
            second_value = entropy2[ids2].detach().mean().item()
            self.ema_entropy = second_value if self.ema_entropy is None else 0.9 * self.ema_entropy + 0.1 * second_value
            loss2 = entropy2[ids2].mean()
            loss2.backward()
        with torch.no_grad():
            for parameter, source in zip(self.ln_params, old):
                parameter.copy_(source)
        self.optimizer.step()
        self.optimizer.zero_grad()
        if self.ema_entropy is not None and self.ema_entropy < 0.2:
            self.model.load_state_dict(self.source_all)
            self.optimizer = torch.optim.SGD(self.ln_params, lr=1e-3, momentum=0.9)
            self.ema_entropy = None
        return True

    def batch(self, raw, cube0, adapt=True):
        batch_size = raw.shape[0]
        channels = raw.shape[-1]
        residual = spectral_residual(raw)
        z_residual = ((residual - self.stats_source['residual_median']) /
                      (self.stats_source['residual_q99_deviation'] + 1e-6))
        patch_mean = raw.mean(axis=(1, 2))
        patch_std = raw.std(axis=(1, 2))
        mean_median, mean_scale, std_median, std_scale = self.stats_source['shape_stats']
        z_mean = np.abs(patch_mean - mean_median) / (mean_scale + 1e-6)
        z_std = np.abs(patch_std - std_median) / (std_scale + 1e-6)
        support = np.maximum(z_mean, z_std)[:, 1:-1]
        score = np.minimum(z_residual, support)
        anomaly = np.zeros((batch_size, channels), dtype=np.float32)
        anomaly[:, 1:-1] = (score > 3.0).astype(np.float32)
        zero_band = (patch_std < 1e-8) & (np.abs(patch_mean) < 1e-8)
        zero_detected = np.zeros_like(zero_band)
        zero_detected[:, 1:-1] = zero_band[:, 1:-1] & (z_residual > 3.0)
        zero_detected[:, 0] = zero_band[:, 0]
        zero_detected[:, -1] = zero_band[:, -1]
        anomaly[zero_detected] = 1.0
        if self.method == 'repair_residual_only':
            anomaly[:] = 0.0
            anomaly[:, 1:-1] = (z_residual > 3.0).astype(np.float32)
        elif self.method == 'repair_shape_only':
            anomaly[:] = 0.0
            anomaly[:, 1:-1] = (support > 3.0).astype(np.float32)
        elif self.method == 'repair_zero_only':
            anomaly[:] = 0.0
        elif self.method in ('repair_localized', 'csr_localized'):
            # Residual evidence is used alone only for spectrally localized faults.
            # Widespread residual alerts are treated as global noise, not dead bands.
            residual_mask = np.zeros_like(anomaly)
            residual_mask[:, 1:-1] = (z_residual > 3.0).astype(np.float32)
            residual_fraction = residual_mask.mean(axis=1)
            localized = ((residual_fraction > 0) & (residual_fraction <= 0.20) &
                         ~zero_detected.any(axis=1))
            anomaly[:, 1:-1] = np.where(
                localized[:, None], residual_mask[:, 1:-1], anomaly[:, 1:-1])
        elif self.method in ('repair_batch_local', 'csr_batch_local', 'csr_safe',
                             'repair_confidence', 'repair_confidence05', 'repair_confidence10'):
            # Non-zero sensor faults must be consistent across the online batch and
            # supported by a batch-median mean shift. This rejects zero-mean noise.
            residual_mask = np.zeros_like(anomaly)
            residual_mask[:, 1:-1] = (z_residual > 3.0).astype(np.float32)
            residual_frequency = residual_mask.mean(axis=0)
            mean_evidence = np.median(z_mean[:, 1:-1], axis=0) > 1.0
            candidate = np.zeros(channels, dtype=bool)
            candidate[1:-1] = (residual_frequency[1:-1] > 0.5) & mean_evidence
            anomaly[:] = 0.0
            if 0 < candidate.sum() <= 0.20 * (channels - 2):
                anomaly[:, 1:-1] = ((residual_mask[:, 1:-1] > 0) &
                                    candidate[None, 1:-1]).astype(np.float32)
        anomaly[zero_detected] = 1.0
        anomaly_weights = anomaly[:, None, None, :]
        anomalous = anomaly.max(axis=1) > 0.05

        x0 = to_tensor(cube0).to(self.device)
        if self.method == 'cotta':
            self.runtime_stats['anomalous'] += int(anomalous.sum())
            return self.cotta_batch(x0, adapt=adapt)
        if self.method not in NO_REPAIR:
            estimation_mask = anomaly
            if self.method == 'repair_naive':
                # Ablation: ordinary interpolation may contaminate estimates with dead neighbors.
                estimation_mask = np.zeros_like(anomaly)
            estimate1, estimate2 = mask_aware_estimates(raw, estimation_mask, self.stats_source['mean'])
            if self.method == 'repair_source_mean':
                estimate1 = np.broadcast_to(self.stats_source['mean'], raw.shape).astype(np.float32)
            repair1 = (1 - anomaly_weights) * raw + anomaly_weights * estimate1
            repair2 = (1 - anomaly_weights) * raw + anomaly_weights * estimate2
            if self.method in MSAE_METHODS:
                # Learned reconstruction replaces the neighbor-median estimate;
                # the detector mask is identical to MASR/CSR for a controlled comparison.
                repair1 = msae_reconstruct(self.msae_model, self.msae_mean, self.msae_std,
                                           raw, anomaly)
            elif self.method in SSMAE_METHODS:
                # External estimator (SS-MAE spectral branch) under the same mask.
                repair1 = ssmae_reconstruct(self.ssmae_model, self.ssmae_mean,
                                            self.ssmae_std, raw, anomaly)
            if self.method in ('repair_weighted', 'repair_naive'):
                repair1 = repair2
            x1 = self.transform(repair1)
            if self.method not in ('repair_all', 'cela_repair', 'repair_naive',
                                   'repair_weighted', 'repair_source_mean', 'repair_confidence',
                                   'repair_confidence05', 'repair_confidence10',
                                   'masr_sga', 'masr_sga_anchor',
                                   'masr_msae', 'masr_ssmae', 'csr_msae_risk'):
                x2 = self.transform(repair2)

        self.model.eval()
        with torch.no_grad():
            out0 = self.model(x0)
        if self.method in NO_REPAIR:
            out = out0
            stable = torch.ones(batch_size, dtype=torch.bool, device=self.device)
            accepted = np.zeros(batch_size, dtype=bool)
        else:
            with torch.no_grad():
                out1 = self.model(x1)
                if self.method in ('repair_confidence', 'repair_confidence05', 'repair_confidence10',
                                   'csr_conf_msae'):
                    conf0 = F.softmax(out0, dim=1).max(1).values
                    conf1 = F.softmax(out1, dim=1).max(1).values
                    margin = {'repair_confidence': 0.0, 'repair_confidence05': 0.05,
                              'repair_confidence10': 0.10, 'csr_conf_msae': 0.0}[self.method]
                    accept = torch.from_numpy(anomalous).to(self.device) & (conf1 + margin >= conf0)
                elif self.method == 'csr_msae_risk':
                    # Risk-calibrated gate (Sec. 3.6): when a harmful repair is costlier
                    # than a missed beneficial one (b > a), the optimal threshold on the
                    # confidence gap is positive: accept only if conf1 >= conf0 + tau,
                    # i.e. demand a strictly positive confidence gain of at least tau.
                    conf0 = F.softmax(out0, dim=1).max(1).values
                    conf1 = F.softmax(out1, dim=1).max(1).values
                    accept = torch.from_numpy(anomalous).to(self.device) & (conf1 >= conf0 + self.risk_margin)
                elif self.method in ('repair_all', 'cela_repair', 'repair_naive',
                                   'repair_weighted', 'repair_source_mean',
                                   'repair_residual_only', 'repair_shape_only', 'repair_zero_only',
                                   'repair_localized', 'repair_batch_local',
                                   'masr_sga', 'masr_sga_anchor', 'masr_msae', 'masr_ssmae'):
                    accept = torch.ones(batch_size, dtype=torch.bool, device=self.device)
                else:
                    out2 = self.model(x2)
                    prob1 = F.softmax(out1, dim=1)
                    prob2 = F.softmax(out2, dim=1)
                    agree = out1.argmax(1) == out2.argmax(1)
                    mixture = (prob1 + prob2) / 2
                    js = 0.5 * ((prob1 * (prob1.clamp_min(1e-8).log() - mixture.clamp_min(1e-8).log())).sum(1) +
                                (prob2 * (prob2.clamp_min(1e-8).log() - mixture.clamp_min(1e-8).log())).sum(1))
                    hard = torch.from_numpy((score.max(axis=1) > 6.0) | zero_detected.any(axis=1)).to(self.device)
                    if self.method == 'csr_safe':
                        accept = torch.from_numpy(anomalous).to(self.device) & agree & (js < 0.05)
                    else:
                        accept = torch.from_numpy(anomalous).to(self.device) & (hard | (agree & (js < 0.05)))
                out = torch.where(accept[:, None], out1, out0)
                x_selected = torch.where(accept[:, None, None, None, None], x1, x0)
                stable = (~torch.from_numpy(anomalous).to(self.device)) | accept
                accepted = accept.detach().cpu().numpy()
        if self.method in NO_REPAIR:
            x_selected = x0
        self.runtime_stats['total'] += batch_size
        self.runtime_stats['accepted'] += int(accepted.sum())
        self.runtime_stats['anomalous'] += int(anomalous.sum())
        if self.method not in NO_REPAIR:
            self.runtime_stats['fallback'] += int((anomalous & ~accepted).sum())
        prediction = out.argmax(1).detach().cpu().numpy()

        if adapt and self.method in ('cela', 'tent', 'cela_repair', 'csr_ctta'):
            out_grad = self.model(x_selected)
            probability = F.softmax(out_grad, dim=1)
            with torch.no_grad():
                confidence = F.softmax(out, dim=1).max(1).values
            if self.method == 'tent':
                selected = torch.ones(batch_size, dtype=torch.bool)
            else:
                selected = (confidence >= 0.7) & stable
            if selected.any():
                entropy = -(probability[selected] * probability[selected].clamp_min(1e-8).log()).sum(1).mean()
                loss = entropy
                if self.method == 'csr_ctta':
                    anchor = sum(((parameter - source).square().sum()
                                  for parameter, source in zip(self.ln_params, self.source_ln)))
                    loss = loss + 1e-3 * anchor
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.runtime_stats['updates'] += 1
        if adapt and self.method == 'eata':
            self.runtime_stats['updates'] += int(self.eata_batch(x_selected))
        if adapt and self.method == 'sar':
            self.runtime_stats['updates'] += int(self.sar_batch(x_selected))
        if adapt and self.method in SGA_METHODS:
            x_adapt = x_selected if self.method.startswith('masr') else x0
            self.runtime_stats['updates'] += int(self.sga_batch(x_adapt, anomaly))
        return prediction

    def run_stage(self, stage, adapt=True):
        predictions = []
        start = time.time()
        for i in range(0, len(self.coords), self.batch_size):
            index = slice(i, min(i + self.batch_size, len(self.coords)))
            raw = extract(stage['raw'], self.coords[index])
            cube = extract(stage['cube'], self.coords[index])
            predictions.append(self.batch(raw, cube, adapt=adapt))
        self.runtime_stats['seconds'] += time.time() - start
        return np.concatenate(predictions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ip', 'pavia', 'salinas'], required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--methods', default='source,repair_all,csr_only,cela,tent,cela_repair,csr_ctta')
    parser.add_argument('--severities', type=int, nargs='+', default=[1])
    parser.add_argument('--corruption-seed', type=int, default=345)
    parser.add_argument('--cycles', type=int, default=1)
    parser.add_argument('--stage-order', default=None,
                        help='Optional comma-separated stage sequence; default: clean,gaussian,stripe,dead,mixed,clean')
    parser.add_argument('--stream-seed', type=int, default=991)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--sga-tau1', type=float, default=2.0,
                        help='PCA-component enrichment gate: mass / uniform-null ratio threshold')
    parser.add_argument('--sga-tau2', type=float, default=0.05,
                        help='LN-channel gate threshold on the propagated sensitivity score')
    parser.add_argument('--sga-anchor-lambda', type=float, default=1e-3,
                        help='Anchor weight for sga_anchor (gated channels only)')
    parser.add_argument('--msae-path', default=None,
                        help='MSAE checkpoint; defaults to <run-dir>/msae.pth when present')
    parser.add_argument('--risk-margin', type=float, default=0.05,
                        help='Cost-derived acceptance tolerance tau for csr_msae_risk')
    parser.add_argument('--threads', type=int, default=2,
                        help='torch CPU threads (default 2, as in the archived runs)')
    parser.add_argument('--device', default='cpu',
                        help="Torch device: 'cpu' or 'cuda'")
    parser.add_argument('--save-predictions', action='store_true')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(345)
    run_dir = Path(args.run_dir)
    scene, labels = load_scene(args.dataset)
    split = np.load(run_dir / 'split.npz')
    coords = split['coords']
    y = split['y']
    train_idx = split['train_idx']
    test_idx = split['test_idx']
    if args.limit and len(test_idx) > args.limit:
        rng = np.random.default_rng(args.stream_seed)
        test_idx = np.sort(rng.choice(test_idx, size=args.limit, replace=False))
    # One common random online order for every compared method.
    order_rng = np.random.default_rng(args.stream_seed)
    test_idx = test_idx[order_rng.permutation(len(test_idx))]
    test_coords = coords[test_idx]
    test_y = y[test_idx]
    pca = joblib.load(run_dir / 'pca.joblib')
    state = torch.load(run_dir / 'source.pth', map_location='cpu', weights_only=True)
    run_config = json.loads((run_dir / 'config.json').read_text()) if (run_dir / 'config.json').exists() else {}
    backbone = run_config.get('backbone', 'ssftt')
    pca_dim = run_config.get('pca_dim', 30)
    stats = source_statistics(scene, coords, train_idx)
    source_digest = hashlib.sha256((run_dir / 'source.pth').read_bytes()).hexdigest()
    output = {'config': vars(args), 'source_sha256': source_digest,
              'protocol': 'spatially buffered 5x5 patches; train-only PCA; predict-before-update; no stage reset',
              'num_test': len(test_idx), 'results': {}}
    methods = args.methods.split(',')
    fishers = source_fishers(state, backbone, int(labels.max()), scene, coords, y, train_idx, pca) if 'eata' in methods else None
    stage_order = args.stage_order.split(',') if args.stage_order else STAGES
    if any(kind not in KNOWN_STAGES for kind in stage_order):
        raise ValueError(f'Unknown stage order: {stage_order}')
    for severity in args.severities:
        prepared = prepare_stages(scene, pca, stats, severity, args.corruption_seed, stage_order * args.cycles)
        for method in methods:
            msae_path = args.msae_path
            if msae_path is None and method in MSAE_METHODS:
                candidate = run_dir / 'msae.pth'
                msae_path = str(candidate) if candidate.exists() else None
            if msae_path is None and method in SSMAE_METHODS:
                candidate = run_dir / 'msae.pth'
                msae_path = str(candidate) if candidate.exists() else None
            runner = Runner(method, state, int(labels.max()), stats, test_coords, test_y, pca, backbone, fishers, args.batch_size, pca_dim,
                            sga_tau1=args.sga_tau1, sga_tau2=args.sga_tau2, sga_anchor_lambda=args.sga_anchor_lambda,
                            msae_path=msae_path, risk_margin=args.risk_margin, device=args.device)
            rows = []
            stage_predictions = []
            for stage_index, stage in enumerate(prepared):
                prediction = runner.run_stage(stage)
                stage_predictions.append(prediction.tolist())
                row = {'stage_index': stage_index, 'kind': stage['kind'],
                       **classification_metrics(test_y, prediction, int(labels.max()))}
                rows.append(row)
                print(method, severity, stage_index, stage['kind'],
                      f"OA={100 * row['oa']:.4f}", flush=True)
            key = f'{method}_s{severity}'
            output['results'][key] = {'rows': rows, 'stats': runner.runtime_stats}
            if args.save_predictions:
                output['results'][key]['predictions'] = stage_predictions
                output['results'][key]['test_y'] = test_y.tolist()
            Path(args.out).write_text(json.dumps(output, indent=2))
        del prepared
    print('SAVED', args.out)


if __name__ == '__main__':
    main()
