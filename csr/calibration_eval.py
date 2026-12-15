"""Calibration evaluation supporting the risk-gating analysis.

Computes expected calibration error (ECE) and Brier score of the frozen
source classifier per corruption stage, for each available backbone. The
risk-gating theory predicts that gate reliability tracks calibration rather
than accuracy; this script produces the per-stage calibration table that
tests the prediction.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'csr'))
from spatial_protocol import load_scene, extract, to_tensor
from backbones import build_model
from spatial_experiment import prepare_stages, source_statistics, STAGES


def ece_brier(confidences, correctness, n_bins=15):
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (confidences > lo) & (confidences <= hi)
        if inside.any():
            ece += inside.mean() * abs(confidences[inside].mean() - correctness[inside].mean())
    return float(ece)


def stage_probabilities(model, cube, coords, batch_size=64):
    probs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            batch = to_tensor(extract(cube, coords[i:i + batch_size]))
            probs.append(F.softmax(model(batch), dim=1).numpy())
    return np.concatenate(probs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ip', 'pavia', 'salinas'], required=True)
    parser.add_argument('--run-dirs', nargs='+', required=True,
                        help='One run dir per backbone, e.g. runs/ip_spatial_s345 runs/ip_cnn2d_s345')
    parser.add_argument('--severities', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    scene, labels = load_scene(args.dataset)
    report = {'dataset': args.dataset, 'severities': args.severities, 'backbones': {}}
    for run_dir in args.run_dirs:
        run_dir = Path(run_dir)
        config = json.loads((run_dir / 'config.json').read_text())
        backbone = config.get('backbone', 'ssftt')
        split = np.load(run_dir / 'split.npz')
        coords, y, train_idx, test_idx = split['coords'], split['y'], split['train_idx'], split['test_idx']
        pca = joblib.load(run_dir / 'pca.joblib')
        state = torch.load(run_dir / 'source.pth', map_location='cpu', weights_only=True)
        model = build_model(backbone, int(labels.max()), pca_dim=config.get('pca_dim', 30))
        model.load_state_dict(state)
        stats = source_statistics(scene, coords, train_idx)
        backbone_rows = []
        for severity in args.severities:
            prepared = prepare_stages(scene, pca, stats, severity, 345, STAGES)
            for stage_index, stage in enumerate(prepared):
                probs = stage_probabilities(model, stage['cube'], coords[test_idx])
                confidence = probs.max(axis=1)
                prediction = probs.argmax(axis=1)
                correctness = (prediction == y[test_idx]).astype(np.float64)
                backbone_rows.append({
                    'severity': severity, 'stage_index': stage_index, 'kind': stage['kind'],
                    'oa': float(correctness.mean()),
                    'ece': ece_brier(confidence, correctness),
                    'mean_confidence': float(confidence.mean()),
                    'brier': float(np.mean(np.sum(probs ** 2, axis=1) -
                                           2 * probs[np.arange(len(probs)), y[test_idx]] + 1)),
                })
            del prepared
        report['backbones'][backbone] = backbone_rows
        print(f'DONE {backbone}', flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print('SAVED', args.out, flush=True)


if __name__ == '__main__':
    main()
