"""Leakage-controlled source training for SSFTT on public HSI scenes.

Protocol: class-covered spatial source clusters; test centers whose patches
would overlap any source patch are removed. PCA is fitted only on pixels inside
source patches. No target labels or target statistics are used for adaptation.
"""
import argparse
import os
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import scipy.io as sio
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(os.environ.get('CSR_ROOT', str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT / 'HSI_SSFTT/cls_SSFTT_IP'))
from backbones import build_model

PATCH = 5
PCA_DIM = 30


def load_scene(name):
    if name == 'ip':
        folder = ROOT / 'HSI_SSFTT/data'
        scene = sio.loadmat(folder / 'Indian_pines_corrected.mat')['indian_pines_corrected']
        labels = sio.loadmat(folder / 'Indian_pines_gt.mat')['indian_pines_gt']
    elif name == 'pavia':
        folder = ROOT / 'data/pavia'
        scene = sio.loadmat(folder / 'PaviaU.mat')['paviaU']
        labels = sio.loadmat(folder / 'PaviaU_gt.mat')['paviaU_gt']
    elif name == 'salinas':
        folder = ROOT / 'data/salinas'
        scene = sio.loadmat(folder / 'Salinas_corrected.mat')['salinas_corrected']
        labels = sio.loadmat(folder / 'Salinas_gt.mat')['salinas_gt']
    else:
        raise ValueError(name)
    return scene.astype(np.float32), labels.astype(np.int64)


def extract(scene, coords, patch=PATCH):
    r = patch // 2
    padded = np.pad(scene, ((r, r), (r, r), (0, 0)), mode='reflect')
    return np.stack([padded[y:y + patch, x:x + patch] for y, x in coords]).astype(np.float32)


def to_tensor(patches):
    return torch.from_numpy(patches).permute(0, 3, 1, 2).unsqueeze(1).float()


def buffered_split(labels, seed=345, train_ratio=0.1, patch=PATCH, num_clusters=3):
    """Class-covered, spatially clustered source samples and non-overlapping test samples.

    A short deterministic stochastic search chooses multiple source clusters per
    class. Samples in the buffer are excluded rather than assigned to either set.
    The returned centers make the chosen split exactly reproducible.
    """
    coords = np.argwhere(labels > 0)
    y = labels[labels > 0].astype(np.int64) - 1
    classes = np.unique(y)
    counts = np.array([(y == c).sum() for c in classes])
    target = np.maximum(1, np.ceil(train_ratio * counts).astype(int))

    def make_train(centers):
        selected = []
        for class_index, c in enumerate(classes):
            ids = np.where(y == c)[0]
            chosen = []
            count = target[class_index]
            quotas = [count // num_clusters + (1 if j < count % num_clusters else 0)
                      for j in range(num_clusters)]
            for cluster, quota in enumerate(quotas):
                distance = ((coords[ids] - coords[centers[class_index, cluster]]) ** 2).sum(axis=1)
                added = 0
                for index in ids[np.argsort(distance)]:
                    if index not in chosen:
                        chosen.append(index)
                        added += 1
                    if added == quota:
                        break
            if len(chosen) < count:
                distances = np.stack([((coords[ids] - coords[centers[class_index, j]]) ** 2).sum(axis=1)
                                      for j in range(num_clusters)])
                for index in ids[np.argsort(distances.min(axis=0))]:
                    if index not in chosen:
                        chosen.append(index)
                    if len(chosen) == count:
                        break
            selected.extend(chosen[:count])
        return np.sort(selected)

    def evaluate(centers):
        train_idx = make_train(centers)
        source = np.zeros(labels.shape, dtype=np.uint8)
        source[coords[train_idx, 0], coords[train_idx, 1]] = 1
        forbidden = cv2.dilate(source, np.ones((2 * patch - 1, 2 * patch - 1), np.uint8))
        candidate = np.ones(len(y), dtype=bool)
        candidate[train_idx] = False
        test_mask = candidate & (forbidden[coords[:, 0], coords[:, 1]] == 0)
        test_counts = np.array([((y == c) & test_mask).sum() for c in classes])
        coverage = int((test_counts >= 1).sum())
        coverage5 = int((test_counts >= 5).sum())
        score = (10000 * coverage + 2000 * coverage5 +
                 100 * np.minimum(test_counts, 20).sum() + .01 * test_mask.sum())
        return score, coverage, coverage5, train_idx, test_mask

    rng = np.random.default_rng(seed)
    centers = np.array([[rng.choice(np.where(y == c)[0]) for _ in range(num_clusters)]
                        for c in classes])
    current = evaluate(centers)
    best = (current[0], centers.copy(), current)
    iterations = 2000
    for iteration in range(iterations):
        proposal = centers.copy()
        c = int(rng.integers(0, len(classes)))
        cluster = int(rng.integers(0, num_clusters))
        proposal[c, cluster] = rng.choice(np.where(y == c)[0])
        result = evaluate(proposal)
        temperature = max(1, 500 * (1 - iteration / iterations))
        if result[0] > current[0] or rng.random() < np.exp((result[0] - current[0]) / temperature):
            centers, current = proposal, result
        if result[0] > best[0]:
            best = (result[0], proposal.copy(), result)
        if result[1] == len(classes) and result[2] == len(classes):
            best = (result[0], proposal.copy(), result)
            break
    centers, current = best[1], best[2]
    train_idx = current[3]
    test_idx = np.where(current[4])[0]
    if len(np.unique(y[train_idx])) != len(classes) or len(np.unique(y[test_idx])) != len(classes):
        raise RuntimeError('Could not obtain all classes in both spatially isolated splits')
    buffered_split.last_centers = centers
    return coords, y, train_idx, test_idx


def source_pixels(scene, coords, train_idx, patch=PATCH):
    """Unique pixels in source patches, used for PCA and band statistics."""
    mask = np.zeros(scene.shape[:2], dtype=bool)
    r = patch // 2
    for y, x in coords[train_idx]:
        y0, y1 = max(0, y - r), min(scene.shape[0], y + r + 1)
        x0, x1 = max(0, x - r), min(scene.shape[1], x + r + 1)
        mask[y0:y1, x0:x1] = True
    return scene[mask], mask


def classification_metrics(y, pred, num_classes):
    cm = confusion_matrix(y, pred, labels=np.arange(num_classes))
    per_class = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    return {
        'oa': float(accuracy_score(y, pred)),
        'aa': float(per_class.mean()),
        'kappa': float(cohen_kappa_score(y, pred)),
        'per_class': per_class.tolist(),
        'confusion_matrix': cm.tolist(),
    }


def predict(model, patches, batch_size=64):
    model.eval()
    output = []
    with torch.no_grad():
        for i in range(0, len(patches), batch_size):
            output.append(model(to_tensor(patches[i:i + batch_size])).argmax(1).cpu().numpy())
    return np.concatenate(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ip', 'pavia', 'salinas'], required=True)
    parser.add_argument('--seed', type=int, default=345)
    parser.add_argument('--backbone', choices=['ssftt', 'ssrn', 'cnn2d'], default='ssftt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--pca-dim', type=int, default=30)
    parser.add_argument('--limit-test', type=int, default=0,
                        help='Optional fixed stratified test-stream cap; 0 uses all eligible pixels.')
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene, labels = load_scene(args.dataset)
    coords, y, train_idx, test_idx = buffered_split(labels, args.seed, patch=PATCH)
    source_centers = buffered_split.last_centers
    if args.limit_test and len(test_idx) > args.limit_test:
        # Selection is made once from the spatially eligible test set and reused by every method.
        test_idx, _ = train_test_split(test_idx, train_size=args.limit_test,
                                       random_state=args.seed + 17, stratify=y[test_idx])
        test_idx = np.sort(test_idx)
    pixels, source_mask = source_pixels(scene, coords, train_idx)
    pca = PCA(n_components=args.pca_dim, whiten=True, random_state=args.seed)
    pca.fit(pixels)
    transformed = pca.transform(scene.reshape(-1, scene.shape[-1])).reshape(*scene.shape[:2], args.pca_dim).astype(np.float32)
    train_patches = extract(transformed, coords[train_idx])
    test_patches = extract(transformed, coords[test_idx])

    model = build_model(args.backbone, num_classes=int(labels.max()), pca_dim=args.pca_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(to_tensor(train_patches), torch.from_numpy(y[train_idx])),
        batch_size=32, shuffle=True, generator=generator)
    start = time.time()
    history = []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for data, target in loader:
            # Dihedral augmentation preserves spectra and improves spatial robustness.
            if torch.rand(()) < 0.5:
                data = torch.flip(data, dims=[-1])
            if torch.rand(()) < 0.5:
                data = torch.flip(data, dims=[-2])
            if torch.rand(()) < 0.5:
                data = data.transpose(-1, -2)
            optimizer.zero_grad()
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(float(np.mean(losses)))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f'{args.dataset} seed={args.seed} epoch={epoch + 1} loss={history[-1]:.6f}', flush=True)
    train_seconds = time.time() - start
    train_pred = predict(model, train_patches)
    test_pred = predict(model, test_patches)
    result = {
        'dataset': args.dataset,
        'backbone': args.backbone,
        'seed': args.seed,
        'patch': PATCH,
        'pca_dim': args.pca_dim,
        'epochs': args.epochs,
        'train_ratio_before_buffer': 0.1,
        'scene_shape': list(scene.shape),
        'num_labeled': int(len(y)),
        'num_train': int(len(train_idx)),
        'num_test': int(len(test_idx)),
        'num_source_pca_pixels': int(len(pixels)),
        'train_seconds': train_seconds,
        'train_metrics': classification_metrics(y[train_idx], train_pred, int(labels.max())),
        'clean_test_metrics': classification_metrics(y[test_idx], test_pred, int(labels.max())),
        'loss_history': history,
    }
    # Verify the defining no-overlap invariant independently of the split implementation.
    minimum_distance = PATCH
    for start in range(0, len(test_idx), 512):
        distances = np.abs(coords[test_idx[start:start + 512], None, :] -
                           coords[train_idx][None, :, :]).max(axis=2)
        minimum_distance = min(minimum_distance, int(distances.min()))
    result['minimum_train_test_chebyshev_distance'] = minimum_distance
    assert minimum_distance >= PATCH
    torch.save(model.state_dict(), out_dir / 'source.pth')
    joblib.dump(pca, out_dir / 'pca.joblib')
    np.savez_compressed(out_dir / 'split.npz', coords=coords, y=y,
                        train_idx=train_idx, test_idx=test_idx, source_mask=source_mask,
                        source_cluster_center_indices=source_centers)
    (out_dir / 'source_result.json').write_text(json.dumps(result, indent=2))
    (out_dir / 'config.json').write_text(json.dumps(vars(args), indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ('loss_history', 'train_metrics', 'clean_test_metrics')}, indent=2))
    print('CLEAN_TEST', {k: v for k, v in result['clean_test_metrics'].items() if k not in ('per_class', 'confusion_matrix')})
    print('SAVED', out_dir)


if __name__ == '__main__':
    main()
