# Reproduction Package — Mask-Aware Spectral Reconstruction for Continual HSI Classification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25262120.svg)](https://doi.org/10.5281/zenodo.25262120)

GitHub mirror of the Zenodo archive [10.5281/zenodo.25262121](https://doi.org/10.5281/zenodo.25262121) (concept DOI: [10.5281/zenodo.25262120](https://doi.org/10.5281/zenodo.25262120)). Paper manuscript sources are intentionally excluded from this mirror (see `.gitignore`).

Version 6 (2026-12-06). This archive supports the manuscript
**"Mask-Aware Spectral Reconstruction for Continual Hyperspectral Image
Classification: Robustness and Failure Modes"**, including the upgraded
components added after the initial submission: the learned MSAE
reconstructor, the decision-theoretic acceptance analysis, the corrected
risk-calibrated gate, the external SS-MAE estimator comparison, and the
associated new experiments (Sections 3.4, 3.6, 5.5–5.6).

## Contents

```
CSR_reproduction_v6/
├─ README.md               ← this file
├─ csr/                    ← all experiment code (29 scripts)
├─ runs/                   ← checkpoints and protocol artifacts
│   ├─ {ip,salinas,pavia}_spatial_s345/   source.pth, pca.joblib, split.npz,
│   │                                     config.json, source_result.json,
│   │                                     msae.pth (MSAE reconstructor),
│   │                                     ssmae.pth (SS-MAE baseline)
│   ├─ ip_spatial_s345/msae_uniform.pth   uniform-mask ablation checkpoint (Sec. 5.6.1)
│   ├─ {ip,salinas,pavia}_cnn2d_s345/     second-backbone artifacts (Sec. 5.2.2, 5.4.7)
│   └─ dc_msae.pth                        MSAE checkpoint for HYDICE DC Mall (Sec. 5.5)
├─ results/                ← 55 result JSON/MD files (see mapping below)
├─ supplementary_tables_S1-S9.md   input of supp_additions.py (S10-S14 generated)
├─ supplementary_tables_S1-S14.md  final supplementary tables
├─ HSI_SSFTT/cls_SSFTT_IP/SSFTTnet.py  ← SSFTT backbone (imported by csr/backbones.py)
├─ figures/                ← all paper figures (PNG)
└─ realdata/               ← HYDICE sensor audit + label mask (dc.tif NOT included, see below)
```

## Result-to-paper mapping

| File | Paper location |
|---|---|
| `{ip,salinas,pavia}_spatial_full_{main,csr,masr_safe}.json` | Tables 2–3 (main full-stream results) |
| `{ip,salinas,pavia}_eata_sar_full.json` | EATA/SAR baselines, Sec. 5.3.2 |
| `{ip,salinas,pavia}_paired_s2.json`, `paired_statistics.json` | McNemar/Holm paired tests, Sec. 5.4.1 |
| `{ip,salinas,pavia}_preds_s2.json` | Per-class predictions, Sec. 5.4.4 |
| `{ip,salinas,pavia}_msae_full.json` | Learned-estimator full streams, Sec. 5.6.1 |
| `{ip,salinas,pavia}_csr_conf.json` | Confidence-gated CSR/CSR-MSAE (Sec. 3.5 rule), Sec. 5.6.1 |
| `{ip,salinas,pavia}_risk_corrected.json` | Risk-calibrated gate (tau=0.05), Sec. 5.6.2. This is the canonical risk-gate record; earlier internal risk-gate values in other files are superseded |
| `{ip,salinas,pavia}_ssmae_full.json` | External SS-MAE estimator streams, Sec. 5.6.1 |
| `*_recon_error_test.json`, `*_recon_error_ssmae.json` | Masked-band MAE (3 estimators), Sec. 5.6.1 |
| `*_calibration.json` | ECE per stage/backbone, Sec. 5.6.3 |
| `ip_msae_uniform_s2.json` | Mask-alignment ablation, Sec. 5.6.1 |
| `{ip,salinas}_msae_paired_s2.json` + `msae_paired_statistics.*` | MSAE McNemar/Holm analysis, Sec. 5.6.1 |
| `realbadbands_{ip,salinas}_msae.json` | AVIRIS real bad-band replay, Sec. 5.5 |
| `dc_mall_msae.json`, `dc_mall_msae_generic.json` | HYDICE measured-fault comparison, Sec. 5.5 |
| `{ip,salinas,pavia}_sga_full.json`, `*_cnn2d_full.json` | SGA baseline and second-backbone streams |

## Input data placement (NOT included, download required)

The three AVIRIS benchmark datasets are public and are NOT redistributed
here. Download them and place the files as follows (paths expected by
`csr/spatial_protocol.py`):

```
CSR_reproduction_v6/HSI_SSFTT/data/
├─ Indian_pines_corrected.mat, Indian_pines_gt.mat
├─ PaviaU.mat, PaviaU_gt.mat
└─ Salinas_corrected.mat, Salinas_gt.mat
```

Sources: the UPV/EHU Hyperspectral Remote Sensing Scenes collection
(https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)
for Indian Pines and Pavia University; Salinas is also available at
https://doi.org/10.5281/zenodo.15771735. The HYDICE Washington DC Mall scene
(`dc.tif`) goes to `realdata/dc.tif` (see the DC Mall section below).

## Environment

- Python 3.14, PyTorch ≥ 2.14 (CPU or CUDA) and torchvision, numpy, scipy,
  scikit-learn, statsmodels, matplotlib, joblib, tifffile,
  opencv-python (or opencv-python-headless), Pillow, einops
- All experiments are deterministic (fixed seeds) and were reproduced
  identically on CPU (torch 2.15.0+cpu) and GPU (torch 2.14.1+cu126):
  stage-level OA agreed to 4 decimal places on the verification run.

## Reproducing the upgraded experiments

```bash
# 1. Full-stream evaluation with the learned estimator (Sec. 5.6.1)
python csr/spatial_experiment.py --dataset ip --run-dir runs/ip_spatial_s345 \
    --methods source,repair_all,masr_msae,csr_msae_risk \
    --severities 1 2 3 --device cuda --out results/ip_msae_full.json

# 2. Confidence-gated variants (Sec. 3.5 rule; Sec. 5.6.1)
python csr/spatial_experiment.py --dataset ip --run-dir runs/ip_spatial_s345 \
    --methods repair_confidence,csr_conf_msae \
    --severities 1 2 3 --device cuda --out results/ip_csr_conf.json

# 3. Risk-calibrated gate, tau = 0.05 (Sec. 3.6, 5.6.2)
python csr/spatial_experiment.py --dataset ip --run-dir runs/ip_spatial_s345 \
    --methods csr_msae_risk --severities 1 2 3 --device cuda \
    --out results/ip_risk_corrected.json

# 4. MSAE pretraining from scratch (optional; checkpoints are provided)
python csr/msae.py --dataset ip --run-dir runs/ip_spatial_s345 --epochs 60

# 5. SS-MAE external estimator (Sec. 5.6.1; reimplementation of the spectral
#    branch of Lin et al. 2023, github.com/summitgao/SS-MAE)
python csr/ssmae_pretrain.py --dataset ip --run-dir runs/ip_spatial_s345 \
    --epochs 300 --device cuda
python csr/spatial_experiment.py --dataset ip --run-dir runs/ip_spatial_s345 \
    --methods masr_ssmae --severities 1 2 3 --device cuda \
    --out results/ip_ssmae_full.json

# 6. Mask-level reconstruction error on held-out test patches (Sec. 5.6.1)
python csr/reconstruction_eval.py --dataset ip --run-dir runs/ip_spatial_s345 \
    --out results/ip_recon_error_ssmae.json

# 7. Calibration (Sec. 5.6.3)
python csr/calibration_eval.py --dataset ip --run-dir runs/ip_spatial_s345 \
    --out results/ip_calibration.json

# 8. HYDICE Washington DC Mall (Sec. 5.5; requires dc.tif, see below)
python csr/dc_msae_experiment.py --variant archive --out results/dc_mall_msae.json
```

## Note on acceptance gates

The paper defines CSR as the confidence rule of Section 3.5
(`accept repair iff conf(repaired) >= conf(raw)`), implemented in
`repair_confidence` / `csr_conf_msae`; the risk-calibrated gate of
Section 3.6 demands a strictly positive confidence gain of at least tau
(`csr_msae_risk`, tau = 0.05). The `csr_only` / `csr_msae` methods retained
in the code are the earlier dual-estimator agreement gate used in internal
development and are NOT the rules reported in the paper.

## Washington DC Mall data

`realdata/dc_labels_project.json` and `realdata/sensor_audit.json` are
included. The raw scene `dc.tif` (191 x 1280 x 307 int16, ~235 MB) is NOT
included; it is the public HYDICE Washington DC Mall image distributed with
the Hyperspectral Remote Sensing Scenes collection
(https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes).
Place it at `realdata/dc.tif` to rerun the DC Mall experiments.

## Integrity

`CHECKSUMS.sha256` lists SHA-256 digests of every file in this archive.
