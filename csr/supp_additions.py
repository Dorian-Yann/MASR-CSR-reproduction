"""Generate supplementary additions S10-S13 from archived result JSONs.

S10: per-stage OA for the upgraded methods (learned estimator variants).
S11: per-stage calibration detail (ECE + Brier, both backbones).
S12: paired McNemar statistics (MSAE vs median).
S13: real-fault validation with the learned estimator (AVIRIS replay + HYDICE).
"""
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DS = {'ip': 'Indian Pines', 'pavia': 'Pavia', 'salinas': 'Salinas'}
METHOD_LABEL = {
    'source': 'Source', 'repair_all': 'Joint-Repair (repair_all)', 'repair_confidence': 'CSR',
    'masr_msae': 'MASR-MSAE', 'csr_conf_msae': 'CSR-MSAE', 'csr_msae_risk': 'CSR_risk-MSAE',
}
METHOD_FILE = {
    'source': 'msae_full', 'repair_all': 'msae_full', 'repair_confidence': 'csr_conf',
    'masr_msae': 'msae_full', 'csr_conf_msae': 'csr_conf', 'csr_msae_risk': 'risk_corrected',
}
METHODS = ['source', 'repair_all', 'repair_confidence', 'masr_msae', 'csr_conf_msae', 'csr_msae_risk']
KINDS = ['clean', 'gaussian', 'stripe', 'dead', 'mixed', 'clean']


def fmt_table(rows):
    lines = ['| Dataset | Method | clean | Gaussian | stripe | dead | mixed | clean (return) | mOA | Worst |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| ' + ' | '.join(r) + ' |')
    return '\n'.join(lines) + '\n'


def s10():
    out = []
    cache = {}
    for sev in (1, 2, 3):
        rows = []
        for ds in ['ip', 'pavia', 'salinas']:
            for method in METHODS:
                src = METHOD_FILE[method]
                if (ds, src) not in cache:
                    cache[(ds, src)] = json.load(open(ROOT / 'results' / f'{ds}_{src}.json'))
                d = cache[(ds, src)]
                key = f'{method}_s{sev}'
                if key not in d['results']:
                    continue
                stage_rows = d['results'][key]['rows']
                oas = [r['oa'] for r in stage_rows]
                worst = min(oas[:-1]) if len(oas) == 6 else min(oas)
                moa = statistics.mean(oas)
                vals = [f'{100*o:.2f}' for o in oas]
                rows.append([DS[ds], METHOD_LABEL[method], *vals, f'{100*moa:.2f}', f'{100*worst:.2f}'])
        out.append(f'## Table S10{"abc"[sev-1]}. Per-stage OA (%) for the learned-estimator '
                   f'methods at severity {sev}, complementing Tables S1--S3.\n')
        out.append(fmt_table(rows))
    return '\n'.join(out)


def s11():
    rows_ece, rows_brier = [], []
    for ds in ['ip', 'salinas', 'pavia']:
        d = json.load(open(ROOT / 'results' / f'{ds}_calibration.json'))
        for bb, entries in d['backbones'].items():
            for e in entries:
                rows_ece.append([DS[ds], 'SSFTT' if bb == 'ssftt' else '2D-CNN',
                                 str(e['severity']), e['kind'], str(e['stage_index']),
                                 f"{e['ece']:.3f}", f"{e['mean_confidence']:.3f}", f"{100*e['oa']:.2f}"])
    head = ('| Dataset | Backbone | Sev. | Stage | Index | ECE | Mean conf. | OA (%) |\n'
            '|---|---|---:|---|---:|---:|---:|---:|\n')
    tbl = head + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows_ece)
    return ('## Table S11. Per-stage calibration detail behind Section 5.6.3 '
            '(expected calibration error and mean confidence per stage).\n\n' + tbl + '\n')


def s12():
    md = (ROOT / 'results' / 'msae_paired_statistics.md').read_text(encoding='utf-8')
    lines = md.splitlines()
    desc = [l for l in lines if l.startswith('McNemar')]
    tbl = [l for l in lines if l.startswith('|')]
    return ('## Table S12. Paired McNemar statistics comparing MASR-MSAE and '
            'neighbor-median repair at severity 2 (Holm correction across 12 tests).\n\n'
            + '\n'.join(desc) + '\n\n' + '\n'.join(tbl) + '\n')


def s14():
    rows = []
    for sev in (1, 2, 3):
        for ds in ['ip', 'salinas', 'pavia']:
            d = json.load(open(ROOT / 'results' / f'{ds}_ssmae_full.json'))
            rows_data = d['results'][f'masr_ssmae_s{sev}']['rows']
            oas = [r['oa'] for r in rows_data]
            worst = min(oas[:-1])
            moa = statistics.mean(oas)
            vals = [f'{100*o:.2f}' for o in oas]
            rows.append([DS[ds], 'MASR-SSMAE', str(sev), *vals, f'{100*moa:.2f}', f'{100*worst:.2f}'])
    head = ('| Dataset | Method | Sev. | clean | Gaussian | stripe | dead | mixed | clean (return) | mOA | Worst |\n'
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n')
    tbl = head + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows)
    return ('## Table S14. Per-stage OA (%) of the external estimator variant '
            '(SS-MAE spectral branch, accept-all) on the nine full-stream settings, '
            'complementing Table S10.\n\n' + tbl + '\n')


def s13():
    rows = []
    for ds, fname in [('ip', 'realbadbands_ip_msae'), ('salinas', 'realbadbands_salinas_msae')]:
        d = json.load(open(ROOT / 'results' / f'{fname}.json'))
        for method, m in d['results'].items():
            if method == 'detection':
                continue
            label = {'source': 'Source', 'repair_all': 'Joint-Repair (repair_all)',
                     'masr_msae': 'MASR-MSAE', 'masr_sga': 'MASR-SGA'}[method]
            rows.append([DS[ds], label, f"{100*m['oa']:.2f}", f"{100*m['aa']:.2f}", f"{m['kappa']:.3f}"])
    dc = json.load(open(ROOT / 'results' / 'dc_mall_msae.json'))
    for key, m in dc['results'].items():
        method, stage = key.split('@')
        label = {'source': 'Source', 'repair_all': 'Joint-Repair (repair_all)',
                 'repair_confidence': 'CSR', 'masr_msae': 'MASR-MSAE'}[method]
        rows.append(['HYDICE DC Mall (' + stage + ')', label,
                     f"{100*m['oa']:.2f}", f"{100*m['aa']:.2f}", f"{m['kappa']:.3f}"])
    head = ('| Scene | Method | OA (%) | AA (%) | Kappa |\n|---|---|---:|---:|---:|\n')
    tbl = head + '\n'.join('| ' + ' | '.join(r) + ' |' for r in rows)
    return ('## Table S13. Real-fault validation including the learned estimator: '
            'archive-flagged unusable-band replay on the AVIRIS scenes and the measured '
            'HYDICE fault profile (complements Table S9).\n\n' + tbl + '\n')


addition = '\n\n' + s10() + '\n\n' + s11() + '\n\n' + s12() + '\n\n' + s13() + '\n\n' + s14()
md = (ROOT / 'supplementary_tables_S1-S9.md').read_text(encoding='utf-8')
md = md.replace('# Supplementary tables (generated from archived result files)',
                '# Supplementary tables (generated from archived result files)')
out = ROOT / 'supplementary_tables_S1-S14.md'
out.write_text(md.rstrip() + addition, encoding='utf-8')
print('written', out)
