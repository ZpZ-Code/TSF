# Task E: collect logs/cosa_official_r3/*.log into results/E_cosa_rerun.csv (one row per run)
# and print per-group seed means (used in results/E_cosa_audit.md).
import csv
import glob
import json
import os
import re

import numpy as np

OUT = '/data/datasets/zpz/warehouse/TSF/审阅/26121103_数据质量与核心假设复核'
LOGDIR = os.path.join(OUT, 'logs/cosa_official_r3')
PAPER = {'F': 0.4574, 'P': 0.4482}
FROZEN_PAPER = 0.4695
DESC = {
    'R0': 'HEAD@527c0fe; round-2 command: POGT/PARTIAL_ADAPT/ADJUST_PRED all True',
    'R1': 'HEAD@527c0fe; PARTIAL_ADAPT False, ADJUST_PRED False (full GT only, delayed); BASE_LR 0.001',
    'R2': 'HEAD@527c0fe; PARTIAL_ADAPT False, ADJUST_PRED False; BASE_LR 0.005 (=eta_max)',
    'R3': 'first commit 43a8c8d (immediate full-horizon update, no delay); BASE_LR 0.001',
    'R4': 'first commit 43a8c8d; BASE_LR 0.005 (=eta_max)',
    'R3x': 'first commit 43a8c8d; scripts/cosa.sh keys taken literally (TTA.SIMPLE.*)',
    'R0z': 'HEAD@527c0fe Frozen (TTA off, TEST on)',
}

rows = []
frozen = None
for f in sorted(glob.glob(os.path.join(LOGDIR, '*.log'))):
    tag = os.path.basename(f)[:-4]
    txt = open(f).read()
    m_exit = re.search(r'### exit=(\d+)', txt)
    exitc = int(m_exit.group(1)) if m_exit else None
    group = tag.split('_')[0]
    mse = mae = nb = avgb = seed = lr = None
    variant = ''
    m = re.search(r'^\{"r3_extra": .*\}$', txt, re.M)
    if m:
        e = json.loads(m.group(0))['r3_extra']
        mse, mae, nb, avgb, seed, lr = e['test_mse'], e['test_mae'], e['n_batches'], e['avg_batch_size'], e['seed'], e['base_lr']
        variant = 'COSA-P' if e['paas'] else 'COSA-F'
    if group == 'R0z':
        mf = re.search(r'test_mse: ([0-9.]+), test_mae: ([0-9.]+)', txt)
        if mf is None:
            tfile = glob.glob('/data/datasets/zpz/warehouse/TSF/workspace/external/COSA_ICLR2026/results/COSA_r3_R0z_frozen/*/*/test.txt')
            mf = re.search(r'test_mse: ([0-9.]+), test_mae: ([0-9.]+)', open(tfile[0]).read()) if tfile else None
        if mf:
            mse, mae = float(mf.group(1)), float(mf.group(2))
            frozen = (mse, mae)
        variant = 'Frozen'
    if group == 'R3x':
        variant = 'COSA-F'
    paper = PAPER.get(variant[-1:]) if variant.startswith('COSA') else (FROZEN_PAPER if variant == 'Frozen' else None)
    rows.append(dict(run=tag, group=group, variant=variant, settings=DESC.get(group, ''), H=96,
                     seed=seed, base_lr=lr, n_batches=nb, avg_batch_size=None if avgb is None else round(avgb, 2),
                     mse=None if mse is None else round(mse, 6), mae=None if mae is None else round(mae, 6),
                     paper_mse=paper, gap_to_paper=None if (mse is None or paper is None) else round(mse - paper, 4),
                     exit_code=exitc, log_file=os.path.relpath(f, OUT)))

with open(os.path.join(OUT, 'results/E_cosa_rerun.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print('frozen', frozen)
groups = {}
for r in rows:
    if r['mse'] is None or r['group'] in ('R0z',):
        continue
    groups.setdefault((r['group'], r['variant']), []).append(r)
for k in sorted(groups):
    g = groups[k]
    ms = np.array([r['mse'] for r in g]); ma = np.array([r['mae'] for r in g])
    half = 1.96 * ms.std(ddof=1) / np.sqrt(len(ms)) if len(ms) > 1 else float('nan')
    print(f"{k[0]:4s} {k[1]:7s} n={len(g):2d} mse={ms.mean():.4f} sd={ms.std(ddof=1) if len(ms)>1 else 0:.4f} "
          f"ci95=[{ms.mean()-half:.4f},{ms.mean()+half:.4f}] min={ms.min():.4f} max={ms.max():.4f} "
          f"mae={ma.mean():.4f} paper={PAPER[k[1][-1]]} gap={ms.mean()-PAPER[k[1][-1]]:+.4f} "
          f"rel_gain={(1-ms.mean()/FROZEN_PAPER)*100:.2f}% avgB={np.mean([r['avg_batch_size'] for r in g]):.2f}")
