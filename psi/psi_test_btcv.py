#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BTCV 測試集（12 例）的病例層級 Ψ1、Ψ6、Ψ8 —— 與訓練集清單相同的計算方式
  預測來源：baseline（nnUNetTrainer）5 折 ensemble 的測試集預測 $PSI_ROOT/btcv_test_pred/nnUNetTrainer
            （只用模型預測，不用標註；標註僅用於 dice 欄）
  Ψ1、Ψ6：沿用 psi/run_all_psi.py 的函式，逐器官計算
  Ψ8：測試影像旋轉 15° → 用同一個 baseline 5 折 ensemble 推論 → 轉回 → 1 − Dice（同 run_psi8_btcv.py）
  病例層級：dice 取器官平均，Ψ 取器官中的最大值（同 recompute_caselevel.py）
輸出：$PSI_ROOT/tree_features/caselevel_btcv_test.csv
用法（在 repo 資料夾）：python3 psi/psi_test_btcv.py
中斷後重跑：已旋轉的影像、已推論的結果會沿用（--continue_prediction）
"""
import glob
import importlib.util
import json
import os
import subprocess
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import rotate

R = os.environ.get('PSI_ROOT') or sys.exit('請先 source env.sh')
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('run_all_psi', os.path.join(HERE, 'run_all_psi.py'))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)                      # 只載入函式（run_all_psi 的 main 不會執行）

RAW = f'{R}/nnUNet_data/nnUNet_raw/Dataset115_BTCV'
PRED = f'{R}/btcv_test_pred/nnUNetTrainer'
WORK = f'{R}/psi8_btcv_test_work'
ANGLE = 15
LABELS = {1: 'Aorta', 2: 'Gallbl', 3: 'KidL', 4: 'KidR', 5: 'Liver', 6: 'Pancr', 7: 'Spleen', 8: 'Stomach'}


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


# ---------- 標註 Dice（僅供 dice 欄，不參與 Ψ） ----------
dsc = {}
for c in json.load(open(f'{PRED}/summary.json'))['metric_per_case']:
    n = os.path.basename(c['reference_file']).replace('.nii.gz', '')
    dsc[n] = {LABELS[int(k)]: v['Dice'] for k, v in c['metrics'].items() if int(k) in LABELS}

preds = {os.path.basename(f).replace('.nii.gz', ''): f for f in sorted(glob.glob(f'{PRED}/*.nii.gz'))}
src = {}
for f in glob.glob(f'{RAW}/imagesTs/*.nii.gz'):
    b = os.path.basename(f).replace('.nii.gz', '')
    src[b[:-5] if b.endswith('_0000') else b] = f
todo = [k for k in sorted(preds) if k in src and k in dsc]
print(f'baseline 測試集預測 {len(preds)} 例，可對應影像與評估 {len(todo)} 例')
if not todo:
    sys.exit(f'找不到可對應的病例：預測 {list(preds)[:3]}　影像 {list(src)[:3]}')

# ---------- Ψ8：旋轉 → 推論 → 轉回 ----------
fin, fout = f'{WORK}/imagesRot', f'{WORK}/predRot'
os.makedirs(fin, exist_ok=True)
os.makedirs(fout, exist_ok=True)
print(f'旋轉 {ANGLE}°', end=' ', flush=True)
for k in todo:
    o = f'{fin}/{k}_0000.nii.gz'
    if not os.path.exists(o):
        img = nib.load(src[k])
        a = np.asarray(img.dataobj).astype(np.float32)
        ar = rotate(a, ANGLE, axes=(0, 1), reshape=False, order=1, mode='constant', cval=float(a.min()))
        nib.save(nib.Nifti1Image(ar, img.affine, img.header), o)
    print('.', end='', flush=True)
print()
print('推論旋轉影像（baseline 5 折 ensemble，與測試集預測相同）')
subprocess.run(['nnUNetv2_predict', '-i', fin, '-o', fout, '-d', '115', '-c', '2d', '-tr', 'nnUNetTrainer',
                '-f', '0', '1', '2', '3', '4', '--continue_prediction', '-npp', '1', '-nps', '1'], check=True)

# ---------- 逐器官 Ψ → 病例層級 ----------
rows = []
for k in todo:
    p0 = np.asarray(nib.load(preds[k]).dataobj)
    fr = f'{fout}/{k}.nii.gz'
    pb = None
    if os.path.exists(fr):
        pr = np.asarray(nib.load(fr).dataobj)
        pb = rotate(pr, -ANGLE, axes=(0, 1), reshape=False, order=0, mode='constant', cval=0)
    for lab, nm in LABELS.items():
        m = p0 == lab
        rows.append(dict(case=k, structure=nm, dice=dsc[k].get(nm),
                         psi1_convex=P.psi1_convex(m), psi6_cc=P.psi6_cc(m),
                         psi8_rotation=(1.0 - dice(m, pb == lab)) if pb is not None else np.nan))
    print('.', end='', flush=True)
print()
d = pd.DataFrame(rows)
d['dice'] = pd.to_numeric(d['dice'], errors='coerce')
recs = []
for case, g in d.groupby('case', sort=True):
    r = {'case': case, 'dice': g.dice.mean(), 'n_struct': len(g)}
    for c in ['psi1_convex', 'psi6_cc', 'psi8_rotation']:
        v = g[c].values.astype(float)
        r[c] = np.nanmax(v) if (~np.isnan(v)).any() else np.nan
    recs.append(r)
cd = pd.DataFrame(recs)
out = f'{R}/tree_features/caselevel_btcv_test.csv'
os.makedirs(os.path.dirname(out), exist_ok=True)
cd.to_csv(out, index=False)
print(cd.to_string(index=False, float_format='%.4f'))
print(f'\n→ {out}')