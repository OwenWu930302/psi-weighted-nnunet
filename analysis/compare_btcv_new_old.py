"""
BTCV：新版專家（每個 batch 都逐張計算 loss，*ps）vs 舊版專家 vs 對照組 allctrl
============================================================
三個層面，有資料就算、沒資料就略過：
  1. OOF（18 例）        fold_*/validation/summary.json（訓練結束時自動產生）
  2. 測試集（12 例）      $PSI_ROOT/btcv_test_pred/<trainer>/summary.json（5 折 ensemble）
  3. 訓練集（同 loss 前後） $PSI_ROOT/btcv_trainfit_pred/<trainer>/fold_k/summary.json
                          每個病例由拿它訓練的各折模型預測，取平均；分成被加權 / 未加權

比較：
  新 − 舊        舊專家約 20–28% 的 batch 走官方路徑（整批 Dice），新專家 0%：路徑比例的影響
  新 − allctrl   新專家與 allctrl 只差在 ×3 加權：乾淨的加權效果
  舊 − allctrl   原本的比較
  w1ctrl − baseline（僅 OOF）同設定重訓兩次：重訓雜訊的基準

規則：任一方為 nan 的「病例 × 器官」兩邊都排除後取平均；Wilcoxon 配對檢定。

用法：
  conda activate expertree
  source <倉庫>/env.sh
  python3 analysis/compare_btcv_new_old.py            # 預設 psi1
  python3 analysis/compare_btcv_new_old.py psi6 psi8  # 其他專家
"""
import glob
import json
import os
import sys
import warnings

import numpy as np
from scipy.stats import wilcoxon

H = os.environ.get('PSI_ROOT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
R = (os.environ.get('nnUNet_results') or f'{H}/nnUNet_data/nnUNet_results') + '/Dataset115_BTCV'
TF = f'{H}/tree_features'
LISTS = {'psi1': 'wcases_btcv_psi1_convex.csv', 'psi6': 'wcases_btcv_psi6_cc.csv', 'psi8': 'wcases_btcv_psi8_rotation.csv'}
TR = {'baseline': 'nnUNetTrainer', 'w1ctrl': 'nnUNetTrainer_btcv_w1ctrl', 'allctrl': 'nnUNetTrainer_btcv_allctrl'}


def read(f):
    out = {}
    for c in json.load(open(f))['metric_per_case']:
        n = os.path.basename(c['reference_file']).replace('.nii.gz', '')
        out[n] = np.array([np.nan if c['metrics'][m]['Dice'] is None else c['metrics'][m]['Dice']
                           for m in sorted(c['metrics'], key=int)], float)
    return out


def load_oof(tr):
    fs = sorted(glob.glob(f'{R}/{tr}__nnUNetPlans__2d/fold_[0-4]/validation/summary.json'))
    if len(fs) < 5:
        return None
    out = {}
    for f in fs:
        out.update(read(f))
    return {c: [v] for c, v in out.items()}


def load_test(tr):
    f = f'{H}/btcv_test_pred/{tr}/summary.json'
    return {c: [v] for c, v in read(f).items()} if os.path.exists(f) else None


def load_trainfit(tr):
    out = {}
    for f in sorted(glob.glob(f'{H}/btcv_trainfit_pred/{tr}/fold_[0-4]/summary.json')):
        k = f.split('/fold_')[1].split('/')[0]
        for c, v in read(f).items():
            out.setdefault(c, {})[k] = v
    return out or None


def case_delta(A, B, c):
    """A − B，同折配對、排除任一方 nan 的器官，再對折取平均"""
    a_list, b_list = A[c], B[c]
    if isinstance(a_list, dict):                       # trainfit：依折配對
        ks = sorted(set(a_list) & set(b_list))
        pairs = [(a_list[k], b_list[k]) for k in ks]
    else:
        pairs = [(a_list[0], b_list[0])]
    ds = []
    for a, b in pairs:
        a, b = a.copy(), b.copy()
        m = np.isnan(a) | np.isnan(b)
        a[m] = b[m] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            ds.append(np.nanmean(a) - np.nanmean(b))
    return float(np.mean(ds)) if ds else np.nan


def summarize(lab, d, width=30):
    d = np.array([x for x in d if not np.isnan(x)])
    if len(d) == 0:
        return
    p = float(wilcoxon(d).pvalue) if len(d) > 1 and np.any(d != 0) else float('nan')
    sd = d.std(ddof=1) if len(d) > 1 else float('nan')
    print(f'  {lab:<{width}} n={len(d):>2}  平均 {d.mean():+.4f}  標準差 {sd:.4f}  升/降 {(d > 0).sum()}/{(d < 0).sum()}  p={p:.3f}')


def run(name):
    old, new = f'nnUNetTrainer_btcv_{name}w3', f'nnUNetTrainer_btcv_{name}w3ps'
    L = {l.split(',')[0].strip() for l in open(f'{TF}/{LISTS[name]}', encoding='utf-8-sig').read().split('\n')[1:] if l.strip()}
    print('=' * 92)
    print(f'{name}：新 {new}  vs  舊 {old}  vs  allctrl　（清單 {len(L)} 例：{" ".join(sorted(L))}）')
    print('=' * 92)

    # ---------- 1. OOF ----------
    D = {k: load_oof(v) for k, v in {**TR, 'old': old, 'new': new}.items()}
    print('\n【1. OOF】每個病例由沒拿它訓練的那一折預測（泛化）')
    if D['new'] is None:
        print('  新專家 5 折尚未全部完成，略過')
    else:
        cases = sorted(D['new'])
        comps = [('new', 'old', '新 − 舊（路徑比例的影響）'), ('new', 'allctrl', '新 − allctrl（乾淨的加權效果）'),
                 ('old', 'allctrl', '舊 − allctrl'), ('w1ctrl', 'baseline', 'w1ctrl − baseline（重訓雜訊基準）')]
        print(f'  {"病例":<10}{"清單":<4}{"新−舊":>10}{"新−allctrl":>12}{"舊−allctrl":>12}{"w1−base":>10}')
        res = {c[2]: [] for c in comps}
        for c in cases:
            line = f'  {c:<10}{"是" if c in L else "否":<4}'
            for i, (a, b, lab) in enumerate(comps):
                d = case_delta(D[a], D[b], c) if D[a] and D[b] and c in D[a] and c in D[b] else np.nan
                res[lab].append(d)
                line += f'{d:>+{10 if i in (0, 3) else 12}.4f}'
            print(line)
        print()
        for lab, d in res.items():
            summarize(lab, d)

    # ---------- 2. 測試集 ----------
    T = {k: load_test(v) for k, v in {'baseline': TR['baseline'], 'allctrl': TR['allctrl'], 'old': old, 'new': new}.items()}
    print('\n【2. 測試集】12 例，5 折 ensemble')
    if T['new'] is None:
        print(f'  找不到 btcv_test_pred/{new}/summary.json，略過（需先推論 + 評估）')
    else:
        cases = sorted(T['new'])
        for a, b, lab in [('new', 'old', '新 − 舊'), ('new', 'allctrl', '新 − allctrl（乾淨的加權效果）'),
                          ('old', 'allctrl', '舊 − allctrl'), ('new', 'baseline', '新 − baseline'),
                          ('allctrl', 'baseline', 'allctrl − baseline')]:
            if T[a] and T[b]:
                summarize(lab, [case_delta(T[a], T[b], c) for c in cases if c in T[b]])

    # ---------- 3. 訓練集（同 loss 前後） ----------
    F = {k: load_trainfit(v) for k, v in {'allctrl': TR['allctrl'], 'old': old, 'new': new}.items()}
    print('\n【3. 訓練集】拿該病例訓練的各折模型預測（取平均）；加權前 = allctrl、加權後 = 專家')
    if F['new'] is None or F['allctrl'] is None:
        print(f'  找不到 btcv_trainfit_pred 的預測，略過（需先執行 predict_btcv_trainfit.sh）')
    else:
        for grp, sel in [('被加權', lambda c: c in L), ('未加權', lambda c: c not in L)]:
            for a, b, lab in [('new', 'allctrl', '新 − allctrl（乾淨的加權效果）'), ('old', 'allctrl', '舊 − allctrl'),
                              ('new', 'old', '新 − 舊')]:
                if F[a] and F[b]:
                    cs = [c for c in sorted(set(F[a]) & set(F[b])) if sel(c)]
                    summarize(f'[{grp}] {lab}', [case_delta(F[a], F[b], c) for c in cs], width=38)
        cs = [c for c in sorted(set(F['new']) & set(F['allctrl'])) if c in L]
        if cs:
            print(f'\n  被加權病例逐例（新專家 vs allctrl）')
            for c in cs:
                print(f'    {c}  Δ {case_delta(F["new"], F["allctrl"], c):+.4f}　（{len(set(F["new"][c]) & set(F["allctrl"][c]))} 折平均）')
    print()


if __name__ == '__main__':
    for n in (sys.argv[1:] or ['psi1']):
        run(n)