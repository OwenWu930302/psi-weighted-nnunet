"""
測試集：特徵明顯的病例，專家（w3n）相對對照組有沒有提升
============================================================
1. 測試集 Ψ：由 baseline 的測試集預測計算（不用標註、不用專家的預測）
     ACDC：tree_features/caselevel_acdc.csv（baseline all 模型，40 例）
     BTCV：tree_features/caselevel_btcv_test.csv（psi/psi_test_btcv.py，12 例）
2. 特徵明顯 = 套用「訓練集加權清單」的門檻（完全不看測試集決定門檻）
     前 30%（top）  ：Ψ ≥ 清單中最小的 Ψ
     最低 30%（bottom）：Ψ ≤ 清單中最大的 Ψ（ACDC Ψ10）
     > 0（gt0）     ：Ψ > 0（ACDC Ψ6、Ψ7）
3. 比較：專家 vs 對照組（權重 1、同一種逐張 loss：ACDC ps1ctrl、BTCV allctrl），另附 vs baseline
     病例 Dice = 器官平均；任一方為 NaN 的器官兩邊同時排除

輸出（$PSI_ROOT/tree_features/test_prominent/，格式同 weighted_cases）：
  test_prominent_<資料集>.csv    每個專家 × 全部測試病例，prominent = 是 / 否，逐器官前後
  test_prominent_summary.csv     特徵明顯組：對照組 → 專家，升 / 降、Wilcoxon；另附 vs baseline
  test_prominent_compare.csv     特徵明顯組 Δ vs 其他病例 Δ，兩組差距，Mann-Whitney
用法：python3 analysis/test_prominent_cases.py
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

H = os.environ.get('PSI_ROOT') or sys.exit('請先 source env.sh')
TF = f'{H}/tree_features'
OUT = f'{TF}/test_prominent'
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORG = {'ACDC': ['RV', 'Myo', 'LV'], 'BTCV': ['Aorta', 'Gallbl', 'KidL', 'KidR', 'Liver', 'Pancr', 'Spleen', 'Stomach']}
PSI_TABLE = {'ACDC': 'caselevel_acdc.csv', 'BTCV': 'caselevel_btcv_test.csv'}
PRED = {'ACDC': {'baseline': f'{H}/nnUNet/acdc_test_pred', 'control': f'{H}/nnUNet/acdc_test_pred_ps1ctrl',
                 'expert': f'{H}/nnUNet/acdc_test_pred_{{e}}'},
        'BTCV': {'baseline': f'{H}/btcv_test_pred/nnUNetTrainer', 'control': f'{H}/btcv_test_pred/nnUNetTrainer_btcv_allctrl',
                 'expert': f'{H}/btcv_test_pred/nnUNetTrainer_btcv_{{e}}'}}
CONTROL = {'ACDC': 'ps1ctrl', 'BTCV': 'allctrl'}
# (資料集, 專家, Ψ 欄位, 規則, 訓練集加權清單)
EXPERTS = [('ACDC', 'psi1w3n', 'psi1_convex', 'top', 'wcases_psi1_convex.csv'),
           ('ACDC', 'psi6w3n', 'psi6_cc', 'gt0', 'wcases_psi6_cc.csv'),
           ('ACDC', 'psi7w3n', 'psi7_genus', 'gt0', 'wcases_psi7_genus.csv'),
           ('ACDC', 'psi10w3n', 'psi10_centroid', 'bottom', 'wcases_acdc_psi10_centroid.csv'),
           ('BTCV', 'psi1w3n', 'psi1_convex', 'top', 'wcases_btcv_psi1_convex.csv'),
           ('BTCV', 'psi6w3n', 'psi6_cc', 'top', 'wcases_btcv_psi6_cc.csv'),
           ('BTCV', 'psi8w3n', 'psi8_rotation', 'top', 'wcases_btcv_psi8_rotation.csv')]


def read(d):
    f = f'{d}/summary.json'
    if not os.path.exists(f):
        return None
    out = {}
    for c in json.load(open(f))['metric_per_case']:
        n = os.path.basename(c['reference_file']).replace('.nii.gz', '')
        out[n] = np.array([np.nan if c['metrics'][k]['Dice'] is None else c['metrics'][k]['Dice']
                           for k in sorted(c['metrics'], key=int)], float)
    return out


def psi_table(ds):
    for p in (f'{TF}/{PSI_TABLE[ds]}', f'{REPO}/results/psi_caselevel/{PSI_TABLE[ds]}'):
        if os.path.exists(p):
            return pd.read_csv(p).set_index('case')
    return None


def pmean(a, b):
    a, b = a.copy(), b.copy()
    m = np.isnan(a) | np.isnan(b)
    a[m] = b[m] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmean(a), np.nanmean(b), a, b


def wil(d):
    d = np.asarray(d)
    return float(wilcoxon(d).pvalue) if len(d) > 1 and np.any(d != 0) else np.nan


os.makedirs(OUT, exist_ok=True)
rows, summ, comp = {'ACDC': [], 'BTCV': []}, [], []
for ds, ex, col, rule, lst in EXPERTS:
    T = psi_table(ds)
    if T is None:
        print(f'⚠ {ds} 找不到測試集 Ψ 表 {PSI_TABLE[ds]}，略過 {ex}')
        continue
    wl = pd.read_csv(f'{TF}/{lst}', encoding='utf-8-sig')
    if rule == 'top':
        thr = wl[col].min(); sel = lambda v: v >= thr; desc = f'≥ {thr:.6g}'
    elif rule == 'bottom':
        thr = wl[col].max(); sel = lambda v: v <= thr; desc = f'≤ {thr:.6g}'
    else:
        thr = 0.0; sel = lambda v: v > 0; desc = '> 0'
    base, ctrl, expt = read(PRED[ds]['baseline']), read(PRED[ds]['control']), read(PRED[ds]['expert'].format(e=ex))
    if expt is None or ctrl is None:
        print(f'⚠ {ds} {ex}：專家或對照組沒有測試集 summary.json，略過')
        continue
    cases = sorted(set(expt) & set(ctrl) & set(T.index))
    for c in cases:
        v = T.loc[c, col]
        prom = bool(not pd.isna(v) and sel(v))
        b, a, bb, aa = pmean(ctrl[c], expt[c])
        r = {'expert': ex, 'psi': col, 'rule': desc, 'case': c, 'psi_value': v, 'prominent': '是' if prom else '否',
             'control': CONTROL[ds], 'before_control': b, 'after_expert': a, 'delta': a - b,
             'result': '提升' if a > b else ('下降' if a < b else '持平')}
        if base is not None and c in base:
            x, y, _, _ = pmean(base[c], expt[c])
            r['baseline'], r['delta_vs_baseline'] = x, y - x
        for i, o in enumerate(ORG[ds]):
            r[f'{o}_before'], r[f'{o}_after'], r[f'{o}_delta'] = bb[i], aa[i], aa[i] - bb[i]
        rows[ds].append(r)
    R = pd.DataFrame([r for r in rows[ds] if r['expert'] == ex])
    P, N = R[R.prominent == '是'], R[R.prominent == '否']
    summ.append({'dataset': ds, 'expert': ex, 'psi': col, 'threshold_from_train_list': desc, 'control': CONTROL[ds],
                 'n_test': len(R), 'n_prominent': len(P),
                 'before_control': P.before_control.mean(), 'after_expert': P.after_expert.mean(),
                 'delta': P.delta.mean(), '提升': int((P.delta > 0).sum()), '下降': int((P.delta < 0).sum()),
                 'wilcoxon_p': wil(P.delta),
                 'delta_vs_baseline': P['delta_vs_baseline'].mean() if 'delta_vs_baseline' in P else np.nan,
                 'wilcoxon_p_vs_baseline': wil(P['delta_vs_baseline']) if 'delta_vs_baseline' in P else np.nan,
                 # 整個測試集（不分組）：專家 vs 對照組
                 'all_before_control': R.before_control.mean(), 'all_after_expert': R.after_expert.mean(),
                 'all_delta': R.delta.mean(), 'all_提升': int((R.delta > 0).sum()), 'all_下降': int((R.delta < 0).sum()),
                 'all_wilcoxon_p': wil(R.delta)})
    comp.append({'dataset': ds, 'expert': ex, 'control': CONTROL[ds],
                 'n_prominent': len(P), 'delta_prominent': P.delta.mean(),
                 '明顯組_提升': int((P.delta > 0).sum()), '明顯組_下降': int((P.delta < 0).sum()),
                 'n_other': len(N), 'delta_other': N.delta.mean(),
                 '其他_提升': int((N.delta > 0).sum()), '其他_下降': int((N.delta < 0).sum()),
                 'prominent_minus_other': P.delta.mean() - N.delta.mean(),
                 'mannwhitney_p': float(mannwhitneyu(P.delta, N.delta).pvalue) if len(P) and len(N) else np.nan})

for ds, rr in rows.items():
    if rr:
        f = f'{OUT}/test_prominent_{ds}.csv'
        pd.DataFrame(rr).to_csv(f, index=False, encoding='utf-8-sig', float_format='%.4f')
        print(f'→ {f}（{len(rr)} 列）')
S, C = pd.DataFrame(summ), pd.DataFrame(comp)
if len(S):
    S.to_csv(f'{OUT}/test_prominent_summary.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    C.to_csv(f'{OUT}/test_prominent_compare.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    pd.set_option('display.width', 250)
    print('\n測試集特徵明顯組：對照組（權重 1）→ 專家（w3n）；門檻取自訓練集加權清單')
    print(S[['dataset', 'expert', 'threshold_from_train_list', 'n_test', 'n_prominent', 'before_control',
             'after_expert', 'delta', '提升', '下降', 'wilcoxon_p', 'delta_vs_baseline']].to_string(index=False, float_format='%.4f'))
    print('\n整個測試集（不分組）：對照組 → 專家')
    print(S[['dataset', 'expert', 'n_test', 'all_before_control', 'all_after_expert', 'all_delta', 'all_提升', 'all_下降',
             'all_wilcoxon_p']].to_string(index=False, float_format='%.4f'))
    print('\n特徵明顯組 vs 其他測試病例（其他病例的 Δ = 兩模型整體偏移，差距 = 特徵明顯組多出的變化）')
    print(C.to_string(index=False, float_format='%.4f'))
    print(f'\n輸出目錄：{OUT}')
    print('提醒：ACDC Ψ1／Ψ6／Ψ7 當初依測試集結果選出（README †），只有 Ψ10 與 BTCV 三個專家無此問題；'
          'BTCV 測試集僅 12 例，明顯組人數少，只能看方向。')