"""
ACDC / BTCV（nnU-Net）：baseline、對照組（權重 1）、Ψ 專家（×3，loss ÷ n = w3n）
格式與 psi-weighted-busi 的 results/ 相同。

模型
  baseline  官方 nnU-Net
  control   權重 1、與專家同一種逐張 loss（ACDC ps1ctrl、BTCV allctrl）
  experts   清單病例 ×3，loss = Σ wᵢ·Lᵢ / n（ACDC psi1/6/7/10w3n、BTCV psi1/6/8w3n）
病例 Dice = 各結構 Dice 的平均；比較兩個模型時，任一方為 NaN 的結構兩邊同時排除

訓練集（模型看過該病例）
  ACDC  fold_all 模型對 160 張訓練影像的預測（fold_all/validation/summary.json）
  BTCV  每個病例由「拿它訓練」的各折模型預測，取平均（analysis/predict_btcv_trainfit.sh）
測試集
  ACDC 40 張、BTCV 12 例；Ψ 由 baseline 的測試集預測計算（tree_features/caselevel_acdc.csv、caselevel_btcv_test.csv）
  prominent  Ψ 超過訓練清單的門檻（top：≥ 清單最小值；bottom：≤ 清單最大值；gt0：> 0）
  low_dice   baseline 測試集 Dice 最低 30%（ACDC 12、BTCV 4；與訓練集篩選的低分組定義相同）
  hit = prominent 且 low_dice；false_pick = prominent 但非 low_dice
  coverage = hit / low_dice；precision = hit / prominent

輸出（$PSI_ROOT/tree_features/analysis_nnunet/）
  percase/<資料集>_<模型>_{test,train}.csv  逐例 Dice（平均與各結構）
  analysis/test_overall.csv                 每個模型：測試集 Dice、vs 對照組、vs baseline
  analysis/test_selection.csv               每個專家：門檻、挑選例數、coverage、precision
  analysis/test_summary.csv                 每個專家 × 組別（all / prominent / low_dice / false_pick）：對照組 → 專家
  analysis/test_percase_<資料集>.csv        逐例
  analysis/weighted_cases_<資料集>.csv      訓練集被加權的病例：對照組 → 專家
  analysis/weighted_cases_<資料集>_all.csv  全部訓練病例，weighted = yes / no
  analysis/weighted_cases_summary.csv       被加權病例：對照組 → 專家
  analysis/weighted_cases_compare.csv       被加權 vs 未加權病例
用法：conda activate expertree; source <倉庫>/env.sh; python3 analysis/analyze_nnunet.py
"""
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

H = os.environ.get('PSI_ROOT') or sys.exit('請先 source env.sh')
RES = os.environ.get('nnUNet_results') or f'{H}/nnUNet_data/nnUNet_results'
PRE = os.environ.get('nnUNet_preprocessed') or f'{H}/nnUNet_data/nnUNet_preprocessed'
TF = f'{H}/tree_features'
OUT = f'{TF}/analysis_nnunet'
LOW_Q = 0.30

ORG = {'ACDC': ['RV', 'Myo', 'LV'], 'BTCV': ['Aorta', 'Gallbl', 'KidL', 'KidR', 'Liver', 'Pancr', 'Spleen', 'Stomach']}
CONTROL = {'ACDC': 'ps1ctrl', 'BTCV': 'allctrl'}
PSI_TEST = {'ACDC': 'caselevel_acdc.csv', 'BTCV': 'caselevel_btcv_test.csv'}
# (資料集, 專家, Ψ 欄位, 規則, 訓練集加權清單)
EXPERTS = [('ACDC', 'psi1w3n', 'psi1_convex', 'top', 'wcases_psi1_convex.csv'),
           ('ACDC', 'psi6w3n', 'psi6_cc', 'gt0', 'wcases_psi6_cc.csv'),
           ('ACDC', 'psi7w3n', 'psi7_genus', 'gt0', 'wcases_psi7_genus.csv'),
           ('ACDC', 'psi10w3n', 'psi10_centroid', 'bottom', 'wcases_acdc_psi10_centroid.csv'),
           ('BTCV', 'psi1w3n', 'psi1_convex', 'top', 'wcases_btcv_psi1_convex.csv'),
           ('BTCV', 'psi6w3n', 'psi6_cc', 'top', 'wcases_btcv_psi6_cc.csv'),
           ('BTCV', 'psi8w3n', 'psi8_rotation', 'top', 'wcases_btcv_psi8_rotation.csv')]


def test_dir(ds, m):
    if ds == 'ACDC':
        return f'{H}/nnUNet/acdc_test_pred' + ('' if m == 'baseline' else f'_{m}')
    return f'{H}/btcv_test_pred/nnUNetTrainer' + ('' if m == 'baseline' else f'_btcv_{m}')


def trainer(ds, m):
    return f'nnUNetTrainer_500epochs_{m}' if ds == 'ACDC' else f'nnUNetTrainer_btcv_{m}'


def read_summary(f):
    """summary.json → {病例: 各結構 Dice}"""
    if not os.path.exists(f):
        return None
    out = {}
    for c in json.load(open(f))['metric_per_case']:
        n = os.path.basename(c['reference_file']).replace('.nii.gz', '')
        out[n] = np.array([np.nan if c['metrics'][k]['Dice'] is None else c['metrics'][k]['Dice']
                           for k in sorted(c['metrics'], key=int)], float)
    return out


def train_scores(ds, m):
    """訓練集：{病例: 各結構 Dice}；BTCV 為拿該病例訓練的各折平均（需每一折都有預測）"""
    if ds == 'ACDC':
        return read_summary(f'{RES}/Dataset116_ACDC/{trainer(ds, m)}__nnUNetPlans__2d/fold_all/validation/summary.json')
    sp = f'{PRE}/Dataset115_BTCV/splits_final.json'
    if not os.path.exists(sp):
        return None
    need = {}
    for k, s in enumerate(json.load(open(sp))):
        for c in s['train']:
            need.setdefault(c, set()).add(k)
    folds = {k: read_summary(f'{H}/btcv_trainfit_pred/{trainer(ds, m)}/fold_{k}/summary.json') for k in range(5)}
    folds = {k: v for k, v in folds.items() if v}
    out = {}
    for c, ks in need.items():
        if ks <= {k for k in folds if c in folds[k]}:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                out[c] = np.nanmean([folds[k][c] for k in ks], 0)
    return out or None


def cmean(a):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return float(np.nanmean(a))


def pair(a, b):
    """任一方為 NaN 的結構兩邊同時排除 → (a 平均, b 平均)"""
    m = np.isnan(a) | np.isnan(b)
    a, b = a.copy(), b.copy()
    a[m] = b[m] = np.nan
    return cmean(a), cmean(b)


def wil(x):
    x = np.asarray(x, float)
    return float(wilcoxon(x).pvalue) if len(x) > 1 and np.any(x != 0) else np.nan


def mwu(a, b):
    return float(mannwhitneyu(a, b).pvalue) if len(a) and len(b) else np.nan


def compare(A, B, cases):
    """兩個模型在共同病例上：DataFrame(control, expert, delta)"""
    rows = {c: pair(A[c], B[c]) for c in cases if c in A and c in B}
    g = pd.DataFrame(rows, index=['control', 'expert']).T
    g['delta'] = g.expert - g.control
    return g


def change(g):
    return dict(n=len(g), before_control=g.control.mean(), after_expert=g.expert.mean(), delta=g.delta.mean(),
                n_up=int((g.delta > 0).sum()), n_down=int((g.delta < 0).sum()), wilcoxon_p=wil(g.delta))


def save_percase(ds, m, split, S):
    rows = [dict(case=c, dice=cmean(v), **{o: v[i] for i, o in enumerate(ORG[ds])}) for c, v in sorted(S.items())]
    pd.DataFrame(rows).to_csv(f'{OUT}/percase/{ds}_{m}_{split}.csv', index=False, encoding='utf-8-sig',
                              float_format='%.4f')


os.makedirs(f'{OUT}/percase', exist_ok=True)
os.makedirs(f'{OUT}/analysis', exist_ok=True)
OVR, SEL, SUM, WS, WC = [], [], [], [], []
TE, TR, TRA = {'ACDC': [], 'BTCV': []}, {'ACDC': [], 'BTCV': []}, {'ACDC': [], 'BTCV': []}
for ds in ('ACDC', 'BTCV'):
    exps = [e for e in EXPERTS if e[0] == ds]
    ctl = CONTROL[ds]
    T = {m: read_summary(f'{test_dir(ds, m)}/summary.json') for m in ['baseline', ctl] + [e[1] for e in exps]}
    for m, S in T.items():
        if S is None:
            print(f'⚠ {ds} {m}：找不到測試集 {test_dir(ds, m)}/summary.json')
        else:
            save_percase(ds, m, 'test', S)
    B, C = T['baseline'], T[ctl]
    if B is None or C is None:
        print(f'⚠ {ds}：缺少 baseline 或對照組的測試集預測，略過')
        continue
    cases = sorted(set(B) & set(C))
    base = pd.Series({c: cmean(B[c]) for c in cases})
    n_low = math.ceil(LOW_Q * len(base))
    LOW = set(base.sort_values(kind='stable').index[:n_low])
    psi = pd.read_csv(f'{TF}/{PSI_TEST[ds]}').set_index('case')
    # 測試集整體
    for m in ['baseline', ctl] + [e[1] for e in exps]:
        if T[m] is None:
            continue
        r = dict(dataset=ds, model=m, n=len(cases), dice=float(np.mean([cmean(T[m][c]) for c in cases])))
        if m != ctl:
            g = compare(C, T[m], cases)
            r.update(delta_vs_control=g.delta.mean(), n_up=int((g.delta > 0).sum()), n_down=int((g.delta < 0).sum()),
                     wilcoxon_p=wil(g.delta))
        if m != 'baseline':
            g = compare(B, T[m], cases)
            r.update(delta_vs_baseline=g.delta.mean(), wilcoxon_p_vs_baseline=wil(g.delta))
        OVR.append(r)
    # 訓練集
    Ctr = train_scores(ds, ctl)
    if Ctr is None:
        print(f'⚠ {ds}：找不到對照組 {ctl} 的訓練集預測，略過訓練集')
    else:
        save_percase(ds, ctl, 'train', Ctr)
    for _, ex, col, rule, lst in exps:
        wl = pd.read_csv(f'{TF}/{lst}', encoding='utf-8-sig')
        wl['case'] = wl.case.astype(str)
        if rule == 'top':
            t = wl[col].min(); sel = (lambda t: lambda v: v >= t)(t); desc = f'>= {t:.6g}'
        elif rule == 'bottom':
            t = wl[col].max(); sel = (lambda t: lambda v: v <= t)(t); desc = f'<= {t:.6g}'
        else:
            sel = lambda v: v > 0; desc = '> 0'
        E = T[ex]
        if E is not None:
            g = compare(C, E, cases)
            g['prominent'] = [bool(c in psi.index and not pd.isna(psi.loc[c, col]) and sel(psi.loc[c, col]))
                              for c in g.index]
            g['low'] = g.index.isin(LOW)
            P, L = g.prominent, g.low
            hit = int((P & L).sum())
            SEL.append(dict(dataset=ds, expert=ex, psi=col, threshold=desc, n_test=len(g), n_prominent=int(P.sum()),
                            n_low_dice=int(L.sum()), n_hit=hit, n_false_pick=int(P.sum()) - hit,
                            n_missed=int(L.sum()) - hit, coverage=hit / max(int(L.sum()), 1),
                            precision=hit / max(int(P.sum()), 1)))
            for name, m in [('all', P | ~P), ('prominent', P), ('low_dice', L), ('false_pick', P & ~L)]:
                SUM.append(dict(dataset=ds, expert=ex, group=name, **change(g[m])))
            for c, r in g.iterrows():
                TE[ds].append(dict(expert=ex, case=c, psi_value=psi.loc[c, col] if c in psi.index else np.nan,
                                   prominent='yes' if r.prominent else 'no', low_dice='yes' if r.low else 'no',
                                   baseline_dice=base[c], before_control=r.control, after_expert=r.expert,
                                   delta=r.delta))
        Etr = train_scores(ds, ex)
        if Etr is None or Ctr is None:
            print(f'⚠ {ds} {ex}：缺少訓練集預測，略過訓練集')
            continue
        save_percase(ds, ex, 'train', Etr)
        g = compare(Ctr, Etr, sorted(set(Ctr) & set(Etr)))
        w = g.index.isin(set(wl.case))
        miss = sorted(set(wl.case) - set(g.index))
        if miss:
            print(f'⚠ {ds} {ex}：{len(miss)} 個被加權病例沒有完整的訓練集預測：{miss[:5]}')
        pv = wl.set_index('case')[col]
        for c, r in g[w].sort_values('delta').iterrows():
            TR[ds].append(dict(expert=ex, case=c, psi_value=pv.get(c, np.nan), before_control=r.control,
                               after_expert=r.expert, delta=r.delta))
        for c, r in g.iterrows():
            TRA[ds].append(dict(expert=ex, case=c, weighted='yes' if c in set(wl.case) else 'no',
                                before_control=r.control, after_expert=r.expert, delta=r.delta))
        W, U = g[w], g[~w]
        WS.append(dict(dataset=ds, expert=ex, **change(W)))
        WC.append(dict(dataset=ds, expert=ex, n_weighted=len(W), delta_weighted=W.delta.mean(), n_unweighted=len(U),
                       delta_unweighted=U.delta.mean() if len(U) else np.nan,
                       weighted_minus_unweighted=W.delta.mean() - U.delta.mean() if len(U) else np.nan,
                       mannwhitney_p=mwu(W.delta, U.delta)))
        if not len(U):
            print(f'⚠ {ds} {ex}：沒有未加權病例的訓練集預測（BTCV 需執行 predict_btcv_trainfit.sh all）')

A = f'{OUT}/analysis'
files = [('test_overall', OVR), ('test_selection', SEL), ('test_summary', SUM),
         ('weighted_cases_summary', WS), ('weighted_cases_compare', WC)]
for ds in ('ACDC', 'BTCV'):
    files += [(f'test_percase_{ds}', TE[ds]), (f'weighted_cases_{ds}', TR[ds]), (f'weighted_cases_{ds}_all', TRA[ds])]
def frame(rows):
    d = pd.DataFrame(rows)
    for k in ('n_up', 'n_down'):
        if k in d:
            d[k] = d[k].astype('Int64')
    return d


for name, rows in files:
    if rows:
        frame(rows).to_csv(f'{A}/{name}.csv', index=False, encoding='utf-8-sig', float_format='%.4f')

pd.set_option('display.width', 220)
pd.set_option('display.max_columns', 30)
for title, rows in [('test set: overall', OVR), ('test set: selection', SEL),
                    ('test set: control -> expert', SUM), ('training set: weighted cases', WS),
                    ('training set: weighted vs unweighted', WC)]:
    if rows:
        print(f'\n[{title}]')
        print(frame(rows).to_string(index=False, float_format='%.4f'))
print(f'\nlow_dice = baseline 測試集 Dice 最低 {LOW_Q:.0%}；輸出：{OUT}')
