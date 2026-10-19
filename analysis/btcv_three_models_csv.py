"""
BTCV Ψ1：三個模型在訓練集上的逐例 Dice → CSV
  allctrl  權重 1（1.0001），每個 batch 都逐張算 loss          = 加權前
  舊 psi1w3   ×3，但約 28% 的 batch 走官方整批 Dice（錯誤的比較）
  新 psi1w3ps ×3，每個 batch 都逐張算 loss（對齊）              = 加權後
資料：$PSI_ROOT/btcv_trainfit_pred/<trainer>/fold_k/summary.json
每個病例由拿它訓練的各折模型預測；三個模型同折配對、任一方 nan 的器官三方都排除，再對折取平均。
用法：python3 btcv_three_models_csv.py [psi1|psi6|psi8]
輸出：$PSI_ROOT/btcv_<psi>_three_models.csv
"""
import glob, json, os, sys
import numpy as np

H = os.environ['PSI_ROOT']
name = sys.argv[1] if len(sys.argv) > 1 else 'psi1'
LIST = {'psi1': 'wcases_btcv_psi1_convex.csv', 'psi6': 'wcases_btcv_psi6_cc.csv', 'psi8': 'wcases_btcv_psi8_rotation.csv'}[name]
L = {l.split(',')[0].strip() for l in open(f'{H}/tree_features/{LIST}', encoding='utf-8-sig').read().split('\n')[1:] if l.strip()}
M = {'allctrl': 'nnUNetTrainer_btcv_allctrl', 'old': f'nnUNetTrainer_btcv_{name}w3', 'new': f'nnUNetTrainer_btcv_{name}w3ps'}


def load(tr):
    out = {}
    for f in glob.glob(f'{H}/btcv_trainfit_pred/{tr}/fold_[0-4]/summary.json'):
        k = f.split('/fold_')[1].split('/')[0]
        for c in json.load(open(f))['metric_per_case']:
            n = os.path.basename(c['reference_file']).replace('.nii.gz', '')
            out.setdefault(n, {})[k] = np.array([np.nan if c['metrics'][m]['Dice'] is None else c['metrics'][m]['Dice']
                                                 for m in sorted(c['metrics'], key=int)], float)
    return out


D = {m: load(t) for m, t in M.items()}
rows = []
for c in sorted(set(D['allctrl']) & set(D['old']) & set(D['new'])):
    ks = sorted(set(D['allctrl'][c]) & set(D['old'][c]) & set(D['new'][c]))
    if not ks:
        continue
    v = {m: [] for m in M}
    for k in ks:
        bad = np.zeros_like(D['allctrl'][c][k], bool)
        for m in M:
            bad |= np.isnan(D[m][c][k])
        for m in M:
            v[m].append(D[m][c][k][~bad].mean())
    a, o, n = (float(np.mean(v[m])) for m in ('allctrl', 'old', 'new'))
    rows.append([c, '是' if c in L else '否', len(ks), a, o, n, o - a, n - a, n - o])

hdr = ['case', 'weighted', 'n_folds', 'allctrl_w1', 'old_w3_mixed', 'new_w3ps',
       'old_minus_allctrl', 'new_minus_allctrl', 'new_minus_old']
out = f'{H}/btcv_{name}_three_models.csv'
with open(out, 'w', encoding='utf-8-sig') as f:
    f.write(','.join(hdr) + '\n')
    for r in rows:
        f.write(','.join([r[0], r[1], str(r[2])] + [f'{x:.4f}' for x in r[3:6]] + [f'{x:+.4f}' for x in r[6:]]) + '\n')
    for g in ('是', '否'):
        R = [r for r in rows if r[1] == g]
        if R:
            m = np.array([r[3:] for r in R]).mean(0)
            up = lambda i: f'{sum(r[i] > 0 for r in R)}/{sum(r[i] < 0 for r in R)}'
            f.write(','.join([f'平均({"被加權" if g == "是" else "未加權"})', g, str(len(R))] + [f'{x:.4f}' for x in m[:3]]
                             + [f'{x:+.4f} (升/降 {up(i)})' for x, i in zip(m[3:], (6, 7, 8))]) + '\n')
print(open(out, encoding='utf-8-sig').read())
print('已寫入', out)