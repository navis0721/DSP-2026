"""
以 C 為底的修法（tools/build_author_cfixes.py）的 Kaggle 提交版，基底與 make_wb360_bds_fixes.py 相同
（wb360-aligned-submission-fastall.ipynb，WB360 MODE = "original"）。

    cd /mnt/nas/users/lyx/isic-2024/notebooks/kaggle
    python make_wb360_bds_cfixes.py

C = EVA cluster 配額（29 群、γ=0）+ 病人上限 2×（= 修法 3）+ 良性預算 2×，群內一半挑 risk 最高、一半隨機。
C 已經含修法 3，所以這裡只換「群內怎麼挑」：

  wb360-bds-Ctab.ipynb      C + 修法 1：群內排序改用 tabular-only OOF 分數（risk_tab）     CV C_tab_best      0.1812
  wb360-bds-Csoft.ipynb     C + 修法 2：群內機率抽樣，每張良性保留一半隨機機會（λ=0.5、α=3） CV C_soft_best     0.1814
  wb360-bds-Csofttab.ipynb  C + 修法 1 + 2：群內機率抽樣，用 risk_tab                     CV C_soft_tab_best 0.1807
（CV：作者資料、單一 CatBoost、seed 1–9 × 5 fold；C_img_best 0.1821、random 0.1824）

與 wb360-bds-{S,Btab,...} 的差別只有 [BDS] cell 多了 CSoftConfig / csoft 抽樣（與 build_author_cfixes.py 相同），
bds_resample 依 CFG.strategy 分派到 resample_fold / resample_fold_soft / resample_fold_csoft。
risk_tab 沿用 make_wb360_bds_fixes.py 的 [BDS-TAB] cell。
cluster_img 標籤內嵌在 [BDS-CLUSTERS] cell（約 300 KB），不需要 isic2024-bds-clusters-author dataset；
Input 與 wb360-aligned-submission-fastall.ipynb 相同（isic-2024-challenge、skin-models-base、old-models-predictions）。
"""
import make_wb360_bds_fixes as fx

C_DESC = 'C = EVA cluster 配額（29 群、γ=0）+ 每個病人上限 2×（即修法 3）+ 良性預算 2 倍。'

CFIXES = {
    'Ctab': dict(
        title='C + 修法 1：群內改用非影像分數（tabular-only OOF）排序',
        desc=C_DESC + '每群配額一半依 **tabular-only OOF 分數**（排除 predictions_* / old_set_*，於本 notebook 內 5-fold CatBoost 計算）'
             '取最高、一半隨機。CV（作者資料，seed 1–9 × 5 fold）pAUC 0.1812；C 0.1821，random 0.1824。',
        cfg="SamplingConfig('C_tab_best', cluster_col='cluster_img', gamma=0.0, risk_frac=0.5, patient_cap=2.0, "
            "risk_col='risk_tab', neg_ratio=0.005)"),
    'Csoft': dict(
        title='C + 修法 2：群內機率抽樣，每張良性保留一半隨機機會',
        desc=C_DESC + '每群配額內改成機率抽樣：p ∝ (1−λ)/n_c + λ·rank_c(risk)^α，λ=0.5、α=3（影像 risk），不加 1/p 權重。'
             'CV pAUC 0.1814；C 0.1821，random 0.1824。',
        cfg="CSoftConfig('C_soft_best', neg_ratio=0.005)"),
    'Csofttab': dict(
        title='C + 修法 1 + 2：群內機率抽樣，用非影像分數',
        desc=C_DESC + '每群配額內機率抽樣（λ=0.5、α=3），rank 用 tabular-only OOF 分數（本 notebook 內計算）。'
             'CV pAUC 0.1807；C 0.1821，random 0.1824。',
        cfg="CSoftConfig('C_soft_tab_best', risk_col='risk_tab', neg_ratio=0.005)"),
}

CSOFT_CODE = '''
# ---- C + 群內機率抽樣（csoft，與 tools/build_author_cfixes.py 相同） ----
@dataclass(frozen=True)
class CSoftConfig:
    name: str
    strategy: str = 'csoft'
    cluster_col: str = 'cluster_img'
    gamma: float = 0.0
    risk_col: str = 'risk'
    alpha: float = 3.0
    mix: float = 0.5
    patient_cap: Optional[float] = 2.0
    pos_ratio: float = 0.003
    neg_ratio: float = sampling_ratio


def _clip_redistribute(p, target):
    # 把 >1 的機率壓到 1，多出來的按比例分給其餘列，總和維持 target
    p = p.copy()
    for _ in range(100):
        over = p > 1
        if not over.any():
            break
        p[over] = 1.0
        free = ~over
        if not free.any() or p[free].sum() == 0:
            break
        p[free] *= (target - over.sum()) / p[free].sum()
    return np.minimum(p, 1.0)


def csoft_probs(ben, cfg, n_budget):
    clusters = ben[cfg.cluster_col].to_numpy()
    _, cl_idx, sizes = np.unique(clusters, return_inverse=True, return_counts=True)
    quotas = allocate_quotas(sizes, n_budget, cfg.gamma)
    risk = ben[cfg.risk_col].to_numpy()
    p = np.zeros(len(ben))
    for c in range(len(sizes)):
        idx = np.where(cl_idx == c)[0]
        if quotas[c] >= len(idx):
            p[idx] = 1.0
            continue
        w = pd.Series(risk[idx]).rank(pct=True).to_numpy() ** cfg.alpha      # 群內 rank
        pc = quotas[c] * ((1 - cfg.mix) / len(idx) + cfg.mix * w / w.sum())
        p[idx] = _clip_redistribute(pc, quotas[c])
    if cfg.patient_cap is not None:                                          # 同 soft_probs 的病人上限
        pats = pd.factorize(ben['patient_id'])[0]
        cap = max(1.0, cfg.patient_cap * n_budget / (pats.max() + 1))
        for _ in range(50):
            s = np.bincount(pats, weights=p)
            over = s[pats] > cap * (1 + 1e-6)
            if not over.any():
                break
            p = np.where(over, p * cap / s[pats], p)
            free = ~over & (p < 1)
            p[free] *= (n_budget - p[~free].sum()) / p[free].sum()
            p = np.minimum(p, 1.0)
    return p, cl_idx


def resample_fold_csoft(tr, cfg, seed):
    y = tr['target'].to_numpy()
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    n_pos_os, n_budget = imblearn_counts(len(pos), len(neg), cfg.pos_ratio, cfg.neg_ratio)
    rng = np.random.default_rng(seed)
    extra_pos = rng.choice(pos, n_pos_os - len(pos), replace=True)
    ben = tr.iloc[neg]
    p, cl_idx = csoft_probs(ben, cfg, n_budget)
    take = rng.random(len(neg)) < p
    pat_cnt = pd.Series(ben['patient_id'].values[take]).value_counts()
    diag = {
        'n_benign_selected': int(take.sum()),
        'max_per_patient': int(pat_cnt.max()),
        'n_patients_used': int(len(pat_cnt)),
        'n_clusters_used': int(len(np.unique(cl_idx[take]))),
        'risk_selected_mean': float(ben['risk'].values[take].mean()),
        'risk_benign_mean': float(ben['risk'].mean()),
        'p_min_ratio': float(p.min() * len(neg) / n_budget),
    }
    return np.concatenate([pos, extra_pos, neg[take]]), diag

'''

DISPATCH_NEW = ("    _fold_fn = {'soft': resample_fold_soft, 'csoft': resample_fold_csoft}.get(CFG.strategy, resample_fold)\n"
                "    idx, diag = _fold_fn(tr, CFG, seed=seed)\n")


# ---------------------------------------------------------------- 內嵌 cluster 標籤（不需要 isic2024-bds-clusters-author）
# C 系列只用到 cluster_img（29 群）。依 train-metadata.csv 的 isic_id 順序存成 uint8 → lzma → base85，約 300 KB，
# 在 kernel 內用比賽資料的 train-metadata.csv 還原 isic_id 對應，結果與讀 dataset 完全相同。
CLUSTERS_PARQUET = fx.wb.HERE.parents[1] / 'kaggle_dataset' / 'isic2024-bds-clusters-author' / 'train_img_clusters_author.parquet'

CELL_EMBED = '''# [BDS-CLUSTERS] 內嵌的影像 cluster 標籤（取代 isic2024-bds-clusters-author dataset）
# cluster_img = 第一名作者 EVA02（ema_small_pretrained）train latent → StandardScaler → PCA(64) → MiniBatchKMeans(29)
# （notebooks/kaggle/build_author_clusters.py），依 train-metadata.csv 的列順序存成 uint8 → lzma → base85。
import base64, hashlib, lzma
_CL_B85 = '{b85}'
_meta_ids = pd.read_csv(f"{{INP['isic-2024-challenge']}}/train-metadata.csv", usecols=['isic_id'])['isic_id'].astype(str)
assert len(_meta_ids) == {n} and hashlib.sha1('\\n'.join(_meta_ids).encode()).hexdigest() == '{sha}', \\
    'train-metadata.csv 的 isic_id 順序和內嵌 cluster 標籤不同'
BDS_CLUSTERS = pd.DataFrame({{
    'isic_id': _meta_ids.to_numpy(),
    'cluster_img': np.frombuffer(lzma.decompress(base64.b85decode(_CL_B85)), dtype=np.uint8).astype(int),
}})
assert len(BDS_CLUSTERS) == {n} and BDS_CLUSTERS.cluster_img.max() == {kmax}
print('BDS_CLUSTERS:', BDS_CLUSTERS.shape, 'clusters =', BDS_CLUSTERS.cluster_img.nunique())
'''

EMBED_REPLACE = [
    ("_hits = [p for d in range(1, 5) for p in glob.glob('/kaggle/input/' + '*/' * d + 'train_img_clusters_author.parquet')]\n"
     "assert _hits, '找不到 train_img_clusters_author.parquet：請把 isic2024-bds-clusters-author dataset 加進 Input'\n"
     "BDS_DIR = os.path.dirname(sorted(_hits)[0])\n"
     "print('BDS_DIR =', BDS_DIR)\n",
     "# cluster 標籤來自上一格 [BDS-CLUSTERS]（內嵌，不需要額外 dataset）\n"),
    ("_cl = pd.read_parquet(f'{BDS_DIR}/train_img_clusters_author.parquet').set_index('isic_id')\n",
     "_cl = BDS_CLUSTERS.set_index('isic_id')\n"),
    ("    'cl_img_k10': _ids.map(_cl['cl_img_k10']).to_numpy(),\n", ""),
    ("影像 cluster：作者的外部資料預訓練 EVA02（ema_small_pretrained）latent 分群",
     "影像 cluster：作者的外部資料預訓練 EVA02（ema_small_pretrained）latent 分群（標籤內嵌於 [BDS-CLUSTERS]）"),
]
MD_OLD = "額外 Input：dataset `isic2024-bds-clusters-author`（`train_img_clusters_author.parquet`：作者 EVA02 latent 的影像 cluster 標籤）。"
MD_NEW = ("**不需要額外 Input**：影像 cluster 標籤（作者 EVA02 latent 分群，`cluster_img`）內嵌在 [BDS-CLUSTERS] cell，"
          "Input 與 `wb360-aligned-submission-fastall.ipynb` 相同。")


def embed_clusters(path):
    import base64, hashlib, lzma
    import numpy as np
    import pandas as pd
    d = pd.read_parquet(CLUSTERS_PARQUET)
    ids = d['isic_id'].astype(str)
    lab = d['cluster_img'].to_numpy()
    assert lab.min() >= 0 and lab.max() < 256
    b85 = base64.b85encode(lzma.compress(lab.astype(np.uint8).tobytes(), preset=9 | lzma.PRESET_EXTREME)).decode()
    assert "'" not in b85 and '\\' not in b85
    cell = CELL_EMBED.format(b85=b85, n=len(d), sha=hashlib.sha1('\n'.join(ids).encode()).hexdigest(), kmax=int(lab.max()))

    nb = fx.json.load(open(path))
    cells = nb['cells']
    i_bds = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code' and ''.join(c['source']).startswith('# [BDS] Benign'))
    s = ''.join(cells[i_bds]['source'])
    for old, new in EMBED_REPLACE:
        assert s.count(old) == 1, old[:80]
        s = s.replace(old, new)
    assert 'train_img_clusters_author' not in s and 'cl_img_k10' not in s
    cells[i_bds]['source'] = s.splitlines(keepends=True)
    cells.insert(i_bds, fx.wb.code(cell))
    for c in cells:
        if c['cell_type'] == 'markdown' and MD_OLD in ''.join(c['source']):
            c['source'] = ''.join(c['source']).replace(MD_OLD, MD_NEW).splitlines(keepends=True)
    assert not any('train_img_clusters_author.parquet' in ''.join(c['source']) for c in cells)
    fx.json.dump(nb, open(path, 'w'), ensure_ascii=False, indent=1)
    print('  + [BDS-CLUSTERS] embedded', len(b85) // 1024, 'KB ->', path.name)


def main():
    orig = (fx.FIXES, fx.SOFT_CODE, fx.DISPATCH_NEW)
    try:
        fx.FIXES = CFIXES
        fx.SOFT_CODE = fx.SOFT_CODE + CSOFT_CODE
        fx.DISPATCH_NEW = DISPATCH_NEW
        fx.OPTIONAL_CLUSTERS = False      # C 系列用 cluster；讀檔部分由 embed_clusters 換成內嵌標籤
        fx.main()
    finally:
        fx.FIXES, fx.SOFT_CODE, fx.DISPATCH_NEW = orig
        fx.OPTIONAL_CLUSTERS = True
    for name in CFIXES:
        embed_clusters(fx.wb.HERE / f'wb360-bds-{name}.ipynb')


if __name__ == '__main__':
    main()
