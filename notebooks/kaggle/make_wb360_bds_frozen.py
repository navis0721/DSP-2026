"""
wb360-bds-S / wb360-bds-Csoft 改用組員的 wb360-reproduce-frozen.ipynb 當基底（WB360 重建 + MILK10k 外部資料版）。

    cd /mnt/nas/users/lyx/isic-2024/notebooks/kaggle
    python make_wb360_bds_frozen.py

輸出（覆蓋原本以 wb360-aligned-submission-fastall.ipynb 為基底的版本）：
  wb360-bds-S.ipynb      修法 2：機率抽樣（λ=0.5、α=3）           = make_wb360_bds_fixes.py 的 'S'
  wb360-bds-Csoft.ipynb  C + 修法 2：群內機率抽樣（cluster 內嵌）  = make_wb360_bds_cfixes.py 的 'Csoft'

[BDS] 程式碼與插入位置和原本的產生器完全相同，只換基底 notebook；基底的 MODE / DROP_ATTRIBUTION / WB_RUN / USE_MILK
設定照原樣保留（要改就改 notebook 裡 [WB360] 那格）。Input = 基底 notebook 的 Input（isic-2024-challenge、
skin-models-base、old-models-predictions、對應 WB_RUN 的 wb360-reg-models*；USE_MILK=True 時另加 milk-closeup-models）。
"""
import make_wb360_bds_cfixes as cfx
import make_wb360_bds_fixes as fx

wb = fx.wb
FROZEN = wb.HERE / 'wb360-reproduce-frozen.ipynb'
OLD_BASE = 'wb360-aligned-submission-fastall.ipynb'
NEW_BASE = 'wb360-reproduce-frozen.ipynb'


def main():
    saved = (wb.SRC, wb.MD_BDS, fx.FIXES, fx.MD_CLUSTERS_NEW, cfx.CFIXES, cfx.MD_NEW)
    try:
        wb.SRC = FROZEN
        assert wb.MD_BDS.count(f'`{OLD_BASE}`（WB360 MODE 不變）') == 1
        wb.MD_BDS = wb.MD_BDS.replace(
            f'`{OLD_BASE}`（WB360 MODE 不變）',
            f'`{NEW_BASE}`（WB360 重建 + MILK 版；`MODE` / `DROP_ATTRIBUTION` / `WB_RUN` / `USE_MILK` 設定不變）')
        fx.MD_CLUSTERS_NEW = fx.MD_CLUSTERS_NEW.replace(OLD_BASE, NEW_BASE)
        cfx.MD_NEW = cfx.MD_NEW.replace(OLD_BASE, NEW_BASE)
        fx.FIXES = {'S': fx.FIXES['S']}
        fx.main()
        cfx.CFIXES = {'Csoft': cfx.CFIXES['Csoft']}
        cfx.main()
    finally:
        wb.SRC, wb.MD_BDS, fx.FIXES, fx.MD_CLUSTERS_NEW, cfx.CFIXES, cfx.MD_NEW = saved

    for name in ('S', 'Csoft'):
        p = wb.HERE / f'wb360-bds-{name}.ipynb'
        src = ''.join(''.join(c['source']) for c in fx.json.load(open(p))['cells'])
        assert OLD_BASE not in src and 'USE_MILK' in src and 'class SoftConfig' in src, p
        print('ok', p.name)


if __name__ == '__main__':
    main()
