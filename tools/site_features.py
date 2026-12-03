"""Body-site melanoma priors from external data (author data, ISIC 2024).

Tables (built once; KC table: kc_rtd_subramaniam2017.csv, see SOURCE_KC, small CSVs in data/external/):
  ci5_xii_melanoma_site_rates.csv
      CI5-XII *detailed* database (IARC 2023, https://ci5.iarc.who.int/ci5-xii/download, CI5-XIId.zip):
      melanoma cases by registry x sex x 5-y age x sub-site (C43.0-4 head/neck, C43.5 trunk, C43.6 upper limb,
      C43.7 lower limb). C43.8 (overlapping) + C43.9 (unspecified) are redistributed proportionally over the four
      sites within registry x sex x age (fallback: registry x sex). Rebuild: `python tools/site_features.py <CI5-XIId dir>`.
      BCC/SCC (C44) are NOT usable: NY State, Queensland, NSW/ACT and Austria do not register keratinocyte cancers,
      Basel registers SCC only.
  melanoma_rtd_uthsc2024.csv
      Melanoma counts by sex x 13 body sites (single US dermatopathology centre, UTHSC Memphis, n = 7236) and %BSA
      per site (average US adults), see SOURCE_RTD: Table 1 (counts), Table 4 (%BSA). RTD = (% of cases) / (% BSA).

Features (all are fixed functions of site / sex / age / hospital, or of the patient's own lesion layout):
  mel_rtd_fine  : RTD by sex x fine tbp_lv_location (UTHSC 2024 counts / %BSA). Hospital independent.
  mel_rtd_ci5   : CI5 site share within (registry, sex, age) / %BSA of the 4 coarse sites. Site effect only.
  mel_site_inc  : log10 CI5 site-specific rate per unit skin (rate_site / %BSA) -> includes registry + age level.
  kc_rtd_bcc/scc: BCC / SCC RTD by fine tbp_lv_location (Subramaniam 2017 Table 1, Queensland). Hospital independent.
  kc_rtd_*_sex  : same, supplement eTable 2 sex-specific RTDs (unknown sex -> overall).
  kc_rtd_*_age  : same, Table 2 age-specific RTDs, linear in age between 47 and 62 y (clamped outside).
  mel_rr_lesion : population site share (CI5, registry x sex x age) / patient's own share of lesions at that site
                  -> per-lesion relative prior, uses the patient's lesion layout instead of a population BSA table.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from external_features import AGE_LO, REGISTRY_MAP

EXT_DIR = Path(__file__).resolve().parents[1] / 'data' / 'external'
SITE_RATES_PATH = EXT_DIR / 'ci5_xii_melanoma_site_rates.csv'
RTD_PATH = EXT_DIR / 'melanoma_rtd_uthsc2024.csv'
SOURCE_RTD = ('A retrospective single-institute study reveals a vertical gradient of the density of cutaneous melanoma '
              'from head to toe. Skin Health Dis 2024. doi:10.1002/ski2.463 (PMC11608879), Tables 1 and 4.')

SITES4 = ['head_neck', 'trunk', 'upper_limb', 'lower_limb']
CI5_SITE_CODES = {134: 'head_neck', 135: 'trunk', 136: 'upper_limb', 137: 'lower_limb'}
CI5_UNSPEC = [138, 139]
ANATOM_TO_SITE4 = {'head/neck': 'head_neck', 'anterior torso': 'trunk', 'posterior torso': 'trunk',
                   'upper extremity': 'upper_limb', 'lower extremity': 'lower_limb'}

# UTHSC 2024, Table 1 (n melanomas, female / male) and Table 4 (%BSA)
RTD_ROWS = [  # site, n_female, n_male, pct_bsa, coarse site
    ('scalp', 30, 347, 3.7, 'head_neck'), ('ear', 38, 312, 0.5, 'head_neck'), ('face', 345, 818, 2.4, 'head_neck'),
    ('neck', 96, 331, 2.4, 'head_neck'), ('upper_arm', 616, 709, 8.0, 'upper_limb'), ('back', 535, 1023, 10.0, 'trunk'),
    ('chest', 194, 305, 10.0, 'trunk'), ('forearm_hand', 252, 365, 11.0, 'upper_limb'), ('abdomen', 64, 77, 6.0, 'trunk'),
    ('buttock_groin', 21, 8, 6.0, 'trunk'), ('thigh_hip', 241, 51, 19.0, 'lower_limb'),
    ('lower_leg', 266, 98, 14.0, 'lower_limb'), ('foot', 55, 26, 7.0, 'lower_limb'),
]
# ISIC tbp_lv_location -> UTHSC sites pooled (cases and %BSA summed)
LOCATION_TO_RTD = {
    'Head & Neck': ['scalp', 'ear', 'face', 'neck'],
    'Arm - Upper': ['upper_arm'], 'Arm - Lower': ['forearm_hand'], 'Arm': ['upper_arm', 'forearm_hand'],
    'Torso Front Top Half': ['chest'], 'Torso Front Bottom Half': ['abdomen'], 'Torso Front': ['chest', 'abdomen'],
    'Torso Back Top Third': ['back'], 'Torso Back Middle Third': ['back'], 'Torso Back Bottom Third': ['back'],
    'Torso Back': ['back'],
    'Leg - Upper': ['thigh_hip'], 'Leg - Lower': ['lower_leg', 'foot'], 'Leg': ['thigh_hip', 'lower_leg', 'foot'],
}

# Subramaniam P, Olsen CM, Thompson BS, Whiteman DC, Neale RE. Anatomical distributions of basal cell carcinoma and
# squamous cell carcinoma in a population-based study in Queensland, Australia. JAMA Dermatol 2017;153(2):175-182.
# doi:10.1001/jamadermatol.2016.4070. QSkin cohort, 3846 BCC + 1304 SCC, %BSA from Lund & Browder 1944.
SOURCE_KC = ('Subramaniam et al. JAMA Dermatol 2017;153(2):175-182, Table 1 (counts, %BSA), Table 2 (RTD by age), '
             'supplement eTable 2 (RTD by sex).')
KC_RTD_PATH = EXT_DIR / 'kc_rtd_subramaniam2017.csv'
KC_ROWS = [  # site, %BSA, n_BCC, n_SCC (Table 1); RTD BCC young/old, RTD SCC young/old (Table 2; 40-54 / 55-69 y)
    ('scalp', 3.7, 89, 46, 0.84, 0.54, 0.38, 1.07),
    ('ears', 0.5, 138, 54, 7.57, 7.02, 5.63, 8.80),
    ('face', 2.4, 1086, 295, 10.53, 12.26, 11.93, 8.94),
    ('neck', 2.4, 234, 40, 2.40, 2.58, 1.37, 1.26),
    ('chest_abdomen', 13.0, 647, 83, 1.45, 1.23, 0.87, 0.42),
    ('back_buttocks', 19.0, 658, 26, 0.91, 0.90, 0.05, 0.12),
    ('upper_arm', 8.0, 234, 56, 1.03, 0.66, 0.47, 0.55),
    ('forearm', 6.0, 257, 223, 1.07, 1.13, 2.19, 2.98),
    ('hand', 5.0, 37, 176, 0.25, 0.17, 3.10, 2.62),
    ('thigh', 19.0, 67, 30, 0.12, 0.08, 0.12, 0.12),
    ('lower_leg', 14.0, 377, 258, 0.53, 0.76, 1.17, 1.46),
    ('foot', 7.0, 22, 17, 0.04, 0.10, 0.07, 0.21),
]
# eTable 2 (supplement): RTD by sex -> BCC women, BCC men, SCC women, SCC men
KC_SEX = {
    'scalp': (0.45, 0.74, 0.13, 1.35), 'ears': (2.68, 10.03, 2.36, 11.12), 'face': (13.61, 10.60, 7.19, 10.50),
    'neck': (2.20, 2.75, 1.28, 1.28), 'chest_abdomen': (1.20, 1.35, 0.64, 0.42), 'back_buttocks': (0.85, 0.94, 0.11, 0.10),
    'upper_arm': (1.05, 0.58, 0.80, 0.41), 'forearm': (1.05, 1.16, 2.64, 2.95), 'hand': (0.17, 0.20, 3.31, 2.41),
    'thigh': (0.10, 0.09, 0.15, 0.11), 'lower_leg': (0.65, 0.73, 1.76, 1.25), 'foot': (0.11, 0.06, 0.20, 0.18),
}
KC_AGE_CENTRES = (47.0, 62.0)        # mid-points of the 40-54 and 55-69 y groups; outside -> clamped
LOCATION_TO_KC = {
    'Head & Neck': ['scalp', 'ears', 'face', 'neck'],
    'Arm - Upper': ['upper_arm'], 'Arm - Lower': ['forearm', 'hand'], 'Arm': ['upper_arm', 'forearm', 'hand'],
    'Torso Front Top Half': ['chest_abdomen'], 'Torso Front Bottom Half': ['chest_abdomen'],
    'Torso Front': ['chest_abdomen'],
    'Torso Back Top Third': ['back_buttocks'], 'Torso Back Middle Third': ['back_buttocks'],
    'Torso Back Bottom Third': ['back_buttocks'], 'Torso Back': ['back_buttocks'],
    'Leg - Upper': ['thigh'], 'Leg - Lower': ['lower_leg', 'foot'], 'Leg': ['thigh', 'lower_leg', 'foot'],
}


def build_kc_table(out_path=KC_RTD_PATH):
    t = pd.DataFrame(KC_ROWS, columns=['site', 'pct_bsa', 'n_bcc', 'n_scc', 'rtd_bcc_young', 'rtd_bcc_old',
                                       'rtd_scc_young', 'rtd_scc_old'])
    assert t.pct_bsa.sum() == 100 and t.n_bcc.sum() == 3846 and t.n_scc.sum() == 1304
    sx = pd.DataFrame(KC_SEX, index=['rtd_bcc_female', 'rtd_bcc_male', 'rtd_scc_female', 'rtd_scc_male']).T
    t = t.join(sx, on='site')
    t.to_csv(out_path, index=False)
    return t


def kc_rtd_table(kc=None):
    """RTD per ISIC location (no Left/Right). Pooled subsites: RTD = sum(RTD_i * BSA_i) / sum(BSA_i)."""
    kc = (pd.read_csv(KC_RTD_PATH) if kc is None else kc).set_index('site')
    kc['rtd_bcc'] = (kc.n_bcc / kc.n_bcc.sum()) / (kc.pct_bsa / 100)
    kc['rtd_scc'] = (kc.n_scc / kc.n_scc.sum()) / (kc.pct_bsa / 100)
    cols = ['rtd_bcc', 'rtd_scc', 'rtd_bcc_young', 'rtd_bcc_old', 'rtd_scc_young', 'rtd_scc_old',
            'rtd_bcc_female', 'rtd_bcc_male', 'rtd_scc_female', 'rtd_scc_male']
    rows = {}
    for loc, sites in LOCATION_TO_KC.items():
        w = kc.loc[sites, 'pct_bsa']
        rows[loc] = kc.loc[sites, cols].mul(w, axis=0).sum() / w.sum()
    return pd.DataFrame(rows).T


def kc_features(df, kc=None):
    tab = kc_rtd_table(kc)
    loc = df['tbp_lv_location'].astype(str).str.replace(r'^(Left|Right) ', '', regex=True)
    t = tab.reindex(loc.to_numpy())
    w_old = ((df['age_approx'].astype(float).to_numpy() - KC_AGE_CENTRES[0]) / np.diff(KC_AGE_CENTRES)[0]).clip(0, 1)
    out = pd.DataFrame({'kc_rtd_bcc': t.rtd_bcc.to_numpy(), 'kc_rtd_scc': t.rtd_scc.to_numpy()}, index=df.index)
    for k in ['bcc', 'scc']:
        y, o = t[f'rtd_{k}_young'].to_numpy(), t[f'rtd_{k}_old'].to_numpy()
        v = (1 - w_old) * y + w_old * o
        out[f'kc_rtd_{k}_age'] = np.where(np.isnan(w_old), t[f'rtd_{k}'].to_numpy(), v)   # unknown age -> overall
    sex = df['sex'].astype(str).str.lower().to_numpy()
    for k in ['bcc', 'scc']:
        out[f'kc_rtd_{k}_sex'] = np.select([sex == 'female', sex == 'male'],
                                           [t[f'rtd_{k}_female'].to_numpy(), t[f'rtd_{k}_male'].to_numpy()],
                                           t[f'rtd_{k}'].to_numpy())                     # unknown sex -> overall
    return out


def build_site_rates(detailed_dir, out_path=SITE_RATES_PATH):
    detailed_dir = Path(detailed_dir)
    rows = []
    for label, regs in {v[0]: v[1] for v in REGISTRY_MAP.values()}.items():
        t = pd.concat([pd.read_csv(detailed_dir / f'{r}.csv', header=None, names=['sex', 'site', 'age', 'n', 'py'])
                       for r in regs])
        t = t[t.age <= 18]                                   # 19 = age unknown (no person-years)
        py = t[t.site == 133].groupby(['sex', 'age']).py.sum()
        n = t[t.site.isin(list(CI5_SITE_CODES) + CI5_UNSPEC)].pivot_table(index=['sex', 'age'], columns='site',
                                                                          values='n', aggfunc='sum').fillna(0)
        spec = n[list(CI5_SITE_CODES)].rename(columns=CI5_SITE_CODES)
        unspec = n[CI5_UNSPEC].sum(1)
        share = spec.div(spec.sum(1), axis=0)
        sex_share = spec.groupby(level='sex').sum()
        sex_share = sex_share.div(sex_share.sum(1), axis=0)
        fallback = sex_share.reindex(share.index.get_level_values('sex')).set_axis(share.index)
        has = spec.sum(1).gt(0)
        share = share.where(pd.DataFrame({c: has for c in share.columns}), fallback)
        full = spec + share.mul(unspec, axis=0)
        for (sex, age), r in full.iterrows():
            for s in SITES4:
                rows.append({'registry': label, 'sex': 'male' if sex == 1 else 'female', 'age_lo': AGE_LO[age - 1],
                             'site': s, 'cases_spec': int(spec.loc[(sex, age), s]), 'cases': r[s],
                             'person_years': int(py.loc[(sex, age)])})
    out = pd.DataFrame(rows)
    out['rate_per_100k'] = 1e5 * out.cases / out.person_years
    out.to_csv(out_path, index=False)
    return out


def build_rtd_table(out_path=RTD_PATH):
    t = pd.DataFrame(RTD_ROWS, columns=['site', 'n_female', 'n_male', 'pct_bsa', 'site4'])
    t.to_csv(out_path, index=False)
    return t


def bsa_site4(rtd=None):
    rtd = pd.read_csv(RTD_PATH) if rtd is None else rtd
    return rtd.groupby('site4').pct_bsa.sum()


def rtd_fine_table(rtd=None):
    """RTD by (sex, ISIC location without Left/Right)."""
    rtd = (pd.read_csv(RTD_PATH) if rtd is None else rtd).set_index('site')
    out = {}
    for sex, col in [('female', 'n_female'), ('male', 'n_male'), ('both', None)]:
        n = rtd[['n_female', 'n_male']].sum(1) if col is None else rtd[col]
        for loc, sites in LOCATION_TO_RTD.items():
            out[(sex, loc)] = (n[sites].sum() / n.sum()) / (rtd.loc[sites, 'pct_bsa'].sum() / 100)
    return pd.Series(out)


def _interp_by_age(df, reg, sex, curves):
    """curves: dict[(registry, sex)] -> array of 18 values (age groups). Linear interpolation between bin centres."""
    age = df['age_approx'].astype(float).clip(0, 87.5).to_numpy()
    centres = AGE_LO + 2.5
    out = np.full(len(df), np.nan)
    for (r, s), idx in pd.DataFrame({'r': reg, 's': sex}).groupby(['r', 's']).indices.items():
        out[idx] = np.interp(age[idx], centres, curves[(r, s)])
    return out


def site_features(df, site_rates=None, rtd=None):
    site_rates = pd.read_csv(SITE_RATES_PATH) if site_rates is None else site_rates
    rtd = pd.read_csv(RTD_PATH) if rtd is None else rtd
    bsa = bsa_site4(rtd) / 100

    reg = df['attribution'].map({k: v[0] for k, v in REGISTRY_MAP.items()})
    if reg.isna().any():
        raise KeyError(f'unmapped attribution: {df.loc[reg.isna(), "attribution"].unique()}')
    reg = reg.astype(str).to_numpy()
    sex = df['sex'].astype(str).str.lower().to_numpy()
    sex = np.where(np.isin(sex, ['male', 'female']), sex, 'both')
    site4 = df['anatom_site_general'].map(ANATOM_TO_SITE4).to_numpy()

    # CI5 curves per (registry, sex, site); 'both' = sexes pooled
    sr = site_rates.copy()
    both = sr.groupby(['registry', 'age_lo', 'site'], as_index=False)[['cases', 'person_years']].sum().assign(sex='both')
    sr = pd.concat([sr, both], ignore_index=True)
    sr['rate'] = 1e5 * sr.cases / sr.person_years
    tot = sr.groupby(['registry', 'sex', 'age_lo']).cases.transform('sum')
    sr['share'] = sr.cases / tot

    out = pd.DataFrame(index=df.index)
    for name in ['mel_site_inc', 'mel_rtd_ci5', 'pop_site_share']:
        out[name] = np.nan
    for s4 in SITES4:
        m = site4 == s4
        if not m.any():
            continue
        g = sr[sr.site == s4].sort_values('age_lo')
        rate_c = {k: v.rate.to_numpy() for k, v in g.groupby(['registry', 'sex'])}
        share_c = {k: v.share.fillna(0).to_numpy() for k, v in g.groupby(['registry', 'sex'])}
        sub = df.loc[m]
        rate = _interp_by_age(sub, reg[m], sex[m], rate_c)
        share = _interp_by_age(sub, reg[m], sex[m], share_c)
        out.loc[m, 'mel_site_inc'] = np.log10(rate / bsa[s4] + 0.1)
        out.loc[m, 'mel_rtd_ci5'] = share / bsa[s4]
        out.loc[m, 'pop_site_share'] = share

    # UTHSC fine-site RTD
    fine = rtd_fine_table(rtd)
    loc = df['tbp_lv_location'].astype(str).str.replace(r'^(Left|Right) ', '', regex=True).to_numpy()
    out['mel_rtd_fine'] = [fine.get((s, l), np.nan) for s, l in zip(sex, loc)]

    # patient's own lesion layout as the denominator (unlabelled lesions only -> no target leakage)
    pid = df['patient_id'].to_numpy()
    lay = pd.DataFrame({'pid': pid, 's4': site4})
    n_site = lay.groupby(['pid', 's4']).s4.transform('size')
    n_pat = lay.dropna().groupby('pid').s4.transform('size').reindex(lay.index)
    pat_share = (n_site / n_pat).to_numpy()
    out['pat_site_share'] = np.where(pd.isna(site4), np.nan, pat_share)
    out = pd.concat([out, kc_features(df)], axis=1)
    out['mel_rr_lesion'] = np.log2(out['pop_site_share'].clip(lower=1e-3) / out['pat_site_share'])   # share is 0 only for some ages < 20
    return out.drop(columns=['pop_site_share'])


SITE_FEATSETS = {
    '+rtd_fine': ['mel_rtd_fine'],
    '+rtd_ci5': ['mel_rtd_ci5'],
    '+site_inc': ['mel_site_inc'],
    '+rr_lesion': ['mel_rr_lesion', 'pat_site_share'],
    '+rtd_kc': ['kc_rtd_bcc', 'kc_rtd_scc'],
    '+rtd_kc_age': ['kc_rtd_bcc_age', 'kc_rtd_scc_age'],
    '+rtd_kc_sex': ['kc_rtd_bcc_sex', 'kc_rtd_scc_sex'],
}


if __name__ == '__main__':
    import sys
    t = build_site_rates(sys.argv[1])
    build_rtd_table()
    build_kc_table()
    print(t.groupby(['registry', 'sex', 'site']).cases.sum().unstack().round(0))
    print(rtd_fine_table().unstack(0).round(2))
