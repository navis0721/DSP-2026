"""External-knowledge features for ISIC 2024.

1. Population melanoma incidence by (registry matched to hospital, sex, age)
   Source: IARC, Cancer Incidence in Five Continents Vol. XII (CI5-XII), 2013-2017, summary database
   (https://ci5.iarc.who.int/ci5-xii/download). Cite: Bray F, et al. (eds). CI5 Vol. XII. IARC 2023.
   `build_ci5_table(raw_dir)` turns cases.csv/pop.csv into a small rate table
   (data/external/ci5_xii_melanoma_rates.csv) so the zip itself does not need to live in the repo.

2. Skin tone of the surrounding skin: Individual Typology Angle (ITA) from tbp_lv_Lext / tbp_lv_Bext
   ITA = arctan((L* - 50) / b*) * 180 / pi  (Chardon et al. 1991). Higher = lighter skin.
"""
from pathlib import Path

import numpy as np
import pandas as pd

MELANOMA = 24          # CI5-XII summary cancer index for C43 "Melanoma of skin"
AGE_LO = np.arange(0, 90, 5)   # 18 age groups: 0-4 ... 80-84, 85+
RATES_PATH = Path(__file__).resolve().parents[1] / 'data' / 'external' / 'ci5_xii_melanoma_rates.csv'

# hospital (attribution) -> CI5-XII registries pooled (cases and person-years summed)
REGISTRY_MAP = {
    'Memorial Sloan Kettering Cancer Center': ('USA, New York State', [384001699]),
    'Department of Dermatology, Hospital Clínic de Barcelona': ('Spain, Girona+Tarragona (Catalonia)', [572401099, 572400199]),
    'University Hospital of Basel': ('Switzerland, Basel', [575600199]),
    'Frazer Institute, The University of Queensland, Dermatology Research Centre': ('Australia, Queensland', [603600399]),
    'ACEMID MIA': ('Australia, NSW/ACT', [603600299]),
    'ViDIR Group, Department of Dermatology, Medical University of Vienna': ('Austria', [504000099]),
    # Greece is not in CI5-XII -> proxy: Cyprus + southern-Italian registries (similar latitude / population)
    'Department of Dermatology, University of Athens, Andreas Syggros Hospital of Skin and Venereal Diseases, '
    'Alexander Stratigos, Konstantinos Liopyris': (
        'PROXY Cyprus + southern Italy', [519600099, 538001699, 538003399, 538003799, 538002999, 538000699]),
    'FNQH Cairns': ('Australia, Queensland', [603600399]),
}


def build_ci5_table(raw_dir, out_path=RATES_PATH):
    raw_dir = Path(raw_dir)
    cases = pd.read_csv(raw_dir / 'cases.csv')
    pop = pd.read_csv(raw_dir / 'pop.csv')
    ncols = [f'N{a}_{a + 4}' for a in AGE_LO[:-1]] + ['N85']
    pcols = [f'P{a}_{a + 4}' for a in AGE_LO[:-1]] + ['P85']
    rows = []
    for label, regs in {v[0]: v[1] for v in REGISTRY_MAP.values()}.items():
        for sex in (1, 2):
            c = cases[(cases.REGISTRY.isin(regs)) & (cases.CANCER == MELANOMA) & (cases.SEX == sex)]
            p = pop[(pop.REGISTRY.isin(regs)) & (pop.SEX == sex)]
            assert len(c) == len(regs) and len(p) == len(regs), (label, sex)
            assert (p.AGE_GROUP == 18).all(), f'{label}: needs 18 age groups'
            n, py = c[ncols].to_numpy().sum(0), p[pcols].to_numpy().sum(0)
            for a, ni, pi in zip(AGE_LO, n, py):
                rows.append({'registry': label, 'sex': 'male' if sex == 1 else 'female', 'age_lo': a,
                             'cases': int(ni), 'person_years': int(pi), 'rate_per_100k': 1e5 * ni / pi})
    out = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def load_rates(path=RATES_PATH):
    return pd.read_csv(path)


def asr_world(rates):
    """Age-standardised rate (Segi world standard) per registry x sex, for reference tables."""
    segi = np.array([12000, 10000, 9000, 9000, 8000, 8000, 6000, 6000, 6000, 6000, 5000, 4000, 4000, 3000, 2000, 1000, 500, 500])
    d = rates.assign(w=segi[(rates.age_lo // 5).astype(int)])
    d = d.assign(rw=d.rate_per_100k * d.w).groupby(['registry', 'sex'])[['rw', 'w']].sum()
    return (d.rw / d.w).rename('asr_world').reset_index()


def incidence_features(df, rates=None):
    """Returns a DataFrame (same index as df) with
       inc_rate      : log10 rate per 100k for (registry, sex, age). age_approx is rounded to 5 y, so it is
                       interpolated between the two 5-y groups it straddles; unknown sex -> mean of both sexes.
       inc_registry  : log10 registry ASR (world std, mean of both sexes) = hospital-level constant (for contrast).
    """
    rates = load_rates() if rates is None else rates
    reg = df['attribution'].map({k: v[0] for k, v in REGISTRY_MAP.items()})
    if reg.isna().any():
        raise KeyError(f'unmapped attribution: {df.loc[reg.isna(), "attribution"].unique()}')
    tab = rates.pivot_table(index=['registry', 'sex'], columns='age_lo', values='rate_per_100k')
    g = rates.groupby(['registry', 'age_lo'])[['cases', 'person_years']].sum()
    both = (1e5 * g.cases / g.person_years).unstack()

    age = df['age_approx'].astype(float).clip(0, 87.5).to_numpy()
    # bin centres are lo + 2.5; interpolate in age between neighbouring centres
    centres = AGE_LO + 2.5
    out = np.empty(len(df))
    sex = df['sex'].astype(str).str.lower().to_numpy()       # missing sex may arrive as NaN, None or '' (polars)
    sex = np.where(np.isin(sex, ['male', 'female']), sex, 'both')
    for (r, s), idx in pd.DataFrame({'r': reg.astype(str).values, 's': sex}).groupby(['r', 's']).indices.items():
        curve = (both.loc[r] if s == 'both' else tab.loc[(r, s)]).to_numpy()
        out[idx] = np.interp(age[idx], centres, curve)
    asr = asr_world(rates).groupby('registry').asr_world.mean()
    return pd.DataFrame({'inc_rate': np.log10(out + 0.1),
                         'inc_registry': np.log10(reg.map(asr).to_numpy())}, index=df.index)


def ita_features(df):
    """ita_ext (lesion surroundings), patient median, deviation from patient median, Fitzpatrick-like bin."""
    ita = np.degrees(np.arctan2(df['tbp_lv_Lext'] - 50, df['tbp_lv_Bext']))
    out = pd.DataFrame({'ita_ext': ita}, index=df.index)
    out['ita_patient_med'] = ita.groupby(df['patient_id']).transform('median')
    out['ita_patient_dev'] = out['ita_ext'] - out['ita_patient_med']
    # Del Bino et al. 2006 skin-type thresholds: >55 very light, 41-55 light, 28-41 intermediate, 10-28 tan, ...
    # NOTE: Vectra WB360 L*/b* are not colorimeter-calibrated; absolute ITA differs by site (MSK ~ +23, NSW ~ -11),
    # so these bins are only descriptive. ita_patient_hrank removes the site offset.
    out['ita_patient_cat'] = np.digitize(out['ita_patient_med'], [-30, 10, 28, 41, 55]).astype(float)
    if 'attribution' in df:
        pat = pd.DataFrame({'h': df['attribution'].astype(str), 'pid': df['patient_id'], 'v': out['ita_patient_med']})
        pat = pat.drop_duplicates('pid').set_index('pid')
        rank = pat.groupby('h')['v'].rank(pct=True)
        out['ita_patient_hrank'] = df['patient_id'].map(rank).to_numpy()
    return out


def add_external_features(df, rates=None):
    return pd.concat([df, incidence_features(df, rates), ita_features(df)], axis=1)


if __name__ == '__main__':
    import sys
    t = build_ci5_table(sys.argv[1])
    print(asr_world(t).pivot(index='registry', columns='sex', values='asr_world').round(1))
