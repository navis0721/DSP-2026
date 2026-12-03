"""
WB360 MODE ablation 的 GBDT feature importance。

重現 notebooks/wb360-aligned-submission-fastall.ipynb 的 tabular 訓練部分（特徵工程、columns_to_drop、
CatBoost / LightGBM / XGBoost 的 9 seeds x 5 folds 迴圈、取樣、影像分數加噪），不做 test 影像推論，
對每個 MODE 收集最後 45 x 3 個 GBDT 的 feature importance。

    cd /mnt/nas/users/lyx/isic-2024
    /mnt/nas/users/lyx/miniconda3/envs/DL/bin/python tools/build_wb360_feature_importance.py \
        --modes original real_subset no_wb360 [pred_wb360] [--seeds 9]

importance 定義（每個模型先正規化成總和 1，再對 45 個 fold 平均）：
  CatBoost  get_feature_importance()           = PredictionValuesChange
  LightGBM  booster_.feature_importance('gain')
  XGBoost   get_booster().get_score('total_gain')
  ensemble  = 三者平均（對應 notebook 三個 GBDT 等權平均）

影像 OOF 用作者版本（data/artifacts/author/），見 RESULTS.md §2。
pred_wb360 需要 Stage-1 的 train OOF（wb360-reg-models/oof_pred_wb360.parquet），用 --wb-oof 指定。

輸出（data/artifacts/wb360_fi/）：
  fi_per_model.parquet   mode, model, seed, fold, feature, importance(正規化)
  fi_summary.csv         mode, feature, group, cb, lgb, xgb, ensemble, rank
  fi_groups.csv          mode, group, cb, lgb, xgb, ensemble
  cv_pauc.csv            mode, model, seed, fold, pauc
"""
import argparse
import json
import time
from pathlib import Path

import catboost as cb
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / 'data/original/train-metadata.csv'
AUTHOR = ROOT / 'data/artifacts/author'
OUT = ROOT / 'data/artifacts/wb360_fi'

err = 1e-5
sampling_ratio = 0.01
seed = 42
group_col = 'patient_id'
id_col = 'isic_id'

# ------------------------------------------------------------------ notebook cell 3 [WB360]
PRED_TARGETS = ["tbp_lv_A", "tbp_lv_Aext", "tbp_lv_B", "tbp_lv_Bext", "tbp_lv_C", "tbp_lv_Cext", "tbp_lv_H", "tbp_lv_Hext", "tbp_lv_L", "tbp_lv_Lext", "tbp_lv_stdL", "tbp_lv_stdLExt", "tbp_lv_deltaA", "tbp_lv_deltaB", "tbp_lv_deltaL", "tbp_lv_deltaLB", "tbp_lv_deltaLBnorm", "tbp_lv_color_std_mean", "tbp_lv_radial_color_std_max", "tbp_lv_norm_color", "tbp_lv_area_perim_ratio", "tbp_lv_eccentricity", "tbp_lv_norm_border", "tbp_lv_symm_2axis", "tbp_lv_nevi_confidence"]
DEP_FORBIDDEN = ["age_normalized_nevi_confidence_2", "age_normalized_nevi_confidence_2_patient_norm", "age_size_symmetry_index", "age_size_symmetry_index_patient_norm", "area_to_perimeter_ratio", "area_to_perimeter_ratio_patient_norm", "border_length_ratio", "border_length_ratio_patient_norm", "clin_size_long_diam_mm", "clin_size_long_diam_mm_patient_norm", "index_age_size_symmetry", "index_age_size_symmetry_patient_norm", "lesion_orientation_3d", "lesion_orientation_3d_patient_norm", "lesion_shape_index", "lesion_shape_index_patient_norm", "lesion_size_ratio", "lesion_size_ratio_patient_norm", "log_lesion_area", "log_lesion_area_patient_norm", "normalized_lesion_size", "normalized_lesion_size_patient_norm", "perimeter_to_area_ratio", "perimeter_to_area_ratio_patient_norm", "position_distance_3d", "position_distance_3d_patient_norm", "shape_complexity_index", "shape_complexity_index_patient_norm", "size_age_interaction", "size_age_interaction_patient_norm", "size_color_contrast_ratio", "size_color_contrast_ratio_patient_norm", "symmetry_perimeter_interaction", "symmetry_perimeter_interaction_patient_norm", "tbp_lv_areaMM2", "tbp_lv_areaMM2_bp", "tbp_lv_areaMM2_patient", "tbp_lv_areaMM2_patient_norm", "tbp_lv_location", "tbp_lv_location_simple", "tbp_lv_minorAxisMM", "tbp_lv_minorAxisMM_patient_norm", "tbp_lv_perimeterMM", "tbp_lv_perimeterMM_patient_norm", "tbp_lv_symm_2axis_angle", "tbp_lv_symm_2axis_angle_patient_norm", "tbp_lv_x", "tbp_lv_x_patient_norm", "tbp_lv_y", "tbp_lv_y_patient_norm", "tbp_lv_z", "tbp_lv_z_patient_norm", "tbp_tile_type", "volume_approximation_3d", "volume_approximation_3d_patient_norm"]
DEP_ANY = ["age_normalized_nevi_confidence", "age_normalized_nevi_confidence_2", "age_normalized_nevi_confidence_2_patient_norm", "age_normalized_nevi_confidence_patient_norm", "age_size_symmetry_index", "age_size_symmetry_index_patient_norm", "area_to_perimeter_ratio", "area_to_perimeter_ratio_patient_norm", "border_color_interaction", "border_color_interaction_2", "border_color_interaction_2_patient_norm", "border_color_interaction_patient_norm", "border_complexity", "border_complexity_patient_norm", "border_length_ratio", "border_length_ratio_patient_norm", "clin_size_long_diam_mm", "clin_size_long_diam_mm_patient_norm", "color_asymmetry_index", "color_asymmetry_index_patient_norm", "color_consistency", "color_consistency_patient_norm", "color_contrast_index", "color_contrast_index_patient_norm", "color_range", "color_range_patient_norm", "color_shape_composite_index", "color_shape_composite_index_patient_norm", "color_uniformity", "color_uniformity_patient_norm", "color_variance_ratio", "color_variance_ratio_patient_norm", "comprehensive_lesion_index", "comprehensive_lesion_index_patient_norm", "consistency_color", "consistency_color_patient_norm", "consistency_symmetry_border", "consistency_symmetry_border_patient_norm", "hue_color_std_interaction", "hue_color_std_interaction_patient_norm", "hue_contrast", "hue_contrast_patient_norm", "index_age_size_symmetry", "index_age_size_symmetry_patient_norm", "lesion_color_difference", "lesion_color_difference_patient_norm", "lesion_orientation_3d", "lesion_orientation_3d_patient_norm", "lesion_severity_index", "lesion_severity_index_patient_norm", "lesion_shape_index", "lesion_shape_index_patient_norm", "lesion_size_ratio", "lesion_size_ratio_patient_norm", "lesion_visibility_score", "lesion_visibility_score_patient_norm", "log_lesion_area", "log_lesion_area_patient_norm", "luminance_contrast", "luminance_contrast_patient_norm", "mean_hue_difference", "mean_hue_difference_patient_norm", "normalized_lesion_size", "normalized_lesion_size_patient_norm", "overall_color_difference", "overall_color_difference_patient_norm", "perimeter_to_area_ratio", "perimeter_to_area_ratio_patient_norm", "position_distance_3d", "position_distance_3d_patient_norm", "shape_color_consistency", "shape_color_consistency_patient_norm", "shape_complexity_index", "shape_complexity_index_patient_norm", "size_age_interaction", "size_age_interaction_patient_norm", "size_color_contrast_ratio", "size_color_contrast_ratio_patient_norm", "std_dev_contrast", "std_dev_contrast_patient_norm", "symmetry_border_consistency", "symmetry_border_consistency_patient_norm", "symmetry_perimeter_interaction", "symmetry_perimeter_interaction_patient_norm", "tbp_lv_A", "tbp_lv_A_patient_norm", "tbp_lv_Aext", "tbp_lv_Aext_patient_norm", "tbp_lv_B", "tbp_lv_B_patient_norm", "tbp_lv_Bext", "tbp_lv_Bext_patient_norm", "tbp_lv_C", "tbp_lv_C_patient_norm", "tbp_lv_Cext", "tbp_lv_Cext_patient_norm", "tbp_lv_H", "tbp_lv_H_patient_norm", "tbp_lv_Hext", "tbp_lv_Hext_patient_norm", "tbp_lv_L", "tbp_lv_L_patient_norm", "tbp_lv_Lext", "tbp_lv_Lext_patient_norm", "tbp_lv_areaMM2", "tbp_lv_areaMM2_bp", "tbp_lv_areaMM2_patient", "tbp_lv_areaMM2_patient_norm", "tbp_lv_area_perim_ratio", "tbp_lv_area_perim_ratio_patient_norm", "tbp_lv_color_std_mean", "tbp_lv_color_std_mean_patient_norm", "tbp_lv_deltaA", "tbp_lv_deltaA_patient_norm", "tbp_lv_deltaB", "tbp_lv_deltaB_patient_norm", "tbp_lv_deltaL", "tbp_lv_deltaLB", "tbp_lv_deltaLB_patient_norm", "tbp_lv_deltaLBnorm", "tbp_lv_deltaLBnorm_patient_norm", "tbp_lv_deltaL_patient_norm", "tbp_lv_eccentricity", "tbp_lv_eccentricity_patient_norm", "tbp_lv_location", "tbp_lv_location_simple", "tbp_lv_minorAxisMM", "tbp_lv_minorAxisMM_patient_norm", "tbp_lv_nevi_confidence", "tbp_lv_nevi_confidence_patient_norm", "tbp_lv_norm_border", "tbp_lv_norm_border_patient_norm", "tbp_lv_norm_color", "tbp_lv_norm_color_patient_norm", "tbp_lv_perimeterMM", "tbp_lv_perimeterMM_patient_norm", "tbp_lv_radial_color_std_max", "tbp_lv_radial_color_std_max_patient_norm", "tbp_lv_stdL", "tbp_lv_stdLExt", "tbp_lv_stdLExt_patient_norm", "tbp_lv_stdL_patient_norm", "tbp_lv_symm_2axis", "tbp_lv_symm_2axis_angle", "tbp_lv_symm_2axis_angle_patient_norm", "tbp_lv_symm_2axis_patient_norm", "tbp_lv_x", "tbp_lv_x_patient_norm", "tbp_lv_y", "tbp_lv_y_patient_norm", "tbp_lv_z", "tbp_lv_z_patient_norm", "tbp_tile_type", "volume_approximation_3d", "volume_approximation_3d_patient_norm"]

# ------------------------------------------------------------------ notebook cell 4
num_cols = ['age_approx', 'clin_size_long_diam_mm', 'tbp_lv_A', 'tbp_lv_Aext', 'tbp_lv_B', 'tbp_lv_Bext', 'tbp_lv_C', 'tbp_lv_Cext', 'tbp_lv_H', 'tbp_lv_Hext', 'tbp_lv_L', 'tbp_lv_Lext', 'tbp_lv_areaMM2', 'tbp_lv_area_perim_ratio', 'tbp_lv_color_std_mean', 'tbp_lv_deltaA', 'tbp_lv_deltaB', 'tbp_lv_deltaL', 'tbp_lv_deltaLB', 'tbp_lv_deltaLBnorm', 'tbp_lv_eccentricity', 'tbp_lv_minorAxisMM', 'tbp_lv_nevi_confidence', 'tbp_lv_norm_border', 'tbp_lv_norm_color', 'tbp_lv_perimeterMM', 'tbp_lv_radial_color_std_max', 'tbp_lv_stdL', 'tbp_lv_stdLExt', 'tbp_lv_symm_2axis', 'tbp_lv_symm_2axis_angle', 'tbp_lv_x', 'tbp_lv_y', 'tbp_lv_z']
new_num_cols = ['lesion_size_ratio', 'lesion_shape_index', 'hue_contrast', 'luminance_contrast', 'lesion_color_difference', 'border_complexity', 'color_uniformity', 'position_distance_3d', 'perimeter_to_area_ratio', 'area_to_perimeter_ratio', 'lesion_visibility_score', 'symmetry_border_consistency', 'consistency_symmetry_border', 'color_consistency', 'consistency_color', 'size_age_interaction', 'hue_color_std_interaction', 'lesion_severity_index', 'shape_complexity_index', 'color_contrast_index', 'log_lesion_area', 'normalized_lesion_size', 'mean_hue_difference', 'std_dev_contrast', 'color_shape_composite_index', 'lesion_orientation_3d', 'overall_color_difference', 'symmetry_perimeter_interaction', 'comprehensive_lesion_index', 'color_variance_ratio', 'border_color_interaction', 'border_color_interaction_2', 'size_color_contrast_ratio', 'age_normalized_nevi_confidence', 'age_normalized_nevi_confidence_2', 'color_asymmetry_index', 'volume_approximation_3d', 'color_range', 'shape_color_consistency', 'border_length_ratio', 'age_size_symmetry_index', 'index_age_size_symmetry']
CAT_COLS0 = ['sex', 'anatom_site_general', 'tbp_tile_type', 'tbp_lv_location', 'tbp_lv_location_simple', 'attribution']
norm_cols = [f'{col}_patient_norm' for col in num_cols + new_num_cols]
special_cols = ['count_per_patient', "tbp_lv_areaMM2_patient", "tbp_lv_areaMM2_bp"]

TOP_LOF_FEATURES = ['tbp_lv_H', 'hue_contrast', 'age_normalized_nevi_confidence_2', 'tbp_lv_deltaB', 'color_uniformity', 'tbp_lv_z', 'clin_size_long_diam_mm', 'tbp_lv_y', 'position_distance_3d', 'hue_contrast', 'tbp_lv_stdLExt', 'mean_hue_difference', 'age_normalized_nevi_confidence', 'lesion_visibility_score', 'position_distance_3d', 'tbp_lv_minorAxisMM', 'tbp_lv_Hext']

# notebook cell 33
COLUMNS_TO_DROP = ['tbp_lv_B', 'tbp_lv_C', 'tbp_lv_H', 'tbp_lv_L', 'tbp_lv_radial_color_std_max', 'tbp_lv_y', 'tbp_lv_z', 'luminance_contrast', 'lesion_color_difference', 'normalized_lesion_size', 'tbp_lv_norm_border_patient_norm', 'lesion_color_difference_patient_norm', 'age_normalized_nevi_confidence_2_patient_norm', 'tbp_lv_deltaA']

# notebook cell 28 / 34（LightGBM 本機 CPU：device 參數拿掉，其餘相同）
LGB_PARAMS = {'objective': 'binary', 'verbosity': -1, 'n_iter': 200, 'boosting_type': 'gbdt', 'random_state': seed, 'lambda_l1': 0.08758718919397321, 'lambda_l2': 0.0039689175176025465, 'learning_rate': 0.03231007103195577, 'max_depth': 4, 'num_leaves': 103, 'colsample_bytree': 0.8329551585827726, 'colsample_bynode': 0.4025961355653304, 'bagging_fraction': 0.7738954452473223, 'bagging_freq': 4, 'min_data_in_leaf': 85, 'scale_pos_weight': 2.7984184778875543}
XGB_PARAMS = {'enable_categorical': True, 'tree_method': 'hist', 'random_state': seed, 'learning_rate': 0.08501257473292347, 'lambda': 8.879624125465703, 'alpha': 0.6779926606782505, 'max_depth': 6, 'subsample': 0.6012681388711075, 'colsample_bytree': 0.8437772277074493, 'colsample_bylevel': 0.5476090898823716, 'colsample_bynode': 0.9928601203635129, 'scale_pos_weight': 3.29440313334688, 'device': 'cuda'}
CB_CFG = dict(iterations=2000, learning_rate=0.02606161517843435, l2_leaf_reg=18.04422276698195, depth=6,
              bagging_temperature=0.8735940473548339, border_count=256, grow_policy='Lossguide', min_data_in_leaf=38)
NOISE_COLS = ['predictions_edg', 'predictions_edg_m', 'predictions_eva', 'predictions_eva_m']


# ------------------------------------------------------------------ notebook cell 15
def read_data(path, cat_cols):
    return (
        pl.read_csv(path, infer_schema_length=100000)
        .with_columns(pl.col('age_approx').cast(pl.String).replace('NA', np.nan).cast(pl.Float64))
        .with_columns(pl.col(pl.Float64).fill_nan(pl.col(pl.Float64).median()))
        .with_columns(
            lesion_size_ratio=pl.col('tbp_lv_minorAxisMM') / pl.col('clin_size_long_diam_mm'),
            lesion_shape_index=pl.col('tbp_lv_areaMM2') / (pl.col('tbp_lv_perimeterMM') ** 2),
            hue_contrast=(pl.col('tbp_lv_H') - pl.col('tbp_lv_Hext')).abs(),
            luminance_contrast=(pl.col('tbp_lv_L') - pl.col('tbp_lv_Lext')).abs(),
            lesion_color_difference=(pl.col('tbp_lv_deltaA') ** 2 + pl.col('tbp_lv_deltaB') ** 2 + pl.col('tbp_lv_deltaL') ** 2).sqrt(),
            border_complexity=pl.col('tbp_lv_norm_border') + pl.col('tbp_lv_symm_2axis'),
            color_uniformity=pl.col('tbp_lv_color_std_mean') / (pl.col('tbp_lv_radial_color_std_max') + err),
        )
        .with_columns(
            position_distance_3d=(pl.col('tbp_lv_x') ** 2 + pl.col('tbp_lv_y') ** 2 + pl.col('tbp_lv_z') ** 2).sqrt(),
            perimeter_to_area_ratio=pl.col('tbp_lv_perimeterMM') / pl.col('tbp_lv_areaMM2'),
            area_to_perimeter_ratio=pl.col('tbp_lv_areaMM2') / pl.col('tbp_lv_perimeterMM'),
            lesion_visibility_score=pl.col('tbp_lv_deltaLBnorm') + pl.col('tbp_lv_norm_color'),
            combined_anatomical_site=pl.col('anatom_site_general') + '_' + pl.col('tbp_lv_location'),
            symmetry_border_consistency=pl.col('tbp_lv_symm_2axis') * pl.col('tbp_lv_norm_border'),
            consistency_symmetry_border=pl.col('tbp_lv_symm_2axis') * pl.col('tbp_lv_norm_border') / (pl.col('tbp_lv_symm_2axis') + pl.col('tbp_lv_norm_border')),
        )
        .with_columns(
            color_consistency=pl.col('tbp_lv_stdL') / pl.col('tbp_lv_Lext'),
            consistency_color=pl.col('tbp_lv_stdL') * pl.col('tbp_lv_Lext') / (pl.col('tbp_lv_stdL') + pl.col('tbp_lv_Lext')),
            size_age_interaction=pl.col('clin_size_long_diam_mm') * pl.col('age_approx'),
            hue_color_std_interaction=pl.col('tbp_lv_H') * pl.col('tbp_lv_color_std_mean'),
            lesion_severity_index=(pl.col('tbp_lv_norm_border') + pl.col('tbp_lv_norm_color') + pl.col('tbp_lv_eccentricity')) / 3,
            shape_complexity_index=pl.col('border_complexity') + pl.col('lesion_shape_index'),
            color_contrast_index=pl.col('tbp_lv_deltaA') + pl.col('tbp_lv_deltaB') + pl.col('tbp_lv_deltaL') + pl.col('tbp_lv_deltaLBnorm'),
        )
        .with_columns(
            log_lesion_area=(pl.col('tbp_lv_areaMM2') + 1).log(),
            normalized_lesion_size=pl.col('clin_size_long_diam_mm') / pl.col('age_approx'),
            mean_hue_difference=(pl.col('tbp_lv_H') + pl.col('tbp_lv_Hext')) / 2,
            std_dev_contrast=((pl.col('tbp_lv_deltaA') ** 2 + pl.col('tbp_lv_deltaB') ** 2 + pl.col('tbp_lv_deltaL') ** 2) / 3).sqrt(),
            color_shape_composite_index=(pl.col('tbp_lv_color_std_mean') + pl.col('tbp_lv_area_perim_ratio') + pl.col('tbp_lv_symm_2axis')) / 3,
            lesion_orientation_3d=pl.arctan2(pl.col('tbp_lv_y'), pl.col('tbp_lv_x')),
            overall_color_difference=(pl.col('tbp_lv_deltaA') + pl.col('tbp_lv_deltaB') + pl.col('tbp_lv_deltaL')) / 3,
        )
        .with_columns(
            symmetry_perimeter_interaction=pl.col('tbp_lv_symm_2axis') * pl.col('tbp_lv_perimeterMM'),
            comprehensive_lesion_index=(pl.col('tbp_lv_area_perim_ratio') + pl.col('tbp_lv_eccentricity') + pl.col('tbp_lv_norm_color') + pl.col('tbp_lv_symm_2axis')) / 4,
            color_variance_ratio=pl.col('tbp_lv_color_std_mean') / pl.col('tbp_lv_stdLExt'),
            border_color_interaction=pl.col('tbp_lv_norm_border') * pl.col('tbp_lv_norm_color'),
            border_color_interaction_2=pl.col('tbp_lv_norm_border') * pl.col('tbp_lv_norm_color') / (pl.col('tbp_lv_norm_border') + pl.col('tbp_lv_norm_color')),
            size_color_contrast_ratio=pl.col('clin_size_long_diam_mm') / pl.col('tbp_lv_deltaLBnorm'),
            age_normalized_nevi_confidence=pl.col('tbp_lv_nevi_confidence') / pl.col('age_approx'),
            age_normalized_nevi_confidence_2=(pl.col('clin_size_long_diam_mm') ** 2 + pl.col('age_approx') ** 2).sqrt(),
            color_asymmetry_index=pl.col('tbp_lv_radial_color_std_max') * pl.col('tbp_lv_symm_2axis'),
        )
        .with_columns(
            volume_approximation_3d=pl.col('tbp_lv_areaMM2') * (pl.col('tbp_lv_x') ** 2 + pl.col('tbp_lv_y') ** 2 + pl.col('tbp_lv_z') ** 2).sqrt(),
            color_range=(pl.col('tbp_lv_L') - pl.col('tbp_lv_Lext')).abs() + (pl.col('tbp_lv_A') - pl.col('tbp_lv_Aext')).abs() + (pl.col('tbp_lv_B') - pl.col('tbp_lv_Bext')).abs(),
            shape_color_consistency=pl.col('tbp_lv_eccentricity') * pl.col('tbp_lv_color_std_mean'),
            border_length_ratio=pl.col('tbp_lv_perimeterMM') / (2 * np.pi * (pl.col('tbp_lv_areaMM2') / np.pi).sqrt()),
            age_size_symmetry_index=pl.col('age_approx') * pl.col('clin_size_long_diam_mm') * pl.col('tbp_lv_symm_2axis'),
            index_age_size_symmetry=pl.col('age_approx') * pl.col('tbp_lv_areaMM2') * pl.col('tbp_lv_symm_2axis'),
        )
        .with_columns(
            ((pl.col(col) - pl.col(col).mean().over('patient_id')) / (pl.col(col).std().over('patient_id') + err)).alias(f'{col}_patient_norm') for col in (num_cols + new_num_cols)
        )
        .with_columns(count_per_patient=pl.col('isic_id').count().over('patient_id'))
        .with_columns(tbp_lv_areaMM2_patient=pl.col('tbp_lv_areaMM2').sum().over('patient_id'))
        .with_columns(tbp_lv_areaMM2_bp=pl.col('tbp_lv_areaMM2').sum().over(['patient_id', 'anatom_site_general']))
        .with_columns(pl.col(cat_cols).cast(pl.Categorical))
        .to_pandas()
        .set_index(id_col)
    )


def get_lof_score(df_train, top_lof_features):
    scalled_array = StandardScaler().fit_transform(df_train[top_lof_features])
    outiler_factors = []
    for patient_id in tqdm(df_train.patient_id.unique(), desc='LOF', mininterval=30):
        mask = (df_train['patient_id'] == patient_id).values
        sum_mask = sum(mask)
        if sum_mask < 3:
            continue
        clf = LocalOutlierFactor(n_neighbors=min(30, sum_mask))
        clf.fit_predict(scalled_array[mask])
        outiler_factors.append(pd.DataFrame({"isic_id": df_train[mask].index.values, "of": clf.negative_outlier_factor_}))
    outiler_factors = pd.concat(outiler_factors).reset_index(drop=True)
    df_train = df_train.merge(outiler_factors.set_index('isic_id'), how="left", left_index=True, right_index=True)
    df_train['of'] = df_train['of'].fillna(-1)
    return df_train


def add_pation_norm(df, column_name, column_name_new):
    df = df.merge(df.groupby("patient_id").agg(**{column_name_new: pd.NamedAgg(column_name, 'mean')}).reset_index(),
                  how="left", on=["patient_id"])
    df[column_name_new] = df[column_name] / df[column_name_new]
    return df


def add_old_model_preds(df_train, path):
    old = pd.read_parquet(path)
    feature_cols_new = [i for i in old.columns if i != 'isic_id']
    df_train = df_train.merge(old, how="left", on=["isic_id"])
    df_train = df_train.merge(df_train.groupby("patient_id").agg(**{
        f"old_set_{k}_m": pd.NamedAgg(f'old_set_{k}', 'mean') for k in range(3)}).reset_index(), how="left", on=["patient_id"])
    for k in range(3):
        df_train[f'old_set_{k}_m'] = df_train[f'old_set_{k}'] / df_train[f'old_set_{k}_m']
    feature_cols_new += ['old_set_0_m', 'old_set_1_m', 'old_set_2_m']
    return df_train, feature_cols_new


def image_oof(name, col):
    d = pd.read_parquet(AUTHOR / f'{name}.parquet')[['isic_id', 'patient_id', 'tmp_predictions_all__pr']]
    d = d.rename(columns={'tmp_predictions_all__pr': col})
    return add_pation_norm(d, column_name=col, column_name_new=f'{col}_m')


def build_features(mode, wb_oof):
    """notebook cells 4, 5, 14, 20–26 的 train 部分。回傳 df_train, feature_cols, cat_cols。"""
    feature_cols = num_cols + new_num_cols + CAT_COLS0 + norm_cols + special_cols
    drop_feats = [] if mode == 'original' else DEP_FORBIDDEN if mode in ('real_subset', 'pred_wb360') else DEP_ANY
    feature_cols = [c for c in feature_cols if c not in drop_feats]
    cat_cols = [c for c in CAT_COLS0 if c not in drop_feats]

    train_path = TRAIN_CSV
    if mode == 'pred_wb360':
        preds = pd.read_parquet(wb_oof)
        preds.columns = ["isic_id"] + [c.replace("pred_", "", 1) for c in preds.columns[1:]]
        meta = pd.read_csv(TRAIN_CSV, low_memory=False)
        merged = meta[["isic_id"]].merge(preds, on="isic_id", how="left")
        assert merged[PRED_TARGETS].notna().all().all(), "missing WB360 predictions"
        meta[PRED_TARGETS] = merged[PRED_TARGETS].values
        train_path = OUT / 'train_meta_pred_wb360.csv'
        meta.to_csv(train_path, index=False, na_rep="NA")

    df_train = read_data(train_path, CAT_COLS0)

    # preprocess(): one-hot（只 fit train；notebook 是 fit train、transform train/test）
    encoder = OneHotEncoder(sparse_output=False, dtype=np.int32, handle_unknown='ignore')
    encoder.fit(df_train[cat_cols])
    new_cat_cols = [f'onehot_{i}' for i in range(len(encoder.get_feature_names_out()))]
    df_train[new_cat_cols] = encoder.transform(df_train[cat_cols])
    df_train[new_cat_cols] = df_train[new_cat_cols].astype('category')
    onehot_names = dict(zip(new_cat_cols, encoder.get_feature_names_out(cat_cols)))
    for col in cat_cols:
        feature_cols.remove(col)
    feature_cols.extend(new_cat_cols)
    cat_cols = new_cat_cols

    top_lof = [c for c in TOP_LOF_FEATURES if c not in drop_feats]
    if top_lof:
        df_train = get_lof_score(df_train, top_lof)
        feature_cols += ['of']

    df_train, extra_f = add_old_model_preds(df_train, AUTHOR / 'old_data_model_forecast.parquet')
    df_train = df_train.merge(image_oof('oof_forecasts_eva', 'predictions_eva'), how="left", on='isic_id')
    feature_cols += extra_f + ['predictions_eva', 'predictions_eva_m']
    df_train = df_train.merge(image_oof('oof_forecasts_edgenext_base', 'predictions_edg'), how="left", on='isic_id')
    feature_cols += ['predictions_edg', 'predictions_edg_m']
    return df_train, feature_cols, cat_cols, onehot_names


def pauc(y_hat, y_true, min_tpr=0.80):
    max_fpr = abs(1 - min_tpr)
    s = roc_auc_score(np.abs(y_true - 1), 1.0 - np.asarray(y_hat), max_fpr=max_fpr)
    return 0.5 * max_fpr ** 2 + (max_fpr - 0.5 * max_fpr ** 2) / (1.0 - 0.5) * (s - 0.5)


def norm_imp(names, vals):
    s = pd.Series(vals, index=names, dtype=float).clip(lower=0)
    return s / s.sum() if s.sum() > 0 else s


def run_mode(mode, wb_oof, n_seeds, models):
    t0 = time.time()
    df_train, feature_cols, cat_cols, onehot_names = build_features(mode, wb_oof)
    feats = [i for i in feature_cols if i not in COLUMNS_TO_DROP]
    print(f'[{mode}] {len(df_train)} rows, {len(feats)} features used by GBDT ({time.time() - t0:.0f}s)', flush=True)
    y_all = df_train['target']
    rows, cv = [], []

    # 三個模型的 seed 規則與 notebook 相同：cb = s，lgb = 10s+17，xgb = 10s+88
    for model in models:
        rng = np.random.RandomState({'cb': 0, 'lgb': 1, 'xgb': 2}[model])   # 加噪用（notebook 沒固定 seed）
        for s in tqdm(range(1, n_seeds + 1), desc=f'{mode}/{model}'):
            rs = {'cb': s, 'lgb': s * 10 + 17, 'xgb': s * 10 + 88}[model]
            tsp = StratifiedGroupKFold(5, shuffle=True, random_state=rs)
            for fold_n, (tr, va) in enumerate(tsp.split(df_train, y=y_all, groups=df_train[group_col])):
                x = df_train.iloc[tr][feats].reset_index(drop=True)
                xv = df_train.iloc[va][feats].reset_index(drop=True)
                y = y_all.iloc[tr].reset_index(drop=True)
                yv = y_all.iloc[va].reset_index(drop=True)
                if model == 'cb':
                    # run_model_cb：先取樣、再加噪；random_state = loop seed
                    x, y = Pipeline([('sampler_1', RandomOverSampler(sampling_strategy=0.003, random_state=rs)),
                                     ('sampler_2', RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=rs))]
                                    ).fit_resample(x, y)
                    for col in NOISE_COLS:
                        x[col] = x[col] + rng.normal(0, 0.1, size=x.shape[0])
                    clf = cb.CatBoostClassifier(loss_function='Logloss', eval_metric='AUC', task_type='GPU', od_wait=100,
                                                random_state=rs, devices='0', **CB_CFG)
                    clf.fit(cb.Pool(x, y.values, cat_features=cat_cols), eval_set=cb.Pool(xv, yv.values, cat_features=cat_cols),
                            verbose=False)
                    p = clf.predict_proba(xv)[:, 1]
                    imp = norm_imp(clf.feature_names_, clf.get_feature_importance())
                else:
                    # run_model_old_lgb / xgb：先加噪、再取樣（Pipeline 內）
                    for col in NOISE_COLS:
                        x[col] = x[col] + rng.normal(0, 0.1, size=x.shape[0])
                    est = lgb.LGBMClassifier(**LGB_PARAMS) if model == 'lgb' else xgb.XGBClassifier(**XGB_PARAMS)
                    pipe = Pipeline([('sampler_1', RandomOverSampler(sampling_strategy=0.003, random_state=rs)),
                                     ('sampler_2', RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=rs)),
                                     ('classifier', est)])
                    pipe.fit(x, y)
                    p = pipe.predict_proba(xv)[:, 1]
                    if model == 'lgb':
                        b = est.booster_
                        imp = norm_imp(b.feature_name(), b.feature_importance('gain'))
                    else:
                        sc = est.get_booster().get_score(importance_type='total_gain')
                        imp = norm_imp(feats, [sc.get(f, 0.0) for f in feats])
                cv.append(dict(mode=mode, model=model, seed=s, fold=fold_n, pauc=pauc(p, yv.values)))
                rows.append(pd.DataFrame(dict(mode=mode, model=model, seed=s, fold=fold_n,
                                              feature=imp.index, importance=imp.values)))
        m = pd.DataFrame(cv).query('mode == @mode and model == @model')['pauc']
        print(f'[{mode}] {model}: pAUC {m.mean():.4f} ± {m.std():.4f}  ({time.time() - t0:.0f}s)', flush=True)
    return pd.concat(rows), pd.DataFrame(cv), onehot_names


# ------------------------------------------------------------------ 特徵分組
COLOR = ('_A', '_Aext', '_B', '_Bext', '_C', '_Cext', '_H', '_Hext', '_L', '_Lext', 'stdL', 'stdLExt', 'delta', 'color', 'hue', 'luminance')


def feature_group(f):
    base = f.replace('_patient_norm', '')
    if f.startswith('predictions_eva') or f.startswith('predictions_edg'):
        return 'image: 2024 EVA/EdgeNeXt'
    if f.startswith('old_set'):
        return 'image: old-data model'
    if f.startswith('onehot_'):
        return 'categorical (one-hot)'
    if f == 'of':
        return 'patient LOF'
    if f in ('count_per_patient', 'tbp_lv_areaMM2_patient', 'tbp_lv_areaMM2_bp'):
        return 'patient aggregate'
    if base in ('age_approx',):
        return 'demographic'
    if base in ('tbp_lv_x', 'tbp_lv_y', 'tbp_lv_z', 'position_distance_3d', 'lesion_orientation_3d'):
        return 'WB360 3D position'
    if base in ('clin_size_long_diam_mm', 'tbp_lv_areaMM2', 'tbp_lv_minorAxisMM', 'tbp_lv_perimeterMM', 'log_lesion_area',
                'normalized_lesion_size', 'size_age_interaction', 'lesion_size_ratio', 'volume_approximation_3d',
                'age_normalized_nevi_confidence_2', 'age_size_symmetry_index', 'index_age_size_symmetry',
                'size_color_contrast_ratio', 'symmetry_perimeter_interaction', 'perimeter_to_area_ratio',
                'area_to_perimeter_ratio', 'lesion_shape_index', 'border_length_ratio', 'shape_complexity_index'):
        return 'WB360 size (mm)'
    if base in ('tbp_lv_nevi_confidence', 'age_normalized_nevi_confidence'):
        return 'WB360 nevi confidence'
    if any(k in base for k in ('border', 'symm', 'eccentricity', 'area_perim', 'shape', 'comprehensive', 'severity')):
        return 'WB360 shape/border'
    if any(k in base for k in COLOR) or 'visibility' in base or 'contrast' in base:
        return 'WB360 color'
    return 'other'


def summarize(fi, onehot):
    # 每個 (mode, model) 對所有 fold 平均；某 fold 沒用到的特徵 importance 視為 0
    n = fi.drop_duplicates(['mode', 'model', 'seed', 'fold']).groupby(['mode', 'model']).size().rename('n')
    per = fi.groupby(['mode', 'model', 'feature'])['importance'].sum().reset_index().join(n, on=['mode', 'model'])
    per['importance'] /= per['n']
    wide = per.pivot_table(index=['mode', 'feature'], columns='model', values='importance', fill_value=0).reset_index()
    for m in ('cb', 'lgb', 'xgb'):
        if m not in wide:
            wide[m] = np.nan
    wide['ensemble'] = wide[['cb', 'lgb', 'xgb']].mean(axis=1)
    wide['group'] = wide['feature'].map(feature_group)
    wide['label'] = [f'{f} [{onehot[m].get(f, "")}]' if f.startswith('onehot_') else f
                     for m, f in zip(wide['mode'], wide['feature'])]
    wide['rank'] = wide.groupby('mode')['ensemble'].rank(ascending=False, method='first').astype(int)
    wide = wide.sort_values(['mode', 'rank'])
    groups = wide.groupby(['mode', 'group'])[['cb', 'lgb', 'xgb', 'ensemble']].sum().reset_index() \
        .sort_values(['mode', 'ensemble'], ascending=[True, False])
    return wide, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modes', nargs='+', default=['original', 'real_subset', 'no_wb360'])
    ap.add_argument('--models', nargs='+', default=['cb', 'lgb', 'xgb'])
    ap.add_argument('--seeds', type=int, default=9)
    ap.add_argument('--wb-oof', default=None, help='oof_pred_wb360.parquet（pred_wb360 用）')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # 保留之前跑過、這次沒有重跑的 mode（例如之後單獨補跑 pred_wb360）
    fis, cvs, onehot = [], [], {}
    if (OUT / 'fi_per_model.parquet').exists():
        keep = lambda d: d[~d['mode'].isin(a.modes)]
        fis.append(keep(pd.read_parquet(OUT / 'fi_per_model.parquet')))
        cvs.append(keep(pd.read_csv(OUT / 'cv_pauc.csv')))
        onehot = json.load(open(OUT / 'onehot_names.json'))
    for mode in a.modes:
        if mode == 'pred_wb360' and not a.wb_oof:
            print('[pred_wb360] 跳過：沒有 --wb-oof'); continue
        fi, cv, oh = run_mode(mode, a.wb_oof, a.seeds, a.models)
        fis.append(fi); cvs.append(cv); onehot[mode] = oh
        # 每跑完一個 mode 就寫檔，中斷也保留已完成的結果
        fi_all, cv_all = pd.concat(fis), pd.concat(cvs)
        fi_all.to_parquet(OUT / 'fi_per_model.parquet', index=False)
        cv_all.to_csv(OUT / 'cv_pauc.csv', index=False)
        json.dump(onehot, open(OUT / 'onehot_names.json', 'w'), indent=1)
        wide, groups = summarize(fi_all, onehot)
        wide.to_csv(OUT / 'fi_summary.csv', index=False)
        groups.to_csv(OUT / 'fi_groups.csv', index=False)

    print(cv_all.groupby(['mode', 'model'])['pauc'].agg(['mean', 'std', 'count']).round(4))
    for mode in wide['mode'].unique():
        print(f'\n===== {mode}: top 20 (ensemble importance)')
        print(wide.query('mode == @mode').head(20)[['rank', 'label', 'group', 'cb', 'lgb', 'xgb', 'ensemble']]
              .round(4).to_string(index=False))
        print(groups.query('mode == @mode').round(4).to_string(index=False))


if __name__ == '__main__':
    main()
