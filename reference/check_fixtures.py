#!/usr/bin/env python3
"""Validate the Stage 1 reference fixtures and self-test reference/judge.py.

Checks performed:
  * all fixtures parse as JSON and satisfy the bml.conformance.v1 format;
  * fixture ids are unique and match <module>/<case>.json file paths;
  * the complete Stage 1 case manifest is present (no missing/extra ids);
  * array descriptors have consistent shape/data, numeric data is finite,
    comparators match outputs and are legal for each expected value type;
  * upstream package versions match versions-stage1.json and the installed venv;
  * logistic objective checks and pipeline save/reload metadata are present;
  * judge.py passes a synthetic actual output built from the fixtures and
    detects tampered cases (value drift, wrong labels, wrong shape, dtype
    mismatch, missing case, error status);
  * the judge CLI returns exit code 0 on the clean synthetic file and 1 on a
    tampered file.
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REFERENCE_DIR = Path(__file__).resolve().parent
REPO_ROOT = REFERENCE_DIR.parent
if str(REFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(REFERENCE_DIR))

import judge  # noqa: E402

def _load_external_versions() -> dict[str, str]:
    path = REFERENCE_DIR / "versions-external.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.get("packages", {}).items()}


EXTERNAL_VERSIONS = _load_external_versions()

SCHEMA_V1 = "bml.conformance.v1"
SCHEMA_V2 = "bml.conformance.v2"
SCHEMA = SCHEMA_V2
SUPPORTED_SCHEMAS = {SCHEMA_V1, SCHEMA_V2}
NONFINITE_TOKENS = {"NaN", "+Inf", "-Inf"}
VALID_ERROR_CATEGORIES = {
    "ShapeMismatch",
    "DimensionMismatch",
    "BroadcastMismatch",
    "InvalidShape",
    "InvalidConfig",
    "IndexOutOfBounds",
    "NonFinite",
    "Singular",
    "NoConvergence",
    "InvalidLabels",
    "UnsupportedMulticlass",
    "EmptyInput",
    "InvalidFormat",
    "ChecksumMismatch",
}
VALID_COMPARATORS = {"exact", "close", "int_exact"}
IN_DTYPES = {"f64", "f32", "i64"}
OUT_DTYPES = {"f64", "f32", "i64", "bool", "str"}
REQUIRED_KEYS = {
    "schema",
    "id",
    "module",
    "upstream",
    "operation",
    "inputs",
    "options",
    "expected",
    "comparators",
    "tolerance",
    "provenance",
}
ALLOWED_KEYS = REQUIRED_KEYS | {"metadata"}
OUTPUT_KEYS = {
    "array": {"out"},
    "preprocessing": {"mean", "var", "scale", "transform", "inverse_transform"},
    "linear": {"coef", "intercept", "predict", "score"},
    "logistic": {"classes", "coef", "intercept", "decision_function", "predict_proba", "predict", "score"},
    "metrics": {"score"},
    "selection": {"X_train", "X_test", "y_train", "y_test"},
    "pipeline": None,  # per-case below
    "linalg": None,
    "sci": None,
    "torch": None,
    "frame": None,
    "ml": None,
    "statsmodels": None,
    "vision": None,
    "audio": None,
}
VISION_IDS = {
    "vision/resize_nearest_up_and_down",
    "vision/resize_bilinear_up_and_down",
    "vision/crop_center_crop_and_pad",
    "vision/normalize_and_flips",
    "vision/to_grayscale_1ch_and_3ch",
    "vision/color_jitter_factors",
    "vision/box_iou_pairwise",
    "vision/nms_with_score_ties",
    "vision/small_convnet_forward_backward",
    "vision/resnet_basic_block_and_backbone",
    "vision/vision_transformer_vit_forward_backward",
    "vision/error_crop_out_of_bounds",
    "vision/avi_raw_rgb24_roundtrip",
    "vision/avi_multistream_pcm16_audio",
    "vision/error_avi_corrupt_riff",
}
AUDIO_IDS = {
    "audio/stft_center_true_and_false",
    "audio/spectrogram_power_and_magnitude",
    "audio/mel_filterbank_htk_and_slaney",
    "audio/mel_spectrogram_htk",
    "audio/amplitude_to_db_power_and_mag",
    "audio/mfcc_and_dct_ortho",
    "audio/resample_sinc_down_and_up",
    "audio/conformer_encoder_forward_backward",
    "audio/ctc_loss_unreduced_mean_sum_and_decode",
    "audio/rnnt_loss_and_model_forward",
    "audio/spec_augment_freq_and_time_masking",
    "audio/audio_classifier_mlp_forward_backward",
    "audio/cmvn_and_compute_deltas",
    "audio/error_ctc_target_exceeds_frames",
    "audio/mu_law_and_alaw_wav_roundtrip",
    "audio/ima_adpcm_and_ogg_flac_roundtrip",
    "audio/error_ogg_bad_crc32",
}
STATSMODELS_IDS = {
    "statsmodels/ols_intercept_true",
    "statsmodels/ols_intercept_false",
    "statsmodels/wls_intercept_true",
    "statsmodels/gls_ar1_sigma",
    "statsmodels/logit_overlap",
    "statsmodels/poisson_log_link",
    "statsmodels/glm_gaussian_identity",
    "statsmodels/glm_binomial_logit",
    "statsmodels/glm_binomial_probit",
    "statsmodels/probit_overlap",
    "statsmodels/glm_poisson_log",
    "statsmodels/glm_gamma_log",
    "statsmodels/glm_inverse_gaussian",
    "statsmodels/glm_negative_binomial_log",
    "statsmodels/glm_poisson_offset_exposure",
    "statsmodels/diagnostics_influence",
    "statsmodels/diagnostics_dw_jb_bp_vif",
    "statsmodels/diagnostics_hc0_to_hc3",
    "statsmodels/rlm_huber_mad",
    "statsmodels/autoreg_ar2_forecast",
    "statsmodels/exp_smoothing_ses_and_holt",
    "statsmodels/seasonal_decompose_add_mul",
    "statsmodels/tsa_acf_pacf_ljung_box",
    "statsmodels/tsa_adfuller_const",
    "statsmodels/kaplan_meier_right_censored",
    "statsmodels/coxph_breslow_right_censored",
    "statsmodels/sarimax_kalman_ar1_ma1_forecast",
    "statsmodels/var_fit_two_lags_forecast",
    "statsmodels/var_irf_fevd",
    "statsmodels/var_select_order_trend_c",
    "statsmodels/var_select_order_trend_n",
    "statsmodels/var_trend_ct_and_ctt",
    "statsmodels/gee_exchangeable_gaussian",
    "statsmodels/mixedlm_random_intercept_reml",
    "statsmodels/logit_quasi_separated_armijo_damped",
    "statsmodels/mixedlm_reml_nan_aic_bic",
    "statsmodels/sarimax_exog_bse_and_forecast",
    "statsmodels/error_ols_row_count_mismatch",
}
ML_WAVE2_IDS = {
    "ml/knn_classifier",
    "ml/knn_regressor",
    "ml/gaussian_nb",
    "ml/multinomial_nb",
    "ml/bernoulli_nb",
    "ml/pca_two_components",
    "ml/decision_tree_classifier",
    "ml/decision_tree_regressor",
    "ml/kfold_3_no_shuffle",
    "ml/prf_binary_and_multiclass",
    "ml/confusion_matrix_multiclass",
    "ml/roc_auc_with_ties",
    "ml/log_loss_and_mae",
    "ml/lasso_alpha0p1_intercept",
    "ml/elastic_net_alpha0p1_l1r0p5",
    "ml/svm_classifier_linear",
    "ml/svm_classifier_rbf",
    "ml/variance_threshold",
    "ml/select_k_best_chi2",
    "ml/select_k_best_f_classif",
    "ml/rfe_linear_regression",
    "ml/polynomial_features_deg2_and_inter",
    "ml/one_hot_encoder_unknown_and_drop",
    "ml/min_max_scaler",
    "ml/robust_scaler",
    "ml/simple_imputer_strategies",
    "ml/gaussian_process_rbf",
    "ml/isotonic_regression_pava",
    "ml/cross_val_and_grid_search_cv",
    "ml/dbscan_two_clusters_noise",
    "ml/dbscan_chain_border",
    "ml/ovr_logistic",
    "ml/ovr_svm_rbf",
    "ml/count_vectorizer_basic",
    "ml/count_vectorizer_bigrams_min_df",
    "ml/tfidf_vectorizer_basic",
    "ml/tfidf_transformer_counts",
    "ml/decision_tree_predict_proba",
    "ml/adaboost_samme_stumps",
    "ml/huber_regressor_mad",
    "ml/spectral_clustering_two_clusters",
    "ml/hist_gbdt_regressor_nan_routing",
    "ml/hist_gbdt_classifier_binary_nan",
    "ml/column_transformer_feature_pipeline",
    "ml/error_single_class_classifier",
    "ml/gradient_boosting_regressor",
    "ml/random_forest_classifier",
    "ml/random_forest_regressor",
    "ml/kmeans_centroids_and_inertia",
    "ml/gaussian_mixture_em_full_cov",
    "ml/sgd_classifier_log_loss",
    "ml/sgd_regressor_squared_error",
    "ml/svm_regressor_linear_epsilon",
    "ml/stratified_kfold_exact_splits",
    "ml/tsne_pca_init_cluster_separation",
    "ml/umap_sparse_graph_and_transform",
    "ml/logistic_multinomial_softmax_lbfgs",
    "ml/huber_regressor_sklearn_owen_scale",
    "ml/knn_distance_weighted_kdtree",
    "ml/error_knn_zero_neighbors",
    "ml/error_kmeans_clusters_exceed_rows",
    "ml/error_logistic_nonfinite_nan",
    "ml/error_pca_components_exceed_dims",
    "ml/truncated_svd_dense_and_csr",
    "ml/hnsw_ann_recall_and_distances",
    "ml/ridge_dual_high_dim_p_gt_n",
    "ml/svm_platt_proba_and_rbf_svr",
    "ml/rf_oob_and_permutation_importance",
}
FRAME_IDS = {
    "frame/csv_infer",
    "frame/csv_roundtrip",
    "frame/select_drop",
    "frame/slice_take_filter",
    "frame/sort_null_last",
    "frame/fill_drop_nulls",
    "frame/inner_join_i64",
    "frame/left_join_i64",
    "frame/groupby_agg",
    "frame/describe_corr",
    "frame/column_arithmetic_nulls",
    "frame/rolling_windows_nulls",
    "frame/expanding_ewm_windows",
    "frame/pivot_table_mean_sum",
    "frame/melt_wide_to_long",
    "frame/get_dummies_str_i64",
    "frame/strings_categorical_dates",
    "frame/tsv_and_sealed_codec",
    "frame/parquet_roundtrip_and_nulls",
    "frame/parquet_to_array_allow_missing_nan",
    "frame/error_parquet_corrupt_bytes",
    "frame/bsqlite_sql_queries",
}
TORCH_IDS = {
    "torch/add_broadcast",
    "torch/mul_same",
    "torch/matmul_2x3_3x2",
    "torch/relu",
    "torch/sigmoid",
    "torch/tanh",
    "torch/softmax_rows",
    "torch/mse",
    "torch/bce_with_logits",
    "torch/backward_chain",
    "torch/backward_matmul_relu",
    "torch/backward_softmax_mse",
    "torch/mlp_forward_backward",
    "torch/linear_forward",
    "torch/sgd_two_steps",
    "torch/adam_two_steps",
    "torch/exp_forward",
    "torch/log_forward",
    "torch/sqrt_forward",
    "torch/power_two",
    "torch/clamp_forward",
    "torch/div_forward",
    "torch/neg_forward",
    "torch/abs_forward",
    "torch/sum_all",
    "torch/mean_all",
    "torch/sum_axis0",
    "torch/mean_axis1",
    "torch/transpose_forward",
    "torch/reshape_forward",
    "torch/slice_rows_forward",
    "torch/slice_cols_forward",
    "torch/get_elem_forward",
    "torch/set_elem_forward",
    "torch/cross_entropy_logits",
    "torch/layer_norm",
    "torch/layer_norm_affine",
    "torch/batch_norm_train",
    "torch/batch_norm_infer",
    "torch/dropout_mask",
    "torch/scheduler_step_lr",
    "torch/scheduler_cosine_lr",
    "torch/rmsprop_two_steps",
    "torch/adagrad_two_steps",
    "torch/conv2d_stride_pad_backward",
    "torch/max_pool2d_backward",
    "torch/avg_pool2d_backward",
    "torch/adaptive_avg_pool2d_flatten_backward",
    "torch/embedding_repeated_backward",
    "torch/rnn_seq_backward",
    "torch/gru_seq_backward",
    "torch/lstm_seq_backward",
    "torch/sdpa_unmasked_backward",
    "torch/sdpa_causal_backward",
    "torch/sdpa_additive_mask_backward",
    "torch/multi_head_attention_backward",
    "torch/transformer_encoder_layer_backward",
    "torch/clip_grad_norm_l2",
    "torch/conv1d_forward",
    "torch/conv1d_backward",
    "torch/adamw_two_steps",
    "torch/conv_transpose1d_backward",
    "torch/conv_transpose2d_backward",
    "torch/conv3d_backward",
    "torch/batch_norm2d_train_eval_backward",
    "torch/error_matmul_inner_dim_mismatch",
    "torch/error_leaf_nonfinite_nan",
    "torch/gguf_quantized_q4_0_q4_1_q8_0",
    "torch/error_gguf_truncated_quant_block",
    "torch/tensor_backend_mlp_conv_grad_scaler",
    "torch/gguf_kquants",
    "torch/safetensors_roundtrip",
    "torch/rmsnorm_rope_swiglu_gqa",
    "torch/tokenizer_bpe_utf8_and_specials",
    "torch/tokenizer_unigram_viterbi_dp",
    "torch/tokenizer_hf_json_and_gguf_vocab",
    "torch/llm_rope_interleaved_vs_neox",
    "torch/llm_gqa_kv_cache_prefill_step_parity",
    "torch/llm_untied_head_and_rmsnorm",
    "torch/llm_gguf_q8_0_and_q4_0_model_parity",
    "torch/llm_lora_adapter_forward_backward_merge",
    "torch/llm_error_token_out_of_vocab",
    "torch/tokenizer_error_malformed_hf_json",
    "torch/llm_kquant_q4k_q6k_forward",
    "torch/llm_lora_bmlr_merge_parity",
    "torch/llm_stream_utf8_stop_chunks",
    "torch/flash_sdpa_causal_and_noncausal_lse",
}
NUMERIC_CORE_IDS = {
    "linalg/solve_3x3",
    "linalg/solve_matrix_3x2",
    "linalg/inv_3x3",
    "linalg/det_3x3",
    "linalg/cholesky_3x3",
    "linalg/svd_singular_values_3x2",
    "linalg/eigh_values_3x3",
    "linalg/norms_3x2",
    "sci/expit_basic",
    "sci/softplus_basic",
    "sci/logsumexp_basic",
    "sci/softmax_basic",
    "sci/log_softmax_basic",
    "sci/gammaln_basic",
    "sci/normal_pdf_basic",
    "sci/normal_cdf_basic",
    "sci/normal_ppf_basic",
    "sci/normal_logcdf_basic",
    "sci/quantile_linear",
    "sci/describe_basic",
    "sci/covariance_correlation",
    "sci/csr_from_coo_canonical",
    "sci/csr_matvec_matmat",
    "sci/csr_transpose_arith",
    "sci/csr_solve_cg",
    "sci/fft_pow2_8",
    "sci/fft_nonpow2_6",
    "sci/fft_complex_4",
    "sci/convolve_full",
    "sci/integrate_trapezoid_nonuniform",
    "sci/integrate_simpson_uniform",
    "sci/interp_linear_interior",
    "sci/polyfit_eval_deg2",
    "sci/least_squares_overdetermined",
    "sci/least_squares_underdetermined",
    "sci/minimize_scalar_golden_quartic",
    "sci/nelder_mead_quadratic_2d",
    "sci/incomplete_beta_gamma",
    "sci/student_t_chi2_f_dists",
    "array/ndarray_broadcast_3d",
    "array/ndarray_views_slice_permute_transpose",
    "array/ndarray_axis_reductions_3d",
    "array/ndarray_nonfinite_masks",
    "array/stable_sum",
    "array/ndarray_boolean_mask_and_where",
    "array/ndarray_integer_take_and_argsort",
    "linalg/lstsq_overdetermined_and_matrix",
    "linalg/lstsq_rank_deficient_pinv_rank",
    "linalg/lu_square_and_rectangular",
    "linalg/eig_real_nonsymmetric_4x4",
    "linalg/eig_complex_conjugate_4x4",
    "linalg/eigh_generalized_spd_4x4",
    "linalg/expm_small_and_scaled",
    "sci/interp1d_linear_boundaries",
    "sci/cubic_spline_natural_and_not_a_knot",
    "sci/signal_convolve_correlate_modes",
    "sci/signal_windows_hann_hamming_blackman",
    "sci/signal_lfilter_iir",
    "sci/signal_periodogram_and_welch",
    "sci/spatial_pdist_cdist_metrics",
    "sci/spatial_knn_euclidean_manhattan",
    "sci/dist_student_t_and_chisquare",
    "sci/dist_expon_gamma_beta",
    "sci/dist_poisson_and_binomial",
    "sci/hypothesis_ttest_1samp_and_ind",
    "sci/hypothesis_chi2_contingency",
    "sci/hypothesis_ks_1samp_and_mannwhitneyu",
    "sci/brentq_roots",
    "sci/quad_adaptive_simpson",
    "sci/solve_ivp_rk4_systems",
    "array/complex_ndarray_ops_and_matmul",
    "linalg/sqrtm_and_logm_4x4",
    "linalg/solve_sylvester_rect",
    "sci/ndimage_gaussian_uniform_2d",
    "sci/linprog_ub_eq_bounds",
    "sci/solve_ivp_bdf_stiff",
    "array/gemm_transpose_blis_65x73",
    "array/gemm_transpose_panel_97x259",
    "array/ieee754_nonfinite_exact_values",
    "array/error_matmul_shape_mismatch",
    "linalg/qr_svd_tall_65x18",
    "linalg/sqrtm_psd_rank_deficient_6x6",
    "linalg/svd_tiny_spectrum_unclamped_20x8",
    "linalg/error_singular_solve",
    "sci/special_nonfinite_poles_and_limits",
    "sci/error_normal_ppf_domain",
    "array/nonfinite_div_exp_masks_f32_f64",
    "array/error_ndarray_reshape_numel",
    "array/error_array_index_oob",
    "linalg/qr_square_and_tall_orthonormal",
    "linalg/schur_real_quasi_triangular_6x6",
    "linalg/hilbert_ill_conditioned_6x6",
    "linalg/vandermonde_ill_conditioned_lstsq",
    "linalg/error_cholesky_indefinite",
    "linalg/error_inv_nonsquare",
    "linalg/error_schur_nonsquare",
    "linalg/error_qr_wide_unsupported",
    "sci/minimize_lbfgsb_box_rosenbrock",
    "sci/kdtree_and_balltree_knn_radius",
    "sci/linprog_ipm_and_dual_simplex",
    "sci/bdf_variable_order_stiff_decay",
    "sci/linprog_infeasible_nan_objective",
    "sci/error_lbfgsb_inverted_bounds",
    "sci/error_kdtree_query_dim_mismatch",
    "sci/error_linprog_ipm_bad_bounds",
    "sci/error_bdf_invalid_rtol",
    "sci/ndimage_uniform_gaussian_3d",
    "sci/ndimage_morphology_3d",
    "sci/ndimage_edt_anisotropic_2d_3d",
    "sci/csr_scale_add_sub_transpose_large",
    "sci/polyfit_centered_ill_conditioned_deg8",
    "sci/solve_ivp_rk45_dopri5_eval",
    "sci/error_rk45_try_rhs_propagated",
    "linalg/logm_complex_schur_and_near_singular",
    "linalg/eigh_householder_vectors_10x10",
    "linalg/eig_dgebal_vectors_unbalanced_5x5",
    "array/npy_roundtrip",
    "sci/linprog_ipm_large",
    "sci/linprog_ipm_eq_bounds",
}
PIPELINE_OUTPUT_KEYS = {
    "pipeline/scaler_logistic": {
        "scaler_mean", "scaler_scale", "coef", "intercept",
        "decision_function", "predict_proba", "predict", "score",
    },
    "pipeline/scaler_ridge": {
        "scaler_mean", "scaler_scale", "coef", "intercept", "predict", "score",
    },
    "pipeline/scaler_transformer_only": {
        "scaler_mean", "scaler_scale", "transform_train", "transform_eval",
    },
}


def expected_ids() -> set[str]:
    ids: set[str] = set()
    for op in ("add", "sub", "mul", "div"):
        for dtype in ("f64", "f32"):
            for mode in ("same", "bcast_row", "bcast_col"):
                ids.add(f"array/{op}_{dtype}_{mode}")
        ids.add(f"array/{op}_mixed_f64_f32")
    for dtype in ("f64", "f32"):
        ids.add(f"array/matmul_{dtype}")
        ids.add(f"array/matvec_{dtype}")
        ids.add(f"array/transpose_{dtype}")
        for op in ("sum", "mean"):
            for suffix in ("all", "all_keepdims", "axis0", "axis1", "axis1_keepdims"):
                ids.add(f"array/{op}_{dtype}_{suffix}")
        for mean_flag, std_flag in (("true", "true"), ("false", "true"), ("true", "false")):
            ids.add(f"preprocessing/scaler_{dtype}_mean_{mean_flag}_std_{std_flag}")
    ids |= {
        "linear/linear_regression_intercept_true",
        "linear/linear_regression_intercept_false",
        "linear/ridge_alpha0p1_intercept_true",
        "linear/ridge_alpha0p1_intercept_false",
        "linear/ridge_alpha1_intercept_true",
        "linear/ridge_alpha1_intercept_false",
        "logistic/logistic_c1p0",
        "logistic/logistic_c10p0",
        "metrics/accuracy_score_basic",
        "metrics/mean_squared_error_basic",
        "metrics/r2_score_basic",
        "metrics/r2_score_constant_y_true",
        "metrics/r2_score_constant_y_true_perfect",
        "selection/train_test_split_shuffle_false_n8",
        "selection/train_test_split_shuffle_false_n10",
        "pipeline/scaler_logistic",
        "pipeline/scaler_ridge",
        "pipeline/scaler_transformer_only",
    }
    return ids | NUMERIC_CORE_IDS | TORCH_IDS | FRAME_IDS | ML_WAVE2_IDS | STATSMODELS_IDS | VISION_IDS | AUDIO_IDS


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int_strict(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _json_finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_finite(v) for k, v in value.items())
    if isinstance(value, list):
        return all(_json_finite(v) for v in value)
    return True


def validate_descriptor(
    desc: Any,
    where: str,
    allowed: set[str],
    errors: list[str],
    allow_nonfinite: bool = False,
) -> None:
    if not isinstance(desc, dict):
        errors.append(f"{where}: expected array descriptor object, got {type(desc).__name__}")
        return
    if set(desc.keys()) != {"dtype", "shape", "data"}:
        errors.append(f"{where}: descriptor keys must be exactly dtype, shape, data; got {sorted(desc.keys())}")
        return
    dtype = desc["dtype"]
    shape = desc["shape"]
    data = desc["data"]
    if dtype not in allowed:
        errors.append(f"{where}: dtype {dtype!r} not in {sorted(allowed)}")
        return
    if not isinstance(shape, list) or not shape or not all(_is_int_strict(n) and n >= 0 for n in shape):
        errors.append(f"{where}: shape must be a non-empty list of non-negative ints, got {shape!r}")
        return
    if not isinstance(data, list):
        errors.append(f"{where}: data must be nested lists")
        return
    try:
        inferred = judge._infer_shape(data)
    except ValueError:
        errors.append(f"{where}: data is ragged")
        return
    if list(inferred) != shape:
        errors.append(f"{where}: data shape {list(inferred)} != declared shape {shape}")
        return
    for idx, value in judge._flatten(data):
        loc = f"{where}.data{list(idx)}"
        if dtype in ("f64", "f32"):
            if allow_nonfinite and isinstance(value, str) and value in NONFINITE_TOKENS:
                continue
            if not _is_number(value) or not math.isfinite(value):
                errors.append(f"{loc}: expected finite {dtype} number, got {value!r}")
                return
        elif dtype == "i64":
            if not _is_int_strict(value):
                errors.append(f"{loc}: expected int, got {value!r}")
                return
        elif dtype == "bool":
            if not isinstance(value, bool):
                errors.append(f"{loc}: expected bool, got {value!r}")
                return
        elif dtype == "str":
            if not isinstance(value, str):
                errors.append(f"{loc}: expected str, got {value!r}")
                return


def validate_input_value(
    value: Any,
    where: str,
    errors: list[str],
    allow_nonfinite: bool = False,
) -> None:
    if isinstance(value, dict):
        validate_descriptor(value, where, IN_DTYPES, errors, allow_nonfinite=allow_nonfinite)
        return
    if isinstance(value, bool) or isinstance(value, str):
        return
    if _is_number(value):
        if not math.isfinite(value):
            errors.append(f"{where}: non-finite scalar input {value!r}")
        return
    if value is None:
        return
    errors.append(f"{where}: unsupported input value type {type(value).__name__}")


def validate_fixture(
    fixture: Any,
    rel_path: str,
    versions: dict[str, Any],
    errors: list[str],
    check_installed: bool = True,
) -> None:
    prefix = f"{rel_path}:"
    if not isinstance(fixture, dict):
        errors.append(f"{prefix} root is not an object")
        return
    missing = REQUIRED_KEYS - set(fixture.keys())
    if missing:
        errors.append(f"{prefix} missing required keys {sorted(missing)}")
        return
    extra = set(fixture.keys()) - ALLOWED_KEYS
    if extra:
        errors.append(f"{prefix} unknown top-level keys {sorted(extra)}")
    if fixture["schema"] not in SUPPORTED_SCHEMAS:
        errors.append(f"{prefix} schema is {fixture['schema']!r}, expected one of {sorted(SUPPORTED_SCHEMAS)}")
    is_v2 = fixture["schema"] == SCHEMA_V2
    fid = fixture["id"]
    module = fixture["module"]
    if not isinstance(fid, str) or fid.count("/") != 1:
        errors.append(f"{prefix} id must be '<module>/<case>', got {fid!r}")
        return
    id_module, id_case = fid.split("/", 1)
    if module != id_module:
        errors.append(f"{prefix} module {module!r} does not match id module {id_module!r}")
    if rel_path != f"{id_module}/{id_case}.json":
        errors.append(f"{prefix} path does not match id (expected {id_module}/{id_case}.json)")
    if not fixture["operation"] or not isinstance(fixture["operation"], str):
        errors.append(f"{prefix} operation must be a non-empty string")

    upstream = fixture["upstream"]
    if not isinstance(upstream, dict) or set(upstream.keys()) != {"package", "version", "function"}:
        errors.append(f"{prefix} upstream must have exactly package, version, function")
    else:
        pkg, ver, func = upstream["package"], upstream["version"], upstream["function"]
        if not all(isinstance(v, str) and v for v in (pkg, ver, func)):
            errors.append(f"{prefix} upstream package/version/function must be non-empty strings")
        if pkg == "python":
            # Standard library oracles follow the recorded interpreter's major.minor.
            recorded = ".".join(map(str, versions["python"]["version_info"][:2]))
            if ver != recorded:
                errors.append(f"{prefix} upstream python version {ver!r} != recorded {recorded!r}")
        elif pkg in EXTERNAL_VERSIONS:
            if ver != EXTERNAL_VERSIONS[pkg]:
                errors.append(f"{prefix} upstream {pkg} version {ver!r} != recorded external {EXTERNAL_VERSIONS[pkg]!r}")
        else:
            recorded = versions.get("packages", {}).get(pkg)
            if recorded is None:
                errors.append(f"{prefix} upstream package {pkg!r} not recorded in versions-stage1.json")
            elif ver != recorded:
                errors.append(f"{prefix} upstream {pkg} version {ver!r} != recorded {recorded!r}")
            if check_installed:
                try:
                    installed = importlib.metadata.version(pkg)
                except importlib.metadata.PackageNotFoundError:
                    errors.append(f"{prefix} upstream package {pkg!r} is not installed in this venv")
                else:
                    if ver != installed:
                        errors.append(f"{prefix} upstream {pkg} version {ver!r} != installed {installed!r}")

    inputs = fixture["inputs"]
    if not isinstance(inputs, dict) or not inputs:
        errors.append(f"{prefix} inputs must be a non-empty object")
    else:
        for name, value in inputs.items():
            validate_input_value(value, f"{prefix} inputs.{name}", errors, allow_nonfinite=is_v2)

    options = fixture["options"]
    if not isinstance(options, dict):
        errors.append(f"{prefix} options must be an object")
    elif not _json_finite(options):
        errors.append(f"{prefix} options contains non-finite JSON numbers")

    tolerance = fixture["tolerance"]
    if (
        not isinstance(tolerance, dict)
        or set(tolerance.keys()) != {"rtol", "atol"}
        or not all(_is_number(tolerance[k]) and math.isfinite(tolerance[k]) and tolerance[k] >= 0 for k in ("rtol", "atol"))
    ):
        errors.append(f"{prefix} tolerance must be {{rtol, atol}} with finite non-negative numbers")

    comparators = fixture["comparators"]
    expected = fixture["expected"]
    if not isinstance(comparators, dict):
        errors.append(f"{prefix} comparators must be an object")
    if not isinstance(expected, dict) or expected.get("status") not in ("ok", "error"):
        errors.append(f"{prefix} expected.status must be 'ok' or 'error'")
        return

    if expected["status"] == "ok":
        outputs = expected.get("outputs")
        if not isinstance(outputs, dict) or not outputs:
            errors.append(f"{prefix} expected.outputs must be a non-empty object")
            return
        if isinstance(comparators, dict) and set(comparators.keys()) != set(outputs.keys()):
            errors.append(
                f"{prefix} comparator keys {sorted(comparators.keys())} != output keys {sorted(outputs.keys())}"
            )
        for name, value in outputs.items():
            where = f"{prefix} expected.outputs.{name}"
            comp = comparators.get(name) if isinstance(comparators, dict) else None
            if not isinstance(comp, dict):
                errors.append(f"{where}: missing comparator object")
                continue
            kind = comp.get("kind")
            if kind not in VALID_COMPARATORS:
                errors.append(f"{where}: bad comparator kind {kind!r}")
                continue
            is_desc = isinstance(value, dict)
            if is_desc:
                validate_descriptor(value, where, OUT_DTYPES, errors, allow_nonfinite=is_v2)
            if kind == "close":
                if set(comp.keys()) != {"kind", "rtol", "atol"}:
                    errors.append(f"{where}: close comparator needs exactly kind, rtol, atol")
                elif not all(_is_number(comp[k]) and math.isfinite(comp[k]) and comp[k] >= 0 for k in ("rtol", "atol")):
                    errors.append(f"{where}: close rtol/atol must be finite non-negative numbers")
                if is_desc:
                    if value.get("dtype") not in ("f64", "f32"):
                        errors.append(f"{where}: close comparator requires f64/f32 array, got {value.get('dtype')!r}")
                elif not (
                    (isinstance(value, float) and math.isfinite(value))
                    or (is_v2 and isinstance(value, str) and value in NONFINITE_TOKENS)
                ):
                    errors.append(
                        f"{where}: close comparator requires finite float scalar (or v2 NaN/+Inf/-Inf token) or f64/f32 descriptor, got {value!r}"
                    )
            elif kind == "exact":
                if set(comp.keys()) != {"kind"}:
                    errors.append(f"{where}: exact comparator takes no tolerance keys")
                if is_desc:
                    if value.get("dtype") not in ("bool", "str", "i64"):
                        errors.append(f"{where}: exact comparator does not accept {value.get('dtype')!r} arrays")
                elif isinstance(value, float) or not isinstance(value, (bool, str, int)):
                    errors.append(f"{where}: exact comparator requires bool/str/int scalar or bool/str/i64 descriptor")
            elif kind == "int_exact":
                if set(comp.keys()) != {"kind"}:
                    errors.append(f"{where}: int_exact comparator takes no tolerance keys")
                if is_desc:
                    if value.get("dtype") != "i64":
                        errors.append(f"{where}: int_exact comparator requires i64 array, got {value.get('dtype')!r}")
                elif not _is_int_strict(value):
                    errors.append(f"{where}: int_exact comparator requires int scalar or i64 descriptor")
        out_keys = set(outputs.keys())
        expected_keys = OUTPUT_KEYS.get(module)
        if module == "array" and (
            is_v2 or fid.startswith("array/ndarray_") or fid.startswith("array/complex_ndarray_")
        ):
            expected_keys = None
        if module == "pipeline":
            expected_keys = PIPELINE_OUTPUT_KEYS.get(fid)
        if expected_keys is not None and out_keys != expected_keys:
            errors.append(f"{prefix} output keys {sorted(out_keys)} != expected {sorted(expected_keys)}")
    else:
        if isinstance(comparators, dict) and comparators:
            errors.append(f"{prefix} error fixture should not declare output comparators")
        if is_v2 and "error_category" not in expected:
            errors.append(f"{prefix} v2 error fixture must declare expected.error_category")
        err_cat = expected.get("error_category", expected.get("error"))
        if isinstance(err_cat, str):
            if err_cat not in VALID_ERROR_CATEGORIES:
                errors.append(
                    f"{prefix} expected error_category {err_cat!r} not in {sorted(VALID_ERROR_CATEGORIES)}"
                )
        elif isinstance(err_cat, list) and err_cat:
            bad_cats = [c for c in err_cat if c not in VALID_ERROR_CATEGORIES]
            if bad_cats:
                errors.append(f"{prefix} invalid error_category items {bad_cats!r}")
        else:
            errors.append(f"{prefix} error fixture missing valid error_category/error")

    provenance = fixture["provenance"]
    if not isinstance(provenance, dict):
        errors.append(f"{prefix} provenance must be an object")
    else:
        gen = provenance.get("generator")
        recipe = provenance.get("recipe")
        if not isinstance(gen, str) or not (REPO_ROOT / gen).is_file():
            errors.append(f"{prefix} provenance.generator {gen!r} does not exist")
        if not isinstance(recipe, str) or not recipe.strip():
            errors.append(f"{prefix} provenance.recipe must be non-empty")
        if not isinstance(provenance.get("notes"), str):
            errors.append(f"{prefix} provenance.notes must be a string")
        if not isinstance(provenance.get("generated_on"), str):
            errors.append(f"{prefix} provenance.generated_on must be a string")

    metadata = fixture.get("metadata", {})
    if not isinstance(metadata, dict):
        errors.append(f"{prefix} metadata must be an object when present")
        metadata = {}
    if not _json_finite(metadata):
        errors.append(f"{prefix} metadata contains non-finite numbers")

    if module == "preprocessing":
        if metadata.get("zero_variance_columns") != [1]:
            errors.append(f"{prefix} preprocessing fixture must record zero_variance_columns=[1]")
    elif module == "logistic":
        opts = fixture.get("options", {}) if isinstance(fixture.get("options"), dict) else {}
        if opts.get("fit_intercept") is not True or opts.get("solver") != "lbfgs":
            errors.append(f"{prefix} logistic options must use fit_intercept=true and solver=lbfgs")
        if opts.get("tol") != 1e-10 or opts.get("max_iter") != 1000:
            errors.append(f"{prefix} logistic options must use tol=1e-10 and max_iter=1000")
        c_val, alpha_val = opts.get("C"), opts.get("alpha")
        if not (_is_number(c_val) and _is_number(alpha_val) and c_val > 0 and alpha_val > 0):
            errors.append(f"{prefix} logistic options must record positive C and alpha (alpha=1/C in sklearn 1.10)")
        elif abs(c_val * alpha_val - 1.0) > 1e-12:
            errors.append(f"{prefix} logistic options alpha={alpha_val} is not 1/C for C={c_val}")
        if c_val not in (1.0, 10.0):
            errors.append(f"{prefix} logistic options C must be 1.0 or 10.0, got {c_val!r}")
        oc = metadata.get("objective_check")
        if not isinstance(oc, dict):
            errors.append(f"{prefix} logistic fixture missing metadata.objective_check")
        else:
            if oc.get("matches_task_objective") is not True:
                errors.append(f"{prefix} objective_check.matches_task_objective is not true")
            for key in ("max_abs_diff_coef", "max_abs_diff_intercept"):
                val = oc.get(key)
                if not _is_number(val) or not math.isfinite(val) or val < 0 or val >= 1e-5:
                    errors.append(f"{prefix} objective_check.{key}={val!r} must be finite and < 1e-5")
            if "(1 / (2C))" not in str(oc.get("objective", "")):
                errors.append(f"{prefix} objective_check.objective does not state the (1/(2C)) objective")
    elif module == "pipeline":
        sr = metadata.get("save_reload")
        if not isinstance(sr, dict) or sr.get("required") is not True or sr.get("expectation") != "bit_identical":
            errors.append(f"{prefix} pipeline fixture must record metadata.save_reload required+bit_identical")
        if isinstance(fixture.get("options"), dict) and fixture["options"].get("save_reload_check") is not True:
            errors.append(f"{prefix} pipeline options.save_reload_check must be true")
        if fid == "pipeline/scaler_logistic":
            oc = metadata.get("objective_check")
            if not isinstance(oc, dict) or oc.get("matches_task_objective") is not True:
                errors.append(f"{prefix} pipeline logistic fixture missing passing objective_check")


# ---------------------------------------------------------------------------
# Judge self-tests
# ---------------------------------------------------------------------------

def _wrap_expected(value: Any) -> Any:
    if isinstance(value, dict) and set(value.keys()) == {"dtype", "shape", "data"}:
        return value["data"]
    return value


def synthetic_actual(fixtures: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """A clean actual output document derived from the fixtures' expected values."""
    cases = []
    for fid, fixture in sorted(fixtures.items()):
        expected = fixture["expected"]
        if expected["status"] == "error":
            err = expected.get("error_category", expected.get("error"))
            if isinstance(err, list):
                err = err[0]
            elif err == "*":
                err = "InvalidConfig"
            cases.append({"id": fid, "status": "error", "error_category": err, "error": err})
        else:
            outputs = {name: copy.deepcopy(_wrap_expected(val)) for name, val in expected["outputs"].items()}
            cases.append({"id": fid, "status": "ok", "outputs": outputs})
    return {"schema": SCHEMA_V2, "cases": cases}


def _case_outputs(doc: dict[str, Any], fid: str) -> tuple[dict[str, Any], dict[str, Any]]:
    for case in doc["cases"]:
        if case["id"] == fid:
            return case, case["outputs"]
    raise KeyError(fid)


def judge_selftests(fixtures: dict[str, dict[str, Any]]) -> list[str]:
    failures: list[str] = []

    def check(condition: bool, label: str) -> None:
        if not condition:
            failures.append(label)

    def run(doc: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        actual = {c["id"]: c for c in doc["cases"]}
        return judge.evaluate(fixtures, actual)

    clean = synthetic_actual(fixtures)
    results, summary = run(clean)
    check(summary["total"] == len(fixtures), f"clean: total {summary['total']} != {len(fixtures)}")
    check(summary["passed"] == len(fixtures), f"clean: passed {summary['passed']} != {len(fixtures)}")
    check(summary["failed"] == 0 and summary["missing"] == 0, f"clean: failures {summary}")

    # 1. close scalar/array inside tolerance passes, outside fails
    fid = "array/add_f64_same"
    doc = copy.deepcopy(clean)
    _, out = _case_outputs(doc, fid)
    base = out["out"][0][0]
    out["out"][0][0] = base + 1e-14
    _, s = run(doc)
    check(s["failed"] == 0, "tolerance: +1e-14 on f64 add should pass")
    out["out"][0][0] = base + 1e-6
    res, s = run(doc)
    check(s["failed"] == 1, "tolerance: +1e-6 on f64 add should fail")
    check(any("outside tolerance" in m for m in next(r for r in res if r["id"] == fid)["messages"]), "tolerance: failure message")

    # 2. f32 tolerances are wider: perturb one f32 matmul value by 1e-6 (passes), 1e-2 (fails)
    for delta, expect_pass in ((1e-6, True), (1e-2, False)):
        doc = copy.deepcopy(clean)
        fid32 = "array/matmul_f32"
        _, out = _case_outputs(doc, fid32)
        out["out"][0][0] += delta
        _, s = run(doc)
        check((s["failed"] == 0) == expect_pass, f"f32 tolerance delta={delta} expect_pass={expect_pass}")

    # 3. int_exact label mismatch fails; integral float accepted
    doc = copy.deepcopy(clean)
    fid_log = "logistic/logistic_c1p0"
    _, out = _case_outputs(doc, fid_log)
    out["predict"][0] = 1 - out["predict"][0]
    _, s = run(doc)
    check(s["failed"] == 1, "int_exact: wrong label should fail")
    doc = copy.deepcopy(clean)
    _, out = _case_outputs(doc, fid_log)
    out["predict"] = [float(v) for v in out["predict"]]
    _, s = run(doc)
    check(s["failed"] == 0, "int_exact: integral floats should be accepted")
    out["predict"][0] = 0.5
    _, s = run(doc)
    check(s["failed"] == 1, "int_exact: non-integral float should fail")

    # 4. missing case fails and is counted as missing
    doc = copy.deepcopy(clean)
    doc["cases"] = [c for c in doc["cases"] if c["id"] != "linear/ridge_alpha1_intercept_true"]
    res, s = run(doc)
    check(s["failed"] == 1 and s["missing"] == 1, "missing case should fail and count as missing")
    check(any(r["id"] == "linear/ridge_alpha1_intercept_true" and r["missing"] for r in res), "missing marker")

    # 5. wrong status fails
    doc = copy.deepcopy(clean)
    case, _ = _case_outputs(doc, "metrics/r2_score_basic")
    case["status"] = "error"
    case["error"] = "SyntheticError"
    case.pop("outputs")
    _, s = run(doc)
    check(s["failed"] == 1, "status: expected ok but got error should fail")

    # 6. wrong shape fails
    doc = copy.deepcopy(clean)
    _, out = _case_outputs(doc, "linear/ridge_alpha1_intercept_true")
    out["coef"] = out["coef"][:2]
    res, s = run(doc)
    check(s["failed"] == 1, "shape: truncated coef should fail")
    check(any("shape mismatch" in m for m in next(r for r in res if r["id"] == "linear/ridge_alpha1_intercept_true")["messages"]), "shape message")

    # 7. flat list accepted with warning (reshaped to expected shape)
    doc = copy.deepcopy(clean)
    fid_add = "array/add_f64_same"
    _, out = _case_outputs(doc, fid_add)
    flat = [v for row in out["out"] for v in row]
    out["out"] = flat
    res, s = run(doc)
    check(s["failed"] == 0, "flat-list leniency should pass")
    r = next(r for r in res if r["id"] == fid_add)
    check(any("flat list" in w for w in r["warnings"]), "flat-list leniency should warn")

    # 8. descriptor form: correct passes, wrong dtype fails
    doc = copy.deepcopy(clean)
    _, out = _case_outputs(doc, fid_add)
    out["out"] = {"dtype": "f64", "shape": [2, 3], "data": out["out"]}
    _, s = run(doc)
    check(s["failed"] == 0, "descriptor form with correct dtype/shape should pass")
    out["out"]["dtype"] = "f32"
    res, s = run(doc)
    check(s["failed"] == 1 and any("dtype mismatch" in m for m in next(r for r in res if r["id"] == fid_add)["messages"]), "descriptor wrong dtype should fail")

    # 9. extra actual case and extra output key are tolerated with warnings
    doc = copy.deepcopy(clean)
    doc["cases"].append({"id": "synthetic/not_a_fixture", "status": "ok", "outputs": {}})
    _, out = _case_outputs(doc, fid_log)
    out["unexpected_extra"] = 123
    res, s = run(doc)
    check(s["failed"] == 0, "extra actual case/output should not fail")
    check(s["unknown_actual_cases"] == ["synthetic/not_a_fixture"], "unknown actual case listed")
    check(any("extra actual outputs ignored" in w for w in next(r for r in res if r["id"] == fid_log)["warnings"]), "extra output warning")

    # 10. error-status fixture handling via evaluate_case (both v1 error and v2 error_category)
    err_fixture_v1 = {
        "id": "synthetic/error_case_v1",
        "expected": {"status": "error", "error": "VariantName"},
        "comparators": {},
        "tolerance": {"rtol": 0.0, "atol": 0.0},
    }
    check(judge.evaluate_case(err_fixture_v1, {"id": "synthetic/error_case_v1", "status": "error", "error": "VariantName"})["passed"], "error v1: matching error passes")
    check(not judge.evaluate_case(err_fixture_v1, {"id": "synthetic/error_case_v1", "status": "error", "error": "Other"})["passed"], "error v1: wrong error fails")

    err_fixture_v2 = {
        "id": "synthetic/error_case_v2",
        "expected": {"status": "error", "error_category": "Singular"},
        "comparators": {},
        "tolerance": {"rtol": 0.0, "atol": 0.0},
    }
    check(judge.evaluate_case(err_fixture_v2, {"id": "synthetic/error_case_v2", "status": "error", "error_category": "Singular"})["passed"], "error v2: matching error_category passes")
    check(not judge.evaluate_case(err_fixture_v2, {"id": "synthetic/error_case_v2", "status": "error", "error_category": "ShapeMismatch"})["passed"], "error v2: wrong error_category fails")
    check(not judge.evaluate_case(err_fixture_v2, {"id": "synthetic/error_case_v2", "status": "ok", "outputs": {}})["passed"], "error v2: ok status fails")

    # 11. v2 NaN / +Inf / -Inf exact-position mask validation via evaluate_case
    nf_fixture = {
        "id": "synthetic/nonfinite_mask_case",
        "expected": {
            "status": "ok",
            "outputs": {
                "vec": {"dtype": "f64", "shape": [4], "data": ["NaN", "+Inf", "-Inf", 1.5]},
            },
        },
        "comparators": {"vec": {"kind": "close", "rtol": 1e-12, "atol": 1e-12}},
        "tolerance": {"rtol": 1e-12, "atol": 1e-12},
    }
    check(judge.evaluate_case(nf_fixture, {"id": "synthetic/nonfinite_mask_case", "status": "ok", "outputs": {"vec": ["NaN", "+Inf", "-Inf", 1.5]}})["passed"], "nonfinite: exact mask match passes")
    check(not judge.evaluate_case(nf_fixture, {"id": "synthetic/nonfinite_mask_case", "status": "ok", "outputs": {"vec": [0.0, "+Inf", "-Inf", 1.5]}})["passed"], "nonfinite: NaN replaced by finite fails")
    check(not judge.evaluate_case(nf_fixture, {"id": "synthetic/nonfinite_mask_case", "status": "ok", "outputs": {"vec": ["NaN", "-Inf", "-Inf", 1.5]}})["passed"], "nonfinite: +Inf vs -Inf sign flip fails")
    check(not judge.evaluate_case(nf_fixture, {"id": "synthetic/nonfinite_mask_case", "status": "ok", "outputs": {"vec": ["+Inf", "+Inf", "-Inf", 1.5]}})["passed"], "nonfinite: NaN vs +Inf fails")
    check(not judge.evaluate_case(nf_fixture, {"id": "synthetic/nonfinite_mask_case", "status": "ok", "outputs": {"vec": ["NaN", "+Inf", "-Inf", "NaN"]}})["passed"], "nonfinite: unexpected NaN at finite index fails")

    # 12. exact comparator behavior via evaluate_case
    exact_fixture = {
        "id": "synthetic/exact_case",
        "expected": {"status": "ok", "outputs": {"flag": True, "name": "abc", "n": 3}},
        "comparators": {"flag": {"kind": "exact"}, "name": {"kind": "exact"}, "n": {"kind": "exact"}},
        "tolerance": {"rtol": 0.0, "atol": 0.0},
    }
    check(judge.evaluate_case(exact_fixture, {"id": "synthetic/exact_case", "status": "ok", "outputs": {"flag": True, "name": "abc", "n": 3}})["passed"], "exact fixture: matching passes")
    check(not judge.evaluate_case(exact_fixture, {"id": "synthetic/exact_case", "status": "ok", "outputs": {"flag": 1, "name": "abc", "n": 3}})["passed"], "exact fixture: bool vs int fails")
    check(not judge.evaluate_case(exact_fixture, {"id": "synthetic/exact_case", "status": "ok", "outputs": {"flag": True, "name": "abc", "n": 3.0}})["passed"], "exact fixture: int vs float fails")

    return failures


def judge_cli_selftest(fixtures_dir: Path, fixtures: dict[str, dict[str, Any]]) -> tuple[bool, str]:
    judge_py = REFERENCE_DIR / "judge.py"
    clean = synthetic_actual(fixtures)
    with tempfile.TemporaryDirectory(prefix="bml-judge-selftest-") as tmp:
        tmp_path = Path(tmp)
        clean_path = tmp_path / "actual_clean.json"
        clean_path.write_text(json.dumps(clean), encoding="utf-8")
        ok_run = subprocess.run(
            [sys.executable, str(judge_py), "--fixtures", str(fixtures_dir), "--actual", str(clean_path), "--quiet"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if ok_run.returncode != 0:
            return False, f"clean CLI exit {ok_run.returncode}: {ok_run.stdout}\n{ok_run.stderr}"
        if f"failed=0 missing=0" not in ok_run.stdout or f"total={len(fixtures)}" not in ok_run.stdout:
            return False, f"clean CLI summary unexpected: {ok_run.stdout!r}"

        bad = copy.deepcopy(clean)
        _, out = _case_outputs(bad, "array/div_f64_same")
        out["out"][1][2] += 0.5
        # Also drop one case so both failure paths show up.
        bad["cases"] = [c for c in bad["cases"] if c["id"] != "metrics/accuracy_score_basic"]
        bad_path = tmp_path / "actual_bad.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        bad_run = subprocess.run(
            [sys.executable, str(judge_py), "--fixtures", str(fixtures_dir), "--actual", str(bad_path), "--quiet"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if bad_run.returncode != 1:
            return False, f"tampered CLI exit {bad_run.returncode}, expected 1: {bad_run.stdout}\n{bad_run.stderr}"
        if "FAIL array/div_f64_same" not in bad_run.stdout or "FAIL metrics/accuracy_score_basic" not in bad_run.stdout:
            return False, f"tampered CLI output missing expected FAIL lines: {bad_run.stdout!r}"
        if "failed=2 missing=1" not in bad_run.stdout:
            return False, f"tampered CLI summary unexpected: {bad_run.stdout!r}"

        # Schema error should exit 2.
        schema_bad = tmp_path / "actual_schema_bad.json"
        schema_bad.write_text(json.dumps({"schema": "wrong", "cases": []}), encoding="utf-8")
        schema_run = subprocess.run(
            [sys.executable, str(judge_py), "--fixtures", str(fixtures_dir), "--actual", str(schema_bad)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if schema_run.returncode != 2:
            return False, f"bad-schema CLI exit {schema_run.returncode}, expected 2"

        # Mutant --plant-bug self-tests: every mutant kind must fail with exit code 1.
        for plant_kind in judge.PLANT_BUG_KINDS:
            plant_run = subprocess.run(
                [
                    sys.executable,
                    str(judge_py),
                    "--fixtures",
                    str(fixtures_dir),
                    "--actual",
                    str(clean_path),
                    "--plant-bug",
                    plant_kind,
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if plant_run.returncode != 1:
                return (
                    False,
                    f"--plant-bug {plant_kind} CLI exit {plant_run.returncode}, expected 1: {plant_run.stdout}\n{plant_run.stderr}",
                )
            if "FAIL " not in plant_run.stdout:
                return False, f"--plant-bug {plant_kind} missing FAIL output: {plant_run.stdout!r}"

    return True, f"clean exit 0, tampered exit 1, bad schema exit 2, {len(judge.PLANT_BUG_KINDS)} --plant-bug mutants caught (exit 1)"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_checks(
    fixtures_dir: Path,
    skip_judge_selftest: bool = False,
    skip_venv_versions: bool = False,
) -> int:
    errors: list[str] = []
    fixtures_dir = Path(fixtures_dir)

    versions_path = REFERENCE_DIR / "versions-stage1.json"
    if not versions_path.is_file():
        print(f"FAIL versions-stage1.json not found at {versions_path}")
        return 1
    versions = json.loads(versions_path.read_text(encoding="utf-8"))
    recorded_pkgs = versions.get("packages", {})
    for required in ("numpy", "scipy", "scikit-learn"):
        if required not in recorded_pkgs:
            errors.append(f"versions-stage1.json missing package {required!r}")
        elif not skip_venv_versions:
            try:
                installed = importlib.metadata.version(required)
            except importlib.metadata.PackageNotFoundError:
                errors.append(f"package {required!r} not installed in venv")
            else:
                if installed != recorded_pkgs[required]:
                    errors.append(
                        f"installed {required}=={installed} != versions-stage1.json {recorded_pkgs[required]}"
                    )
    for pkg, ver in recorded_pkgs.items():
        if skip_venv_versions:
            break
        try:
            installed = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"recorded package {pkg!r} is not installed")
            continue
        if installed != ver:
            errors.append(f"installed {pkg}=={installed} != versions-stage1.json {ver}")

    fixtures: dict[str, dict[str, Any]] = {}
    files = sorted(fixtures_dir.rglob("*.json")) if fixtures_dir.is_dir() else []
    if not files:
        errors.append(f"no fixture files under {fixtures_dir}")
    for path in files:
        rel = path.relative_to(fixtures_dir).as_posix()
        try:
            fixture = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{rel}: cannot parse JSON: {exc}")
            continue
        validate_fixture(fixture, rel, versions, errors, check_installed=not skip_venv_versions)
        if isinstance(fixture, dict) and isinstance(fixture.get("id"), str):
            fid = fixture["id"]
            if fid in fixtures:
                errors.append(f"{rel}: duplicate fixture id {fid!r}")
            fixtures[fid] = fixture
        # JSON with NaN/Infinity is accepted by json.loads; reject it outright.
        if not _json_finite(fixture):
            errors.append(f"{rel}: contains non-finite JSON numbers")

    expected = expected_ids()
    actual_ids = set(fixtures)
    missing_ids = sorted(expected - actual_ids)
    extra_ids = sorted(actual_ids - expected)
    if missing_ids:
        errors.append(f"manifest: missing {len(missing_ids)} expected fixture(s): {missing_ids}")
    if extra_ids:
        errors.append(f"manifest: {len(extra_ids)} unexpected fixture(s): {extra_ids}")

    selftest_failures: list[str] = []
    cli_ok = False
    cli_detail = "skipped"
    if not skip_judge_selftest and not missing_ids and not errors:
        selftest_failures = judge_selftests(fixtures)
        cli_ok, cli_detail = judge_cli_selftest(fixtures_dir, fixtures)

    print(f"[check] fixture files: {len(files)}")
    print(f"[check] unique ids: {len(fixtures)}")
    print(f"[check] Stage 1 manifest: expected={len(expected)} missing={len(missing_ids)} extra={len(extra_ids)}")
    print(f"[check] recorded packages: " + ", ".join(f"{k}=={v}" for k, v in sorted(recorded_pkgs.items())))
    if skip_venv_versions:
        print("[check] installed venv version checks: skipped (--skip-venv-versions)")

    if errors:
        print(f"[check] validation errors: {len(errors)}")
        for err in errors[:50]:
            print(f"  ERROR {err}")
        if len(errors) > 50:
            print(f"  ... {len(errors) - 50} more")
        print("FAIL")
        return 1

    print("[check] schema, descriptors, finiteness, comparators: OK")
    if skip_judge_selftest:
        print("[check] judge self-tests: skipped")
    else:
        if selftest_failures:
            print(f"[check] judge in-process self-tests: FAILED ({len(selftest_failures)})")
            for f in selftest_failures:
                print(f"  FAIL {f}")
        else:
            print("[check] judge in-process self-tests: OK (tolerance, int_exact, missing, status, shape, dtype, flat-list, extras, error fixtures)")
        print(f"[check] judge CLI self-test: {'OK' if cli_ok else 'FAILED'} ({cli_detail})")
        if selftest_failures or not cli_ok:
            print("FAIL")
            return 1

    print(f"OK: {len(fixtures)} fixtures valid")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate reference fixtures and self-test judge.py")
    parser.add_argument("--fixtures", type=Path, default=REFERENCE_DIR / "fixtures")
    parser.add_argument("--skip-judge-selftest", action="store_true")
    parser.add_argument(
        "--skip-venv-versions",
        action="store_true",
        help="skip comparing installed package versions against versions-stage1.json (CI without the oracle venv)",
    )
    parser.add_argument(
        "--plant-bug",
        choices=judge.PLANT_BUG_KINDS,
        help="run a planted-bug mutant against synthetic actuals and exit non-zero (1) when caught",
    )
    args = parser.parse_args(argv)
    if args.plant_bug is not None:
        fixtures = judge.load_fixtures(args.fixtures)
        clean = synthetic_actual(fixtures)
        with tempfile.TemporaryDirectory(prefix="bml-check-plant-bug-") as tmp:
            clean_path = Path(tmp) / "synthetic_clean.json"
            clean_path.write_text(json.dumps(clean), encoding="utf-8")
            return judge.main(
                ["--fixtures", str(args.fixtures), "--actual", str(clean_path), "--plant-bug", args.plant_bug, "--quiet"]
            )
    return run_checks(
        args.fixtures,
        skip_judge_selftest=args.skip_judge_selftest,
        skip_venv_versions=args.skip_venv_versions,
    )


if __name__ == "__main__":
    raise SystemExit(main())
