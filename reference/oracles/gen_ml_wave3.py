#!/usr/bin/env python3
"""Generate scikit-learn 1.10.0 parity fixtures for bml.ml Wave 3 breadth."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_selection import RFE, SelectKBest, VarianceThreshold, chi2, f_classif
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.svm import SVC

ORACLES_DIR = Path(__file__).resolve().parent
if str(ORACLES_DIR) not in sys.path:
    sys.path.insert(0, str(ORACLES_DIR))

from common import arr, make_fixture, package_version, scalar, write_module_fixtures  # noqa: E402
from datasets import linear_data, linear_eval_data  # noqa: E402
import gen_ml_wave2  # noqa: E402

GENERATOR = "reference/oracles/gen_ml_wave3.py"
VERSION = package_version("scikit-learn")
TOL = {"rtol": 1e-9, "atol": 1e-10}
TOL_CD = {"rtol": 1e-7, "atol": 1e-8}
TOL_FEAT = {"rtol": 1e-8, "atol": 1e-9}
TOL_SVM = {"rtol": 2e-3, "atol": 2e-3}
INT_EXACT = {"kind": "int_exact"}


def fx(
    case: str,
    fn: str,
    op: str,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    recipe: str,
    options: dict[str, Any] | None = None,
    int_keys: set[str] | None = None,
    tol: dict[str, float] = TOL,
) -> dict[str, Any]:
    int_keys = int_keys or set()
    comps: dict[str, dict[str, Any]] = {}
    for k in outputs:
        if k in int_keys:
            comps[k] = INT_EXACT
        else:
            comps[k] = {"kind": "close", **tol}
    return make_fixture(
        id=f"ml/{case}",
        upstream_package="scikit-learn",
        upstream_version=VERSION,
        upstream_function=fn,
        operation=op,
        inputs=inputs,
        options=options or {},
        outputs=outputs,
        comparators=comps,
        tolerance=tol,
        generator=GENERATOR,
        recipe=recipe,
        notes="Wave 3 deterministic scikit-learn 1.10.0 oracle for bml.ml.",
    )


def build() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    # 1. Precision / Recall / F1 across Binary, Macro, Micro, Weighted (including zero_division=0).
    yb_true = np.array([0, 1, 1, 0, 1, 0, 1, 1], dtype=np.int64)
    yb_pred = np.array([0, 1, 0, 0, 1, 1, 1, 0], dtype=np.int64)
    ym_true = np.array([0, 1, 2, 0, 1, 2, 1, 2, 0], dtype=np.int64)
    ym_pred = np.array([0, 2, 2, 0, 1, 0, 1, 2, 1], dtype=np.int64)
    out.append(
        fx(
            "prf_binary_and_multiclass",
            "sklearn.metrics.precision_recall_fscore_support",
            "prf_scores",
            {
                "yb_true": arr(yb_true, "i64"),
                "yb_pred": arr(yb_pred, "i64"),
                "ym_true": arr(ym_true, "i64"),
                "ym_pred": arr(ym_pred, "i64"),
            },
            {
                "bin_precision": scalar(precision_score(yb_true, yb_pred, average="binary", zero_division=0), "f64"),
                "bin_recall": scalar(recall_score(yb_true, yb_pred, average="binary", zero_division=0), "f64"),
                "bin_f1": scalar(f1_score(yb_true, yb_pred, average="binary", zero_division=0), "f64"),
                "macro_precision": scalar(precision_score(ym_true, ym_pred, average="macro", zero_division=0), "f64"),
                "macro_recall": scalar(recall_score(ym_true, ym_pred, average="macro", zero_division=0), "f64"),
                "macro_f1": scalar(f1_score(ym_true, ym_pred, average="macro", zero_division=0), "f64"),
                "micro_precision": scalar(precision_score(ym_true, ym_pred, average="micro", zero_division=0), "f64"),
                "micro_recall": scalar(recall_score(ym_true, ym_pred, average="micro", zero_division=0), "f64"),
                "micro_f1": scalar(f1_score(ym_true, ym_pred, average="micro", zero_division=0), "f64"),
                "weighted_precision": scalar(precision_score(ym_true, ym_pred, average="weighted", zero_division=0), "f64"),
                "weighted_recall": scalar(recall_score(ym_true, ym_pred, average="weighted", zero_division=0), "f64"),
                "weighted_f1": scalar(f1_score(ym_true, ym_pred, average="weighted", zero_division=0), "f64"),
            },
            "precision_score, recall_score, and f1_score with average in {'binary','macro','micro','weighted'}, zero_division=0.",
        )
    )

    # 2. Confusion matrix on multiclass labels [10, 20, 30].
    yc_true = np.array([10, 20, 30, 10, 20, 30, 20, 30], dtype=np.int64)
    yc_pred = np.array([10, 20, 20, 30, 20, 30, 10, 30], dtype=np.int64)
    cm_labels = np.array([10, 20, 30], dtype=np.int64)
    cm = confusion_matrix(yc_true, yc_pred, labels=cm_labels)
    out.append(
        fx(
            "confusion_matrix_multiclass",
            "sklearn.metrics.confusion_matrix",
            "confusion_matrix",
            {"y_true": arr(yc_true, "i64"), "y_pred": arr(yc_pred, "i64")},
            {
                "labels": arr(cm_labels, "i64"),
                "matrix": arr(cm.astype(np.float64), "f64"),
            },
            "confusion_matrix(y_true, y_pred) over sorted union labels [10, 20, 30].",
            int_keys={"labels"},
        )
    )

    # 3. ROC AUC with tied prediction scores.
    yr_true = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.int64)
    yr_score = np.array([0.1, 0.4, 0.4, 0.35, 0.8, 0.4, 0.9, 0.95], dtype=np.float64)
    out.append(
        fx(
            "roc_auc_with_ties",
            "sklearn.metrics.roc_auc_score",
            "roc_auc_score",
            {"y_true": arr(yr_true, "i64"), "y_score": arr(yr_score, "f64")},
            {"auc": scalar(roc_auc_score(yr_true, yr_score), "f64")},
            "roc_auc_score(y_true, y_score) with 3-way tie at score=0.4.",
        )
    )

    # 4. Binary log_loss and regression mean_absolute_error.
    yll_true = np.array([0, 1, 1, 0, 1, 0], dtype=np.int64)
    yll_prob = np.array([0.12, 0.85, 0.65, 0.30, 0.92, 0.08], dtype=np.float64)
    ymae_true = np.array([2.5, -0.5, 2.0, 7.0, -3.25], dtype=np.float64)
    ymae_pred = np.array([3.0, -0.0, 2.0, 8.5, -2.75], dtype=np.float64)
    out.append(
        fx(
            "log_loss_and_mae",
            "sklearn.metrics.log_loss",
            "log_loss_and_mae",
            {
                "y_bin": arr(yll_true, "i64"),
                "y_prob": arr(yll_prob, "f64"),
                "y_reg": arr(ymae_true, "f64"),
                "y_pred": arr(ymae_pred, "f64"),
            },
            {
                "log_loss": scalar(log_loss(yll_true, yll_prob), "f64"),
                "mae": scalar(mean_absolute_error(ymae_true, ymae_pred), "f64"),
            },
            "sklearn.metrics.log_loss(y_bin, y_prob) and mean_absolute_error(y_reg, y_pred).",
        )
    )

    # 5 & 6. Lasso and ElasticNet coordinate descent.
    ld = linear_data()
    le = linear_eval_data()
    X_lin, y_lin = ld["X"], ld["y"]
    Xe_lin, ye_lin = le["X_eval"], le["y_eval"]

    lasso = Lasso(alpha=0.1, fit_intercept=True, max_iter=5000, tol=1e-11).fit(X_lin, y_lin)
    out.append(
        fx(
            "lasso_alpha0p1_intercept",
            "sklearn.linear_model.Lasso",
            "lasso",
            {"X": arr(X_lin, "f64"), "y": arr(y_lin, "f64"), "X_eval": arr(Xe_lin, "f64"), "y_eval": arr(ye_lin, "f64")},
            {
                "coef": arr(lasso.coef_, "f64"),
                "intercept": scalar(float(lasso.intercept_), "f64"),
                "predict": arr(lasso.predict(Xe_lin), "f64"),
                "score": scalar(lasso.score(Xe_lin, ye_lin), "f64"),
            },
            "Lasso(alpha=0.1, fit_intercept=True, max_iter=5000, tol=1e-11) on Stage 1 linear_data.",
            options={"alpha": 0.1, "fit_intercept": True, "max_iter": 5000, "tol": 1e-11},
            tol=TOL_CD,
        )
    )

    enet = ElasticNet(alpha=0.1, l1_ratio=0.5, fit_intercept=True, max_iter=5000, tol=1e-11).fit(X_lin, y_lin)
    out.append(
        fx(
            "elastic_net_alpha0p1_l1r0p5",
            "sklearn.linear_model.ElasticNet",
            "elastic_net",
            {"X": arr(X_lin, "f64"), "y": arr(y_lin, "f64"), "X_eval": arr(Xe_lin, "f64"), "y_eval": arr(ye_lin, "f64")},
            {
                "coef": arr(enet.coef_, "f64"),
                "intercept": scalar(float(enet.intercept_), "f64"),
                "predict": arr(enet.predict(Xe_lin), "f64"),
                "score": scalar(enet.score(Xe_lin, ye_lin), "f64"),
            },
            "ElasticNet(alpha=0.1, l1_ratio=0.5, fit_intercept=True, max_iter=5000, tol=1e-11) on Stage 1 linear_data.",
            options={"alpha": 0.1, "l1_ratio": 0.5, "fit_intercept": True, "max_iter": 5000, "tol": 1e-11},
            tol=TOL_CD,
        )
    )

    # 7. SvmClassifier with Linear kernel on symmetric linearly separable 2D dataset.
    X_svm_lin = np.array(
        [
            [-2.0, -1.0],
            [-1.5, -2.0],
            [-1.0, -1.0],
            [-2.0, -2.0],
            [1.0, 1.0],
            [1.5, 2.0],
            [2.0, 1.0],
            [2.0, 2.0],
        ],
        dtype=np.float64,
    )
    y_svm_lin = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    Xe_svm_lin = np.array([[-1.2, -1.4], [-0.5, -0.8], [0.6, 0.9], [1.4, 1.3]], dtype=np.float64)
    ye_svm_lin = np.array([0, 0, 1, 1], dtype=np.int64)
    svc_lin = SVC(C=1.0, kernel="linear", tol=1e-7).fit(X_svm_lin, y_svm_lin)
    out.append(
        fx(
            "svm_classifier_linear",
            "sklearn.svm.SVC",
            "svm_classifier",
            {"X": arr(X_svm_lin, "f64"), "y": arr(y_svm_lin, "i64"), "X_eval": arr(Xe_svm_lin, "f64"), "y_eval": arr(ye_svm_lin, "i64")},
            {
                "classes": arr(svc_lin.classes_, "i64"),
                "intercept": scalar(float(svc_lin.intercept_[0]), "f64"),
                "decision_function": arr(svc_lin.decision_function(Xe_svm_lin), "f64"),
                "predict": arr(svc_lin.predict(Xe_svm_lin), "i64"),
                "score": scalar(svc_lin.score(Xe_svm_lin, ye_svm_lin), "f64"),
            },
            "SVC(C=1.0, kernel='linear', tol=1e-7) on 8x2 linearly separable clusters.",
            options={"C": 1.0, "kernel": "linear", "max_iter": 2000, "tol": 1e-6},
            int_keys={"classes", "predict"},
            tol=TOL_SVM,
        )
    )

    # 8. SvmClassifier with RBF kernel on nonlinearly separable concentric inner/outer ring dataset.
    X_svm_rbf = np.array(
        [
            [0.2, 0.1],
            [-0.2, 0.15],
            [0.1, -0.25],
            [-0.15, -0.1],
            [2.0, 0.0],
            [-2.0, 0.0],
            [0.0, 2.0],
            [0.0, -2.0],
        ],
        dtype=np.float64,
    )
    y_svm_rbf = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    Xe_svm_rbf = np.array([[0.0, 0.0], [0.15, -0.1], [1.8, 0.2], [-0.2, -1.9]], dtype=np.float64)
    ye_svm_rbf = np.array([0, 0, 1, 1], dtype=np.int64)
    svc_rbf = SVC(C=2.0, kernel="rbf", gamma=0.5, tol=1e-7).fit(X_svm_rbf, y_svm_rbf)
    out.append(
        fx(
            "svm_classifier_rbf",
            "sklearn.svm.SVC",
            "svm_classifier",
            {"X": arr(X_svm_rbf, "f64"), "y": arr(y_svm_rbf, "i64"), "X_eval": arr(Xe_svm_rbf, "f64"), "y_eval": arr(ye_svm_rbf, "i64")},
            {
                "classes": arr(svc_rbf.classes_, "i64"),
                "intercept": scalar(float(svc_rbf.intercept_[0]), "f64"),
                "decision_function": arr(svc_rbf.decision_function(Xe_svm_rbf), "f64"),
                "predict": arr(svc_rbf.predict(Xe_svm_rbf), "i64"),
                "score": scalar(svc_rbf.score(Xe_svm_rbf, ye_svm_rbf), "f64"),
            },
            "SVC(C=2.0, kernel='rbf', gamma=0.5, tol=1e-7) on 8x2 concentric inner/outer ring data.",
            options={"C": 2.0, "kernel": "rbf", "gamma": 0.5, "max_iter": 2000, "tol": 1e-6},
            int_keys={"classes", "predict"},
            tol=TOL_SVM,
        )
    )

    # 9. VarianceThreshold.
    X_vt = np.array(
        [
            [1.0, 5.0, 0.10, -2.0],
            [2.0, 5.0, 0.12, 0.0],
            [3.0, 5.0, 0.11, 2.0],
            [4.0, 5.0, 0.09, 4.0],
        ],
        dtype=np.float64,
    )
    vt = VarianceThreshold(threshold=0.05).fit(X_vt)
    out.append(
        fx(
            "variance_threshold",
            "sklearn.feature_selection.VarianceThreshold",
            "variance_threshold",
            {"X": arr(X_vt, "f64")},
            {
                "variances": arr(vt.variances_, "f64"),
                "support_indices": arr(vt.get_support(indices=True).astype(np.int64), "i64"),
                "transform": arr(vt.transform(X_vt), "f64"),
            },
            "VarianceThreshold(threshold=0.05) dropping constant and low-variance columns.",
            options={"threshold": 0.05},
            int_keys={"support_indices"},
        )
    )

    # 10. SelectKBest with Chi2.
    X_chi = np.array(
        [
            [10.0, 1.0, 0.2, 5.0],
            [12.0, 1.0, 0.1, 4.0],
            [9.0, 1.0, 0.3, 6.0],
            [1.0, 1.0, 8.0, 5.0],
            [0.5, 1.0, 9.5, 4.5],
            [1.5, 1.0, 7.5, 5.5],
        ],
        dtype=np.float64,
    )
    y_chi = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    skb_chi = SelectKBest(score_func=chi2, k=2).fit(X_chi, y_chi)
    out.append(
        fx(
            "select_k_best_chi2",
            "sklearn.feature_selection.SelectKBest",
            "select_k_best",
            {"X": arr(X_chi, "f64"), "y": arr(y_chi, "i64")},
            {
                "scores": arr(np.nan_to_num(skb_chi.scores_, nan=0.0), "f64"),
                "pvalues": arr(np.nan_to_num(skb_chi.pvalues_, nan=1.0), "f64"),
                "support_indices": arr(skb_chi.get_support(indices=True).astype(np.int64), "i64"),
                "transform": arr(skb_chi.transform(X_chi), "f64"),
            },
            "SelectKBest(score_func=chi2, k=2) on 6x4 nonnegative feature matrix.",
            options={"score_func": "chi2", "k": 2},
            int_keys={"support_indices"},
            tol=TOL_FEAT,
        )
    )

    # 11. SelectKBest with FClassif.
    X_fc = np.array(
        [
            [-2.0, 0.1, 5.0, 1.0],
            [-1.8, -0.2, 4.8, 1.2],
            [-2.2, 0.3, 5.1, 0.9],
            [2.1, -0.1, 5.0, 3.5],
            [1.9, 0.2, 4.9, 3.8],
            [2.3, 0.0, 5.2, 3.2],
        ],
        dtype=np.float64,
    )
    skb_fc = SelectKBest(score_func=f_classif, k=2).fit(X_fc, y_chi)
    out.append(
        fx(
            "select_k_best_f_classif",
            "sklearn.feature_selection.SelectKBest",
            "select_k_best",
            {"X": arr(X_fc, "f64"), "y": arr(y_chi, "i64")},
            {
                "scores": arr(skb_fc.scores_, "f64"),
                "pvalues": arr(skb_fc.pvalues_, "f64"),
                "support_indices": arr(skb_fc.get_support(indices=True).astype(np.int64), "i64"),
                "transform": arr(skb_fc.transform(X_fc), "f64"),
            },
            "SelectKBest(score_func=f_classif, k=2) ANOVA F-test on 6x4 feature matrix.",
            options={"score_func": "f_classif", "k": 2},
            int_keys={"support_indices"},
            tol=TOL_FEAT,
        )
    )

    # 12. RFE over LinearRegression.
    rng_rfe = np.random.RandomState(6301)
    X_rfe = np.round(rng_rfe.normal(size=(12, 4)), 4)
    y_rfe = np.round(3.0 * X_rfe[:, 0] + 0.02 * X_rfe[:, 1] - 2.2 * X_rfe[:, 2] + 0.001 * X_rfe[:, 3] + 0.5 + 0.05 * rng_rfe.normal(size=12), 6)
    rfe = RFE(estimator=LinearRegression(), n_features_to_select=2, step=1).fit(X_rfe, y_rfe)
    out.append(
        fx(
            "rfe_linear_regression",
            "sklearn.feature_selection.RFE",
            "rfe_linear",
            {"X": arr(X_rfe, "f64"), "y": arr(y_rfe, "f64")},
            {
                "support_indices": arr(rfe.get_support(indices=True).astype(np.int64), "i64"),
                "ranking": arr(rfe.ranking_.astype(np.int64), "i64"),
                "transform": arr(rfe.transform(X_rfe), "f64"),
                "predict": arr(rfe.predict(X_rfe), "f64"),
                "score": scalar(rfe.score(X_rfe, y_rfe), "f64"),
            },
            "RFE(LinearRegression(), n_features_to_select=2, step=1) on 12x4 design with two strong and two weak features.",
            options={"n_features_to_select": 2, "step": 1},
            int_keys={"support_indices", "ranking"},
            tol=TOL_FEAT,
        )
    )

    # 13. PolynomialFeatures (full degree=2 with bias, and interaction_only degree=3 without bias).
    X_poly = np.array([[1.0, -2.0, 0.5], [0.0, 3.0, -1.5], [2.0, 1.0, 2.5]], dtype=np.float64)
    pf_full = PolynomialFeatures(degree=2, interaction_only=False, include_bias=True).fit(X_poly)
    pf_inter = PolynomialFeatures(degree=3, interaction_only=True, include_bias=False).fit(X_poly)
    out.append(
        fx(
            "polynomial_features_deg2_and_inter",
            "sklearn.preprocessing.PolynomialFeatures",
            "polynomial_features",
            {"X": arr(X_poly, "f64")},
            {
                "deg2_full": arr(pf_full.transform(X_poly), "f64"),
                "deg3_inter_nobias": arr(pf_inter.transform(X_poly), "f64"),
            },
            "PolynomialFeatures(degree=2, include_bias=True) and PolynomialFeatures(degree=3, interaction_only=True, include_bias=False).",
        )
    )

    # 14. OneHotEncoder (handle_unknown='ignore' and drop='first').
    X_ohe = np.array([[10.0, 1.0], [20.0, 2.0], [10.0, 3.0], [30.0, 2.0]], dtype=np.float64)
    Xe_ohe = np.array([[20.0, 1.0], [99.0, 3.0]], dtype=np.float64)
    ohe_ign = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(X_ohe)
    ohe_drop = OneHotEncoder(sparse_output=False, drop="first").fit(X_ohe)
    out.append(
        fx(
            "one_hot_encoder_unknown_and_drop",
            "sklearn.preprocessing.OneHotEncoder",
            "one_hot_encoder",
            {"X": arr(X_ohe, "f64"), "X_eval_unknown": arr(Xe_ohe, "f64")},
            {
                "full_train": arr(ohe_ign.transform(X_ohe), "f64"),
                "eval_unknown_ignored": arr(ohe_ign.transform(Xe_ohe), "f64"),
                "drop_first_train": arr(ohe_drop.transform(X_ohe), "f64"),
            },
            "OneHotEncoder(handle_unknown='ignore') on unseen category 99.0 and OneHotEncoder(drop='first').",
        )
    )

    # 15. MinMaxScaler with custom range [-1, 1].
    X_mm = np.array([[1.0, 10.0, -2.0], [3.0, 12.0, 0.0], [5.0, 18.0, 6.0]], dtype=np.float64)
    mms = MinMaxScaler(feature_range=(-1.0, 1.0)).fit(X_mm)
    X_mm_t = mms.transform(X_mm)
    out.append(
        fx(
            "min_max_scaler",
            "sklearn.preprocessing.MinMaxScaler",
            "min_max_scaler",
            {"X": arr(X_mm, "f64")},
            {
                "data_min": arr(mms.data_min_, "f64"),
                "data_max": arr(mms.data_max_, "f64"),
                "scale": arr(mms.scale_, "f64"),
                "transform": arr(X_mm_t, "f64"),
                "inverse_transform": arr(mms.inverse_transform(X_mm_t), "f64"),
            },
            "MinMaxScaler(feature_range=(-1.0, 1.0)) across three distinct-span features.",
            options={"feature_min": -1.0, "feature_max": 1.0},
        )
    )

    # 16. RobustScaler (median & IQR, including zero-IQR column).
    X_rob = np.array(
        [
            [1.0, 7.0, -10.0],
            [2.0, 7.0, 0.0],
            [3.0, 7.0, 2.0],
            [4.0, 7.0, 4.0],
            [100.0, 7.0, 8.0],
        ],
        dtype=np.float64,
    )
    robs = RobustScaler().fit(X_rob)
    X_rob_t = robs.transform(X_rob)
    out.append(
        fx(
            "robust_scaler",
            "sklearn.preprocessing.RobustScaler",
            "robust_scaler",
            {"X": arr(X_rob, "f64")},
            {
                "center": arr(robs.center_, "f64"),
                "scale": arr(robs.scale_, "f64"),
                "transform": arr(X_rob_t, "f64"),
                "inverse_transform": arr(robs.inverse_transform(X_rob_t), "f64"),
            },
            "RobustScaler(with_centering=True, with_scaling=True, quantile_range=(25.0, 75.0)) with outlier and constant column.",
        )
    )

    # 17. SimpleImputer across Mean, Median, MostFrequent, and Constant (-99.0).
    X_imp_vals = np.array(
        [
            [1.0, 10.0, 5.0],
            [2.0, 0.0, 5.0],
            [0.0, 20.0, 2.0],
            [2.0, 40.0, 0.0],
            [7.0, 10.0, 2.0],
        ],
        dtype=np.float64,
    )
    X_imp_mask = np.array(
        [
            [0, 0, 0],
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 1],
            [0, 0, 0],
        ],
        dtype=np.int64,
    )
    X_imp_nan = np.where(X_imp_mask == 1, np.nan, X_imp_vals)
    imp_mean = SimpleImputer(strategy="mean").fit(X_imp_nan)
    imp_med = SimpleImputer(strategy="median").fit(X_imp_nan)
    imp_freq = SimpleImputer(strategy="most_frequent").fit(X_imp_nan)
    imp_const = SimpleImputer(strategy="constant", fill_value=-99.0).fit(X_imp_nan)
    out.append(
        fx(
            "simple_imputer_strategies",
            "sklearn.impute.SimpleImputer",
            "simple_imputer",
            {"X_values": arr(X_imp_vals, "f64"), "X_missing_mask": arr(X_imp_mask, "i64")},
            {
                "mean_stats": arr(imp_mean.statistics_, "f64"),
                "mean_transform": arr(imp_mean.transform(X_imp_nan), "f64"),
                "median_stats": arr(imp_med.statistics_, "f64"),
                "median_transform": arr(imp_med.transform(X_imp_nan), "f64"),
                "freq_stats": arr(imp_freq.statistics_, "f64"),
                "freq_transform": arr(imp_freq.transform(X_imp_nan), "f64"),
                "const_transform": arr(imp_const.transform(X_imp_nan), "f64"),
            },
            "SimpleImputer(strategy in {'mean','median','most_frequent','constant'(-99.0)}) with missing mask.",
            options={"fill_value": -99.0},
        )
    )

    # 18. GaussianProcessRegressor with fixed RBF kernel (optimizer=None).
    X_gp = np.array([[0.0], [0.8], [1.6], [2.4], [3.2], [4.0]], dtype=np.float64)
    y_gp = np.sin(X_gp[:, 0]) + 0.25 * np.cos(2.0 * X_gp[:, 0])
    Xe_gp = np.array([[0.4], [1.2], [2.0], [3.6]], dtype=np.float64)
    ye_gp = np.sin(Xe_gp[:, 0]) + 0.25 * np.cos(2.0 * Xe_gp[:, 0])
    gpr = GaussianProcessRegressor(kernel=RBF(length_scale=1.2), alpha=0.05, optimizer=None, normalize_y=False).fit(X_gp, y_gp)
    gp_mean, gp_std = gpr.predict(Xe_gp, return_std=True)
    out.append(
        fx(
            "gaussian_process_rbf",
            "sklearn.gaussian_process.GaussianProcessRegressor",
            "gaussian_process",
            {"X": arr(X_gp, "f64"), "y": arr(y_gp, "f64"), "X_eval": arr(Xe_gp, "f64"), "y_eval": arr(ye_gp, "f64")},
            {
                "mean": arr(gp_mean, "f64"),
                "std": arr(gp_std, "f64"),
                "log_marginal_likelihood": scalar(float(gpr.log_marginal_likelihood_value_), "f64"),
                "score": scalar(gpr.score(Xe_gp, ye_gp), "f64"),
            },
            "GaussianProcessRegressor(kernel=RBF(length_scale=1.2), alpha=0.05, optimizer=None) posterior mean, std, and LML.",
            options={"length_scale": 1.2, "alpha": 0.05},
            tol=TOL_FEAT,
        )
    )

    # 19. IsotonicRegression (PAVA with duplicate x knots, bounds, and out_of_bounds='clip').
    x_iso = np.array([0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    y_iso = np.array([-1.0, 3.0, 1.0, 1.5, 6.0, 5.0, 12.0], dtype=np.float64)
    xq_iso = np.array([-1.0, 0.5, 1.0, 1.5, 3.5, 6.0], dtype=np.float64)
    iso = IsotonicRegression(y_min=0.0, y_max=10.0, increasing=True, out_of_bounds="clip").fit(x_iso, y_iso)
    out.append(
        fx(
            "isotonic_regression_pava",
            "sklearn.isotonic.IsotonicRegression",
            "isotonic_regression",
            {"x": arr(x_iso, "f64"), "y": arr(y_iso, "f64"), "x_eval": arr(xq_iso, "f64")},
            {
                "x_thresholds": arr(iso.X_thresholds_, "f64"),
                "y_thresholds": arr(iso.y_thresholds_, "f64"),
                "train_pred": arr(iso.predict(x_iso), "f64"),
                "eval_pred": arr(iso.predict(xq_iso), "f64"),
                "score": scalar(iso.score(x_iso, y_iso), "f64"),
            },
            "IsotonicRegression(y_min=0.0, y_max=10.0, increasing=True, out_of_bounds='clip') with duplicate x=1.0 and pool violations.",
            options={"increasing": True, "has_bounds": True, "y_min": 0.0, "y_max": 10.0},
        )
    )

    # 20. cross_val_score + GridSearchCV over standardized Ridge with deterministic KFold(n_splits=3, shuffle=False).
    rng_cv = np.random.RandomState(6401)
    X_cv = np.round(rng_cv.normal(size=(15, 3)), 4)
    y_cv = np.round(X_cv @ np.array([2.0, -1.5, 0.8]) + 0.4 + 0.35 * rng_cv.normal(size=15), 6)
    cv3 = KFold(n_splits=3, shuffle=False)
    pipe_cv = make_pipeline(StandardScaler(), Ridge(alpha=0.5))
    cvs = cross_val_score(pipe_cv, X_cv, y_cv, cv=cv3)
    alphas = [0.01, 0.1, 1.0, 5.0]
    gs = GridSearchCV(make_pipeline(StandardScaler(), Ridge()), {"ridge__alpha": alphas}, cv=cv3, refit=True).fit(X_cv, y_cv)
    out.append(
        fx(
            "cross_val_and_grid_search_cv",
            "sklearn.model_selection.GridSearchCV",
            "cross_val_and_grid_search",
            {"X": arr(X_cv, "f64"), "y": arr(y_cv, "f64")},
            {
                "pipe_cv_scores": arr(cvs, "f64"),
                "grid_cv_scores": arr(gs.cv_results_["mean_test_score"], "f64"),
                "best_index": int(gs.best_index_),
                "best_alpha": scalar(float(gs.best_params_["ridge__alpha"]), "f64"),
                "best_score": scalar(float(gs.best_score_), "f64"),
                "predict": arr(gs.predict(X_cv), "f64"),
                "score": scalar(gs.score(X_cv, y_cv), "f64"),
            },
            "cross_val_score(Pipeline(StandardScaler, Ridge(0.5)), KFold(3)) and GridSearchCV(Ridge alphas=[0.01,0.1,1.0,5.0], standardize=True).",
            options={"n_splits": 3, "pipe_alpha": 0.5, "alphas": alphas},
            int_keys={"best_index"},
            tol=TOL_FEAT,
        )
    )

    return out


def main() -> int:
    combined = gen_ml_wave2.build() + build()
    count = write_module_fixtures("ml", combined)
    print(f"[ml] wrote {count} fixtures (9 wave-2 + {count - 9} wave-3, scikit-learn {VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
