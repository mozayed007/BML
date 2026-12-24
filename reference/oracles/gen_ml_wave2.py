#!/usr/bin/env python3
"""Generate scikit-learn 1.10.0 parity fixtures for bml.ml Stage 4 wave 2."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from common import arr, make_fixture, package_version, scalar, write_module_fixtures

GENERATOR = "reference/oracles/gen_ml_wave2.py"
VERSION = package_version("scikit-learn")
TOL = {"rtol": 1e-9, "atol": 1e-11}
TOL_PCA = {"rtol": 1e-8, "atol": 1e-10}
TOL_TREE = {"rtol": 1e-10, "atol": 1e-12}
INT_EXACT = {"kind": "int_exact"}


def fx(
    case: str,
    fn: str,
    op: str,
    inputs: dict[str, Any],
    outputs: dict[str, Any],
    recipe: str,
    options: dict[str, Any],
    int_keys: set[str] | None = None,
    tol: dict[str, float] = TOL,
) -> dict[str, Any]:
    int_keys = int_keys or set()
    comps = {}
    for k, v in outputs.items():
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
        options=options,
        outputs=outputs,
        comparators=comps,
        tolerance=tol,
        generator=GENERATOR,
        recipe=recipe,
        notes="Stage 4 wave-2 sklearn oracle; Blood-native API semantics documented in bml.ml.",
    )


def build() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # 1-2. KNN classifier and regressor.
    X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [5.0, 5.0], [5.0, 6.0], [6.0, 5.0], [6.0, 6.0]])
    yc = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    Xe = np.array([[0.2, 0.1], [1.2, 0.9], [4.8, 5.1], [6.2, 5.8]])
    ye = np.array([0, 0, 1, 1], dtype=np.int64)
    clf = KNeighborsClassifier(n_neighbors=3).fit(X, yc)
    out.append(
        fx(
            "knn_classifier",
            "sklearn.neighbors.KNeighborsClassifier",
            "knn_classifier",
            {"X": arr(X, "f64"), "y": arr(yc, "i64"), "X_eval": arr(Xe, "f64"), "y_eval": arr(ye, "i64")},
            {
                "classes": arr(clf.classes_, "i64"),
                "predict_proba": arr(clf.predict_proba(Xe), "f64"),
                "predict": arr(clf.predict(Xe), "i64"),
                "score": scalar(clf.score(Xe, ye), "f64"),
            },
            "KNeighborsClassifier(n_neighbors=3, weights='uniform') fit on 8x2 two-cluster data; eval 4x2.",
            {"k": 3},
            int_keys={"classes", "predict"},
        )
    )
    yr = np.array([1.0, 1.2, 0.8, 1.4, 10.0, 10.5, 9.5, 11.0])
    reg = KNeighborsRegressor(n_neighbors=2).fit(X, yr)
    out.append(
        fx(
            "knn_regressor",
            "sklearn.neighbors.KNeighborsRegressor",
            "knn_regressor",
            {"X": arr(X, "f64"), "y": arr(yr, "f64"), "X_eval": arr(Xe, "f64"), "y_eval": arr([1.0, 1.3, 10.2, 10.8], "f64")},
            {"predict": arr(reg.predict(Xe), "f64"), "score": scalar(reg.score(Xe, [1.0, 1.3, 10.2, 10.8]), "f64")},
            "KNeighborsRegressor(n_neighbors=2, weights='uniform') fit on 8x2 data; eval 4x2.",
            {"k": 2},
        )
    )

    # 3. Gaussian NB.
    Xg = np.array([[1.0, 2.0], [1.5, 1.8], [2.0, 2.5], [5.0, 6.0], [5.5, 5.5], [6.0, 6.5]])
    yg = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    gnb = GaussianNB(var_smoothing=1e-9).fit(Xg, yg)
    out.append(
        fx(
            "gaussian_nb",
            "sklearn.naive_bayes.GaussianNB",
            "gaussian_nb",
            {"X": arr(Xg, "f64"), "y": arr(yg, "i64"), "X_eval": arr(Xg, "f64"), "y_eval": arr(yg, "i64")},
            {
                "classes": arr(gnb.classes_, "i64"),
                "theta": arr(gnb.theta_, "f64"),
                "var": arr(gnb.var_, "f64"),
                "class_prior": arr(gnb.class_prior_, "f64"),
                "predict_proba": arr(gnb.predict_proba(Xg), "f64"),
                "predict": arr(gnb.predict(Xg), "i64"),
                "score": scalar(gnb.score(Xg, yg), "f64"),
            },
            "GaussianNB(var_smoothing=1e-9) on 6x2 two-class data; eval on training X.",
            {"var_smoothing": 1e-9},
            int_keys={"classes", "predict"},
        )
    )

    # 4. Multinomial NB.
    Xm = np.array([[2.0, 1.0, 0.0], [3.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 2.0, 3.0], [1.0, 1.0, 4.0], [0.0, 3.0, 2.0]])
    mnb = MultinomialNB(alpha=1.0).fit(Xm, yg)
    out.append(
        fx(
            "multinomial_nb",
            "sklearn.naive_bayes.MultinomialNB",
            "multinomial_nb",
            {"X": arr(Xm, "f64"), "y": arr(yg, "i64"), "X_eval": arr(Xm, "f64"), "y_eval": arr(yg, "i64")},
            {
                "classes": arr(mnb.classes_, "i64"),
                "feature_log_prob": arr(mnb.feature_log_prob_, "f64"),
                "class_log_prior": arr(mnb.class_log_prior_, "f64"),
                "predict_proba": arr(mnb.predict_proba(Xm), "f64"),
                "predict": arr(mnb.predict(Xm), "i64"),
                "score": scalar(mnb.score(Xm, yg), "f64"),
            },
            "MultinomialNB(alpha=1.0) on 6x3 nonnegative count data; eval on training X.",
            {"alpha": 1.0},
            int_keys={"classes", "predict"},
        )
    )

    # 5. Bernoulli NB.
    Xb = np.array([[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 1], [1, 1, 1], [0, 1, 0]], dtype=np.float64)
    bnb = BernoulliNB(alpha=1.0, binarize=0.0).fit(Xb, yg)
    out.append(
        fx(
            "bernoulli_nb",
            "sklearn.naive_bayes.BernoulliNB",
            "bernoulli_nb",
            {"X": arr(Xb, "f64"), "y": arr(yg, "i64"), "X_eval": arr(Xb, "f64"), "y_eval": arr(yg, "i64")},
            {
                "classes": arr(bnb.classes_, "i64"),
                "feature_log_prob": arr(bnb.feature_log_prob_, "f64"),
                "class_log_prior": arr(bnb.class_log_prior_, "f64"),
                "predict_proba": arr(bnb.predict_proba(Xb), "f64"),
                "predict": arr(bnb.predict(Xb), "i64"),
                "score": scalar(bnb.score(Xb, yg), "f64"),
            },
            "BernoulliNB(alpha=1.0, binarize=0.0) on 6x3 binary data; eval on training X.",
            {"alpha": 1.0},
            int_keys={"classes", "predict"},
        )
    )

    # 6. PCA with loading-sign canonicalization.
    Xp = np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 2.0], [3.0, 4.0, 2.5], [4.0, 3.0, 3.5], [5.0, 6.0, 4.0]])
    pca = PCA(n_components=2, svd_solver="full").fit(Xp)
    comps = pca.components_.copy()
    z = pca.transform(Xp).copy()
    for j in range(comps.shape[0]):
        idx = int(np.argmax(np.abs(comps[j])))
        if comps[j, idx] < 0:
            comps[j] *= -1.0
            z[:, j] *= -1.0
    inv = pca.mean_ + z @ comps
    out.append(
        fx(
            "pca_two_components",
            "sklearn.decomposition.PCA",
            "pca",
            {"X": arr(Xp, "f64")},
            {
                "mean": arr(pca.mean_, "f64"),
                "components": arr(comps, "f64"),
                "explained_variance": arr(pca.explained_variance_, "f64"),
                "explained_variance_ratio": arr(pca.explained_variance_ratio_, "f64"),
                "transform": arr(z, "f64"),
                "inverse_transform": arr(inv, "f64"),
            },
            "PCA(n_components=2, svd_solver='full') on 5x3 data; components sign-canonicalized so each largest-absolute loading is positive.",
            {"n_components": 2},
            tol=TOL_PCA,
        )
    )

    # 7. DecisionTreeClassifier.
    Xt = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0]])
    ytc = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    Xte = np.array([[0.5], [2.5], [4.5], [6.5]])
    yte = np.array([0, 0, 1, 1], dtype=np.int64)
    tc = DecisionTreeClassifier(criterion="gini", max_depth=2, min_samples_split=2, min_samples_leaf=1).fit(Xt, ytc)
    out.append(
        fx(
            "decision_tree_classifier",
            "sklearn.tree.DecisionTreeClassifier",
            "decision_tree_classifier",
            {"X": arr(Xt, "f64"), "y": arr(ytc, "i64"), "X_eval": arr(Xte, "f64"), "y_eval": arr(yte, "i64")},
            {
                "classes": arr(tc.classes_, "i64"),
                "predict": arr(tc.predict(Xte), "i64"),
                "score": scalar(tc.score(Xte, yte), "f64"),
                "depth": scalar(tc.get_depth(), "i64"),
                "n_leaves": scalar(tc.get_n_leaves(), "i64"),
            },
            "DecisionTreeClassifier(criterion='gini', max_depth=2) on 8x1 step data; eval midpoints.",
            {"criterion": 0, "max_depth": 2, "min_samples_split": 2, "min_samples_leaf": 1},
            int_keys={"classes", "predict", "depth", "n_leaves"},
            tol=TOL_TREE,
        )
    )

    # 8. DecisionTreeRegressor.
    ytr = np.array([0.0, 0.5, 1.0, 1.5, 5.0, 5.5, 6.0, 6.5])
    ytre = np.array([0.25, 1.25, 5.25, 6.25])
    tr = DecisionTreeRegressor(max_depth=2, min_samples_split=2, min_samples_leaf=1).fit(Xt, ytr)
    out.append(
        fx(
            "decision_tree_regressor",
            "sklearn.tree.DecisionTreeRegressor",
            "decision_tree_regressor",
            {"X": arr(Xt, "f64"), "y": arr(ytr, "f64"), "X_eval": arr(Xte, "f64"), "y_eval": arr([0.25, 1.25, 5.25, 6.25], "f64")},
            {
                "predict": arr(tr.predict(Xte), "f64"),
                "score": scalar(tr.score(Xte, [0.25, 1.25, 5.25, 6.25]), "f64"),
                "depth": scalar(tr.get_depth(), "i64"),
                "n_leaves": scalar(tr.get_n_leaves(), "i64"),
            },
            "DecisionTreeRegressor(max_depth=2) on 8x1 two-level step data; eval midpoints.",
            {"max_depth": 2, "min_samples_split": 2, "min_samples_leaf": 1},
            int_keys={"depth", "n_leaves"},
            tol=TOL_TREE,
        )
    )

    # 9. KFold without shuffling.
    folds = list(KFold(n_splits=3, shuffle=False).split(np.arange(10)))
    outputs: dict[str, Any] = {}
    ints: set[str] = set()
    for i, (tr_idx, te_idx) in enumerate(folds):
        outputs[f"fold{i}_train"] = arr(tr_idx, "i64")
        outputs[f"fold{i}_test"] = arr(te_idx, "i64")
        ints |= {f"fold{i}_train", f"fold{i}_test"}
    out.append(
        fx(
            "kfold_3_no_shuffle",
            "sklearn.model_selection.KFold",
            "kfold",
            {"n_samples": 10},
            outputs,
            "KFold(n_splits=3, shuffle=False).split(np.arange(10)); contiguous index folds.",
            {"n_splits": 3, "shuffle": False},
            int_keys=ints,
        )
    )
    return out


def main() -> int:
    count = write_module_fixtures("ml", build())
    print(f"[ml] wrote {count} Stage 4 wave-2 fixtures (scikit-learn {VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
