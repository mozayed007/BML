#!/usr/bin/env python3
"""Generate statsmodels 0.15.0 OLS parity fixtures for bml.statsmodels."""

from __future__ import annotations

from typing import Any

import numpy as np
import statsmodels.api as sm
import statsmodels
from statsmodels.duration.survfunc import SurvfuncRight
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.holtwinters import Holt, SimpleExpSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, adfuller, pacf

from common import arr, make_fixture, scalar, write_module_fixtures
from datasets import linear_data

GENERATOR = "reference/oracles/gen_statsmodels.py"
VERSION = statsmodels.__version__
TOL = {"rtol": 1e-8, "atol": 1e-10}
INT_KEYS = {"nobs", "df_resid", "df_model"}


def build() -> list[dict[str, Any]]:
    data = linear_data()
    X = data["X"]
    y = data["y"]
    out: list[dict[str, Any]] = []
    for add_intercept in (True, False):
        Xd = sm.add_constant(X, has_constant="add") if add_intercept else X
        res = sm.OLS(y, Xd).fit()
        outputs = {
            "params": arr(np.asarray(res.params), "f64"),
            "bse": arr(np.asarray(res.bse), "f64"),
            "tvalues": arr(np.asarray(res.tvalues), "f64"),
            "pvalues": arr(np.asarray(res.pvalues), "f64"),
            "conf_lower": arr(np.asarray(res.conf_int(alpha=0.05)[:, 0]), "f64"),
            "conf_upper": arr(np.asarray(res.conf_int(alpha=0.05)[:, 1]), "f64"),
            "residuals": arr(np.asarray(res.resid), "f64"),
            "fitted": arr(np.asarray(res.fittedvalues), "f64"),
            "nobs": int(res.nobs),
            "df_resid": int(res.df_resid),
            "df_model": int(res.df_model),
            "r2": scalar(float(res.rsquared), "f64"),
            "adj_r2": scalar(float(res.rsquared_adj), "f64"),
            "fvalue": scalar(float(res.fvalue), "f64"),
            "f_pvalue": scalar(float(res.f_pvalue), "f64"),
            "ssr": scalar(float(res.ssr), "f64"),
            "ess": scalar(float(res.ess), "f64"),
            "tss": scalar(float(res.centered_tss if add_intercept else res.uncentered_tss), "f64"),
            "loglik": scalar(float(res.llf), "f64"),
            "aic": scalar(float(res.aic), "f64"),
            "bic": scalar(float(res.bic), "f64"),
        }
        comps = {}
        for k, v in outputs.items():
            if k in INT_KEYS:
                comps[k] = {"kind": "int_exact"}
            else:
                comps[k] = {"kind": "close", **TOL}
        fid = f"statsmodels/ols_intercept_{str(add_intercept).lower()}"
        out.append(
            make_fixture(
                id=fid,
                upstream_package="statsmodels",
                upstream_version=VERSION,
                upstream_function="statsmodels.api.OLS",
                operation="ols",
                inputs={"X": arr(X, "f64"), "y": arr(y, "f64")},
                options={"add_intercept": add_intercept},
                outputs=outputs,
                comparators=comps,
                tolerance=TOL,
                generator=GENERATOR,
                recipe=f"statsmodels.api.OLS(y, {'sm.add_constant(X)' if add_intercept else 'X'}).fit() on deterministic 8x3 linear_data.",
                notes="Householder QR in Blood vs statsmodels pinv/SVD; tight well-conditioned 8x3 data.",
            )
        )

    def add_linear(case: str, fn: str, op: str, inputs: dict[str, Any], options: dict[str, Any], res: Any, recipe: str) -> None:
        outputs = {
            "params": arr(np.asarray(res.params), "f64"),
            "bse": arr(np.asarray(res.bse), "f64"),
            "tvalues": arr(np.asarray(res.tvalues), "f64"),
            "pvalues": arr(np.asarray(res.pvalues), "f64"),
            "fitted": arr(np.asarray(res.fittedvalues), "f64"),
            "ssr": scalar(float(res.ssr), "f64"),
            "llf": scalar(float(res.llf), "f64"),
            "aic": scalar(float(res.aic), "f64"),
            "bic": scalar(float(res.bic), "f64"),
        }
        comps = {k: {"kind": "close", **TOL} for k in outputs}
        out.append(
            make_fixture(
                id=f"statsmodels/{case}",
                upstream_package="statsmodels",
                upstream_version=VERSION,
                upstream_function=fn,
                operation=op,
                inputs=inputs,
                options=options,
                outputs=outputs,
                comparators=comps,
                tolerance=TOL,
                generator=GENERATOR,
                recipe=recipe,
                notes="Linear-model parameters, inference, fitted values, SSR, log-likelihood, AIC/BIC.",
            )
        )

    # WLS with positive integer weights.
    w = np.array([1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0])
    Xd = sm.add_constant(X, has_constant="add")
    wres = sm.WLS(y, Xd, weights=w).fit()
    add_linear("wls_intercept_true", "statsmodels.api.WLS", "wls", {"X": arr(X, "f64"), "y": arr(y, "f64"), "weights": arr(w, "f64")}, {"add_intercept": True, "weights": w.tolist()}, wres, "sm.WLS(y, sm.add_constant(X), weights=w).fit().")

    # GLS with AR(1)-style SPD covariance (rho = 0.3).
    n = len(y)
    rho = 0.3
    sigma = np.array([[rho ** abs(i - j) for j in range(n)] for i in range(n)], dtype=np.float64)
    gres = sm.GLS(y, Xd, sigma=sigma).fit()
    add_linear("gls_ar1_sigma", "statsmodels.api.GLS", "gls", {"X": arr(X, "f64"), "y": arr(y, "f64"), "sigma": arr(sigma, "f64")}, {"add_intercept": True, "rho": rho}, gres, "sm.GLS(y, sm.add_constant(X), sigma=ar1_corr(rho=0.3, n=8)).fit().")

    def add_glm(case: str, fn: str, op: str, inputs: dict[str, Any], options: dict[str, Any], res: Any, recipe: str, include_deviance: bool = True) -> None:
        outputs = {
            "params": arr(np.asarray(res.params), "f64"),
            "bse": arr(np.asarray(res.bse), "f64"),
            "zvalues": arr(np.asarray(res.tvalues), "f64"),
            "pvalues": arr(np.asarray(res.pvalues), "f64"),
            "fitted": arr(np.asarray(res.predict()), "f64"),
            "llf": scalar(float(res.llf), "f64"),
            "aic": scalar(float(res.aic), "f64"),
            "bic": scalar(float(res.bic), "f64"),
        }
        if include_deviance:
            outputs["deviance"] = scalar(float(res.deviance), "f64")
        comps = {k: {"kind": "close", **TOL} for k in outputs}
        out.append(
            make_fixture(
                id=f"statsmodels/{case}",
                upstream_package="statsmodels",
                upstream_version=VERSION,
                upstream_function=fn,
                operation=op,
                inputs=inputs,
                options=options,
                outputs=outputs,
                comparators=comps,
                tolerance=TOL,
                generator=GENERATOR,
                recipe=recipe,
                notes="GLM/discrete fit: parameters, standard errors, z/t values, p-values, fitted means, log-likelihood, AIC/BIC.",
            )
        )

    xl = np.array([-3.0, -2.0, -1.5, -1.0, 1.0, 1.5, 2.0, 3.0])
    yl = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0])
    lres = sm.Logit(yl, sm.add_constant(xl, has_constant="add")).fit(disp=False, tol=1e-10, maxiter=200)
    add_glm("logit_overlap", "statsmodels.api.Logit", "logit", {"X": arr(xl.reshape(-1, 1), "f64"), "y": arr(yl, "f64")}, {"add_intercept": True, "tol": 1e-10, "max_iter": 100}, lres, "sm.Logit(y, sm.add_constant(x)).fit(disp=False, tol=1e-10, maxiter=200) on non-separable 8x1 data.", include_deviance=False)

    xp = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    yp = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0])
    pres = sm.Poisson(yp, sm.add_constant(xp, has_constant="add")).fit(disp=False, tol=1e-10, maxiter=200)
    add_glm("poisson_log_link", "statsmodels.api.Poisson", "poisson", {"X": arr(xp.reshape(-1, 1), "f64"), "y": arr(yp, "f64")}, {"add_intercept": True, "tol": 1e-10, "max_iter": 100}, pres, "sm.Poisson(y, sm.add_constant(x)).fit(disp=False, tol=1e-10, maxiter=200) on nonnegative count data.", include_deviance=False)

    def add_general_glm(
        case: str,
        fn: str,
        op: str,
        inputs: dict[str, Any],
        options: dict[str, Any],
        res: Any,
        recipe: str,
        tol: dict[str, float] = TOL,
    ) -> None:
        outputs = {
            "params": arr(np.asarray(res.params), "f64"),
            "bse": arr(np.asarray(res.bse), "f64"),
            "zvalues": arr(np.asarray(res.tvalues), "f64"),
            "pvalues": arr(np.asarray(res.pvalues), "f64"),
            "fitted": arr(np.asarray(res.fittedvalues), "f64"),
            "pearson_residuals": arr(np.asarray(res.resid_pearson), "f64"),
            "deviance_residuals": arr(np.asarray(res.resid_deviance), "f64"),
            "nobs": int(res.nobs),
            "df_resid": int(res.df_resid),
            "llf": scalar(float(res.llf), "f64"),
            "aic": scalar(float(res.aic), "f64"),
            "bic": scalar(float(res.bic_llf), "f64"),
            "deviance": scalar(float(res.deviance), "f64"),
            "scale": scalar(float(res.scale), "f64"),
        }
        comps = {}
        for k in outputs:
            if k in INT_KEYS:
                comps[k] = {"kind": "int_exact"}
            else:
                comps[k] = {"kind": "close", **tol}
        out.append(
            make_fixture(
                id=f"statsmodels/{case}",
                upstream_package="statsmodels",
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
                notes="Fisher-scoring IRLS general GLM parity: params, bse, z, p, fitted, Pearson/deviance residuals, llf, deviance, scale, AIC, BIC (-2*llf + k*ln(n)).",
            )
        )

    # 1. Gaussian / Identity
    r_gauss = sm.GLM(y, sm.add_constant(X, has_constant="add"), family=sm.families.Gaussian(sm.families.links.Identity())).fit(scale="dev", tol=1e-12, maxiter=200)
    add_general_glm(
        "glm_gaussian_identity",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(X, "f64"), "y": arr(y, "f64")},
        {"family": "Gaussian", "link": "Identity", "add_intercept": True, "tol": 1e-10, "max_iter": 100},
        r_gauss,
        "sm.GLM(y, sm.add_constant(X), family=Gaussian(Identity())).fit(scale='dev', tol=1e-12, maxiter=200).",
    )

    # 2. Binomial / Logit (10x2 binary overlap)
    xb_2d = np.array(
        [
            [-2.5, 0.5],
            [-1.8, -0.4],
            [-1.2, 1.1],
            [-0.5, -0.8],
            [0.3, 0.9],
            [0.9, -0.6],
            [1.6, 0.4],
            [2.1, -1.0],
            [2.7, 0.8],
            [-0.8, 0.2],
        ],
        dtype=np.float64,
    )
    yb_bin = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    r_bin_logit = sm.GLM(yb_bin, sm.add_constant(xb_2d, has_constant="add"), family=sm.families.Binomial(sm.families.links.Logit())).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_binomial_logit",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xb_2d, "f64"), "y": arr(yb_bin, "f64")},
        {"family": "Binomial", "link": "Logit", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_bin_logit,
        "sm.GLM(y, sm.add_constant(X), family=Binomial(Logit())).fit(tol=1e-13, maxiter=200) on 10x2 binary overlap response.",
    )

    # 3. Binomial / Probit via Glm and via Probit struct
    r_bin_probit = sm.GLM(yb_bin, sm.add_constant(xb_2d, has_constant="add"), family=sm.families.Binomial(sm.families.links.Probit())).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_binomial_probit",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xb_2d, "f64"), "y": arr(yb_bin, "f64")},
        {"family": "Binomial", "link": "Probit", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_bin_probit,
        "sm.GLM(y, sm.add_constant(X), family=Binomial(Probit())).fit(tol=1e-13, maxiter=200) on 10x2 binary overlap response.",
        tol={"rtol": 1e-7, "atol": 1e-8},
    )

    r_probit_bin = sm.GLM(yl, sm.add_constant(xl, has_constant="add"), family=sm.families.Binomial(sm.families.links.Probit())).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "probit_overlap",
        "statsmodels.api.GLM",
        "probit",
        {"X": arr(xl.reshape(-1, 1), "f64"), "y": arr(yl, "f64")},
        {"add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_probit_bin,
        "sm.GLM(y, sm.add_constant(x), family=Binomial(Probit())).fit(tol=1e-13, maxiter=200) Fisher-scoring probit on 8x1 binary overlap data.",
        tol={"rtol": 1e-7, "atol": 1e-8},
    )

    # 4. Poisson / Log via Glm
    r_pois_glm = sm.GLM(yp, sm.add_constant(xp, has_constant="add"), family=sm.families.Poisson(sm.families.links.Log())).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_poisson_log",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xp.reshape(-1, 1), "f64"), "y": arr(yp, "f64")},
        {"family": "Poisson", "link": "Log", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_pois_glm,
        "sm.GLM(y, sm.add_constant(x), family=Poisson(Log())).fit(tol=1e-13, maxiter=200).",
    )

    # 5. Gamma / Log
    xg = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    yg = np.array([1.0, 1.2, 1.8, 2.7, 3.9, 5.8, 8.1], dtype=np.float64)
    r_gamma = sm.GLM(yg, sm.add_constant(xg, has_constant="add"), family=sm.families.Gamma(sm.families.links.Log())).fit(scale="dev", tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_gamma_log",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xg.reshape(-1, 1), "f64"), "y": arr(yg, "f64")},
        {"family": "Gamma", "link": "Log", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_gamma,
        "sm.GLM(y, sm.add_constant(x), family=Gamma(Log())).fit(scale='dev', tol=1e-13, maxiter=200).",
    )

    # 6. InverseGaussian / InverseSquared (canonical link)
    xig = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    yig = np.array([2.1, 1.6, 1.3, 1.1, 0.98, 0.88, 0.8], dtype=np.float64)
    r_ig = sm.GLM(yig, sm.add_constant(xig, has_constant="add"), family=sm.families.InverseGaussian(sm.families.links.InverseSquared())).fit(scale="dev", tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_inverse_gaussian",
        "statsmodels.api.GLM",
        "glm",
        {"X": arr(xig.reshape(-1, 1), "f64"), "y": arr(yig, "f64")},
        {"family": "InverseGaussian", "link": "Inverse", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_ig,
        "sm.GLM(y, sm.add_constant(x), family=InverseGaussian(InverseSquared())).fit(scale='dev', tol=1e-13, maxiter=200).",
    )

    # 7. NegativeBinomial / Log (NB2 with fixed alpha = 0.5)
    xnb = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=np.float64)
    ynb = np.array([1.0, 2.0, 1.0, 7.0, 3.0, 12.0, 6.0, 20.0], dtype=np.float64)
    r_nb = sm.GLM(ynb, sm.add_constant(xnb, has_constant="add"), family=sm.families.NegativeBinomial(link=sm.families.links.Log(), alpha=0.5)).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_negative_binomial_log",
        "statsmodels.api.GLM",
        "negative_binomial",
        {"X": arr(xnb.reshape(-1, 1), "f64"), "y": arr(ynb, "f64")},
        {"add_intercept": True, "alpha": 0.5, "tol": 1e-12, "max_iter": 200},
        r_nb,
        "sm.GLM(y, sm.add_constant(x), family=NegativeBinomial(Log(), alpha=0.5)).fit(tol=1e-13, maxiter=200).",
        tol={"rtol": 1e-7, "atol": 1e-8},
    )

    # 8. Poisson / Log with offset and exposure
    off = np.array([0.1, -0.1, 0.2, 0.0, -0.2, 0.1, 0.0, 0.15], dtype=np.float64)
    exp_vec = np.array([1.0, 1.5, 1.0, 2.0, 2.0, 3.0, 2.5, 4.0], dtype=np.float64)
    r_oe = sm.GLM(
        ynb,
        sm.add_constant(xnb, has_constant="add"),
        family=sm.families.Poisson(sm.families.links.Log()),
        offset=off,
        exposure=exp_vec,
    ).fit(tol=1e-13, maxiter=200)
    add_general_glm(
        "glm_poisson_offset_exposure",
        "statsmodels.api.GLM",
        "glm_offset",
        {"X": arr(xnb.reshape(-1, 1), "f64"), "y": arr(ynb, "f64"), "offset": arr(off, "f64"), "exposure": arr(exp_vec, "f64")},
        {"family": "Poisson", "link": "Log", "add_intercept": True, "tol": 1e-12, "max_iter": 200},
        r_oe,
        "sm.GLM(y, sm.add_constant(x), family=Poisson(Log()), offset=offset, exposure=exposure).fit(tol=1e-13, maxiter=200).",
    )

    def add_sm_case(
        case: str,
        fn: str,
        op: str,
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        recipe: str,
        options: dict[str, Any] | None = None,
        int_keys: set[str] | None = None,
        tol: dict[str, float] = TOL,
    ) -> None:
        int_keys = int_keys or set()
        comps = {k: ({"kind": "int_exact"} if k in int_keys else {"kind": "close", **tol}) for k in outputs}
        out.append(
            make_fixture(
                id=f"statsmodels/{case}",
                upstream_package="statsmodels",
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
                notes="Wave 2 statsmodels 0.15.0 parity oracle for bml.statsmodels.",
            )
        )

    # 9. OLS influence diagnostics: leverage, internal/external studentized residuals, Cook's D.
    ols_inf = sm.OLS(y, Xd).fit()
    infl = ols_inf.get_influence()
    add_sm_case(
        "diagnostics_influence",
        "statsmodels.stats.outliers_influence.OLSInfluence",
        "diagnostics_influence",
        {"X": arr(X, "f64"), "y": arr(y, "f64")},
        {
            "leverage": arr(np.asarray(infl.hat_matrix_diag), "f64"),
            "standardized_residuals": arr(np.asarray(infl.resid_studentized_internal), "f64"),
            "studentized_residuals": arr(np.asarray(infl.resid_studentized_external), "f64"),
            "cooks_distance": arr(np.asarray(infl.cooks_distance[0]), "f64"),
        },
        "OLS(y, add_constant(X)).fit().get_influence() leverage, standardized/studentized residuals, Cook's distance.",
        options={"add_intercept": True},
    )

    # 10. Durbin-Watson, Jarque-Bera, Breusch-Pagan, and VIF.
    resid_ols = np.asarray(ols_inf.resid)
    dw_val = float(durbin_watson(resid_ols))
    jb_stat, jb_pval, jb_skew, jb_kurt = jarque_bera(resid_ols)
    bp_lm, bp_lmp, bp_f, bp_fp = het_breuschpagan(resid_ols, Xd)
    vif_vals = np.array([variance_inflation_factor(Xd, j + 1) for j in range(X.shape[1])], dtype=np.float64)
    add_sm_case(
        "diagnostics_dw_jb_bp_vif",
        "statsmodels.stats.diagnostic.het_breuschpagan",
        "diagnostics_dw_jb_bp_vif",
        {"X": arr(X, "f64"), "y": arr(y, "f64")},
        {
            "durbin_watson": scalar(dw_val, "f64"),
            "jb_stat": scalar(float(jb_stat), "f64"),
            "jb_pvalue": scalar(float(jb_pval), "f64"),
            "jb_skew": scalar(float(jb_skew), "f64"),
            "jb_kurtosis": scalar(float(jb_kurt), "f64"),
            "bp_lm": scalar(float(bp_lm), "f64"),
            "bp_lm_pvalue": scalar(float(bp_lmp), "f64"),
            "bp_fvalue": scalar(float(bp_f), "f64"),
            "bp_f_pvalue": scalar(float(bp_fp), "f64"),
            "vif": arr(vif_vals, "f64"),
        },
        "durbin_watson, jarque_bera, het_breuschpagan, and variance_inflation_factor on 8x3 linear_data.",
        options={"add_intercept": True},
    )

    # 11. Heteroscedasticity-consistent HC0..HC3 covariance & standard errors.
    hc0 = sm.OLS(y, Xd).fit(cov_type="HC0")
    hc1 = sm.OLS(y, Xd).fit(cov_type="HC1")
    hc2 = sm.OLS(y, Xd).fit(cov_type="HC2")
    hc3 = sm.OLS(y, Xd).fit(cov_type="HC3")
    add_sm_case(
        "diagnostics_hc0_to_hc3",
        "statsmodels.regression.linear_model.OLSResults.get_robustcov_results",
        "diagnostics_hc",
        {"X": arr(X, "f64"), "y": arr(y, "f64")},
        {
            "hc0_cov": arr(np.asarray(hc0.cov_params()), "f64"),
            "hc3_cov": arr(np.asarray(hc3.cov_params()), "f64"),
            "hc0_bse": arr(np.asarray(hc0.bse), "f64"),
            "hc1_bse": arr(np.asarray(hc1.bse), "f64"),
            "hc2_bse": arr(np.asarray(hc2.bse), "f64"),
            "hc3_bse": arr(np.asarray(hc3.bse), "f64"),
        },
        "OLS(y, add_constant(X)).fit(cov_type='HC0'..'HC3') sandwich covariances and standard errors.",
        options={"add_intercept": True},
    )

    # 12. Huber RLM with uncentered MAD scale and Huber H1 covariance.
    x_rlm = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0]], dtype=np.float64)
    y_rlm = np.array([2.1, 3.9, 6.2, 8.0, 9.8, 12.1, 25.0, 16.0], dtype=np.float64)
    rlm_res = sm.RLM(y_rlm, sm.add_constant(x_rlm, has_constant="add"), M=sm.robust.norms.HuberT(t=1.345)).fit(
        maxiter=100,
        tol=1e-12,
        scale_est="mad",
        cov="H1",
    )
    add_sm_case(
        "rlm_huber_mad",
        "statsmodels.api.RLM",
        "rlm_huber",
        {"X": arr(x_rlm, "f64"), "y": arr(y_rlm, "f64")},
        {
            "params": arr(np.asarray(rlm_res.params), "f64"),
            "bse": arr(np.asarray(rlm_res.bse), "f64"),
            "zvalues": arr(np.asarray(rlm_res.tvalues), "f64"),
            "pvalues": arr(np.asarray(rlm_res.pvalues), "f64"),
            "fitted": arr(np.asarray(rlm_res.fittedvalues), "f64"),
            "residuals": arr(np.asarray(rlm_res.resid), "f64"),
            "weights": arr(np.asarray(rlm_res.weights), "f64"),
            "scale": scalar(float(rlm_res.scale), "f64"),
            "nobs": int(rlm_res.nobs),
            "df_resid": int(rlm_res.df_resid),
        },
        "sm.RLM(y, add_constant(X), M=HuberT(1.345)).fit(tol=1e-12, scale_est=MAD(center=0.0), cov='H1') with outlier at index 6.",
        options={"add_intercept": True, "huber_t": 1.345, "max_iter": 100, "tol": 1e-12},
        int_keys={"nobs", "df_resid"},
        tol={"rtol": 1e-7, "atol": 1e-8},
    )

    # 13. AutoReg AR(2) with constant + 4-step recursive forecasts.
    y_ar = np.array([1.2, 1.8, 2.5, 2.1, 2.9, 3.4, 3.1, 3.9, 4.2, 4.0, 4.8, 5.1], dtype=np.float64)
    ar_res = AutoReg(y_ar, lags=2, trend="c").fit()
    ols_ar = sm.OLS(y_ar[2:], np.column_stack([np.ones(len(y_ar) - 2), y_ar[1:-1], y_ar[:-2]])).fit()
    ar_fc = np.asarray(ar_res.predict(start=len(y_ar), end=len(y_ar) + 3), dtype=np.float64)
    add_sm_case(
        "autoreg_ar2_forecast",
        "statsmodels.tsa.ar_model.AutoReg",
        "autoreg",
        {"y": arr(y_ar, "f64")},
        {
            "params": arr(np.asarray(ar_res.params), "f64"),
            "bse": arr(np.asarray(ols_ar.bse), "f64"),
            "tvalues": arr(np.asarray(ols_ar.tvalues), "f64"),
            "pvalues": arr(np.asarray(ols_ar.pvalues), "f64"),
            "fitted": arr(np.asarray(ar_res.fittedvalues), "f64"),
            "residuals": arr(np.asarray(ar_res.resid), "f64"),
            "nobs": int(ar_res.nobs),
            "df_resid": int(ar_res.df_resid),
            "loglik": scalar(float(ols_ar.llf), "f64"),
            "aic": scalar(float(ols_ar.aic), "f64"),
            "bic": scalar(float(ols_ar.bic), "f64"),
            "forecast": arr(ar_fc, "f64"),
        },
        "AutoReg(y, lags=2, trend='c') conditional OLS fit and 4-step recursive forecast.",
        options={"lags": 2, "steps": 4},
        int_keys={"nobs", "df_resid"},
    )

    # 14. SimpleExpSmoothing and Holt fixed-parameter fits & forecasts.
    ses_res = SimpleExpSmoothing(y_ar, initialization_method="known", initial_level=float(y_ar[0])).fit(
        smoothing_level=0.35,
        optimized=False,
    )
    holt_res = Holt(
        y_ar,
        initialization_method="known",
        initial_level=float(2.0 * y_ar[0] - y_ar[1]),
        initial_trend=float(y_ar[1] - y_ar[0]),
    ).fit(smoothing_level=0.4, smoothing_trend=0.2, optimized=False)
    add_sm_case(
        "exp_smoothing_ses_and_holt",
        "statsmodels.tsa.holtwinters.Holt",
        "exp_smoothing",
        {"y": arr(y_ar, "f64")},
        {
            "ses_fitted": arr(np.asarray(ses_res.fittedvalues), "f64"),
            "ses_sse": scalar(float(ses_res.sse), "f64"),
            "ses_forecast": arr(np.asarray(ses_res.forecast(3)), "f64"),
            "holt_fitted": arr(np.asarray(holt_res.fittedvalues), "f64"),
            "holt_sse": scalar(float(holt_res.sse), "f64"),
            "holt_forecast": arr(np.asarray(holt_res.forecast(3)), "f64"),
        },
        "SimpleExpSmoothing(alpha=0.35) and Holt(alpha=0.4, beta=0.2) fitted values, SSE, and 3-step forecasts.",
        options={"ses_alpha": 0.35, "holt_alpha": 0.4, "holt_beta": 0.2, "steps": 3},
    )

    # 15. Classical seasonal_decompose (Additive and Multiplicative, even period=4).
    t_idx = np.arange(12, dtype=np.float64)
    seas_pat = np.array([1.5, -0.5, -1.2, 0.2] * 3, dtype=np.float64)
    y_sadd = 10.0 + 0.5 * t_idx + seas_pat + np.array([0.1, -0.05, 0.02, -0.08, 0.04, -0.02, 0.06, -0.04, 0.01, -0.03, 0.05, -0.01])
    y_smul = (10.0 + 0.4 * t_idx) * np.array([1.2, 0.9, 0.8, 1.1] * 3, dtype=np.float64)
    sd_add = seasonal_decompose(y_sadd, model="additive", period=4)
    sd_mul = seasonal_decompose(y_smul, model="multiplicative", period=4)
    add_sm_case(
        "seasonal_decompose_add_mul",
        "statsmodels.tsa.seasonal.seasonal_decompose",
        "seasonal_decompose",
        {"y_add": arr(y_sadd, "f64"), "y_mul": arr(y_smul, "f64")},
        {
            "add_trend_inner": arr(np.asarray(sd_add.trend[2:10]), "f64"),
            "add_seasonal": arr(np.asarray(sd_add.seasonal), "f64"),
            "add_resid_inner": arr(np.asarray(sd_add.resid[2:10]), "f64"),
            "mul_trend_inner": arr(np.asarray(sd_mul.trend[2:10]), "f64"),
            "mul_seasonal": arr(np.asarray(sd_mul.seasonal), "f64"),
            "mul_resid_inner": arr(np.asarray(sd_mul.resid[2:10]), "f64"),
        },
        "seasonal_decompose(period=4, model='additive' & 'multiplicative') centered 2x4 MA trend, seasonal, and interior residuals.",
        options={"period": 4, "inner_start": 2, "inner_end": 10},
    )

    # 16. Sample ACF, PACF (Yule-Walker 'ywm'), and Ljung-Box Q statistics/p-values.
    y_ts = np.array([1.2, 2.1, 1.5, 2.4, 1.8, 2.7, 2.0, 2.9, 2.2, 3.1, 2.5, 3.3, 2.7, 3.5], dtype=np.float64)
    acf_v = acf(y_ts, nlags=5, fft=False)
    pacf_v = pacf(y_ts, nlags=5, method="ywm")
    lb_df = acorr_ljungbox(y_ts, lags=4)
    add_sm_case(
        "tsa_acf_pacf_ljung_box",
        "statsmodels.tsa.stattools.acf",
        "acf_pacf_ljung_box",
        {"y": arr(y_ts, "f64")},
        {
            "acf": arr(np.asarray(acf_v), "f64"),
            "pacf": arr(np.asarray(pacf_v), "f64"),
            "lb_stat": arr(lb_df["lb_stat"].to_numpy(dtype=np.float64), "f64"),
            "lb_pvalue": arr(lb_df["lb_pvalue"].to_numpy(dtype=np.float64), "f64"),
        },
        "acf(y, nlags=5, fft=False), pacf(y, nlags=5, method='ywm'), and acorr_ljungbox(y, lags=4).",
        options={"nlags": 5, "lb_lags": 4},
    )

    # 17. Augmented Dickey-Fuller (ADF) unit-root test statistic (`c` and `ct`).
    adf_c = adfuller(y_ts, maxlag=1, autolag=None, regression="c", result_object=False)
    adf_ct = adfuller(y_ts, maxlag=1, autolag=None, regression="ct", result_object=False)
    add_sm_case(
        "tsa_adfuller_const",
        "statsmodels.tsa.stattools.adfuller",
        "adfuller",
        {"y": arr(y_ts, "f64")},
        {
            "c_stat": scalar(float(adf_c[0]), "f64"),
            "c_used_lag": int(adf_c[2]),
            "c_nobs": int(adf_c[3]),
            "ct_stat": scalar(float(adf_ct[0]), "f64"),
            "ct_used_lag": int(adf_ct[2]),
            "ct_nobs": int(adf_ct[3]),
        },
        "adfuller(y, maxlag=1, autolag=None, regression='c' & 'ct') OLS t-statistics and effective sample counts.",
        options={"lags": 1},
        int_keys={"c_used_lag", "c_nobs", "ct_used_lag", "ct_nobs"},
    )

    # 18. Kaplan-Meier survival estimator with tied events/censoring and Greenwood standard errors.
    km_dur = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 6.0, 8.0, 9.0], dtype=np.float64)
    km_evt = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    km_queries = np.array([0.5, 1.0, 2.5, 4.0, 6.0, 8.5], dtype=np.float64)
    sf = SurvfuncRight(km_dur, km_evt)
    step_vals = np.array([1.0 if q < sf.surv_times[0] else float(sf.surv_prob[np.searchsorted(sf.surv_times, q, side="right") - 1]) for q in km_queries])
    med_idx = int(np.where(sf.surv_prob <= 0.5 + 1e-12)[0][0])
    add_sm_case(
        "kaplan_meier_right_censored",
        "statsmodels.duration.survfunc.SurvfuncRight",
        "kaplan_meier",
        {"durations": arr(km_dur, "f64"), "events": arr(km_evt, "f64"), "queries": arr(km_queries, "f64")},
        {
            "event_times": arr(np.asarray(sf.surv_times, dtype=np.float64), "f64"),
            "event_survival": arr(np.asarray(sf.surv_prob, dtype=np.float64), "f64"),
            "event_bse": arr(np.asarray(sf.surv_prob_se, dtype=np.float64), "f64"),
            "event_at_risk": arr(np.asarray(sf.n_risk, dtype=np.float64), "f64"),
            "event_counts": arr(np.asarray(sf.n_events, dtype=np.float64), "f64"),
            "step_curve": arr(step_vals, "f64"),
            "median_survival": scalar(float(sf.surv_times[med_idx]), "f64"),
        },
        "SurvfuncRight(durations, events) Kaplan-Meier survival probabilities, Greenwood SE, risk sets, step evaluation, and median.",
    )
    return out


def main() -> int:
    count = write_module_fixtures("statsmodels", build())
    print(f"[statsmodels] wrote {count} fixtures (statsmodels {VERSION})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
