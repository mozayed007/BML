# `bml.sci` scorecard

- Upstream reference: SciPy (`scipy.special`, `scipy.stats`, `scipy.integrate`, `scipy.optimize`, `scipy.interpolate`, `scipy.fft`, `scipy.signal`, `scipy.spatial`, `scipy.sparse`).
- Pinned oracle versions: SciPy `1.18.1` and NumPy `2.5.5` (`reference/.venv`).
- Blood package state: built with **40 passing unit tests** and **48 passing SciPy/NumPy cassettes** (`sci/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Because Blood 0.0.19 closures are call-site literals that cannot be stored inside structs, `bml.sci` exposes both higher-order call-site functions (`brentq`, `minimize_scalar_golden`, `nelder_mead`, `quad`, `solve_ivp_rk4`) and storable closed specification enums (`ScalarFn`, `OdeSystem`) where needed. FFT supports exact radix-2 Cooley-Tukey and general non-power-of-two lengths via Bluestein's chirp-z algorithm.

## API families

| API family | Status | Implementation | Oracle evidence (48 cassettes) |
| --- | --- | --- | --- |
| Special & incomplete functions (`sigmoid`, `softplus`, `log_sigmoid`, `lgamma`, `lbeta`, `logsumexp`, `softmax`, `log_softmax`, `normal_{pdf,cdf,ppf,logcdf}`, regularized incomplete beta/gamma, Student-t/chi2/F CDF & PPF) | adapted | built | 12 cassettes pass (`expit_basic`, `softplus_basic`, `logsumexp_basic`, `softmax_basic`, `log_softmax_basic`, `gammaln_basic`, `normal_{pdf,cdf,ppf,logcdf}_basic`, `incomplete_beta_gamma`, `student_t_chi2_f_dists`) |
| Probability distributions (`Normal`, `StudentT`, `ChiSquare`, `Exponential`, `GammaDist`, `BetaDist`, `PoissonDist`, `BinomialDist`) & descriptive stats (`describe`, `quantile`, `covariance`, `correlation`, `zscore`) | adapted | built (`pdf`/`pmf`, `logpdf`/`logpmf`, `cdf`, `ppf`, `mean`, `var`, `SplitMix64` `sample`) | 6 cassettes pass (`dist_student_t_and_chisquare`, `dist_expon_gamma_beta`, `dist_poisson_and_binomial`, `describe_basic`, `quantile_linear`, `covariance_correlation`) |
| Hypothesis tests (`ttest_1samp`, `ttest_ind` Student/Welch, `chi2_contingency`, `ks_1samp`, `mannwhitneyu`) | adapted | built | 3 cassettes pass (`hypothesis_ttest_1samp_and_ind`, `hypothesis_chi2_contingency`, `hypothesis_ks_1samp_and_mannwhitneyu`) |
| Integration & ODEs (`integrate_trapezoid`, `cumulative_trapezoid`, `integrate_simpson`, adaptive `quad`/`quad_fn`, `solve_ivp_rk4`) | adapted | built | 4 cassettes pass (`integrate_trapezoid_nonuniform`, `integrate_simpson_uniform`, `quad_adaptive_simpson`, `solve_ivp_rk4_systems`) |
| Optimization & root finding (`brentq`/`brentq_fn`, `minimize_scalar_golden`, `nelder_mead`, SVD `least_squares`) | adapted | built | 5 cassettes pass (`brentq_roots`, `minimize_scalar_golden_quartic`, `nelder_mead_quadratic_2d`, `least_squares_overdetermined`, `least_squares_underdetermined`) |
| Interpolation & polynomial fit (`interp_linear`, `interp1d_linear` with boundary modes, `CubicSpline` natural/not-a-knot/clamped + derivatives, `polyfit_eval`) | adapted | built | 4 cassettes pass (`interp_linear_interior`, `interp1d_linear_boundaries`, `cubic_spline_natural_and_not_a_knot`, `polyfit_eval_deg2`) |
| FFT & convolution (`Complex`, `fft_complex`, `ifft_complex`, `fft`, `ifft_real`, `fft_magnitudes`, `convolve`) | parity | built (radix-2 + Bluestein arbitrary-N) | 4 cassettes pass (`fft_complex_4`, `fft_pow2_8`, `fft_nonpow2_6`, `convolve_full`) |
| Signal processing (`convolve_mode`, `correlate`, `hann`/`hamming`/`blackman`, IIR/FIR `lfilter`, `periodogram`, `welch`) | adapted | built | 4 cassettes pass (`signal_convolve_correlate_modes`, `signal_windows_hann_hamming_blackman`, `signal_lfilter_iir`, `signal_periodogram_and_welch`) |
| Sparse CSR matrices & iterative solvers (`Csr` from COO/dense, transpose, add/sub, matvec, matmat, `solve_cg`) | adapted | built | 4 cassettes pass (`csr_from_coo_canonical`, `csr_transpose_arith`, `csr_matvec_matmat`, `csr_solve_cg`) |
| Spatial distances & neighbor search (`pdist`, `squareform`, `cdist`, `spatial_knn` across Euclidean/Manhattan/Cosine/Chebyshev) | adapted | built | 2 cassettes pass (`spatial_pdist_cdist_metrics`, `spatial_knn_euclidean_manhattan`) |
| Multidimensional `ndimage` filtering, LP/MIP (`linprog`), stiff implicit BDF ODEs | pending | not started | none yet |

## Explicit exclusions

- Cython, `LowLevelCallable`, Fortran/C ABI wrappers, and compiled extension internals.
- Storable heap-allocated closures in structs (replaced by call-site closures and closed `ScalarFn`/`OdeSystem` enums).
- Object arrays, deprecated legacy SciPy aliases, plotting, and formatted repr parity.
