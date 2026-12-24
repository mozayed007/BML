# `bml.ml` scorecard

- Upstream reference: `scikit-learn` (`1.10.0`), with SciPy (`1.18.1`) and NumPy (`2.5.5`).
- Pinned oracle versions: scikit-learn `1.10.0`, SciPy `1.18.1`, and NumPy `2.5.5` (`reference/.venv`).
- Blood package state: built across Stage 1 and Stage 4 (waves 2 and 3) with **116 passing unit tests** and **52 passing oracle cassettes** (`preprocessing` 6, `linear` 6, `logistic` 2, `metrics` 5, `selection` 2, `pipeline` 2, `ml` 29).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Linear and coordinate-descent models compare fitted coefficients, intercepts, and predictions. Binary logistic and SMO SVM classifiers compare predicted classes, probabilities / decision values, and objective consistency. PCA canonicalizes component loading signs (largest absolute entry positive). Tree, ensemble, and stochastic estimators use explicit `SplitMix64` seeds for deterministic Blood execution and are checked on invariants and bit-identical sealed reloads.

## API families

| API family | Status | Implementation | Oracle evidence (52 cassettes) |
| --- | --- | --- | --- |
| Stage 1 linear & binary logistic (`LinearRegression`, `Ridge`, `LogisticRegression`) | adapted | built (normal-equation/Cholesky linear & ridge, damped Newton binary logistic) | 8 cassettes pass (`linear/*` 6, `logistic/*` 2) |
| Regularized, robust, and SGD linear models (`Lasso`, `ElasticNet`, `HuberRegressor`, `SGDClassifier`, `SGDRegressor`, stepwise forward helper) | adapted | built (cyclic coordinate descent for Lasso/ElasticNet, IRLS Huber, deterministic epoch SGD) | `lasso_alpha0p1_intercept`, `elastic_net_alpha0p1_l1r0p5` pass + `sparse_linear_tests.blood` |
| Preprocessing & imputation (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, `SimpleImputer`, `OneHotEncoder`, `PolynomialFeatures`) | adapted | built | 11 cassettes pass (`preprocessing/*` 6, `min_max_scaler`, `robust_scaler`, `simple_imputer_strategies`, `one_hot_encoder_unknown_and_drop`, `polynomial_features_deg2_and_inter`) |
| Feature selection (`VarianceThreshold`, `SelectKBest` ANOVA F / chi2, `RFE`) | adapted | built | 4 cassettes pass (`variance_threshold`, `select_k_best_f_classif`, `select_k_best_chi2`, `rfe_linear_regression`) |
| Workflow, CV, and hyperparameter search (`Pipeline`, `train_test_split`, `KFold`, `StratifiedKFold`, `cross_val_score`, `GridSearchCV`) | adapted | built | 6 cassettes pass (`pipeline/*` 2, `selection/*` 2, `kfold_3_no_shuffle`, `cross_val_and_grid_search_cv`) |
| Regression & classification metrics (`accuracy_score`, `mean_squared_error`, `mean_absolute_error`, `r2_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `log_loss`, `roc_auc_score`) | parity | built (binary & multiclass macro/micro/weighted PRF, tie-aware trapezoidal ROC AUC) | 9 cassettes pass (`metrics/*` 5, `confusion_matrix_multiclass`, `prf_binary_and_multiclass`, `log_loss_and_mae`, `roc_auc_with_ties`) |
| Neighbors & naive Bayes (`KNeighborsClassifier`, `KNeighborsRegressor`, `GaussianNB`, `MultinomialNB`, `BernoulliNB`) | parity | built | 5 cassettes pass (`knn_classifier`, `knn_regressor`, `gaussian_nb`, `multinomial_nb`, `bernoulli_nb`) |
| Support vector machines & Gaussian processes (`SvmClassifier` SMO with Linear/RBF/Polynomial/Sigmoid `Kernel`, `SvmRegressor`, RBF `GaussianProcessRegressor` with posterior std & log marginal likelihood) | adapted | built | 3 cassettes pass (`svm_classifier_linear`, `svm_classifier_rbf`, `gaussian_process_rbf`) |
| Decision trees & ensembles (`DecisionTreeClassifier`, `DecisionTreeRegressor`, `BaggingClassifier`/`Regressor`, `RandomForestClassifier`/`Regressor`, SAMME `AdaBoostClassifier`, `GradientBoostingRegressor`) | adapted | built (CART Gini/entropy/MSE + `SplitMix64` bootstrap/feature subsampling) | 2 cassettes pass (`decision_tree_classifier`, `decision_tree_regressor`) + 17+ ensemble unit tests |
| Clustering, decomposition, mixture, and calibration (`KMeans`, `PCA`, `GaussianMixture` EM full/diag, PAVA `IsotonicRegression`) | adapted | built | 2 cassettes pass (`pca_two_components`, `isotonic_regression_pava`) + `KMeans` & `GaussianMixture` unit tests |
| Sealed model persistence (`BMML` v1, `BMS4` v1, `BMW3` v1 inside `BML1` CRC-32 envelope) | adapted | built for `FittedScaler`, `FittedLinear`, `FittedLogistic`, `FittedPipeline`, `FittedKMeans`, `FittedPCA`, `FittedGaussianNB`, KNN, CART trees, Multinomial/Bernoulli NB, SVM/SVR, Bagging, RandomForest, AdaBoost, GBR, and GP | `codec_tests`, `stage4_codec_tests`, `wave3_codec_tests` + conformance & `bml.examples` bit-identical reload checks |
| Manifold learning (`TSNE`, `UMAP`), spectral/DBSCAN clustering, multiclass OvR/softmax logistic & SVM wrappers, text TF-IDF | pending | not started | none yet |

## Explicit exclusions

- Python callables, duck-typed custom estimators, `joblib`/pickle serialization, and `loky` multiprocessing.
- `set_output` pandas/polars wrappers, network dataset fetchers, plotting, and estimator repr/tag parity.
