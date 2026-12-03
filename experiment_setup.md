# IS507 Experiment Setup (`run_benchmark.py`)

| Category | Parameter | Default | Details / CLI Override |
| :--- | :--- | :--- | :--- |
| **Synthetic DGP** | Generator | `causalscience.BDSCM` (`0.1.0a22`) | Back-door SCM with exact ground-truth $\mu_0, \mu_1, e$ |
| | Covariate dim ($d_X$) | `25` | Continuous (`parametric`); `--dx 5 10 25` ($d_X \ge 2$) |
| | Covariate dist. & roles | `gaussian_copula`, all confounders | Per-column random `normal/uniform/beta/laplace/student_t` (rank 2–3, $\alpha \in [0.2, 0.8]$); `x_role_probs=(1,0,0,0)` |
| | Treatment overlap ($m$) | `0.05` | `propensity_margin_range=(m, m)`, $e(x) \in [m, 1-m]$; `--overlap 0.01 0.05` ($0 < m < 0.5$) |
| | Treatment mechanism | `random` | Per-seed uniform over `logistic`, `decision_tree` (d=3), `neural_network` (tanh), `independent` ($p=0.5$) |
| | Effect heterogeneity (`mode`) | `joint`, `separate`, `null` | `family="gaussian"`, 1-layer random NN (`hidden=16`): shared $(A,X)$ / two arm NNs (`separate_effect_scale_range=(1,1)`) / $\mu_0=\mu_1$; `--modes` |
| | Outcome noise | `BDSCM` default | `noise_std ~ LogU(0.1, 3.0)`, random `normal/laplace/student_t/skew_normal`, 50% heteroscedastic |
| | Sample size ($n_{\text{tr}} / n_{\text{te}}$) | `32, 128, 512, 2048, 8192` / `500` | Disjoint `sample_episode`, $\ge 2$ units/arm guaranteed; `--n-train`, `--n-test` |
| | Seeds | `10` (`0..9`) | 1 new SCM (`task_seed=seed`) per seed; `--seeds` ($\ge 1$) |
| **IHDP** | Dataset & split | IHDP-10 (`d=25`, 747 rows), 90/10 | `AMLab-Amsterdam/CEVAE` (6 cont. + 19 bin.), stratified `n_tr=672 / n_te=75`, 10 reps; `--ihdp {include,only,skip}`, `--ihdp-reps` |
| **Learners** | Meta-learners | `S`, `T`, `PW`, `DR` | Unified `XGBRegressor` / `XGBClassifier` (`n_estimators=50, max_depth=3, lr=0.1, reg_lambda=1.0`) |
| | Cross-fitting | Stratified `K=2` | Fixed 2-fold across all $n$; `PW` and `DR` share identical out-of-fold nuisances |
| | Propensity clip | `overlap` (BDSCM) / `0.05` (IHDP) | Applied to $\hat{e}(x)$ in `PW`/`DR`; `--clip` ($0 < \text{clip} < 0.5$) |
| **Evaluation** | Metrics | CAPO & CATE RMSE | `rmse_mu0`, `rmse_mu1`, `rmse_capo` ($\sqrt{\frac{1}{2}(\text{MSE}_0+\text{MSE}_1)}$), `rmse_cate` (PEHE) |
| | Outputs | `results/` | `raw.csv`, `summary.csv`, `results.png`; `--out-dir` |
