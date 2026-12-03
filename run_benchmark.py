"""Compact CATE & CAPO benchmark using causalscience BDSCM + IHDP (XGBoost, 2-fold)."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier, XGBRegressor

from causalscience import BDSCM, CovariateOptions, OutcomeOptions, TreatmentOptions

ROOT = Path(__file__).resolve().parent
IHDP_URL = "https://raw.githubusercontent.com/AMLab-Amsterdam/CEVAE/master/datasets/IHDP/csv/ihdp_npci_{i}.csv"
LEARNERS = ("S", "T", "PW", "DR")
XGB_KW = dict(n_estimators=50, max_depth=3, learning_rate=0.1, reg_lambda=1.0, n_jobs=1, verbosity=0)


def _reg(seed: int) -> XGBRegressor:
    return XGBRegressor(random_state=seed, **XGB_KW)


def _clf(seed: int) -> XGBClassifier:
    return XGBClassifier(random_state=seed, eval_metric="logloss", **XGB_KW)


def _oof_nuisance(X: np.ndarray, A: np.ndarray, Y: np.ndarray, clip: float, seed: int):
    """Stratified 2-fold out-of-fold nuisance estimates (e_hat, mu0_hat, mu1_hat)."""
    if not (np.isfinite(clip) and 0.0 < clip < 0.5):
        raise ValueError(f"clip must satisfy 0 < clip < 0.5, got {clip}.")
    n = len(A)
    e_oof, m0_oof, m1_oof = np.empty(n), np.empty(n), np.empty(n)
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    for k, (tr, va) in enumerate(skf.split(X, A)):
        s = seed * 10 + k
        clf = _clf(s).fit(X[tr], A[tr])
        e_oof[va] = np.clip(clf.predict_proba(X[va])[:, 1], clip, 1.0 - clip)
        m0_oof[va] = _reg(s + 1).fit(X[tr][A[tr] == 0], Y[tr][A[tr] == 0]).predict(X[va])
        m1_oof[va] = _reg(s + 2).fit(X[tr][A[tr] == 1], Y[tr][A[tr] == 1]).predict(X[va])
    return e_oof, m0_oof, m1_oof


def fit_predict_all(
    X_tr: np.ndarray, A_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, clip: float, seed: int
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit S, T, PW, DR learners (XGBoost, K=2) and return (mu0_hat, mu1_hat, tau_hat)."""
    n_te = len(X_te)
    preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # S-learner
    m_s = _reg(seed).fit(np.column_stack([X_tr, A_tr]), Y_tr)
    mu0_s = m_s.predict(np.column_stack([X_te, np.zeros(n_te)]))
    mu1_s = m_s.predict(np.column_stack([X_te, np.ones(n_te)]))
    preds["S"] = (mu0_s, mu1_s, mu1_s - mu0_s)

    # T-learner
    mu0_t = _reg(seed).fit(X_tr[A_tr == 0], Y_tr[A_tr == 0]).predict(X_te)
    mu1_t = _reg(seed + 1).fit(X_tr[A_tr == 1], Y_tr[A_tr == 1]).predict(X_te)
    preds["T"] = (mu0_t, mu1_t, mu1_t - mu0_t)

    # Shared 2-fold nuisance for PW & DR
    e_oof, m0_oof, m1_oof = _oof_nuisance(X_tr, A_tr, Y_tr, clip=clip, seed=seed)

    # PW-learner (IPW pseudo-outcomes for CAPO & CATE)
    psi0_pw = ((1.0 - A_tr) / (1.0 - e_oof)) * Y_tr
    psi1_pw = (A_tr / e_oof) * Y_tr
    preds["PW"] = (
        _reg(seed + 10).fit(X_tr, psi0_pw).predict(X_te),
        _reg(seed + 11).fit(X_tr, psi1_pw).predict(X_te),
        _reg(seed + 12).fit(X_tr, psi1_pw - psi0_pw).predict(X_te),
    )

    # DR-learner (AIPW pseudo-outcomes for CAPO & CATE)
    psi0_dr = m0_oof + ((1.0 - A_tr) / (1.0 - e_oof)) * (Y_tr - m0_oof)
    psi1_dr = m1_oof + (A_tr / e_oof) * (Y_tr - m1_oof)
    preds["DR"] = (
        _reg(seed + 20).fit(X_tr, psi0_dr).predict(X_te),
        _reg(seed + 21).fit(X_tr, psi1_dr).predict(X_te),
        _reg(seed + 22).fit(X_tr, psi1_dr - psi0_dr).predict(X_te),
    )
    return preds


def evaluate(mu0_hat: np.ndarray, mu1_hat: np.ndarray, tau_hat: np.ndarray, mu0: np.ndarray, mu1: np.ndarray) -> dict:
    mse0 = float(np.mean((mu0_hat - mu0) ** 2))
    mse1 = float(np.mean((mu1_hat - mu1) ** 2))
    return dict(
        rmse_mu0=float(np.sqrt(mse0)),
        rmse_mu1=float(np.sqrt(mse1)),
        rmse_capo=float(np.sqrt(0.5 * (mse0 + mse1))),
        rmse_cate=float(np.sqrt(np.mean((tau_hat - (mu1 - mu0)) ** 2))),
    )


def sample_bdscm(dx: int, overlap: float, mode: str, n_train: int, n_test: int, seed: int):
    """Draw a BDSCM episode guaranteed to have >= 2 units per arm for 2-fold CV."""
    task = BDSCM(
        d_X=dx,
        task_seed=seed,
        covariates=CovariateOptions(mechanism="parametric"),
        treatment=TreatmentOptions(propensity_margin_range=(overlap, overlap)),
        outcome=OutcomeOptions(family="gaussian", mode=mode, separate_effect_scale_range=(1.0, 1.0)),
    )
    for attempt in range(50):
        ep = task.sample_episode(n=n_train + n_test, n_context=n_train, data_seed=1000 + seed * 100 + attempt)
        A_tr = ep["context"]["A"].astype(int)
        if np.count_nonzero(A_tr == 0) >= 2 and np.count_nonzero(A_tr == 1) >= 2:
            return (
                ep["context"]["X"], A_tr, ep["context"]["Y"].astype(float),
                ep["query"]["X"], ep["truth"]["mu0"], ep["truth"]["mu1"],
            )
    raise RuntimeError(f"Failed to sample >=2 units per arm (n={n_train}, overlap={overlap}, seed={seed}).")


def load_ihdp(rep: int, data_dir: Path, test_size: float = 0.1):
    """Load (and cache) standard IHDP realization (rep in 1..10) with stratified train/test split."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"ihdp_npci_{rep}.csv"
    if not path.exists():
        urlretrieve(IHDP_URL.format(i=rep), path)
    arr = np.loadtxt(path, delimiter=",")
    A, Y, mu0, mu1, X = arr[:, 0].astype(int), arr[:, 1], arr[:, 3], arr[:, 4], arr[:, 5:]
    idx = np.arange(len(A))
    tr, te = train_test_split(idx, test_size=test_size, stratify=A, random_state=rep)
    return X[tr], A[tr], Y[tr], X[te], mu0[te], mu1[te]


def plot_results(df: pd.DataFrame, out_path: Path) -> None:
    syn = df[df["dataset"] == "bdscm"]
    ihdp = df[df["dataset"] == "ihdp"]
    combos = list(syn.groupby(["dx", "overlap", "mode"]).groups.keys()) if not syn.empty else []
    n_cols = max(1, len(combos) + (0 if ihdp.empty else 1))
    fig, axes = plt.subplots(2, n_cols, figsize=(4.2 * n_cols, 7.0), squeeze=False)

    for col, (dx, ov, mode) in enumerate(combos):
        sub = syn[(syn["dx"] == dx) & (syn["overlap"] == ov) & (syn["mode"] == mode)]
        for row, (metric, label) in enumerate([("rmse_cate", "CATE RMSE (PEHE)"), ("rmse_capo", "CAPO RMSE")]):
            ax = axes[row, col]
            for lrn in LEARNERS:
                g = sub[sub["learner"] == lrn].groupby("n_train")[metric].agg(["mean", "std"]).sort_index()
                ax.errorbar(g.index, g["mean"], yerr=g["std"], marker="o", capsize=3, label=lrn)
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted(sub["n_train"].unique()))
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.grid(alpha=0.3)
            if row == 0:
                ax.set_title(f"BDSCM | d={dx}, ov={ov}, {mode}")
            if col == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("Train sample size (n)")
            ax.legend(fontsize=8)

    if not ihdp.empty:
        col = len(combos)
        for row, (metric, label) in enumerate([("rmse_cate", "CATE RMSE (PEHE)"), ("rmse_capo", "CAPO RMSE")]):
            ax = axes[row, col]
            g = ihdp.groupby("learner")[metric].agg(["mean", "std"]).reindex(LEARNERS)
            ax.bar(LEARNERS, g["mean"], yerr=g["std"], capsize=4, alpha=0.85)
            ax.grid(axis="y", alpha=0.3)
            if row == 0:
                ax.set_title("IHDP (d=25, n_tr=672)")
            if col == 0:
                ax.set_ylabel(label)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="IS507 CATE & CAPO Learner Benchmark (BDSCM + IHDP)")
    p.add_argument("--n-train", type=int, nargs="+", default=[32, 128, 512, 2048, 8192])
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--dx", type=int, nargs="+", default=[25])
    p.add_argument("--overlap", type=float, nargs="+", default=[0.05])
    p.add_argument("--modes", nargs="+", default=["joint", "separate", "null"], choices=["joint", "separate", "null"])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--ihdp", choices=["include", "only", "skip"], default="include")
    p.add_argument("--ihdp-reps", type=int, default=10, help="Number of IHDP realizations (1..10)")
    p.add_argument("--clip", type=float, default=None, help="Propensity clip bound (default: overlap for BDSCM, 0.05 for IHDP)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args()

    if args.clip is not None and not (np.isfinite(args.clip) and 0.0 < args.clip < 0.5):
        p.error("--clip must satisfy 0 < clip < 0.5.")
    if args.ihdp != "only":
        if args.seeds < 1:
            p.error("--seeds must be >= 1 when BDSCM runs.")
        if any(n < 4 for n in args.n_train) or args.n_test < 1:
            p.error("--n-train values must be >= 4 and --n-test must be >= 1.")
        if any(d < 2 for d in args.dx):
            p.error("--dx values must be >= 2.")
        if any(not (np.isfinite(ov) and 0.0 < ov < 0.5) for ov in args.overlap):
            p.error("--overlap values must satisfy 0 < overlap < 0.5.")
    if args.ihdp != "skip" and not (1 <= args.ihdp_reps <= 10):
        p.error("--ihdp-reps must be between 1 and 10 when IHDP runs.")

    rows: list[dict] = []

    if args.ihdp != "only":
        for dx, ov, mode, n_tr in product(args.dx, args.overlap, args.modes, args.n_train):
            clip = ov if args.clip is None else args.clip
            for seed in range(args.seeds):
                X_tr, A_tr, Y_tr, X_te, mu0, mu1 = sample_bdscm(dx, ov, mode, n_tr, args.n_test, seed)
                for lrn, (m0_h, m1_h, tau_h) in fit_predict_all(X_tr, A_tr, Y_tr, X_te, clip=clip, seed=seed).items():
                    rows.append(dict(
                        dataset="bdscm", dx=dx, overlap=ov, mode=mode, n_train=n_tr, seed=seed, learner=lrn,
                        **evaluate(m0_h, m1_h, tau_h, mu0, mu1),
                    ))

    if args.ihdp != "skip":
        clip_ihdp = 0.05 if args.clip is None else args.clip
        for rep in range(1, min(args.ihdp_reps, 10) + 1):
            X_tr, A_tr, Y_tr, X_te, mu0, mu1 = load_ihdp(rep, ROOT / "data")
            for lrn, (m0_h, m1_h, tau_h) in fit_predict_all(X_tr, A_tr, Y_tr, X_te, clip=clip_ihdp, seed=rep).items():
                rows.append(dict(
                    dataset="ihdp", dx=X_tr.shape[1], overlap=np.nan, mode="ihdp", n_train=len(X_tr), seed=rep, learner=lrn,
                    **evaluate(m0_h, m1_h, tau_h, mu0, mu1),
                ))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "raw.csv", index=False)

    summary = (
        df.groupby(["dataset", "dx", "overlap", "mode", "n_train", "learner"], dropna=False)
        [["rmse_mu0", "rmse_mu1", "rmse_capo", "rmse_cate"]]
        .agg(["mean", "std"])
        .round(4)
    )
    summary.to_csv(args.out_dir / "summary.csv")
    plot_results(df, args.out_dir / "results.png")

    print(summary.to_string())
    print(f"\nSaved to {args.out_dir}")


if __name__ == "__main__":
    main()
