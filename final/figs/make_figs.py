"""Result figures for the IS507 final slides. Input: raw.csv from run_benchmark.py (PR #1)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LEARNERS = ["S", "T", "PW", "DR"]
COLORS = {"S": "#1F77B4", "T": "#FF7F0E", "PW": "#2CA02C", "DR": "#D62728"}
plt.rcParams.update({"font.size": 18, "axes.spines.top": False, "axes.spines.right": False})

# keep_default_na=False: otherwise the mode string "null" is read as NaN and dropped
df = pd.read_csv(HERE / "raw.csv", keep_default_na=False)
df = df[df["dataset"] == "bdscm"].astype({"n_train": int, "rmse_cate": float})
g = df.groupby(["mode", "n_train", "learner"])["rmse_cate"].agg(["mean", "sem"])
assert set(df["mode"]) == {"joint", "separate", "null"} and df.groupby(["mode", "n_train", "learner"]).size().eq(10).all()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / name, bbox_inches="tight")
    plt.close(fig)


# R2: sample-size axis (separate)
fig, ax = plt.subplots(figsize=(9, 4.6))
for l in LEARNERS:
    s = g.loc["separate"].xs(l, level="learner").sort_index()
    ax.errorbar(s.index, s["mean"], yerr=s["sem"], marker="o", ms=8, lw=2.5, capsize=4, color=COLORS[l], label=l)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xticks([128, 512, 2048, 8192], ["128", "512", "2048", "8192"])
ax.set_yticks([0.5, 1, 2, 5], ["0.5", "1", "2", "5"])
ax.minorticks_off()
ax.set_xlabel("Training sample size n")
ax.set_ylabel("CATE RMSE (log)")
ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "r2_samplesize.pdf")

# R3: effect-heterogeneity axis (n=2048)
modes = ["null", "joint", "separate"]
x, w = np.arange(len(modes)), 0.2
fig, ax = plt.subplots(figsize=(9, 4.6))
for k, l in enumerate(LEARNERS):
    m = [g.loc[(md, 2048, l), "mean"] for md in modes]
    e = [g.loc[(md, 2048, l), "sem"] for md in modes]
    ax.bar(x + (k - 1.5) * w, m, w, yerr=e, capsize=4, color=COLORS[l], label=l)
ax.text(0 - 1.5 * w, 0.05, "≈0", ha="center", fontsize=15)
ax.set_xticks(x, ["No effect", "Small", "Large"])
ax.set_ylabel("CATE RMSE")
ax.legend(ncol=4, frameon=False, loc="upper left")
ax.set_ylim(0, 1.9)
save(fig, "r3_shape.pdf")
print(g.loc[(slice(None), 2048), :].round(2).unstack("learner")["mean"][LEARNERS])

# R4: IHDP (real covariates, n=672)
ih = pd.read_csv(HERE / "raw.csv", keep_default_na=False)
ih = ih[ih["dataset"] == "ihdp"].astype({"rmse_cate": float}).groupby("learner")["rmse_cate"].agg(["mean", "sem"]).loc[LEARNERS]
fig, ax = plt.subplots(figsize=(9, 4.6))
ax.bar(LEARNERS, ih["mean"], 0.6, yerr=ih["sem"], capsize=4, color=[COLORS[l] for l in LEARNERS])
for k, v in enumerate(ih["mean"]):
    ax.text(k + 0.33, v, f"{v:.2f}", ha="left", va="bottom", fontsize=16)
ax.set_yscale("log")
ax.set_yticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
ax.minorticks_off()
ax.set_ylabel("CATE RMSE (log)")
save(fig, "r4_ihdp.pdf")
print(ih.round(2))
