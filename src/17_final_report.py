"""Final-report analyses for model (e) (ia2513-lang's 12-feature group-weighted random forest, see team_models.py).

Same rules as before: the team's 20 splits, nothing tuned on test data, default cutoff 0.5, results as they come.
  1 confusion matrix (pooled over 20 splits, overall and per human group)
  2 error analysis by user_id only: accounts most often wrongly flagged / missed, feature means vs correct accounts
  3 permutation importance of the 12 features (copied from results/team_permutation_all_features.csv, script 16)
  4 check of the matched-cutoff figures (reads results/team_cross_results.csv)
  5 label-shuffle check: training labels shuffled, tested on true test labels
  6 cost curve: flagged humans / missed bots per 10,000 accounts, thresholds 0.05-0.95, bot shares 5/15/30%
Outputs: results/report/*.csv and *.png.   Usage: python src/17_final_report.py
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

import common
import config
import team_models as tm

OUT = config.RESULTS / "report"
OUT.mkdir(exist_ok=True)
TRAIN = ["bot_train", "it_human_train", "us_human_train"]
TEST = ["bot_test", "it_human_test", "us_human_test"]
THRESHOLDS = np.round(np.arange(0.05, 0.9501, 0.05), 2)
SHARES = [0.05, 0.15, 0.30]
FE = tm.FEATURES_12


def run_seed(seed):
    f, fs = common.final_features()
    sp = pd.read_csv(config.RESULTS / "splits.csv")
    d = fs.assign(split=fs["user_id"].map(sp[sp["seed"] == seed].set_index("user_id")["split"]))
    tr, te = d[d["split"].isin(TRAIN)], d[d["split"].isin(TEST)]
    m = tm.fit_member("e", tr, FE, seed)
    s = tm.member_score(m, te, FE)
    scores = te[["user_id", "source", "label"]].assign(seed=seed, score=s)
    # label shuffle: permute labels among training accounts (weights stay tied to source, as in the real model)
    rng = np.random.default_rng(1000 + seed)
    trs = tr.assign(label=rng.permutation(tr["label"].values))
    ms = tm.fit_member("e", trs, FE, seed)
    auc_shuf = roc_auc_score(te["label"], tm.member_score(ms, te, FE))
    return scores, {"seed": seed, "roc_auc_shuffled": auc_shuf, "roc_auc_real": roc_auc_score(te["label"], s)}


def main():
    res = Parallel(n_jobs=9)(delayed(run_seed)(s) for s in config.SPLIT_SEEDS)
    sc = pd.concat([r[0] for r in res], ignore_index=True)
    sc["flag"] = (sc["score"] >= 0.5).astype(int)
    sc.round(5).to_csv(OUT / "model_e_test_scores_by_split.csv", index=False)

    # 1 confusion matrices
    rows = []
    for name, srcs in [("overall", ["bot", "it_human", "us_human"]), ("bots + Italian humans", ["bot", "it_human"]),
                       ("bots + American humans", ["bot", "us_human"])]:
        t = sc[sc["source"].isin(srcs)]
        tp, fn = ((t.label == 1) & (t.flag == 1)).sum(), ((t.label == 1) & (t.flag == 0)).sum()
        fp, tn = ((t.label == 0) & (t.flag == 1)).sum(), ((t.label == 0) & (t.flag == 0)).sum()
        rows.append({"test_set": name, "true_bot_flagged": tp, "true_bot_missed": fn, "human_flagged": fp, "human_not_flagged": tn,
                     "recall_%": 100 * tp / (tp + fn), "false_positive_rate_%": 100 * fp / (fp + tn), "precision_%": 100 * tp / (tp + fp),
                     "n_account_tests": len(t)})
    cm = pd.DataFrame(rows)
    cm.round(3).to_csv(OUT / "confusion_matrix.csv", index=False)
    print("1. CONFUSION MATRIX (counts summed over 20 splits; an account appears in about 30% of the splits)\n", cm.round(2).to_string(index=False))

    # 2 error analysis, by user_id
    sc["wrong"] = (sc["flag"] != sc["label"]).astype(int)
    acc = sc.groupby(["user_id", "source", "label"]).agg(n_tests=("wrong", "size"), n_wrong=("wrong", "sum"), mean_score=("score", "mean")).reset_index()
    acc["error_rate"] = acc["n_wrong"] / acc["n_tests"]
    f, fs = common.final_features()
    acc = acc.merge(fs[["user_id"] + FE], on="user_id")
    acc.round(4).to_csv(OUT / "account_error_rates.csv", index=False)
    print("\n2. ERROR ANALYSIS: accounts tested in the test set at least once:", len(acc), "| wrong in at least one test:", int((acc.n_wrong > 0).sum()))
    groups = {}
    for lab, src_filter, nm in [(0, ["it_human", "us_human"], "humans"), (1, ["bot"], "bots")]:
        a = acc[acc["label"] == lab]
        bad = a[a["error_rate"] >= 0.5]
        good = a[a["n_wrong"] == 0]
        print(f"   {nm}: {len(a)} accounts; {len(bad)} wrong in >=50% of their tests, {int((a.n_wrong > 0).sum())} wrong at least once, {len(good)} never wrong")
        top = a.sort_values(["error_rate", "n_tests"], ascending=False).head(15)
        top[["user_id", "source", "n_tests", "n_wrong", "error_rate", "mean_score"]].round(3).to_csv(OUT / f"most_often_wrong_{nm}.csv", index=False)
        print(top[["user_id", "source", "n_tests", "n_wrong", "mean_score"]].round(3).to_string(index=False))
        groups[nm] = (bad, good, a)
    comp = []
    for nm, (bad, good, a) in groups.items():
        for feat in FE:
            comp.append({"group": nm, "feature": feat, "wrong_mean": bad[feat].mean(), "wrong_median": bad[feat].median(),
                         "never_wrong_mean": good[feat].mean(), "never_wrong_median": good[feat].median(),
                         "n_wrong_group": len(bad), "n_never_wrong": len(good)})
    comp = pd.DataFrame(comp)
    comp.round(4).to_csv(OUT / "error_feature_comparison.csv", index=False)
    print("\n   feature medians: wrongly classified (>=50% of tests) vs never wrong")
    for nm in groups:
        print(f"   --- {nm}")
        print(comp[comp.group == nm][["feature", "wrong_median", "never_wrong_median", "wrong_mean", "never_wrong_mean"]].round(3).to_string(index=False))
    it = acc[(acc.label == 0)].groupby("source").agg(n=("user_id", "size"), wrong_once=("n_wrong", lambda x: (x > 0).sum()))
    print("\n   humans wrong at least once, by source:\n", it.to_string())

    # 3 permutation importance (script 16, model e, 3 shuffles per split)
    pm = pd.read_csv(config.RESULTS / "team_permutation_all_features.csv")
    pm = pm[(pm["model"] == "e") & pm["feature"].isin(FE)].sort_values("importance_mean", ascending=False).drop(columns="model")
    pm.to_csv(OUT / "permutation_importance_model_e.csv", index=False)
    print("\n3. PERMUTATION IMPORTANCE model (e), mean AUC drop [2.5%, 97.5%] over 20 splits (3 shuffles per split)")
    for r in pm.itertuples():
        print(f"   {r.feature:<22} {r.importance_mean:.4f} [{r.lo:.4f}, {r.hi:.4f}]")

    # 4 matched-cutoff figures
    cr = pd.read_csv(config.RESULTS / "team_cross_results.csv")
    c4 = cr[cr["model"].isin(["e", "b"])].pivot(index="model", columns="cross", values="unseen_fpr_at_that_threshold_mean")
    c4["mean_of_A_and_B"] = c4.mean(axis=1)
    c4.round(3).to_csv(OUT / "matched_cutoff_check.csv")
    print("\n4. MATCHED-CUTOFF unseen-human FPR % (mean over 20 splits):\n", c4.round(3).to_string())

    # 5 label shuffle
    sh = pd.DataFrame([r[1] for r in res])
    sh.round(4).to_csv(OUT / "label_shuffle_by_split.csv", index=False)
    print(f"\n5. LABEL SHUFFLE: ROC-AUC mean {sh.roc_auc_shuffled.mean():.3f} [{sh.roc_auc_shuffled.quantile(.025):.3f}, {sh.roc_auc_shuffled.quantile(.975):.3f}]"
          f" sd {sh.roc_auc_shuffled.std():.3f}; min {sh.roc_auc_shuffled.min():.3f} max {sh.roc_auc_shuffled.max():.3f}; real labels {sh.roc_auc_real.mean():.3f}")

    # 6 cost curve: per-split rates, averaged over splits
    rows = []
    for seed, g in sc.groupby("seed"):
        bots, hum = g[g.label == 1], g[g.label == 0]
        for t in THRESHOLDS:
            fpr = (hum.score >= t).mean()
            rows.append({"seed": seed, "threshold": t, "fpr": fpr, "fpr_italian": (hum[hum.source == "it_human"].score >= t).mean(),
                         "fpr_american": (hum[hum.source == "us_human"].score >= t).mean(), "fnr": (bots.score < t).mean()})
    per = pd.DataFrame(rows).drop(columns="seed").groupby("threshold")
    cc = pd.concat({"mean": per.mean(), "lo": per.quantile(.025), "hi": per.quantile(.975)}, axis=1)
    cc.columns = [f"{c}_{k}" for k, c in cc.columns]
    cc = cc.reset_index()
    out = []
    for share in SHARES:
        for r in cc.itertuples():
            out.append({"bot_share": share, "threshold": r.threshold, "humans_flagged_per_10000": 10000 * (1 - share) * r.fpr_mean,
                        "humans_flagged_lo": 10000 * (1 - share) * r.fpr_lo, "humans_flagged_hi": 10000 * (1 - share) * r.fpr_hi,
                        "bots_missed_per_10000": 10000 * share * r.fnr_mean, "bots_missed_lo": 10000 * share * r.fnr_lo,
                        "bots_missed_hi": 10000 * share * r.fnr_hi, "italian_humans_flagged_per_10000": 10000 * (1 - share) * r.fpr_italian_mean,
                        "american_humans_flagged_per_10000": 10000 * (1 - share) * r.fpr_american_mean,
                        "fpr_%": 100 * r.fpr_mean, "fnr_%": 100 * r.fnr_mean})
    cost = pd.DataFrame(out)
    cost.round(2).to_csv(OUT / "cost_curve.csv", index=False)
    print("\n6. COST CURVE per 10,000 accounts (flagged humans / missed bots), mean over splits")
    wide = cost.pivot(index="threshold", columns="bot_share", values=["humans_flagged_per_10000", "bots_missed_per_10000"]).round(1)
    print(wide.to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for share, col in zip(SHARES, ["#4c78a8", "#f58518", "#54a24b"]):
        c = cost[cost.bot_share == share]
        ax[0].plot(c.threshold, c.humans_flagged_per_10000, marker="o", ms=3, color=col, label=f"bots {share:.0%}")
        ax[1].plot(c.threshold, c.bots_missed_per_10000, marker="o", ms=3, color=col, label=f"bots {share:.0%}")
    ax[0].set(title="Humans wrongly flagged per 10,000 accounts", xlabel="threshold", ylabel="accounts")
    ax[1].set(title="Bots missed per 10,000 accounts", xlabel="threshold")
    for a in ax:
        a.axvline(0.5, color="grey", ls=":", lw=1)
        a.legend()
    fig.suptitle("Model (e), mean over 20 splits (dotted line = default cutoff 0.5)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "cost_curve.png", dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    p = pm.sort_values("importance_mean")
    ax.barh(p.feature, p.importance_mean, xerr=[p.importance_mean - p.lo, p.hi - p.importance_mean], color="#4c78a8")
    ax.set(xlabel="mean drop in ROC-AUC (bar = 2.5-97.5% range over splits)", title="Permutation importance, model (e)")
    fig.tight_layout()
    fig.savefig(OUT / "permutation_importance.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
