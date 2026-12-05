"""Bias checks. Outputs in results/: human_vs_human.csv, single_feature_baseline.csv, top_features.csv.

1. Human vs human: can the features tell E13 (IT) humans from American humans? 5-fold CV logistic regression,
   repeated with 20 different fold assignments (config.SPLIT_SEEDS), on feature sets a, b and c.
2. Single-feature baseline: best accuracy of one threshold per feature for bot vs human (all 21 feature columns).
3. Top-10 features of Model A and Model B: how often each feature is in the top 10 across the 20 splits.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

import common
import config


def best_threshold_accuracy(x, y):
    """Best accuracy of 'x > t' or 'x <= t' as the bot rule, over all thresholds (ties respected)."""
    x, y = np.asarray(x, float), np.asarray(y, int)
    o = np.argsort(x, kind="stable")
    xs, ys = x[o], y[o]
    pos_below = np.concatenate([[0], np.cumsum(ys)])
    neg_below = np.concatenate([[0], np.cumsum(1 - ys)])
    valid = np.concatenate([[True], xs[1:] != xs[:-1], [True]])  # cut only between distinct values
    P, N = ys.sum(), (1 - ys).sum()
    acc_hi = (neg_below + (P - pos_below)) / len(y)   # bot if x above the cut
    acc_lo = (pos_below + (N - neg_below)) / len(y)   # bot if x below the cut
    return max(acc_hi[valid].max(), acc_lo[valid].max())


def human_vs_human(f):
    h = f[f["source"] != "bot"]
    y = (h["source"] == "us_human").astype(int)
    lo, hi = config.RANGE_PCT
    out = []
    for name, cols in common.feature_sets(f).items():
        if name == "d":
            continue  # asked for sets a (reference), b and c
        model, order = common.make_lr(cols)
        aucs = [cross_val_score(model, h[cols], y, scoring="roc_auc",
                                cv=StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=seed)).mean()
                for seed in config.SPLIT_SEEDS]
        model.fit(h[cols], y)
        coef = pd.Series(model.named_steps["clf"].coef_[0], index=order)
        top = coef.reindex(coef.abs().sort_values(ascending=False).index).head(5)
        out.append({"feature_set": name, "description": config.FEATURE_SET_DESCRIPTIONS[name],
                    "n_it_human": int((y == 0).sum()), "n_us_human": int((y == 1).sum()),
                    "roc_auc_mean": np.mean(aucs), "roc_auc_lo": np.percentile(aucs, lo), "roc_auc_hi": np.percentile(aucs, hi),
                    "top5_features (coef >0 pushes toward US; fit on all humans)": "; ".join(f"{k} ({v:+.2f})" for k, v in top.items())})
    res = pd.DataFrame(out)
    res.round(4).to_csv(config.RESULTS / "human_vs_human.csv", index=False)
    print(f"1. HUMAN vs HUMAN (E13 vs American), 5-fold CV logistic regression, {len(config.SPLIT_SEEDS)} fold assignments")
    for _, r in res.iterrows():
        print(f"  set {r['feature_set']} ({r['description']}): ROC-AUC {r['roc_auc_mean']:.3f} [{r['roc_auc_lo']:.3f}, {r['roc_auc_hi']:.3f}]")
        print(f"      top 5: {r.iloc[-1]}")


def single_feature(f, feats):
    rows = []
    comparisons = {"bot vs all humans": f, "bot vs E13 humans": f[f["source"] != "us_human"],
                   "bot vs American humans": f[f["source"] != "it_human"]}
    for feat in feats:
        row = {"feature": feat}
        for cname, d in comparisons.items():
            row[cname] = best_threshold_accuracy(d[feat], d["label"])
        rows.append(row)
    res = pd.DataFrame(rows).set_index("feature")
    res["flag_above_95"] = (res.max(axis=1) > config.SINGLE_FEATURE_FLAG)
    res = res.sort_values("bot vs all humans", ascending=False)
    base = {c: max(d["label"].mean(), 1 - d["label"].mean()) for c, d in comparisons.items()}
    res.round(4).to_csv(config.RESULTS / "single_feature_baseline.csv")
    print("\n2. SINGLE-FEATURE BASELINE (best one-threshold accuracy; majority-class baseline: "
          + ", ".join(f"{k} {v:.3f}" for k, v in base.items()) + ")")
    print(res.round(3).to_string())
    print("Flagged (>95% in any comparison):", list(res.index[res["flag_above_95"]]) or "none")


def top_features():
    w = pd.read_csv(config.RESULTS / "model_feature_weights_by_split.csv")
    w["abs"] = w["weight"].abs()
    w = w[w["abs"] > 0]  # a feature the model never uses (zero tree importance) is not "top"
    w["rank"] = w.groupby(["seed", "feature_set", "model", "classifier"])["abs"].rank(ascending=False, method="first")
    w["top10"] = w["rank"] <= 10
    n = len(config.SPLIT_SEEDS)
    rows = []
    for (fs, clf, feat), d in w.groupby(["feature_set", "classifier", "feature"]):
        top = {m: set(d.loc[d["top10"] & (d["model"] == m), "seed"]) for m in "AB"}
        mean_w = d.groupby("model")["weight"].apply(lambda x: x.sum() / n)  # mean over all splits (absent = 0)
        rows.append({"feature_set": fs, "classifier": clf, "feature": feat,
                     "A_in_top10_of_20": len(top["A"]), "B_in_top10_of_20": len(top["B"]),
                     "both_in_top10_same_split_of_20": len(top["A"] & top["B"]),
                     "A_mean_weight": mean_w.get("A", 0.0), "B_mean_weight": mean_w.get("B", 0.0)})
    res = pd.DataFrame(rows).sort_values(["feature_set", "classifier", "both_in_top10_same_split_of_20",
                                           "A_in_top10_of_20"], ascending=[True, True, False, False])
    res.round(4).to_csv(config.RESULTS / "top_features.csv", index=False)
    print(f"\n3. TOP-10 FEATURES: in how many of {n} splits is each feature in the top 10 (|coef| for logistic, importance for tree)?")
    for (fs, clf), d in res.groupby(["feature_set", "classifier"]):
        if fs not in ("a", "b", "d"):
            continue
        print(f"\n  set {fs}, {clf}  (A / B / both in the same split)")
        for _, r in d.head(8).iterrows():
            print(f"    {r['feature']:<24} {r['A_in_top10_of_20']:>2} / {r['B_in_top10_of_20']:>2} / {r['both_in_top10_same_split_of_20']:>2}   mean weight A {r['A_mean_weight']:+.3f}  B {r['B_mean_weight']:+.3f}")


def main():
    f = pd.read_csv(config.FEATURES_PATH)
    human_vs_human(f)
    single_feature(f, common.feature_columns(f))
    top_features()


if __name__ == "__main__":
    main()
