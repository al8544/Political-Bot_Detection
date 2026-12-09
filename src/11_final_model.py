"""Final model: logistic regression (standardized features, class_weight="balanced") on feature set c,
with hour_entropy / max_6h_share / active_hours from the 100-tweet sample (script 10).
Trained on bot_train + E13 train + American train; tested on the matching test sets, over the 20 splits from 07.

Evaluation sets (per split): overall = bot_test + both human tests; italian = bot_test + E13 test;
american = bot_test + American test. Recall is the same bot_test in all three. FPR = % of that set's humans
labelled bot. No tuning; threshold 0.5.
Also run for reference: the same model with the full-window time features (round-2 set c).

Outputs (results/): final_model_by_split.csv, final_model_results.csv, final_model_coefficients.csv.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

import common
import config

METRICS = ["precision", "recall", "f1", "roc_auc", "false_positive_rate"]
TIME_COLS = config.SHAPE_TIME_FEATURES


def evaluate(model, d):
    y, pred, prob = d["label"], model.predict(d[model.feats]), model.predict_proba(d[model.feats])[:, 1]
    return {"precision": precision_score(y, pred), "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, prob), "false_positive_rate": 100 * (pred[(y == 0).values] == 1).mean()}


def run(f, feats, variant, sp):
    rows, coefs = [], []
    for seed in config.SPLIT_SEEDS:
        f = f.assign(split=f["user_id"].map(sp[sp["seed"] == seed].set_index("user_id")["split"]))
        tr = f[f["split"].isin(["bot_train", "it_human_train", "us_human_train"])]
        model, order = common.make_lr(feats)
        model.fit(tr[feats], tr["label"])
        model.feats = feats
        coefs += [{"seed": seed, "feature": k, "coef": v} for k, v in zip(order, model.named_steps["clf"].coef_[0])]
        bot = f[f["split"] == "bot_test"]
        for name, humans in [("overall", ["it_human_test", "us_human_test"]), ("italian", ["it_human_test"]), ("american", ["us_human_test"])]:
            d = pd.concat([bot, f[f["split"].isin(humans)]])
            rows.append({"variant": variant, "seed": seed, "eval_set": name, "n_test": len(d), **evaluate(model, d)})
    return pd.DataFrame(rows), pd.DataFrame(coefs)


def main():
    f, fs = common.final_features()
    feats = common.feature_sets(f)[config.FINAL_FEATURE_SET]
    feats14 = common.bluesky_shared_features(feats)  # the 14 features also computable on Bluesky
    sp = pd.read_csv(config.RESULTS / "splits.csv")
    assert fs[feats].notna().all().all()

    V16, V14 = "final (time features from 100-tweet sample)", "14 shared with Bluesky (time features from 100-tweet sample)"
    by_s, co_s = run(fs, feats, V16, sp)
    by_f, _ = run(f, feats, "reference (time features from full window)", sp)
    by_14, _ = run(fs, feats14, V14, sp)
    by = pd.concat([by_s, by_f, by_14])
    by.round(4).to_csv(config.RESULTS / "final_model_by_split.csv", index=False)

    lo, hi = config.RANGE_PCT
    g = by.groupby(["variant", "eval_set"], sort=False)[METRICS]
    res = pd.concat({"mean": g.mean(), "lo": g.quantile(lo / 100), "hi": g.quantile(hi / 100)}, axis=1)
    res.columns = [f"{m}_{s}" for s, m in res.columns]
    res = res.reset_index()
    res.insert(2, "n_splits", len(config.SPLIT_SEEDS))
    res.round(4).to_csv(config.RESULTS / "final_model_results.csv", index=False)
    for variant, d in res.groupby("variant", sort=False):
        print(f"\n{variant}: mean [2.5%, 97.5%] over {len(config.SPLIT_SEEDS)} splits")
        for _, r in d.iterrows():
            cells = "  ".join(f"{m} {r[m + '_mean']:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]" if m != "false_positive_rate"
                              else f"FPR% {r[m + '_mean']:.2f} [{r[m + '_lo']:.2f}, {r[m + '_hi']:.2f}]" for m in METRICS)
            print(f"  {r['eval_set']:<9} {cells}")
    p = by_s.pivot(index="seed", columns="eval_set", values="false_positive_rate")
    diff = p["italian"] - p["american"]
    print(f"\nFPR Italian minus American (pts, paired by split): {diff.mean():+.2f} [{np.percentile(diff, lo):+.2f}, {np.percentile(diff, hi):+.2f}]; "
          f"Italian higher in {int((diff > 0).sum())}/20 splits")

    # paired comparison, 14 shared features vs the 16-feature final model (same splits)
    cmp_rows = []
    for ev in ("overall", "italian", "american"):
        a = by_s[by_s["eval_set"] == ev].set_index("seed")
        b = by_14[by_14["eval_set"] == ev].set_index("seed")
        for m in METRICS:
            d = b[m] - a[m]
            cmp_rows.append({"eval_set": ev, "metric": m, "mean_16_features": a[m].mean(), "mean_14_features": b[m].mean(),
                             "mean_diff_14_minus_16": d.mean(), "diff_lo": np.percentile(d, lo), "diff_hi": np.percentile(d, hi),
                             "splits_14_higher": int((d > 0).sum()), "splits_14_lower": int((d < 0).sum())})
    cmp = pd.DataFrame(cmp_rows)
    cmp.round(5).to_csv(config.RESULTS / "final_model_14_vs_16.csv", index=False)
    print("\n14 shared features minus 16 features (paired by split): mean diff [2.5%, 97.5%] (splits higher/lower)")
    for _, r in cmp.iterrows():
        print(f"  {r['eval_set']:<9} {r['metric']:<20} 16: {r['mean_16_features']:.4f}  14: {r['mean_14_features']:.4f}  "
              f"diff {r['mean_diff_14_minus_16']:+.4f} [{r['diff_lo']:+.4f}, {r['diff_hi']:+.4f}] ({r['splits_14_higher']}/{r['splits_14_lower']})")

    # final coefficients: fit on ALL accounts (bots + both human sources); standardized, so per 1 SD of the (log-)feature
    model, order = common.make_lr(feats)
    model.fit(fs[feats], fs["label"])
    final = pd.Series(model.named_steps["clf"].coef_[0], index=order)
    sc = co_s.groupby("feature")["coef"]
    out = pd.DataFrame({"coef_final_fit": final, "odds_ratio_per_sd": np.exp(final), "coef_mean_20_splits": sc.mean(),
                        "coef_lo": sc.quantile(lo / 100), "coef_hi": sc.quantile(hi / 100),
                        "same_sign_in_splits_of_20": co_s.groupby("feature")["coef"].apply(lambda x: int((np.sign(x) == np.sign(x.mean())).sum()))})
    out = out.reindex(final.abs().sort_values(ascending=False).index)
    out.insert(0, "rank", range(1, len(out) + 1))
    out.round(4).to_csv(config.RESULTS / "final_model_coefficients.csv", index_label="feature")
    print(f"\nFinal coefficients (fit on all {len(fs)} accounts; positive = more bot-like):")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
