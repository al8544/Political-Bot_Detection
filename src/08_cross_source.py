"""Cross-source test over 20 splits x 4 feature sets.
Model A: bot_train + E13 train. Model B: bot_train + US train. Each: logistic regression and decision tree
(max_depth by 5-fold CV on the training set only). No other tuning; decision threshold 0.5.
Feature sets (config.FEATURE_SET_DESCRIPTIONS): a current, b shape-time instead of UTC blocks,
c = b - hashtag_rate, d = c - mention/reply/retweet rate.

Outputs in results/: cross_source_by_split.csv (one row per seed x set x model x classifier),
cross_source_results.csv (mean and 2.5-97.5 percentile range over the splits),
fpr_change_between_sets.csv (paired change in unseen-human FPR between sets), model_feature_weights_by_split.csv.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import common
import config

MODELS = {"A": ("bot_train", "it_human_train", "us_human", "E13"),
          "B": ("bot_train", "us_human_train", "it_human", "American")}
METRICS = ["own_precision", "own_recall", "own_f1", "own_roc_auc", "own_false_positive_rate",
           "bot_test_pct_caught", "unseen_pct_correct_human", "unseen_false_positive_rate", "tree_max_depth"]


def make_tree(seed):
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=seed)
    return GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=seed),
                        {"max_depth": config.TREE_DEPTHS}, cv=cv, scoring=config.TREE_CV_SCORING)


def evaluate(model, feats, te, bot_te, unseen):
    pred, prob = model.predict(te[feats]), model.predict_proba(te[feats])[:, 1]
    un_pred = model.predict(unseen[feats])
    return {"own_precision": precision_score(te["label"], pred), "own_recall": recall_score(te["label"], pred),
            "own_f1": f1_score(te["label"], pred), "own_roc_auc": roc_auc_score(te["label"], prob),
            "own_false_positive_rate": 100 * (pred[(te["label"] == 0).values] == 1).mean(),
            "bot_test_pct_caught": 100 * (model.predict(bot_te[feats]) == 1).mean(),
            "unseen_pct_correct_human": 100 * (un_pred == 0).mean(),
            "unseen_false_positive_rate": 100 * (un_pred == 1).mean()}


def main():
    f = pd.read_csv(config.FEATURES_PATH)
    sets = common.feature_sets(f)
    sp = pd.read_csv(config.RESULTS / "splits.csv")
    rows, weights = [], []
    for seed in config.SPLIT_SEEDS:
        f["split"] = f["user_id"].map(sp[sp["seed"] == seed].set_index("user_id")["split"])
        assert f["split"].notna().all()
        bot_te = f[f["split"] == "bot_test"]
        for set_name, feats in sets.items():
            for m, (bot_tr, hum_tr, unseen_src, _) in MODELS.items():
                tr = f[f["split"].isin([bot_tr, hum_tr])]
                te = f[f["split"].isin(["bot_test", hum_tr.replace("_train", "_test")])]
                unseen = f[f["source"] == unseen_src]  # ALL accounts of the human source this model never saw
                for clf in ("logistic", "tree"):
                    if clf == "logistic":
                        model, order = common.make_lr(feats)
                        model.fit(tr[feats], tr["label"])
                        w, depth = pd.Series(model.named_steps["clf"].coef_[0], index=order), np.nan
                    else:
                        model = make_tree(seed).fit(tr[feats], tr["label"])
                        w = pd.Series(model.best_estimator_.feature_importances_, index=feats)
                        depth = model.best_params_["max_depth"]
                    rows.append({"seed": seed, "feature_set": set_name, "model": m, "classifier": clf,
                                 "tree_max_depth": depth, **evaluate(model, feats, te, bot_te, unseen)})
                    weights += [{"seed": seed, "feature_set": set_name, "model": m, "classifier": clf,
                                 "feature": k, "weight": v} for k, v in w.items()]
    by = pd.DataFrame(rows)
    by.round(4).to_csv(config.RESULTS / "cross_source_by_split.csv", index=False)
    pd.DataFrame(weights).round(5).to_csv(config.RESULTS / "model_feature_weights_by_split.csv", index=False)

    lo, hi = config.RANGE_PCT
    key = ["feature_set", "model", "classifier"]
    g = by.groupby(key)[METRICS]
    res = pd.concat({"mean": g.mean(), "lo": g.quantile(lo / 100), "hi": g.quantile(hi / 100)}, axis=1)
    res.columns = [f"{m}_{s}" for s, m in res.columns]
    res = res.reset_index()
    res.insert(3, "n_splits", len(config.SPLIT_SEEDS))
    res.round(3).to_csv(config.RESULTS / "cross_source_results.csv", index=False)

    # paired change in unseen-human FPR between feature sets (same seed, same split)
    piv = by.pivot_table(index=["seed", "model", "classifier"], columns="feature_set", values="unseen_false_positive_rate")
    ch = []
    for new_s, old_s in [("b", "a"), ("c", "b"), ("d", "c"), ("c", "a"), ("d", "a")]:
        d = (piv[new_s] - piv[old_s]).groupby(["model", "classifier"])
        ch.append(pd.DataFrame({"comparison": f"{new_s} vs {old_s}", "mean_change_pts": d.mean(), "lo": d.quantile(lo / 100),
                                "hi": d.quantile(hi / 100), "splits_improved": d.apply(lambda x: int((x < 0).sum())),
                                "splits_worse": d.apply(lambda x: int((x > 0).sum()))}).reset_index())
    pd.concat(ch).round(3).to_csv(config.RESULTS / "fpr_change_between_sets.csv", index=False)

    fmt = lambda r, c: f"{r[c + '_mean']:.1f} [{r[c + '_lo']:.1f}, {r[c + '_hi']:.1f}]"
    for title, c in [("UNSEEN-HUMAN FALSE POSITIVE RATE %", "unseen_false_positive_rate"), ("BOTS CAUGHT % (same bot_test)", "bot_test_pct_caught"),
                     ("OWN-SOURCE FALSE POSITIVE RATE %", "own_false_positive_rate")]:
        t = res.assign(cell=res.apply(lambda r: fmt(r, c), axis=1), col=res["model"] + " " + res["classifier"]).pivot(
            index="feature_set", columns="col", values="cell")
        print(f"\n{title}: mean [2.5%, 97.5%] over {len(config.SPLIT_SEEDS)} splits\n{t.to_string()}")
    for c in ("own_f1", "own_roc_auc"):
        t = res.assign(cell=res.apply(lambda r: f"{r[c + '_mean']:.3f} [{r[c + '_lo']:.3f}, {r[c + '_hi']:.3f}]", axis=1),
                       col=res["model"] + " " + res["classifier"]).pivot(index="feature_set", columns="col", values="cell")
        print(f"\n{c.upper()}\n{t.to_string()}")
    print("\nTree max_depth chosen (mean):\n", res[res["classifier"] == "tree"].pivot(index="feature_set", columns="model", values="tree_max_depth_mean").round(1).to_string())
    print("\nPaired change in unseen FPR (percentage points): mean [2.5%, 97.5%]  (splits improved / worse out of 20)")
    print(pd.read_csv(config.RESULTS / "fpr_change_between_sets.csv").assign(
        cell=lambda d: d.apply(lambda r: f"{r.mean_change_pts:+.1f} [{r.lo:+.1f}, {r.hi:+.1f}] ({r.splits_improved}/{r.splits_worse})", axis=1),
        col=lambda d: d["model"] + " " + d["classifier"]).pivot(index="comparison", columns="col", values="cell").to_string())


if __name__ == "__main__":
    main()
