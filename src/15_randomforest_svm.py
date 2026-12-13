"""Two extra models (Random Forest, SVM-RBF) next to the final logistic regression, plus a soft-vote ensemble.

Same protocol as script 11 (final model) and 07 (cross-source): feature set config.FINAL_FEATURE_SET with the
100-tweet-sample time features, 20 splits (results/splits.csv), threshold 0.5 on predicted probability, no tuning.
Fixed hyperparameters, chosen a priori (nothing is fit on test data):
  random_forest: 300 trees, min_samples_leaf=3, class_weight="balanced_subsample"
  svm:           RBF kernel, C=1, gamma="scale", class_weight="balanced", probability=True
  ensemble:      mean predicted P(bot) of logistic + random_forest + svm (equal weights)
Both new models reuse the logistic pipeline's preprocessing (whatever common.make_lr does before its "clf" step:
log1p / standardizing), so all models see identical inputs.

Parts: 1 pooled model (train bot + E13 + American; eval overall / italian / american);
       2 cross-source Models A and B (FPR on ALL accounts of the human source never seen in training).
Outputs (results/): ensemble_by_split.csv, ensemble_results.csv,
                    ensemble_cross_source_by_split.csv, ensemble_cross_source_results.csv
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.svm import SVC

import common
import config

LO, HI = config.RANGE_PCT
SEEDS = config.SPLIT_SEEDS
KINDS = ["logistic", "random_forest", "svm"]
VARIANTS = KINDS + ["ensemble"]
M = ["precision", "recall", "f1", "roc_auc", "false_positive_rate"]
TRAIN = ["bot_train", "it_human_train", "us_human_train"]
EVALS = {"overall": ["it_human_test", "us_human_test"], "italian": ["it_human_test"], "american": ["us_human_test"]}
MODELS = {"A": ("bot_train", "it_human_train", "us_human"), "B": ("bot_train", "us_human_train", "it_human")}

CLF = {
    "random_forest": lambda seed: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                                         n_jobs=-1, random_state=seed),
    "svm": lambda seed: SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed),
}


def make_model(kind, feats, seed):
    lr, _ = common.make_lr(feats)
    if kind == "logistic":
        return lr
    pipe = clone(lr)
    pipe.steps[-1] = ("clf", CLF[kind](seed))  # same preprocessing, different final estimator
    return pipe


def fit_all(tr, feats, seed):
    return {k: make_model(k, feats, seed).fit(tr[feats], tr["label"]) for k in KINDS}


def probs(models, d, feats):
    p = {k: m.predict_proba(d[feats])[:, 1] for k, m in models.items()}
    p["ensemble"] = np.mean([p[k] for k in KINDS], axis=0)
    return p


def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {"precision": precision_score(y, pred), "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, prob), "false_positive_rate": 100 * (pred[(y == 0).values] == 1).mean()}


def summarize(by, keys, cols):
    g = by.groupby(keys, sort=False)[cols]
    res = pd.concat({"mean": g.mean(), "lo": g.quantile(LO / 100), "hi": g.quantile(HI / 100)}, axis=1)
    res.columns = [f"{m}_{s}" for s, m in res.columns]
    return res.reset_index()


def main():
    f, fs = common.final_features()
    feats = common.feature_sets(f)[config.FINAL_FEATURE_SET]
    sp = pd.read_csv(config.RESULTS / "splits.csv")
    assert fs[feats].notna().all().all()

    pooled_rows, cross_rows = [], []
    for seed in SEEDS:
        d = fs.assign(split=fs["user_id"].map(sp[sp["seed"] == seed].set_index("user_id")["split"]))
        assert d["split"].notna().all()
        bot_te = d[d["split"] == "bot_test"]

        # 1 pooled model
        models = fit_all(d[d["split"].isin(TRAIN)], feats, seed)
        for name, hs in EVALS.items():
            t = pd.concat([bot_te, d[d["split"].isin(hs)]])
            for v, p in probs(models, t, feats).items():
                pooled_rows.append({"variant": v, "seed": seed, "eval_set": name, "n_test": len(t), **metrics(t["label"], p)})

        # 2 cross-source
        for m, (bot_tr, hum_tr, unseen_src) in MODELS.items():
            tr = d[d["split"].isin([bot_tr, hum_tr])]
            te = pd.concat([bot_te, d[d["split"] == hum_tr.replace("_train", "_test")]])
            unseen = d[d["source"] == unseen_src]  # ALL accounts of the human source this model never saw
            models = fit_all(tr, feats, seed)
            p_te, p_bot, p_un = probs(models, te, feats), probs(models, bot_te, feats), probs(models, unseen, feats)
            for v in VARIANTS:
                mt = metrics(te["label"], p_te[v])
                cross_rows.append({"variant": v, "seed": seed, "model": m, "own_f1": mt["f1"], "own_roc_auc": mt["roc_auc"],
                                   "own_false_positive_rate": mt["false_positive_rate"],
                                   "bot_test_pct_caught": 100 * (p_bot[v] >= 0.5).mean(),
                                   "unseen_n": len(unseen), "unseen_false_positive_rate": 100 * (p_un[v] >= 0.5).mean()})
        print(f"seed {seed} done")

    by = pd.DataFrame(pooled_rows)
    by.round(4).to_csv(config.RESULTS / "ensemble_by_split.csv", index=False)
    res = summarize(by, ["variant", "eval_set"], M)
    res.insert(2, "n_splits", len(SEEDS))
    res.round(4).to_csv(config.RESULTS / "ensemble_results.csv", index=False)
    print(f"\n1. POOLED MODEL, mean [2.5%, 97.5%] over {len(SEEDS)} splits")
    for v, g in res.groupby("variant", sort=False):
        print(f"  {v}")
        for _, r in g.iterrows():
            cells = "  ".join(f"{m} {r[m + '_mean']:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]" if m != "false_positive_rate"
                              else f"FPR% {r[m + '_mean']:.2f} [{r[m + '_lo']:.2f}, {r[m + '_hi']:.2f}]" for m in M)
            print(f"    {r['eval_set']:<9} {cells}")

    # paired comparison of each variant against the logistic baseline, same splits
    print("\n   paired difference vs logistic (mean [2.5%, 97.5%]; splits higher/lower)")
    for v in VARIANTS[1:]:
        for ev in EVALS:
            a = by[(by["variant"] == "logistic") & (by["eval_set"] == ev)].set_index("seed")
            b = by[(by["variant"] == v) & (by["eval_set"] == ev)].set_index("seed")
            for m in ("f1", "false_positive_rate"):
                dd = b[m] - a[m]
                print(f"    {v:<14} {ev:<9} {m:<20} {dd.mean():+.4f} [{np.percentile(dd, LO):+.4f}, {np.percentile(dd, HI):+.4f}] "
                      f"({int((dd > 0).sum())}/{int((dd < 0).sum())})")

    cs = pd.DataFrame(cross_rows)
    cs.round(4).to_csv(config.RESULTS / "ensemble_cross_source_by_split.csv", index=False)
    cols = ["own_f1", "own_roc_auc", "own_false_positive_rate", "bot_test_pct_caught", "unseen_false_positive_rate"]
    csr = summarize(cs, ["variant", "model"], cols)
    csr.round(3).to_csv(config.RESULTS / "ensemble_cross_source_results.csv", index=False)
    print("\n2. CROSS-SOURCE, FPR % on ALL accounts of the human source never seen in training")
    for _, r in csr.iterrows():
        print(f"  {r['variant']:<14} Model {r['model']}  unseen FPR {r['unseen_false_positive_rate_mean']:.1f} "
              f"[{r['unseen_false_positive_rate_lo']:.1f}, {r['unseen_false_positive_rate_hi']:.1f}]"
              f" | own FPR {r['own_false_positive_rate_mean']:.1f} | own F1 {r['own_f1_mean']:.3f}"
              f" | bots caught {r['bot_test_pct_caught_mean']:.1f}%")


if __name__ == "__main__":
    main()
