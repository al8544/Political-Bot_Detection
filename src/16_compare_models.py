"""Head-to-head comparison of every team member's final model, plus a combined calibrated ensemble.

CREDIT: al8544 (16-feature logistic, src/08 and 11), thaiminhnguyen06-eng (random forest, SVM, ensemble: src/15),
ia2513-lang (12-feature group-weighted random forest: my_random_forest.py). Model definitions: src/team_models.py.
The originals are unchanged. Rules as before: the team's 20 splits (07), account-level, nothing tuned on test data,
threshold 0.5 unless stated, results reported as they come out.

Models: (a) logistic 16 | (b) RF 16 | (c) SVM 16 | (d) ensemble as written (raw average of a, b, c) |
        (e) RF 12 group weights | (f) logistic 12 group weights | (g) calibrated soft vote of a, b, c, e.
For each, over the same 20 splits:
  pooled (train on bots + both human sources): precision, recall, F1, ROC-AUC, FPR overall / Italian / American;
         recall at a fixed 2% false-positive rate (read off the ROC curve of each test set);
  cross-source A (bots + Italian, tested on American) and B (the reverse): FPR on ALL accounts of the unseen
         human source at threshold 0.5, plus a threshold-transfer check: the threshold that gives 2% FPR on the
         model's OWN human test set, then recall on bot_test and FPR on the unseen humans at that threshold;
  permutation importance (AUC drop on the held-out test set, 3 shuffles) in the pooled model.
Then: paired comparisons vs (a), human-vs-human for the 16- and 12-feature sets, ranking.
Usage: python src/16_compare_models.py [--seeds 0,1]      Outputs: results/team_*.csv
"""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score

import common
import config
import team_models as tm

LO, HI = config.RANGE_PCT
KEYS, NAMES = tm.KEYS, tm.NAMES
TRAIN = ["bot_train", "it_human_train", "us_human_train"]
EVALS = {"overall": ["it_human_test", "us_human_test"], "italian": ["it_human_test"], "american": ["us_human_test"]}
CROSS = {"A": ("it_human_train", "us_human"), "B": ("us_human_train", "it_human")}
PERM_REPEATS, FIXED_FPR = 3, 0.02


def metrics(y, s):
    y = np.asarray(y)
    pred = (s >= 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y, s)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, s), "false_positive_rate": 100 * (pred[y == 0] == 1).mean(),
            "recall_at_2pct_fpr": float(np.interp(FIXED_FPR, fpr, tpr))}


def run_seed(seed):
    f, fs = common.final_features()
    FE = tm.feature_lists(f)
    union = sorted(set(FE["a"]) | set(FE["e"]))
    assert fs[union].notna().all().all(), "NaN after merging the sampled time features"
    sp = pd.read_csv(config.RESULTS / "splits.csv")
    d = fs.assign(split=fs["user_id"].map(sp[sp["seed"] == seed].set_index("user_id")["split"]))
    assert d["split"].notna().all()
    bot_te = d[d["split"] == "bot_test"]
    out = {"pooled": [], "cross": [], "perm": []}

    def build(train_splits):
        tr = d[d["split"].isin(train_splits)]
        members = {k: tm.fit_member(k, tr, FE[k], seed) for k in "abcef"}
        platts = {k: tm.fit_platt(k, tr, FE[k], seed) for k in "abce"}
        return lambda df: tm.score_all(members, platts, df, FE)

    scorer = build(TRAIN)
    for name, hs in EVALS.items():
        t = pd.concat([bot_te, d[d["split"].isin(hs)]])
        s = scorer(t)
        for k in KEYS:
            out["pooled"].append({"model": k, "seed": seed, "eval_set": name, "n_test": len(t), **metrics(t["label"], s[k])})
    t = pd.concat([bot_te, d[d["split"].isin(EVALS["overall"])]])
    y, base = t["label"].values, scorer(t)
    auc0 = {k: roc_auc_score(y, base[k]) for k in KEYS}
    rng = np.random.default_rng(seed)
    for feat in union:
        drops = {k: [] for k in KEYS}
        for _ in range(PERM_REPEATS):
            tp = t.copy()
            tp[feat] = rng.permutation(tp[feat].values)
            sp_ = scorer(tp)
            for k in KEYS:
                drops[k].append(auc0[k] - roc_auc_score(y, sp_[k]))
        out["perm"] += [{"model": k, "seed": seed, "feature": feat, "importance": float(np.mean(drops[k]))} for k in KEYS]

    for m, (hum_tr, unseen_src) in CROSS.items():
        scorer = build(["bot_train", hum_tr])
        own = pd.concat([bot_te, d[d["split"] == hum_tr.replace("_train", "_test")]])
        unseen = d[d["source"] == unseen_src]  # ALL accounts of the human source never seen in training
        s_own, s_bot, s_un = scorer(own), scorer(bot_te), scorer(unseen)
        for k in KEYS:
            mt = metrics(own["label"], s_own[k])
            hs = s_own[k][own["label"].values == 0]
            thr = np.quantile(hs, 1 - FIXED_FPR)  # 2% FPR on the model's own human test set, strict '>'
            out["cross"].append({"model": k, "seed": seed, "cross": m, "own_f1": mt["f1"], "own_roc_auc": mt["roc_auc"],
                                 "own_false_positive_rate": mt["false_positive_rate"], "bot_test_pct_caught": 100 * (s_bot[k] >= 0.5).mean(),
                                 "unseen_n": len(unseen), "unseen_false_positive_rate": 100 * (s_un[k] >= 0.5).mean(),
                                 "recall_at_own_2pct_threshold": 100 * (s_bot[k] > thr).mean(),
                                 "own_fpr_at_that_threshold": 100 * (hs > thr).mean(),
                                 "unseen_fpr_at_that_threshold": 100 * (s_un[k] > thr).mean()})
    return out


def summarize(by, keys, cols):
    g = by.groupby(keys, sort=False)[cols]
    res = pd.concat({"mean": g.mean(), "lo": g.quantile(LO / 100), "hi": g.quantile(HI / 100)}, axis=1)
    res.columns = [f"{m}_{s}" for s, m in res.columns]
    return res.reset_index()


def fmt(r, c, nd=3):
    return f"{r[c + '_mean']:.{nd}f} [{r[c + '_lo']:.{nd}f}, {r[c + '_hi']:.{nd}f}]"


def human_vs_human(f, fs, FE):
    h = fs[fs["source"] != "bot"]
    y = (h["source"] == "us_human").astype(int)
    rows = []
    for name, feats in [("16 features (models a, b, c)", FE["a"]), ("12 features (models e, f)", FE["e"])]:
        model, order = common.make_lr(feats)
        aucs = [cross_val_score(model, h[feats], y, scoring="roc_auc",
                                cv=StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=s)).mean() for s in config.SPLIT_SEEDS]
        model.fit(h[feats], y)
        coef = pd.Series(model.named_steps["clf"].coef_[0], index=order)
        top = coef.reindex(coef.abs().sort_values(ascending=False).index).head(5)
        rows.append({"feature_set": name, "n_it_human": int((y == 0).sum()), "n_us_human": int((y == 1).sum()),
                     "roc_auc_mean": np.mean(aucs), "roc_auc_lo": np.percentile(aucs, LO), "roc_auc_hi": np.percentile(aucs, HI),
                     "top5 (coef>0 pushes toward American)": "; ".join(f"{k} ({v:+.2f})" for k, v in top.items())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(map(str, config.SPLIT_SEEDS)))
    seeds = [int(s) for s in ap.parse_args().seeds.split(",")]
    res = Parallel(n_jobs=min(len(seeds), 9))(delayed(run_seed)(s) for s in seeds)
    by = pd.DataFrame([r for o in res for r in o["pooled"]])
    cs = pd.DataFrame([r for o in res for r in o["cross"]])
    perm = pd.DataFrame([r for o in res for r in o["perm"]])
    R = config.RESULTS
    by.round(5).to_csv(R / "team_pooled_by_split.csv", index=False)
    cs.round(5).to_csv(R / "team_cross_by_split.csv", index=False)
    perm.round(6).to_csv(R / "team_permutation_by_split.csv", index=False)

    pooled = summarize(by, ["model", "eval_set"], ["precision", "recall", "f1", "roc_auc", "false_positive_rate", "recall_at_2pct_fpr"])
    pooled.insert(2, "n_splits", len(seeds))
    pooled.round(4).to_csv(R / "team_pooled_results.csv", index=False)
    cross = summarize(cs, ["model", "cross"], ["own_f1", "own_roc_auc", "own_false_positive_rate", "bot_test_pct_caught", "unseen_false_positive_rate",
                                               "recall_at_own_2pct_threshold", "own_fpr_at_that_threshold", "unseen_fpr_at_that_threshold"])
    cross.round(3).to_csv(R / "team_cross_results.csv", index=False)

    print(f"\n=== POOLED (train on bots + both human sources), mean [2.5%, 97.5%] over {len(seeds)} splits")
    for k in KEYS:
        print(f"\n{NAMES[k]}   [{tm.AUTHOR[k]}]")
        for _, r in pooled[pooled["model"] == k].iterrows():
            print(f"   {r['eval_set']:<9} F1 {fmt(r, 'f1')}  AUC {fmt(r, 'roc_auc')}  prec {r['precision_mean']:.3f}  rec {r['recall_mean']:.3f}"
                  f"  FPR% {fmt(r, 'false_positive_rate', 2)}  recall@2%FPR {fmt(r, 'recall_at_2pct_fpr')}")
    print("\n=== CROSS-SOURCE: FPR % on ALL accounts of the human source never seen (threshold 0.5), and at the own-2%-FPR threshold")
    for k in KEYS:
        for _, r in cross[cross["model"] == k].iterrows():
            print(f"   {NAMES[k][:44]:<44} Model {r['cross']}: unseen FPR {fmt(r, 'unseen_false_positive_rate', 1)} | own FPR {r['own_false_positive_rate_mean']:.1f}"
                  f" | bots caught {r['bot_test_pct_caught_mean']:.1f}% | at own-2% threshold: recall {r['recall_at_own_2pct_threshold_mean']:.1f}%, unseen FPR {fmt(r, 'unseen_fpr_at_that_threshold', 1)}")

    # permutation importance: top 5 by mean over splits
    pm = perm.groupby(["model", "feature"])["importance"].agg(["mean", lambda x: np.percentile(x, LO), lambda x: np.percentile(x, HI)]).reset_index()
    pm.columns = ["model", "feature", "importance_mean", "lo", "hi"]
    top5 = pm.sort_values(["model", "importance_mean"], ascending=[True, False]).groupby("model").head(5)
    top5.round(5).to_csv(R / "team_permutation_top5.csv", index=False)
    pm.round(5).to_csv(R / "team_permutation_all_features.csv", index=False)
    print("\n=== PERMUTATION IMPORTANCE (mean AUC drop on held-out test sets), top 5")
    for k in KEYS:
        print(f"   {NAMES[k][:50]:<50} " + "; ".join(f"{r.feature} {r.importance_mean:.3f}" for r in top5[top5['model'] == k].itertuples()))

    # paired comparison vs (a)
    rows = []
    cmp_specs = [("pooled F1 (overall)", by[by["eval_set"] == "overall"], "f1", True),
                 ("pooled FPR % (overall)", by[by["eval_set"] == "overall"], "false_positive_rate", False),
                 ("pooled FPR % (Italian)", by[by["eval_set"] == "italian"], "false_positive_rate", False),
                 ("pooled FPR % (American)", by[by["eval_set"] == "american"], "false_positive_rate", False),
                 ("recall at 2% FPR (overall)", by[by["eval_set"] == "overall"], "recall_at_2pct_fpr", True),
                 ("cross-source FPR % Model A", cs[cs["cross"] == "A"], "unseen_false_positive_rate", False),
                 ("cross-source FPR % Model B", cs[cs["cross"] == "B"], "unseen_false_positive_rate", False)]
    for label, d, col, higher in cmp_specs:
        a = d[d["model"] == "a"].set_index("seed")[col]
        for k in KEYS[1:]:
            x = d[d["model"] == k].set_index("seed")[col]
            diff = x - a
            better = int((diff > 0).sum() if higher else (diff < 0).sum())
            worse = int((diff < 0).sum() if higher else (diff > 0).sum())
            rows.append({"comparison": label, "model": k, "mean_a": a.mean(), "mean_model": x.mean(), "mean_diff_model_minus_a": diff.mean(),
                         "diff_lo": np.percentile(diff, LO), "diff_hi": np.percentile(diff, HI), "splits_model_better": better, "splits_model_worse": worse})
    paired = pd.DataFrame(rows)
    paired.round(4).to_csv(R / "team_paired_vs_a.csv", index=False)
    print("\n=== PAIRED vs (a) logistic 16: mean difference (model minus a) [2.5%, 97.5%]; splits where the model is better / worse")
    for label in paired["comparison"].unique():
        print(f"  {label}")
        for _, r in paired[paired["comparison"] == label].iterrows():
            print(f"     {r['model']}: {r['mean_diff_model_minus_a']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]  better {r['splits_model_better']}/ worse {r['splits_model_worse']}")

    # ranking 1 (as specified): cross-source FPR at threshold 0.5 first, then FPR gap between human groups, then pooled F1.
    # ranking 2 (robust to calibration): cross-source FPR on the unseen humans at the threshold that gives 2% FPR on the
    # model's OWN human test set, then the same two tie-breakers.
    rk = []
    for k in KEYS:
        c = cross[cross["model"] == k].set_index("cross")
        p = pooled[pooled["model"] == k].set_index("eval_set")
        rk.append({"model": k, "name": NAMES[k], "cross_source_fpr_mean_AB": (c.loc["A", "unseen_false_positive_rate_mean"] + c.loc["B", "unseen_false_positive_rate_mean"]) / 2,
                   "cross_A": c.loc["A", "unseen_false_positive_rate_mean"], "cross_B": c.loc["B", "unseen_false_positive_rate_mean"],
                   "transfer_fpr_mean_AB": (c.loc["A", "unseen_fpr_at_that_threshold_mean"] + c.loc["B", "unseen_fpr_at_that_threshold_mean"]) / 2,
                   "transfer_A": c.loc["A", "unseen_fpr_at_that_threshold_mean"], "transfer_B": c.loc["B", "unseen_fpr_at_that_threshold_mean"],
                   "fpr_gap_italian_vs_american": abs(p.loc["italian", "false_positive_rate_mean"] - p.loc["american", "false_positive_rate_mean"]),
                   "pooled_f1": p.loc["overall", "f1_mean"], "pooled_fpr": p.loc["overall", "false_positive_rate_mean"],
                   "recall_at_2pct_fpr": p.loc["overall", "recall_at_2pct_fpr_mean"]})
    rk = pd.DataFrame(rk)
    rk["rank_at_0.5"] = rk.sort_values(["cross_source_fpr_mean_AB", "fpr_gap_italian_vs_american", "pooled_f1"], ascending=[True, True, False]).reset_index().reset_index().set_index("index")["level_0"].reindex(rk.index) + 1
    rk["rank_threshold_transfer"] = rk.sort_values(["transfer_fpr_mean_AB", "fpr_gap_italian_vs_american", "pooled_f1"], ascending=[True, True, False]).reset_index().reset_index().set_index("index")["level_0"].reindex(rk.index) + 1
    rk = rk.sort_values("rank_at_0.5")
    rk.round(3).to_csv(R / "team_ranking.csv", index=False)
    print("\n=== RANKING (1: cross-source FPR at 0.5, then FPR gap, then F1;  2: same but cross-source FPR at each model's own-2%-FPR threshold)")
    print(rk.drop(columns=["name"]).round(3).to_string(index=False))

    # paired comparison against the model ranked first at 0.5 (post hoc: chosen after seeing the ranking)
    best = rk.iloc[0]["model"]
    gap = by[by["eval_set"].isin(["italian", "american"])].pivot_table(index=["model", "seed"], columns="eval_set", values="false_positive_rate")
    gap = (gap["italian"] - gap["american"]).abs().rename("gap").reset_index()
    specs = [("pooled F1 (overall)", by[by["eval_set"] == "overall"], "f1", True),
             ("pooled FPR % (overall)", by[by["eval_set"] == "overall"], "false_positive_rate", False),
             ("FPR gap Italian vs American (points)", gap, "gap", False),
             ("cross-source FPR % Model A (0.5)", cs[cs["cross"] == "A"], "unseen_false_positive_rate", False),
             ("cross-source FPR % Model B (0.5)", cs[cs["cross"] == "B"], "unseen_false_positive_rate", False),
             ("cross-source FPR % Model A (own-2% threshold)", cs[cs["cross"] == "A"], "unseen_fpr_at_that_threshold", False),
             ("cross-source FPR % Model B (own-2% threshold)", cs[cs["cross"] == "B"], "unseen_fpr_at_that_threshold", False)]
    rows = []
    for label, d, col, higher in specs:
        a = d[d["model"] == best].set_index("seed")[col]
        for k in KEYS:
            if k == best:
                continue
            x = d[d["model"] == k].set_index("seed")[col]
            diff = x - a
            rows.append({"comparison": label, "reference_model": best, "model": k, "mean_ref": a.mean(), "mean_model": x.mean(),
                         "mean_diff_model_minus_ref": diff.mean(), "diff_lo": np.percentile(diff, LO), "diff_hi": np.percentile(diff, HI),
                         "splits_model_better": int((diff > 0).sum() if higher else (diff < 0).sum()),
                         "splits_model_worse": int((diff < 0).sum() if higher else (diff > 0).sum())})
    pb = pd.DataFrame(rows)
    pb.round(4).to_csv(R / "team_paired_vs_top_ranked.csv", index=False)
    print(f"\n=== PAIRED vs the top-ranked model at 0.5, ({best}): mean difference (model minus {best}) [2.5%, 97.5%]; splits where the model is better / worse")
    for label in pb["comparison"].unique():
        print(f"  {label}")
        for _, r in pb[pb["comparison"] == label].iterrows():
            print(f"     {r['model']}: {r['mean_diff_model_minus_ref']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}]  better {r['splits_model_better']}/ worse {r['splits_model_worse']}")

    f, fs = common.final_features()
    hv = human_vs_human(f, fs, tm.feature_lists(f))
    hv.round(4).to_csv(R / "team_human_vs_human.csv", index=False)
    print("\n=== HUMAN vs HUMAN (E13 vs American), logistic regression, 5-fold CV x 20 fold assignments")
    for _, r in hv.iterrows():
        print(f"   {r['feature_set']}: ROC-AUC {r['roc_auc_mean']:.3f} [{r['roc_auc_lo']:.3f}, {r['roc_auc_hi']:.3f}]; top 5: {r.iloc[-1]}")


if __name__ == "__main__":
    main()
