"""Profile-only model (10 features from users.csv, script 13). No tuning on test data; threshold 0.5.

Two populations, both over the 20 seeds in config.SPLIT_SEEDS:
  all     = all 5,946 accounts, incl. American humans with no tweets (splits: results/splits_profile.csv)
  matched = the 3,526 accounts of the tweet model, with the SAME splits as the tweet model (results/splits.csv),
            so profile-only and tweet-model results are paired split by split.
Parts: 1 single-feature baseline; 2 human-vs-human AUC; 3 pooled logistic regression (F1, ROC-AUC, FPR overall and per
human source); 4 cross-source Models A/B (logistic + tree); 5 comparison with the 16-feature tweet model; 6 coefficients.
Outputs: results/profile_*.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

import common
import config

FEATS, SEEDS = config.PROFILE_FEATURES, config.SPLIT_SEEDS
LO, HI = config.RANGE_PCT
M = ["precision", "recall", "f1", "roc_auc", "false_positive_rate"]
TRAIN = ["bot_train", "it_human_train", "us_human_train"]
EVALS = {"overall": ["it_human_test", "us_human_test"], "italian": ["it_human_test"], "american": ["us_human_test"]}
MODELS = {"A": ("bot_train", "it_human_train", "us_human"), "B": ("bot_train", "us_human_train", "it_human")}


def metrics(y, pred, prob):
    return {"precision": precision_score(y, pred), "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, prob), "false_positive_rate": 100 * (pred[(y == 0).values] == 1).mean()}


def summarize(by, keys, cols):
    g = by.groupby(keys, sort=False)[cols]
    res = pd.concat({"mean": g.mean(), "lo": g.quantile(LO / 100), "hi": g.quantile(HI / 100)}, axis=1)
    res.columns = [f"{m}_{s}" for s, m in res.columns]
    return res.reset_index()


def with_split(f, sp, seed):
    d = f.assign(split=f["user_id"].map(sp[sp["seed"] == seed].set_index("user_id")["split"]))
    assert d["split"].notna().all()
    return d


def pooled(f, sp, pop):
    rows, coefs = [], []
    for seed in SEEDS:
        d = with_split(f, sp, seed)
        tr = d[d["split"].isin(TRAIN)]
        model, order = common.make_lr(FEATS)
        model.fit(tr[FEATS], tr["label"])
        coefs += [{"seed": seed, "feature": k, "coef": v} for k, v in zip(order, model.named_steps["clf"].coef_[0])]
        bot = d[d["split"] == "bot_test"]
        for name, hs in EVALS.items():
            t = pd.concat([bot, d[d["split"].isin(hs)]])
            rows.append({"population": pop, "seed": seed, "eval_set": name, "n_test": len(t),
                         **metrics(t["label"], model.predict(t[FEATS]), model.predict_proba(t[FEATS])[:, 1])})
        if pop == "all":  # American test humans with vs without any exported tweet
            us = d[d["split"] == "us_human_test"]
            p = model.predict(us[FEATS])
            for nm, m in [("american_with_tweets", us["has_tweets"] == 1), ("american_without_tweets", us["has_tweets"] == 0)]:
                rows.append({"population": pop, "seed": seed, "eval_set": nm, "n_test": int(m.sum()),
                             "false_positive_rate": 100 * (p[m.values] == 1).mean()})
    return pd.DataFrame(rows), pd.DataFrame(coefs)


def cross_source(f, sp, pop):
    rows = []
    for seed in SEEDS:
        d = with_split(f, sp, seed)
        bot_te = d[d["split"] == "bot_test"]
        for m, (bot_tr, hum_tr, unseen_src) in MODELS.items():
            tr = d[d["split"].isin([bot_tr, hum_tr])]
            te = pd.concat([bot_te, d[d["split"] == hum_tr.replace("_train", "_test")]])
            unseen = d[d["source"] == unseen_src]  # ALL accounts of the human source this model never saw
            for clf in ("logistic", "tree"):
                if clf == "logistic":
                    model, _ = common.make_lr(FEATS)
                    model.fit(tr[FEATS], tr["label"])
                    depth = np.nan
                else:
                    model = common.make_tree(seed).fit(tr[FEATS], tr["label"])
                    depth = model.best_params_["max_depth"]
                mt = metrics(te["label"], model.predict(te[FEATS]), model.predict_proba(te[FEATS])[:, 1])
                un = model.predict(unseen[FEATS])
                rows.append({"population": pop, "seed": seed, "model": m, "classifier": clf, "tree_max_depth": depth,
                             "own_f1": mt["f1"], "own_roc_auc": mt["roc_auc"], "own_false_positive_rate": mt["false_positive_rate"],
                             "bot_test_pct_caught": 100 * (model.predict(bot_te[FEATS]) == 1).mean(),
                             "unseen_n": len(unseen), "unseen_false_positive_rate": 100 * (un == 1).mean()})
    return pd.DataFrame(rows)


def main():
    p = pd.read_csv(config.PROFILE_PATH)
    pops = {"all": (p, pd.read_csv(config.RESULTS / "splits_profile.csv")),
            "matched": (p[p["in_tweet_model"] == 1], pd.read_csv(config.RESULTS / "splits.csv"))}
    hum = p[p["source"] != "bot"]

    # 1 single-feature baseline (all accounts; thresholds fit on all accounts, so optimistic)
    comps = {"bot vs all humans": p, "bot vs E13 humans": p[p["source"] != "us_human"], "bot vs American humans": p[p["source"] != "it_human"]}
    sf = pd.DataFrame({c: [common.best_threshold_accuracy(d[f], d["label"]) for f in FEATS] for c, d in comps.items()}, index=FEATS)
    sf["flag_above_95"] = sf.max(axis=1) > config.SINGLE_FEATURE_FLAG
    sf = sf.sort_values("bot vs all humans", ascending=False)
    sf.round(4).to_csv(config.RESULTS / "profile_single_feature_baseline.csv", index_label="feature")
    base = {c: max(d["label"].mean(), 1 - d["label"].mean()) for c, d in comps.items()}
    print("1. SINGLE-FEATURE BASELINE, all 5,946 accounts (majority baseline: " + ", ".join(f"{k} {v:.3f}" for k, v in base.items()) + ")")
    print(sf.round(3).to_string())
    print("   flagged (>95%):", list(sf.index[sf["flag_above_95"]]) or "none")

    # 2 human vs human (E13 vs American, all accounts), 5-fold CV x 20 fold assignments
    y = (hum["source"] == "us_human").astype(int)
    model, order = common.make_lr(FEATS)
    aucs = [cross_val_score(model, hum[FEATS], y, scoring="roc_auc", cv=StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=s)).mean() for s in SEEDS]
    model.fit(hum[FEATS], y)
    cf = pd.Series(model.named_steps["clf"].coef_[0], index=order)
    top = cf.reindex(cf.abs().sort_values(ascending=False).index).head(5)
    hv = pd.DataFrame([{"n_it_human": int((y == 0).sum()), "n_us_human": int((y == 1).sum()), "roc_auc_mean": np.mean(aucs),
                        "roc_auc_lo": np.percentile(aucs, LO), "roc_auc_hi": np.percentile(aucs, HI),
                        "top5 (coef>0 pushes toward American)": "; ".join(f"{k} ({v:+.2f})" for k, v in top.items())}])
    hv.round(4).to_csv(config.RESULTS / "profile_human_vs_human.csv", index=False)
    print(f"\n2. HUMAN vs HUMAN (E13 vs American, all accounts): ROC-AUC {np.mean(aucs):.3f} [{np.percentile(aucs, LO):.3f}, {np.percentile(aucs, HI):.3f}]")
    print("   top 5:", hv.iloc[0, -1])

    # 3 pooled logistic regression
    by_list, coef_all = [], None
    for pop, (f, sp) in pops.items():
        b, c = pooled(f, sp, pop)
        by_list.append(b)
        if pop == "all":
            coef_all = c
    by = pd.concat(by_list)
    by.round(4).to_csv(config.RESULTS / "profile_model_by_split.csv", index=False)
    res = summarize(by, ["population", "eval_set"], M)
    res.round(4).to_csv(config.RESULTS / "profile_model_results.csv", index=False)
    print(f"\n3. POOLED LOGISTIC REGRESSION, mean [2.5%, 97.5%] over {len(SEEDS)} splits")
    for pop in pops:
        print(f"  population: {pop} ({len(pops[pop][0])} accounts)")
        for _, r in res[res["population"] == pop].iterrows():
            cells = "  ".join(f"{m} {r[m + '_mean']:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}]" if m != "false_positive_rate" and not np.isnan(r[m + "_mean"])
                              else (f"FPR% {r[m + '_mean']:.2f} [{r[m + '_lo']:.2f}, {r[m + '_hi']:.2f}]" if m == "false_positive_rate" else "") for m in M)
            print(f"    {r['eval_set']:<24} {cells}")

    # 4 cross-source
    cs = pd.concat([cross_source(f, sp, pop) for pop, (f, sp) in pops.items()])
    cs.round(4).to_csv(config.RESULTS / "profile_cross_source_by_split.csv", index=False)
    csr = summarize(cs, ["population", "model", "classifier"], ["own_f1", "own_roc_auc", "own_false_positive_rate", "bot_test_pct_caught", "unseen_false_positive_rate", "tree_max_depth"])
    csr.round(3).to_csv(config.RESULTS / "profile_cross_source_results.csv", index=False)
    print("\n4. CROSS-SOURCE (profile-only), FPR % on ALL accounts of the human source never seen, mean [2.5%, 97.5%]")
    for pop in pops:
        d = csr[csr["population"] == pop]
        print(f"  population {pop}:")
        for _, r in d.iterrows():
            print(f"    Model {r['model']} {r['classifier']:<8} unseen FPR {r['unseen_false_positive_rate_mean']:.1f} [{r['unseen_false_positive_rate_lo']:.1f}, {r['unseen_false_positive_rate_hi']:.1f}]"
                  f" | own-source FPR {r['own_false_positive_rate_mean']:.1f} | own F1 {r['own_f1_mean']:.3f} | bots caught {r['bot_test_pct_caught_mean']:.1f}%")

    # 5 comparison with the 16-feature tweet model, paired by split on the matched population
    tw = pd.read_csv(config.RESULTS / "final_model_by_split.csv")
    tw = tw[tw["variant"].str.startswith("final (")]
    pm = by[by["population"] == "matched"]
    rows = []
    for ev in EVALS:
        for m in M:
            a = tw[tw["eval_set"] == ev].set_index("seed")[m]
            b = pm[pm["eval_set"] == ev].set_index("seed")[m]
            d = b - a
            rows.append({"comparison": "overall metrics", "eval_set": ev, "metric": m, "tweet_model_16_features": a.mean(),
                         "profile_only_matched": b.mean(), "profile_only_all_accounts": by[(by["population"] == "all") & (by["eval_set"] == ev)][m].mean(),
                         "paired_diff_profile_minus_tweet": d.mean(), "diff_lo": np.percentile(d, LO), "diff_hi": np.percentile(d, HI),
                         "splits_profile_higher": int((d > 0).sum()), "splits_profile_lower": int((d < 0).sum())})
    tw_cs = pd.read_csv(config.RESULTS / "cross_source_by_split.csv")
    tw_cs = tw_cs[tw_cs["feature_set"] == "c"]
    pcs = cs[cs["population"] == "matched"]
    for (m, clf), g in pcs.groupby(["model", "classifier"]):
        a = tw_cs[(tw_cs["model"] == m) & (tw_cs["classifier"] == clf)].set_index("seed")["unseen_false_positive_rate"]
        b = g.set_index("seed")["unseen_false_positive_rate"]
        d = b - a
        rows.append({"comparison": "cross-source unseen FPR", "eval_set": f"Model {m} {clf}", "metric": "unseen_false_positive_rate",
                     "tweet_model_16_features": a.mean(), "profile_only_matched": b.mean(),
                     "profile_only_all_accounts": cs[(cs["population"] == "all") & (cs["model"] == m) & (cs["classifier"] == clf)]["unseen_false_positive_rate"].mean(),
                     "paired_diff_profile_minus_tweet": d.mean(), "diff_lo": np.percentile(d, LO), "diff_hi": np.percentile(d, HI),
                     "splits_profile_higher": int((d > 0).sum()), "splits_profile_lower": int((d < 0).sum())})
    cmp = pd.DataFrame(rows)
    cmp.round(4).to_csv(config.RESULTS / "profile_vs_tweet_comparison.csv", index=False)
    print("\n5. PROFILE-ONLY vs 16-FEATURE TWEET MODEL (means; paired difference on the same accounts and splits)")
    for _, r in cmp.iterrows():
        print(f"  {r['comparison'][:7]:<8} {r['eval_set']:<18} {r['metric']:<20} tweet {r['tweet_model_16_features']:.3f} | profile(matched) {r['profile_only_matched']:.3f} | profile(all) {r['profile_only_all_accounts']:.3f}"
              f" | diff {r['paired_diff_profile_minus_tweet']:+.3f} [{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] ({r['splits_profile_higher']}/{r['splits_profile_lower']})")
    print("   note: cross-source comparison uses the tweet model's feature set (c) from round 2")

    # 6 coefficients: fit on all 5,946 accounts; mean and range over the 20 split fits (population all)
    model, order = common.make_lr(FEATS)
    model.fit(p[FEATS], p["label"])
    final = pd.Series(model.named_steps["clf"].coef_[0], index=order)
    sc = coef_all.groupby("feature")["coef"]
    out = pd.DataFrame({"coef_final_fit": final, "odds_ratio_per_sd": np.exp(final), "coef_mean_20_splits": sc.mean(),
                        "coef_lo": sc.quantile(LO / 100), "coef_hi": sc.quantile(HI / 100),
                        "same_sign_in_splits_of_20": coef_all.groupby("feature")["coef"].apply(lambda x: int((np.sign(x) == np.sign(x.mean())).sum()))})
    out = out.reindex(final.abs().sort_values(ascending=False).index)
    out.insert(0, "rank", range(1, len(out) + 1))
    out.round(4).to_csv(config.RESULTS / "profile_model_coefficients.csv", index_label="feature")
    print("\n6. FINAL COEFFICIENTS (fit on all 5,946 accounts; standardized, log1p for heavy-tailed; positive = more bot-like)")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
