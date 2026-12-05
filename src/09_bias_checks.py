"""Bias checks. Outputs in results/: human_vs_human.csv, single_feature_baseline.csv, top_features.csv.

1. Human vs human: can the features tell E13 (IT) humans from American humans? (5-fold CV logistic regression)
2. Single-feature baseline: best accuracy of one threshold per feature for bot vs human.
3. Top 10 features of Model A and Model B side by side (logistic |coef| and tree importance).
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


def human_vs_human(f, feats):
    h = f[f["source"] != "bot"]
    y = (h["source"] == "us_human").astype(int)
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    out = []
    for name, cols in [("all features", feats),
                       ("supplementary: without UTC hour-block features", [c for c in feats if not c.startswith("share_utc")])]:
        model, order = common.make_lr(cols)
        auc = cross_val_score(model, h[cols], y, cv=cv, scoring="roc_auc")
        model.fit(h[cols], y)
        coef = pd.Series(model.named_steps["clf"].coef_[0], index=order)
        top = coef.reindex(coef.abs().sort_values(ascending=False).index).head(5)
        out.append({"feature_set": name, "n_it_human": int((y == 0).sum()), "n_us_human": int((y == 1).sum()),
                    "roc_auc_mean": auc.mean(), "roc_auc_std": auc.std(),
                    "top5_features (coef >0 pushes toward US)": "; ".join(f"{k} ({v:+.2f})" for k, v in top.items())})
    res = pd.DataFrame(out)
    res.round(4).to_csv(config.RESULTS / "human_vs_human.csv", index=False)
    print("1. HUMAN vs HUMAN (E13 vs American), 5-fold CV logistic regression")
    print(res.round(3).T.to_string(header=False))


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


def top_features(feats):
    w = pd.read_csv(config.RESULTS / "model_feature_weights.csv")
    rows = []
    for clf in ("logistic", "tree"):
        tabs = {}
        for m in ("A", "B"):
            d = w[(w["model"] == m) & (w["classifier"] == clf)].set_index("feature")["weight"]
            d = d.reindex(d.abs().sort_values(ascending=False).index)
            d = d[d != 0]  # a feature the model never uses (zero tree importance) is not "top"
            tabs[m] = pd.DataFrame({"rank": range(1, len(d) + 1), "value": d.values}, index=d.index)
        top = {m: set(t.index[:10]) for m, t in tabs.items()}
        get = lambda m, feat, col: tabs[m][col].get(feat, np.nan)
        for feat in sorted(top["A"] | top["B"], key=lambda x: (np.nanmin([get("A", x, "rank"), get("B", x, "rank")]), x)):
            rows.append({"classifier": clf, "feature": feat,
                         "A_rank": get("A", feat, "rank"), "A_value": get("A", feat, "value"),
                         "B_rank": get("B", feat, "rank"), "B_value": get("B", feat, "value"),
                         "in_top10_of_both": feat in top["A"] and feat in top["B"]})
        print(f"\n3. TOP 10 FEATURES, {clf} ({'standardized coefficient' if clf == 'logistic' else 'importance'}); * = in both models' top 10")
        print(f"{'rank':>4}  {'Model A (bot + E13)':<34} {'Model B (bot + American)':<34}")
        for i in range(10):
            cells = []
            for m in ("A", "B"):
                t = tabs[m]
                if i >= len(t):
                    cells.append("-  (importance 0)")
                    continue
                feat, val = t.index[i], t["value"].iloc[i]
                cells.append(f"{feat} ({val:+.3f}){' *' if feat in top['A'] and feat in top['B'] else ''}")
            print(f"{i + 1:>4}  {cells[0]:<34} {cells[1]:<34}")
        print(f"  in both top-10: {sorted(top['A'] & top['B'])}")
    pd.DataFrame(rows).round(4).to_csv(config.RESULTS / "top_features.csv", index=False)


def main():
    f = pd.read_csv(config.FEATURES_PATH)
    feats = common.feature_columns(f)
    human_vs_human(f, feats)
    single_feature(f, feats)
    top_features(feats)


if __name__ == "__main__":
    main()
