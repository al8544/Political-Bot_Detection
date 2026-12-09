"""Sanity check, NOT an evaluation: score the Bluesky pilot accounts with the 14-feature Twitter model.

Fits the 14-feature logistic regression (same settings as script 11) on all 3,526 Twitter accounts, then scores the
accounts in bluesky/pilot_features.csv (local, git-ignored; make it with bluesky/fetch.py + bluesky/features.py).
Only aggregates are written to results/ (bluesky_pilot_scores_summary.csv); per-account scores go to the git-ignored
bluesky/pilot_scores.csv. Not part of run_all.py because it needs the locally fetched Bluesky cache.
Also writes results/final_model14_coefficients.csv (model-level, no account data).
"""
import numpy as np
import pandas as pd

import common
import config

PILOT = config.ROOT / "bluesky" / "pilot_features.csv"


def main():
    if not PILOT.exists():
        print(f"{PILOT} not found: run `python bluesky/fetch.py bluesky/handles_pilot.txt` and `python bluesky/features.py` first")
        return
    f, fs = common.final_features()
    feats = common.bluesky_shared_features(common.feature_sets(f)[config.FINAL_FEATURE_SET])
    model, order = common.make_lr(feats)
    model.fit(fs[feats], fs["label"])
    coef = pd.Series(model.named_steps["clf"].coef_[0], index=order)
    coef.reindex(coef.abs().sort_values(ascending=False).index).round(4).rename("coef").to_csv(
        config.RESULTS / "final_model14_coefficients.csv", index_label="feature")
    print("14-feature model coefficients (fit on all accounts):\n", coef.reindex(coef.abs().sort_values(ascending=False).index).round(3).to_string())

    b = pd.read_csv(PILOT)
    missing = [c for c in feats if c not in b]
    assert not missing, missing
    b["reason_not_scored"] = np.where(~b["eligible"], "fewer than 20 items", np.where(b[feats].isna().any(axis=1), "feature undefined (no authored posts)", ""))
    ok = b["reason_not_scored"] == ""
    b["p_bot"] = np.nan
    b.loc[ok, "p_bot"] = model.predict_proba(b.loc[ok, feats])[:, 1]
    b[["handle", "bot_self_label", "reason_not_scored", "p_bot"]].to_csv(config.ROOT / "bluesky" / "pilot_scores.csv", index=False)  # local only

    lo, hi = fs[feats].min(), fs[feats].max()
    outside = ((b.loc[ok, feats] < lo) | (b.loc[ok, feats] > hi))
    rows = []
    for name, g in [("self-labelled bot", b[b["bot_self_label"]]), ("other (no self-applied bot label)", b[~b["bot_self_label"]])]:
        p = g["p_bot"].dropna()
        rows.append({"group": name, "accounts": len(g), "scored": len(p), "not_scored_too_few_items": int((g["reason_not_scored"] == "fewer than 20 items").sum()),
                     "not_scored_feature_undefined": int(g["reason_not_scored"].str.startswith("feature undefined").sum()),
                     "mean_p_bot": p.mean(), "median_p_bot": p.median(), "min_p_bot": p.min(), "max_p_bot": p.max(),
                     "share_p_ge_0.5": (p >= 0.5).mean() if len(p) else np.nan,
                     "scored_with_a_feature_outside_twitter_training_range": int(outside.loc[g.index.intersection(outside.index)].any(axis=1).sum())})
    summ = pd.DataFrame(rows)
    summ.round(3).to_csv(config.RESULTS / "bluesky_pilot_scores_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nBluesky pilot, aggregate only (sanity check, not an evaluation):\n", summ.round(3).T.to_string(header=False))
    print("\nfeatures outside the Twitter training range (count of scored accounts):", outside.sum()[outside.sum() > 0].to_dict())


if __name__ == "__main__":
    main()
