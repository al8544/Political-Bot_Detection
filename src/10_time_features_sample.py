"""Recompute hour_entropy, max_6h_share, active_hours on a fixed random sample of TIME_SAMPLE_SIZE (100) tweets
per account, drawn from the account's latest-200 window. Accounts with fewer than 100 tweets use all of them.

Why: these features depend on how many tweets are used (fewer tweets -> fewer active hours, lower entropy), and the
window holds 20-200 tweets. Sampling 100 removes that dependence for every account with >= 100 tweets.

Output: data/processed/time_features_sample100.csv (user_id, source, n_window_tweets, n_sampled, the 3 features),
results/time_feature_sample_summary.csv. As a check, the same code on the full window must reproduce features.csv.
"""
import numpy as np
import pandas as pd

import common
import config


def main():
    f = pd.read_csv(config.FEATURES_PATH, usecols=["user_id", "source", "hour_entropy", "max_6h_share", "active_hours"]).set_index("user_id")
    parts = []
    for name in config.SOURCES:
        t = common.read_table(common.table_path(name, "recent"), columns=["user_id", "created_at"])
        parts.append(t[t["user_id"].isin(f.index)])
    t = pd.concat(parts, ignore_index=True)
    t["ts"] = common.parse_twitter_dt(t["created_at"])
    t = t.sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)

    full = common.shape_time_features(t)  # refactor check: must equal the round-2 columns in features.csv
    for c in full:
        assert np.allclose(full.loc[f.index, c], f[c]), f"{c}: full-window recompute differs from features.csv"

    rng = np.random.default_rng(config.TIME_SAMPLE_SEED)
    t["_r"] = rng.random(len(t))
    keep = t.groupby("user_id")["_r"].rank(method="first") <= config.TIME_SAMPLE_SIZE  # uniform sample of up to 100 per account
    samp = t[keep]
    out = common.shape_time_features(samp)
    out.insert(0, "n_sampled", samp.groupby("user_id").size())
    out.insert(0, "n_window_tweets", t.groupby("user_id").size())
    out.insert(0, "source", f["source"])
    out = out.loc[f.index].reset_index()
    out.to_csv(config.PROCESSED / "time_features_sample100.csv", index=False)

    s = out.groupby("source").agg(accounts=("user_id", "size"),
                                  accounts_below_100_use_all=("n_window_tweets", lambda x: int((x < config.TIME_SAMPLE_SIZE).sum())),
                                  accounts_sampled_down=("n_window_tweets", lambda x: int((x >= config.TIME_SAMPLE_SIZE).sum())),
                                  min_window=("n_window_tweets", "min"), median_window=("n_window_tweets", "median"))
    s.loc["all"] = [s["accounts"].sum(), s["accounts_below_100_use_all"].sum(), s["accounts_sampled_down"].sum(),
                    out["n_window_tweets"].min(), out["n_window_tweets"].median()]
    s.astype(int).to_csv(config.RESULTS / "time_feature_sample_summary.csv")
    print("full-window recompute reproduces features.csv: OK")
    print(s.astype(int).to_string())
    print("\nmedian feature values, sample-100 vs full window:")
    print(pd.concat({"sample100": out.groupby("source")[list(full)].median(), "full": f.groupby("source")[list(full)].median()}, axis=1).round(3).to_string())


if __name__ == "__main__":
    main()
