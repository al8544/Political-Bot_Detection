"""Account-level features from each account's most recent tweets (accounts with >= MIN_TWEETS_FOR_ACCOUNT).

Step 1, source-artifact check (results/source_artifact_check.csv, source_artifact_agreement.csv,
excluded_fields.csv): how each field is stored per source. Features avoid any field stored
differently by source (config.EXCLUDED_FIELDS says what and why).
Step 2, features -> data/processed/features.csv. Skipped if that file exists.

No calendar-date, account-age or location features. Hour blocks use UTC for every source.
"""
import html

import numpy as np
import pandas as pd

import common
import config

TWEET_COLS = ["text", "created_at", "in_reply_to_status_id", "in_reply_to_user_id", "retweeted_status_id",
              "num_urls", "num_hashtags", "num_mentions", "has_geo"]
USER_COLS = ["followers_count", "friends_count", "statuses_count"]
RT_RE, MENTION_RE, URL_RE, HASH_RE = r"^RT @", r"@\w+", r"https?://", r"#\w+"


def unescape(s):
    return s.map(lambda x: html.unescape(x) if isinstance(x, str) else x)


def pct_row(s):
    num = pd.to_numeric(s, errors="coerce")
    return {"pct_null": 100 * s.isna().mean(), "pct_empty": 100 * (s.astype(str).str.strip() == "").mean(),
            "pct_zero": 100 * (num == 0).mean()}


def artifact_check(tweets, users):
    rows, agree = [], []
    for name in config.SOURCES:
        t, u = tweets[name], users[name]
        for c in TWEET_COLS:
            rows.append({"field": c, "source": name, **(pct_row(t[c]) if c in t else {"pct_null": np.nan})})
        for c in USER_COLS:
            rows.append({"field": f"users.{c}", "source": name, **pct_row(u[c])})
        tx = unescape(t["text"])
        ok = tx.notna()
        num = lambda c: pd.to_numeric(t[c], errors="coerce")
        rt_text = tx.str.match(RT_RE)
        agree.append({"source": name,
                      "retweet_in_text_pct": 100 * rt_text[ok].mean(),
                      "retweet_in_retweeted_status_id_pct": 100 * (num("retweeted_status_id") > 0).mean(),
                      "reply_in_status_id_pct": 100 * (num("in_reply_to_status_id") > 0).mean(),
                      "reply_in_user_id_pct": 100 * (num("in_reply_to_user_id") > 0).mean(),
                      "text_null_pct": 100 * (~ok).mean(),
                      **{f"{k}_col_vs_text_agree_pct": 100 * (num(col)[ok] == tx[ok].str.count(rx)).mean()
                         for k, col, rx in [("urls", "num_urls", URL_RE), ("hashtags", "num_hashtags", HASH_RE),
                                            ("mentions", "num_mentions", MENTION_RE)]},
                      **{f"{k}_col_mean": num(col).mean() for k, col in
                         [("urls", "num_urls"), ("hashtags", "num_hashtags"), ("mentions", "num_mentions")]},
                      **{f"{k}_text_mean": tx[ok].str.count(rx).mean() for k, rx in
                         [("urls", URL_RE), ("hashtags", HASH_RE), ("mentions", MENTION_RE)]}})
    res = pd.DataFrame(rows).round(2)
    ag = pd.DataFrame(agree).round(2)
    res.to_csv(config.RESULTS / "source_artifact_check.csv", index=False)
    ag.to_csv(config.RESULTS / "source_artifact_agreement.csv", index=False)
    pd.DataFrame(list(config.EXCLUDED_FIELDS.items()), columns=["field", "reason"]).to_csv(
        config.RESULTS / "excluded_fields.csv", index=False)
    print("Null / empty / zero % by field and source:")
    print(res.pivot(index="field", columns="source", values=["pct_null", "pct_zero"]).to_string())
    print("\nRetweet/reply marking and column-vs-text agreement:")
    print(ag.set_index("source").T.to_string())
    print("\nExcluded fields:")
    for f, why in config.EXCLUDED_FIELDS.items():
        print(f"  - {f}: {why}")


def build(t, users):
    t = t.copy()
    t["ts"] = common.parse_twitter_dt(t["created_at"])
    assert t["ts"].notna().all()
    t = t.sort_values(["user_id", "ts"])
    t["gap_h"] = t.groupby("user_id")["ts"].diff().dt.total_seconds() / 3600
    tx = unescape(t["text"])
    ok = tx.notna()
    t["tx"] = tx
    t["is_rt"] = tx.str.match(RT_RE).where(ok).astype(float)
    t["is_reply"] = (pd.to_numeric(t["in_reply_to_status_id"], errors="coerce") > 0).astype(float)
    t["has_mention"] = tx.str.contains(MENTION_RE).where(ok).astype(float)
    t["has_url"] = tx.str.contains(URL_RE).where(ok).astype(float)
    t["has_hash"] = tx.str.contains(HASH_RE).where(ok).astype(float)
    t["len"] = tx.str.len()
    t["has_geo"] = t["has_geo"].astype(float)
    block = (t["ts"].dt.hour // (24 // config.HOUR_BLOCKS))
    for b in range(config.HOUR_BLOCKS):
        t[f"hour_block_{b}"] = (block == b).astype(float)
    g = t.groupby("user_id")
    n = g.size()
    span = (g["ts"].max() - g["ts"].min()).dt.total_seconds() / 86400
    f = pd.DataFrame({
        "tweets_per_day": n / span.clip(lower=config.MIN_GAP_WINDOW_DAYS),
        "gap_mean_hours": g["gap_h"].mean(),
        "gap_std_hours": g["gap_h"].std(),
    })
    f["burstiness"] = ((f["gap_std_hours"] - f["gap_mean_hours"]) / (f["gap_std_hours"] + f["gap_mean_hours"])).fillna(0)
    for b in range(config.HOUR_BLOCKS):
        lo = b * 24 // config.HOUR_BLOCKS
        f[f"share_utc_{lo:02d}_{lo + 24 // config.HOUR_BLOCKS:02d}"] = g[f"hour_block_{b}"].mean()
    f["retweet_rate"] = g["is_rt"].mean()
    f["reply_rate"] = g["is_reply"].mean()
    f["mention_rate"] = g["has_mention"].mean()
    f["url_rate"] = g["has_url"].mean()
    f["hashtag_rate"] = g["has_hash"].mean()
    f["duplicate_text_rate"] = 1 - g["tx"].nunique() / g["tx"].count()
    f["mean_tweet_len"] = g["len"].mean()
    f["has_geo_rate"] = g["has_geo"].mean()
    u = users.set_index("id")
    f["followers_per_friend"] = ((u["followers_count"] + 1) / (u["friends_count"] + 1)).reindex(f.index)
    f["statuses_per_follower"] = (u["statuses_count"] / (u["followers_count"] + 1)).reindex(f.index)
    # Time-zone-independent shape of the daily routine, from the 24-bin UTC hour histogram. All three are
    # unchanged by circularly shifting the histogram (i.e. by a different time zone). They depend on sample size
    # (fewer tweets -> fewer active hours, lower entropy), and the window is 20-200 tweets.
    counts = pd.crosstab(t["user_id"], t["ts"].dt.hour).reindex(columns=range(24), fill_value=0)
    p = counts.div(counts.sum(axis=1), axis=0)
    f["hour_entropy"] = -(p * np.log2(p.where(p > 0))).sum(axis=1)  # bits; 0*log0 is skipped as NaN
    win6 = sum(np.roll(counts.values, -k, axis=1) for k in range(6))  # all 24 circular 6-hour windows
    f["max_6h_share"] = pd.Series(win6.max(axis=1) / counts.sum(axis=1).values, index=counts.index)
    f["active_hours"] = (counts > 0).sum(axis=1)
    return f[n >= config.MIN_TWEETS_FOR_ACCOUNT]  # window size itself is not a feature (bots almost always hit the cap)


def main():
    if config.FEATURES_PATH.exists():
        print(f"{config.FEATURES_PATH} exists, skipping")
        return
    config.RESULTS.mkdir(exist_ok=True)
    tweets = {n: common.read_table(common.table_path(n, "recent")) for n in config.SOURCES}
    users = {n: common.read_table(common.table_path(n, "users"), columns=["id"] + USER_COLS) for n in config.SOURCES}
    artifact_check(tweets, users)

    parts = []
    for name, src in config.SOURCES.items():
        f = build(tweets[name], users[name])
        f.insert(0, "source", src["group"])
        parts.append(f)
        print(f"\n{name}: {len(f)} accounts with >= {config.MIN_TWEETS_FOR_ACCOUNT} tweets")
    feats = pd.concat(parts)
    feats.index.name = "user_id"
    feats = feats.reset_index()
    ac = pd.read_csv(config.PROCESSED / "account_country.csv")[["user_id", "country"]]
    feats = feats.merge(ac, on="user_id", how="left", validate="one_to_one")
    feats.insert(2, "country", feats.pop("country"))
    feats.insert(3, "label", (feats["source"] == "bot").astype(int))
    assert feats["country"].notna().all() and not feats.isna().any().any(), feats.isna().sum()
    feats.to_csv(config.FEATURES_PATH, index=False)
    print(f"\nfeatures.csv: {len(feats)} rows x {feats.shape[1]} cols")
    print(feats.groupby("source").size().to_string())
    print(feats.groupby("source").median(numeric_only=True).T.round(3).to_string())


if __name__ == "__main__":
    main()
