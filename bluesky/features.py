"""Bluesky pilot features from the cache written by fetch.py (no network). One row per handle.

Feature set (c) as in the main pipeline, minus mean_tweet_len and has_geo_rate (dropped for Bluesky), so 14 features,
plus mention_rate_explicit for comparison. See feature_mapping.md for definitions and the reasons.

Conventions
- An "item" is one entry of the account's feed (own post, own reply, or own repost); the latest 200 are used.
- All times are SERVER times: post.indexedAt for posts and replies, reason.indexedAt for reposts. record.createdAt is never used.
- mention_rate (Twitter-style): share of items that have an explicit mention facet, are a reply, or are a repost.
  (On Twitter, replies and 'RT @...' text carried an @handle; Bluesky does not write those into the text.)
- mention_rate_explicit: share of items that are the account's own post with an explicit mention facet. Same denominator.
- url_rate, duplicate_text_rate: over the account's own authored posts (a repost has no text); NaN if there are none.
- hour_entropy, max_6h_share, active_hours: shared code src/common.shape_time_features on a fixed random sample of up to
  100 items (same size and seed as the main pipeline).
Reads the handles from the local bluesky/handles_pilot.txt (git-ignored).
Output: bluesky/pilot_features.csv (git-ignored, per-account). Run: python bluesky/fetch.py && python bluesky/features.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import common  # noqa: E402  (shared time-feature code)
from fetch import HANDLES_FILE, read_handles  # noqa: E402  (same local handle list as fetch.py)
import config  # noqa: E402  (TIME_SAMPLE_SIZE / SEED, MIN_TWEETS_FOR_ACCOUNT)

MENTION, LINK = "app.bsky.richtext.facet#mention", "app.bsky.richtext.facet#link"
MIN_GAP_WINDOW_DAYS = config.MIN_GAP_WINDOW_DAYS


def items_frame(feed, did):
    rows = []
    for it in feed:
        post, rec, reason = it["post"], it["post"]["record"], it.get("reason")
        repost = bool(reason) and reason["$type"].endswith("reasonRepost")
        own = (not repost) and post["author"]["did"] == did
        feats = {f["$type"] for fc in rec.get("facets", []) for f in fc["features"]} if own else set()
        emb = (rec.get("embed") or {}).get("$type", "")
        rows.append({"ts": pd.to_datetime(reason["indexedAt"] if repost else post["indexedAt"], utc=True),
                     "repost": repost, "own": own, "reply": own and "reply" in rec,
                     "mention": MENTION in feats, "link": own and (LINK in feats or "embed.external" in emb),
                     "text": rec["text"] if own else None})
    return pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)


def account_features(handle):
    prof = json.loads((HERE / "raw" / handle / "profile.json").read_text())
    feed = json.loads((HERE / "raw" / handle / "feed.json").read_text())["items"]
    d = items_frame(feed, prof["did"])
    n = len(d)
    out = {"handle": handle, "did": prof["did"], "n_items": n, "eligible": n >= config.MIN_TWEETS_FOR_ACCOUNT,
           "bot_self_label": any(l["val"] == "bot" and l["src"] == prof["did"] for l in prof.get("labels", [])),
           "other_label_vals": ";".join(sorted({l["val"] for l in prof.get("labels", []) if l["val"] != "bot"}))}
    if n < 2:
        return out
    gaps = d["ts"].diff().dropna().dt.total_seconds() / 3600
    span = (d["ts"].iloc[-1] - d["ts"].iloc[0]).total_seconds() / 86400
    mean, std = gaps.mean(), gaps.std()
    own = d[d["own"]]
    f, fr = prof["followersCount"], prof["followsCount"]
    out.update({
        "tweets_per_day": n / max(span, MIN_GAP_WINDOW_DAYS), "gap_mean_hours": mean, "gap_std_hours": std,
        "burstiness": 0.0 if mean + std == 0 else (std - mean) / (std + mean),
        "retweet_rate": d["repost"].mean(), "reply_rate": d["reply"].mean(),
        "mention_rate": (d["mention"] | d["reply"] | d["repost"]).mean(),
        "url_rate": own["link"].mean() if len(own) else np.nan,
        "duplicate_text_rate": 1 - own["text"].nunique() / len(own) if len(own) else np.nan,
        "followers_per_friend": (f + 1) / (fr + 1), "statuses_per_follower": prof["postsCount"] / (f + 1),
        "mention_rate_explicit": d["mention"].mean()})
    # time-shape features on a fixed random sample of up to 100 items (same scheme as src/10_time_features_sample.py)
    r = np.random.default_rng(config.TIME_SAMPLE_SEED).random(n)
    keep = pd.Series(r).rank(method="first") <= config.TIME_SAMPLE_SIZE
    s = pd.DataFrame({"user_id": handle, "ts": d["ts"][keep.values]})
    out.update(common.shape_time_features(s).iloc[0].to_dict())
    return out


def main():
    handles = []
    for h in read_handles(HANDLES_FILE):  # the local, git-ignored list; format in handles_pilot.example.txt
        if (HERE / "raw" / h / "feed.json").exists():
            handles.append(h)
        else:
            print(f"no cache for one handle in {HANDLES_FILE.name}; run fetch.py first (skipped)")
    cols = ["handle", "n_items", "eligible", "bot_self_label", "other_label_vals", "tweets_per_day", "gap_mean_hours", "gap_std_hours",
            "burstiness", "retweet_rate", "reply_rate", "mention_rate", "url_rate", "duplicate_text_rate", "followers_per_friend",
            "statuses_per_follower", "hour_entropy", "max_6h_share", "active_hours", "mention_rate_explicit"]
    df = pd.DataFrame([account_features(h) for h in handles]).reindex(columns=cols)
    df.round(4).to_csv(HERE / "pilot_features.csv", index=False)
    pd.set_option("display.width", 320, "display.max_columns", 40)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
