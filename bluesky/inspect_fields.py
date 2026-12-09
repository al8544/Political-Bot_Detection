"""Read bluesky/raw/ (no network) and report which fields exist for our feature-set (c) and how they would be computed.

Per account: counts and rates computed the way the Twitter pipeline defines them, plus how profile labels appear.
Exploration only (field availability, labels). The feature definitions actually used are in features.py.
Run: python bluesky/inspect_fields.py
"""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parent / "raw"
MENTION, LINK, TAG = "app.bsky.richtext.facet#mention", "app.bsky.richtext.facet#link", "app.bsky.richtext.facet#tag"


def ts(s):
    return pd.to_datetime(s, utc=True)


def analyse(handle):
    prof = json.loads((RAW / handle / "profile.json").read_text())
    feed = json.loads((RAW / handle / "feed.json").read_text())["items"]
    rows, authored = [], []
    for it in feed:
        post, rec, reason = it["post"], it["post"]["record"], it.get("reason")
        is_repost = bool(reason) and reason["$type"].endswith("reasonRepost")
        feats = [f["$type"] for fc in rec.get("facets", []) for f in fc["features"]]
        emb = (rec.get("embed") or {}).get("$type", "")
        rows.append({
            "repost": is_repost,
            "time": ts(reason["indexedAt"]) if is_repost else ts(post["indexedAt"]),   # server-set time of the item (createdAt is client-set)
            "reply": (not is_repost) and "reply" in rec, "quote": "recordWithMedia" in emb or emb.endswith("embed.record"),
            "mention": MENTION in feats, "link": LINK in feats or emb.endswith("embed.external") or "embed.external" in emb,
            "tag": TAG in feats or bool(rec.get("tags")), "n_chars": len(rec.get("text", "")),
            "text": None if is_repost else rec.get("text", ""),
            "skew_s": abs((ts(post["indexedAt"]) - ts(rec["createdAt"])).total_seconds()),
            "own_post": post["author"]["did"] == prof["did"], "lang": (rec.get("langs") or [None])[0],
        })
    d = pd.DataFrame(rows)
    labels = [(l["val"], "self" if l["src"] == prof["did"] else "third-party", l["cts"][:10]) for l in prof.get("labels", [])]
    a = d[~d["repost"]]
    t = d["time"].sort_values()
    gaps = t.diff().dropna().dt.total_seconds() / 3600
    return {"handle": handle, "labels": labels, "followers": prof.get("followersCount"), "follows": prof.get("followsCount"),
            "posts": prof.get("postsCount"), "created": prof.get("createdAt", "")[:10], "items": len(d),
            "repost_rate": d["repost"].mean(), "reply_rate": d["reply"].mean(), "quote_rate": d["quote"].mean(),
            "mention_rate": a["mention"].mean() if len(a) else np.nan,
            "mention_tw_style": (d["mention"] | d["reply"] | d["repost"]).mean(),  # Twitter text had @ in replies and 'RT @'; Bluesky text does not "link_rate": a["link"].mean() if len(a) else np.nan,
            "hashtag_rate": a["tag"].mean() if len(a) else np.nan, "mean_chars": a["n_chars"].mean() if len(a) else np.nan,
            "dup_text_rate": 1 - a["text"].nunique() / len(a) if len(a) else np.nan,
            "span_days": (t.max() - t.min()).total_seconds() / 86400 if len(d) > 1 else np.nan,
            "gap_mean_h": gaps.mean(), "gap_std_h": gaps.std(), "active_hours": t.dt.hour.nunique(),
            "max_createdAt_vs_indexedAt_s": a["skew_s"].max() if len(a) else np.nan, "prof_keys": sorted(prof), "d": d}


def main():
    res = [analyse(p.name) for p in sorted(RAW.iterdir()) if (p / "feed.json").exists()]
    t = pd.DataFrame(res).drop(columns=["prof_keys", "d", "labels"])
    t.insert(1, "label", [", ".join(f"{v}({s})" for v, s, _ in r["labels"]) or "-" for r in res])
    pd.set_option("display.width", 300, "display.max_columns", 40)
    print(t.round(3).to_string(index=False))
    print("\nprofile keys seen:", sorted({k for r in res for k in r["prof_keys"]}))
    print("\nlabel details:")
    for r in res:
        print(" ", r["handle"], r["labels"])


if __name__ == "__main__":
    main()
