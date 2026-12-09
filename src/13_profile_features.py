"""Profile-only features from users.csv, for ALL accounts (including American humans with no tweets).

Step 1, source-artifact check on the underlying users.csv columns (results/profile_artifact_check.csv,
results/profile_excluded_fields.csv). Step 2, features -> data/processed/profile_features.csv. Step 3, 70/30 account
splits over the 20 seeds for this full population -> results/splits_profile.csv. Skipped if profile_features.csv exists.

Features (10): followers_per_friend (f+1)/(fr+1), statuses_per_follower s/(f+1), favourites_per_status fav/(s+1),
listed_per_follower listed/(f+1), has_description, description_length (HTML-unescaped chars), has_url (presence only),
default_profile_image, digits_in_screen_name (count of digit characters), name_similarity (difflib ratio between the
display name and the screen name, both lower-cased with non-alphanumerics removed; 0 if either is empty).
No dates, account age, raw counts or location fields. has_tweets / in_tweet_model are bookkeeping columns, not features.
"""
import html
import re
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import common
import config

COLS = ["id", "name", "screen_name", "statuses_count", "followers_count", "friends_count", "favourites_count",
        "listed_count", "url", "description", "default_profile_image"]


def artifact_check(users):
    rows = []
    for name, u in users.items():
        for c in COLS[1:]:
            s, st = u[c], u[c].astype(str).str.strip()
            rows.append({"source": name, "field": c, "dtype": str(s.dtype), "pct_null": 100 * s.isna().mean(),
                         "pct_empty_string": 100 * ((st == "") & s.notna()).mean(),
                         "pct_zero": 100 * (pd.to_numeric(s, errors="coerce") == 0).mean()})
    r = pd.DataFrame(rows).round(2)
    r.to_csv(config.RESULTS / "profile_artifact_check.csv", index=False)
    pd.DataFrame(list(config.PROFILE_EXCLUDED.items()), columns=["field", "reason"]).to_csv(config.RESULTS / "profile_excluded_fields.csv", index=False)
    print("Source-artifact check (% null / % zero) per field and source:")
    print(r.pivot(index="field", columns="source", values=["pct_null", "pct_zero"]).to_string())
    print("\ndefault_profile_image positives:", {n: int((u["default_profile_image"] == 1).sum()) for n, u in users.items()},
          "(null = false, 1.0 = true in every source)")
    print("share of non-null urls that are t.co links:", {n: f"{100 * u['url'].dropna().astype(str).str.contains('//t.co/', regex=False).mean():.0f}%" for n, u in users.items()})
    print("\nExcluded fields:")
    for k, v in config.PROFILE_EXCLUDED.items():
        print(f"  - {k}: {v}")


def norm(s):
    return re.sub(r"[\W_]+", "", str(s).lower()) if isinstance(s, str) else ""


def similarity(name, screen):
    a, b = norm(name), norm(screen)
    return SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def build(u):
    f, fr, s = u["followers_count"], u["friends_count"], u["statuses_count"]
    desc = u["description"].map(lambda x: html.unescape(x).strip() if isinstance(x, str) else "")
    out = pd.DataFrame({"user_id": u["id"],
                        "followers_per_friend": (f + 1) / (fr + 1), "statuses_per_follower": s / (f + 1),
                        "favourites_per_status": u["favourites_count"] / (s + 1), "listed_per_follower": u["listed_count"] / (f + 1),
                        "has_description": (desc.str.len() > 0).astype(int), "description_length": desc.str.len(),
                        "has_url": (u["url"].fillna("").astype(str).str.strip() != "").astype(int),
                        "default_profile_image": (u["default_profile_image"] == 1).astype(int),
                        "digits_in_screen_name": u["screen_name"].astype(str).str.count(r"\d"),
                        "name_similarity": [similarity(n, sn) for n, sn in zip(u["name"], u["screen_name"])]})
    return out


def main():
    if config.PROFILE_PATH.exists():
        print(f"{config.PROFILE_PATH} exists, skipping")
        return
    config.RESULTS.mkdir(exist_ok=True)
    users = {n: common.read_table(common.table_path(n, "users"), columns=COLS) for n in config.SOURCES}
    artifact_check(users)

    in_model = set(pd.read_csv(config.FEATURES_PATH, usecols=["user_id"])["user_id"])
    parts = []
    for name, src in config.SOURCES.items():
        f = build(users[name])
        f.insert(1, "source", src["group"])
        has_t = set(common.read_table(common.table_path(name, "recent"), columns=["user_id"])["user_id"])  # any exported tweet
        f["has_tweets"] = f["user_id"].isin(has_t).astype(int)
        parts.append(f)
    feats = pd.concat(parts, ignore_index=True)
    ac = pd.read_csv(config.PROCESSED / "account_country.csv")[["user_id", "country"]]
    feats = feats.merge(ac, on="user_id", how="left", validate="one_to_one")
    feats.insert(2, "country", feats.pop("country"))
    feats.insert(3, "label", (feats["source"] == "bot").astype(int))
    feats["in_tweet_model"] = feats["user_id"].isin(in_model).astype(int)  # the 3,526 accounts of the tweet model
    assert feats["country"].notna().all() and not feats.isna().any().any() and feats["user_id"].is_unique
    feats.to_csv(config.PROFILE_PATH, index=False)
    print(f"\nprofile_features.csv: {len(feats)} accounts")
    print(feats.groupby("source").agg(accounts=("user_id", "size"), with_any_tweet=("has_tweets", "sum"), in_tweet_model=("in_tweet_model", "sum")).to_string())
    med = feats.groupby("source")[config.PROFILE_FEATURES].median().T
    med.round(3).to_csv(config.RESULTS / "profile_feature_medians.csv")
    print("\nmedians by source:\n", med.round(3).to_string())

    parts = []
    for seed in config.SPLIT_SEEDS:
        for source, d in feats.groupby("source"):
            tr, te = train_test_split(d["user_id"], test_size=config.TEST_FRACTION, random_state=seed)
            parts += [pd.DataFrame({"user_id": tr, "source": source, "seed": seed, "split": f"{source}_train"}),
                      pd.DataFrame({"user_id": te, "source": source, "seed": seed, "split": f"{source}_test"})]
    sp = pd.concat(parts, ignore_index=True)
    assert len(sp) == len(feats) * len(config.SPLIT_SEEDS)
    sp.to_csv(config.RESULTS / "splits_profile.csv", index=False)
    print("\nsplit sizes (seed 0):", sp[sp["seed"] == 0]["split"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
