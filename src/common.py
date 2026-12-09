"""Small helpers shared by the numbered scripts (table I/O, date parsing)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import config

try:
    import pyarrow  # noqa: F401
    PARQUET = True
except ImportError:
    PARQUET = False

TWITTER_DT = "%a %b %d %H:%M:%S %z %Y"  # e.g. "Tue Jun 11 11:20:35 +0000 2013"


def table_path(source, kind):
    """data/processed/<source>_<kind>.parquet (or .csv without pyarrow)."""
    return config.PROCESSED / f"{source}_{kind}.{'parquet' if PARQUET else 'csv'}"


def write_table(df, path):
    df.to_parquet(path, index=False) if PARQUET else df.to_csv(path, index=False)


def read_table(path, columns=None):
    if PARQUET:
        return pd.read_parquet(path, columns=columns)
    return pd.read_csv(path, usecols=columns, low_memory=False)


def parse_twitter_dt(s):
    return pd.to_datetime(s, format=TWITTER_DT, errors="coerce", utc=True)


def feature_columns(df):
    """All feature columns of features.csv (everything except the id/label columns)."""
    return [c for c in df.columns if c not in ("user_id", "source", "country", "label")]


# heavy-tailed, non-negative features get log1p before standardizing (trees are unaffected by this)
LOG_FEATURES = ["tweets_per_day", "gap_mean_hours", "gap_std_hours", "followers_per_friend",
                "statuses_per_follower", "mean_tweet_len",
                "favourites_per_status", "listed_per_follower", "description_length", "digits_in_screen_name"]  # last four: profile model


def make_lr(feats):
    prep = ColumnTransformer([("log", FunctionTransformer(np.log1p), [c for c in feats if c in LOG_FEATURES])],
                             remainder="passthrough")
    order = [c for c in feats if c in LOG_FEATURES] + [c for c in feats if c not in LOG_FEATURES]
    return Pipeline([("prep", prep), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))]), order


def feature_sets(df):
    """The four feature sets compared in 08/09: a (UTC blocks), b (shape time features), c (b - hashtag), d (c - interaction rates)."""
    allc = feature_columns(df)
    a = [c for c in allc if c not in config.SHAPE_TIME_FEATURES]
    b = [c for c in allc if c not in config.UTC_BLOCK_FEATURES]
    c = [x for x in b if x != "hashtag_rate"]
    d = [x for x in c if x not in ("mention_rate", "reply_rate", "retweet_rate")]
    return {"a": a, "b": b, "c": c, "d": d}


def shape_time_features(t):
    """Time-zone-independent shape of the daily routine, per account.

    t: tweets with user_id and a tz-aware ts. Uses the 24-bin UTC hour histogram; all three outputs are unchanged
    by a circular shift of it (a different time zone). They do depend on how many tweets are used.
    Returns hour_entropy (bits), max_6h_share (largest share in any circular 6-hour window), active_hours.
    """
    counts = pd.crosstab(t["user_id"], t["ts"].dt.hour).reindex(columns=range(24), fill_value=0)
    p = counts.div(counts.sum(axis=1), axis=0)
    out = pd.DataFrame(index=counts.index)
    out["hour_entropy"] = -(p * np.log2(p.where(p > 0))).sum(axis=1)  # 0*log0 skipped as NaN
    win6 = sum(np.roll(counts.values, -k, axis=1) for k in range(6))  # all 24 circular 6-hour windows
    out["max_6h_share"] = win6.max(axis=1) / counts.sum(axis=1).values
    out["active_hours"] = (counts > 0).sum(axis=1)
    return out


def final_features():
    """(features.csv, same with the 3 time-shape features replaced by their 100-tweet-sample versions from script 10)."""
    f = pd.read_csv(config.FEATURES_PATH)
    ts = pd.read_csv(config.PROCESSED / "time_features_sample100.csv").set_index("user_id")
    fs = f.copy()
    for c in config.SHAPE_TIME_FEATURES:
        fs[c] = fs["user_id"].map(ts[c])
    assert fs[config.SHAPE_TIME_FEATURES].notna().all().all()
    return f, fs


def bluesky_shared_features(feats):
    """The features of a set that can also be computed on Bluesky (drops config.BLUESKY_DROPPED_FEATURES)."""
    return [c for c in feats if c not in config.BLUESKY_DROPPED_FEATURES]


def make_tree(seed):
    """Decision tree, class_weight balanced, max_depth chosen by CV on the training data only (config.TREE_DEPTHS)."""
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=seed)
    return GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=seed),
                        {"max_depth": config.TREE_DEPTHS}, cv=cv, scoring=config.TREE_CV_SCORING)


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
