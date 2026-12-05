"""Small helpers shared by the numbered scripts (table I/O, date parsing)."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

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
    """Model features = everything after the id/label columns of features.csv."""
    return [c for c in df.columns if c not in ("user_id", "source", "country", "label")]


# heavy-tailed, non-negative features get log1p before standardizing (trees are unaffected by this)
LOG_FEATURES = ["tweets_per_day", "gap_mean_hours", "gap_std_hours", "followers_per_friend",
                "statuses_per_follower", "mean_tweet_len"]


def make_lr(feats):
    prep = ColumnTransformer([("log", FunctionTransformer(np.log1p), [c for c in feats if c in LOG_FEATURES])],
                             remainder="passthrough")
    order = [c for c in feats if c in LOG_FEATURES] + [c for c in feats if c not in LOG_FEATURES]
    return Pipeline([("prep", prep), ("scale", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))]), order
