"""Small helpers shared by the numbered scripts (table I/O, date parsing)."""
import pandas as pd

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
