"""Load raw users/tweets, add a has_geo flag, drop geo, drop null-user_id rows, save to data/processed/.

Outputs per source: <source>_users.{parquet|csv}, <source>_tweets.{parquet|csv}
(tweets get a bool has_geo column; the raw geo column is dropped).
"""
import csv
import sys

import pandas as pd

import common
import config

csv.field_size_limit(sys.maxsize)


def geo_flags(path):
    """One bool per non-blank record, in file order: is geo non-empty?

    Uses the csv module because pandas' C parser cuts fields at NUL bytes, so the binary
    WKB geo values would all read as empty. A record too short to have a geo field is False.
    """
    flags = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        gi = next(reader).index("geo")
        for row in reader:
            if row:  # blank lines are skipped by pandas too, keeping the two aligned
                flags.append(len(row) > gi and row[gi] not in ("", "NULL"))
    return flags


def main():
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, src in config.SOURCES.items():
        users = pd.read_csv(src["raw"] / "users.csv", low_memory=False, **config.READ_KW)
        common.write_table(users, common.table_path(name, "users"))

        tpath = src["raw"] / "tweets.csv"
        cols = [c for c in pd.read_csv(tpath, nrows=0).columns if c != "geo"]
        t = pd.read_csv(tpath, usecols=cols, low_memory=False, **config.READ_KW)
        flags = geo_flags(tpath)
        assert len(flags) == len(t), f"{name}: geo flags ({len(flags)}) misaligned with rows ({len(t)})"
        t["has_geo"] = flags

        n_read = len(t)
        t = t[t["user_id"].notna()].copy()  # the PHP timeout error line in genuine_accounts lands here
        removed = n_read - len(t)
        t["user_id"] = pd.to_numeric(t["user_id"]).astype("int64")  # raises if anything non-numeric remains
        common.write_table(t, common.table_path(name, "tweets"))

        print(f"[{name}] users {len(users)} | tweets read {n_read}, removed (null user_id) {removed}, kept {len(t)} "
              f"| accounts with tweets {t['user_id'].nunique()} | has_geo {t['has_geo'].mean():.3%}")


if __name__ == "__main__":
    main()
