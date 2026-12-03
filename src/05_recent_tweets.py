"""Keep each account's most recent MAX_TWEETS_PER_ACCOUNT tweets; report accounts with >= MIN_TWEETS_FOR_ACCOUNT.

Outputs: data/processed/<source>_recent.{parquet|csv} (cleaned tweets, capped), recent_tweets_summary.csv.
"""
import pandas as pd

import common
import config


def main():
    rows = []
    for name in config.SOURCES:
        t = common.read_table(common.table_path(name, "tweets"))
        t["_ts"] = common.parse_twitter_dt(t["created_at"])
        t = t.sort_values(["user_id", "_ts"], ascending=[True, False], kind="stable")
        recent = t.groupby("user_id", sort=False).head(config.MAX_TWEETS_PER_ACCOUNT).drop(columns="_ts")
        common.write_table(recent, common.table_path(name, "recent"))
        n = t.groupby("user_id").size()
        rows.append({"source": name, "accounts_with_tweets": len(n),
                     f"accounts_ge_{config.MIN_TWEETS_FOR_ACCOUNT}": int((n >= config.MIN_TWEETS_FOR_ACCOUNT).sum()),
                     f"accounts_capped_at_{config.MAX_TWEETS_PER_ACCOUNT}": int((n > config.MAX_TWEETS_PER_ACCOUNT).sum()),
                     "tweets_before": len(t), "tweets_kept": len(recent)})
    s = pd.DataFrame(rows)
    s.to_csv(config.PROCESSED / "recent_tweets_summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
