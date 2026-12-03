"""EDA checks. Outputs in data/processed/: date_ranges.csv, geo_coverage.csv,
monthly_tweets.png, genuine_selection_bias.csv (all printed too)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import common
import config


def main():
    out = config.PROCESSED
    ranges, geo, monthly, tweet_users = [], [], {}, {}
    for name, src in config.SOURCES.items():
        t = common.read_table(common.table_path(name, "tweets"), columns=["user_id", "created_at", "has_geo"])
        ts = common.parse_twitter_dt(t["created_at"])
        ranges.append({"source": name, "unparseable": int(ts.isna().sum()), "earliest": ts.min(), "latest": ts.max()})
        geo.append({"source": name, "tweets": len(t), "tweets_with_geo": int(t["has_geo"].sum()),
                    "pct_with_geo": round(100 * t["has_geo"].mean(), 3),
                    "accounts_with_tweets": t["user_id"].nunique(),
                    "accounts_with_geo": t.loc[t["has_geo"], "user_id"].nunique()})
        monthly[name] = ts.dropna().dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
        tweet_users[name] = set(t["user_id"])

    ranges, geo = pd.DataFrame(ranges), pd.DataFrame(geo)
    ranges.to_csv(out / "date_ranges.csv", index=False)
    geo.to_csv(out / "geo_coverage.csv", index=False)
    print("Date ranges\n", ranges.to_string(index=False))
    print("\nGeo coverage\n", geo.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 5))
    for name, m in monthly.items():
        ax.plot(m.index.to_timestamp(), m.values, label=config.SOURCES[name]["label"])
    ax.set_ylabel("tweets / month")
    ax.set_title("Monthly tweet counts")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "monthly_tweets.png", dpi=130)

    # Selection bias: genuine users with vs without any tweet (the tweets export was cut off by a PHP timeout)
    u = common.read_table(common.table_path("genuine_accounts", "users"),
                          columns=["id", "followers_count", "friends_count", "statuses_count", "created_at", "crawled_at"])
    u["has_tweets"] = u["id"].isin(tweet_users["genuine_accounts"])
    u["age_days"] = (pd.to_datetime(u["crawled_at"], utc=True, errors="coerce") - common.parse_twitter_dt(u["created_at"])).dt.days
    med = u.groupby("has_tweets")[["followers_count", "friends_count", "statuses_count", "age_days"]].median()
    med.insert(0, "users", u["has_tweets"].value_counts())
    med.to_csv(out / "genuine_selection_bias.csv")
    print("\nGenuine users, medians by has_tweets\n", med.to_string())


if __name__ == "__main__":
    main()
