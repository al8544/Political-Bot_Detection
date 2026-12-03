"""Build data/processed/account_country.csv: user_id, group, country, country_source.

Humans: country from the dataset (genuine_accounts = US, E13 = IT).
Bots (social_spambots_1): inferred from the profile, first match wins:
  1. US if time_zone contains "US & Canada" or location matches US_LOCATION_RE
  2. IT if lang == "it", or time_zone == "Rome", or location matches IT_LOCATION_RE
  3. otherwise "unknown"
"""
import pandas as pd

import common
import config

HUMAN_COUNTRY = {"us_human": "US", "it_human": "IT"}


def bot_country(u):
    loc = u["location"].fillna("")
    us = u["time_zone"].fillna("").str.contains(config.US_TIMEZONE_SUBSTRING, regex=False) | loc.str.contains(
        config.US_LOCATION_RE, case=False, regex=True)
    it = (u["lang"] == config.IT_LANG) | (u["time_zone"] == config.IT_TIMEZONE) | loc.str.contains(
        config.IT_LOCATION_RE, case=False, regex=True)
    country = pd.Series("unknown", index=u.index)
    country[it] = "IT"
    country[us] = "US"  # applied last, so US evidence wins over IT
    return country


def main():
    parts = []
    for name, src in config.SOURCES.items():
        group = src["group"]
        u = common.read_table(common.table_path(name, "users"))
        if group == "bot":
            country, how = bot_country(u), "profile"
        else:
            country, how = HUMAN_COUNTRY[group], "dataset"
        parts.append(pd.DataFrame({"user_id": u["id"], "group": group, "country": country, "country_source": how}))
    out = pd.concat(parts, ignore_index=True)
    out.to_csv(config.PROCESSED / "account_country.csv", index=False)
    print(f"account_country.csv: {len(out)} rows, duplicate user_ids: {int(out['user_id'].duplicated().sum())}")
    print(out.groupby(["group", "country"]).size().to_string())


if __name__ == "__main__":
    main()
