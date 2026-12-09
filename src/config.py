"""Shared settings for the pipeline. Edit here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

BASE_URL = "https://botometer.osome.iu.edu/bot-repository/datasets"
ARCHIVE_2017 = RAW / "cresci-2017.csv.zip"
ARCHIVE_2015 = RAW / "cresci-2015.csv.tar.gz"
URL_2017 = f"{BASE_URL}/cresci-2017/cresci-2017.csv.zip"
URL_2015 = f"{BASE_URL}/cresci-2015/cresci-2015.csv.tar.gz"

# source name -> group label, chart label, raw folder (holds users.csv and tweets.csv)
SOURCES = {
    "genuine_accounts": {"group": "us_human", "label": "genuine (US)", "raw": RAW / "cresci-2017" / "genuine_accounts"},
    "social_spambots_1": {"group": "bot", "label": "social_spambots_1", "raw": RAW / "cresci-2017" / "social_spambots_1"},
    "E13": {"group": "it_human", "label": "E13 genuine (IT)", "raw": RAW / "cresci-2015" / "E13"},
}

READ_KW = {"encoding_errors": "replace"}  # raw files contain non-UTF-8 bytes (binary geo column)

# 05_recent_tweets.py
MAX_TWEETS_PER_ACCOUNT = 200
MIN_TWEETS_FOR_ACCOUNT = 20

# 03_country_labels.py: bot country rule (regexes are case-insensitive, whole-word)
US_LOCATION_RE = (r"\b(?:USA|United States|El Paso|San Francisco|Stockton|Portland|Charlotte"
                  r"|New York|Los Angeles|Chicago|Texas|California|Florida)\b")
IT_LOCATION_RE = (r"\b(?:Ital(?:ia|y)|Roma|Rome|Milano|Torino|Napoli|Firenze|Livorno|Genova|Verona"
                  r"|Palermo|Perugia|Salerno|Bari|Lecce|Bologna|Venezia|Trapani|Bergamo|Cagliari"
                  r"|Catania|Viterbo)\b")
US_TIMEZONE_SUBSTRING = "US & Canada"
IT_TIMEZONE = "Rome"
IT_LANG = "it"

# ---- cross-source bias test (06-09) ----
RESULTS = ROOT / "results"
FEATURES_PATH = PROCESSED / "features.csv"
SPLIT_SEEDS = list(range(20))            # 07-09: every split-dependent number is repeated over these seeds
RANGE_PCT = (2.5, 97.5)                  # reported "95% range" = these percentiles across the splits
TEST_FRACTION = 0.3                      # 07: 70/30 split per population
CV_FOLDS = 5                             # 08 tree depth CV, 09 human-vs-human CV
TREE_DEPTHS = [2, 3, 4, 5, 6, 8, 10]     # 08: max_depth grid, picked by CV on the training set only
TREE_CV_SCORING = "roc_auc"
SINGLE_FEATURE_FLAG = 0.95               # 09: flag single-feature accuracy above this
MIN_GAP_WINDOW_DAYS = 1 / 24             # 06: tweets_per_day uses at least a 1-hour span
HOUR_BLOCKS = 4                          # 06: UTC hour blocks of 24/HOUR_BLOCKS hours

# Time features. UTC hour blocks encode the clock (time zone); the "shape" features do not.
UTC_BLOCK_FEATURES = ["share_utc_00_06", "share_utc_06_12", "share_utc_12_18", "share_utc_18_24"]
SHAPE_TIME_FEATURES = ["hour_entropy", "max_6h_share", "active_hours"]
# 08/09 feature sets (built in common.feature_sets)
FEATURE_SET_DESCRIPTIONS = {
    "a": "current features (UTC hour blocks)",
    "b": "UTC hour blocks replaced by hour_entropy, max_6h_share, active_hours",
    "c": "(b) without hashtag_rate",
    "d": "(c) without mention_rate, reply_rate, retweet_rate",
}

# 06: fields NOT used for features, and why (also written to results/excluded_fields.csv)
EXCLUDED_FIELDS = {
    "retweeted_status_id": "E13 stores it 100% null (retweets only visible in the text); genuine/bots use 0 for none. Retweets are derived from text 'RT @' instead, identically for all sources.",
    "num_urls": "Disagrees with the tweet text by source (genuine undercounts: 0.19 vs 0.31 per tweet in text; agreement 84% genuine, 94% E13, 99% bots). URLs derived from text instead.",
    "num_hashtags / num_mentions": "Agree with the text in all sources (98-100%), but derived from text with the same regex as URLs so all rate features come from one field.",
    "retweet_count / favorite_count / reply_count": "Depend on crawl date and API version (reply_count is 100% zero in cresci-2017 and 92% null in E13).",
    "truncated, contributors, favorited, retweeted, possibly_sensitive": "100% null, or absent from E13.",
    "source (client app)": "Not requested; client-app strings differ by era (2007-2015) so would proxy collection date.",
    "created_at / timestamp / crawled_at as calendar dates, account created_at": "Excluded by design: no calendar-date or account-age features.",
    "location, time_zone, lang, utc_offset, place, geo": "Excluded by design: no location fields (geo is used only as the has_geo rate you asked for).",
    "'local' hour": "Not available without location fields; hour blocks use UTC for every source (see decisions.md).",
}

# ---- final model (10-11) ----
TIME_SAMPLE_SIZE = 100      # 10: time features recomputed on a random sample of this many tweets per account
TIME_SAMPLE_SEED = 42       # 10: fixed seed for that sample
FINAL_FEATURE_SET = "c"     # 11: feature set used by the final model

# ---- Bluesky pilot (12) ----
BLUESKY_DROPPED_FEATURES = ["mean_tweet_len", "has_geo_rate"]   # not computable / not comparable on Bluesky (decisions D28)

# ---- profile-only model (13-14) ----
PROFILE_PATH = PROCESSED / "profile_features.csv"
PROFILE_FEATURES = ["followers_per_friend", "statuses_per_follower", "favourites_per_status", "listed_per_follower",
                    "has_description", "description_length", "has_url", "default_profile_image",
                    "digits_in_screen_name", "name_similarity"]
PROFILE_EXCLUDED = {
    "created_at, crawled_at, timestamp, updated": "Dates / account age: excluded by design.",
    "statuses_count, followers_count, friends_count, favourites_count, listed_count (raw)": "Raw counts excluded by design (their scale depends on the crawl date: E13 2013, bots 2014, genuine 2015); used only inside ratios.",
    "location, time_zone, lang, utc_offset, geo_enabled": "Location fields: excluded by design.",
    "url (content)": "Stored differently by source: a t.co link in 100% of genuine and bot accounts but only 34% of E13's non-null urls (the rest are expanded URLs). Only presence (null vs not null, coded the same everywhere) is used.",
    "description (content)": "Only presence and length are used. Null means none in all sources (E13 also has 2 empty strings, treated the same).",
    "contributors_enabled, crawled_at, follow_request_sent, following, is_translator, notifications, test_set_1, test_set_2, timestamp": "Present in only some sources.",
    "dataset": "Only in E13: a source marker.",
    "profile colours, background and image URLs, default_profile, verified, protected": "Not requested.",
}
