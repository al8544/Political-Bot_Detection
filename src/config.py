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
