# Cleaning pipeline

Run everything with `python run_all.py` (about 3 minutes plus the 665 MB download). Settings are in [`src/config.py`](../src/config.py); the reasoning behind each choice is in [decisions.md](decisions.md). Numbers below come from a from-scratch run and match our earlier interactive analysis.

## Which processed files are in the repo

`data/processed/` is split by level. Account-level files, charts and summary tables are committed; tweet-level tables and cleaned copies of raw user data are not (see [D8](decisions.md#d8-what-is-committed)) and must be regenerated with `python run_all.py`.

| File | In repo? | Size | Made by |
|---|---|---|---|
| `account_country.csv` | yes | 0.2 MB | 03 |
| `monthly_tweets.png` | yes | 0.06 MB | 04 |
| `date_ranges.csv`, `geo_coverage.csv`, `genuine_selection_bias.csv` | yes | tiny | 04 |
| `recent_tweets_summary.csv` | yes | tiny | 05 |
| `features.csv` (one row per account, 21 feature columns) | yes (account-level) | 0.9 MB | 06 |
| `time_features_sample100.csv` (3 time features from a 100-tweet sample) | yes (account-level) | 0.2 MB | 10 |
| `profile_features.csv` (one row per account, 10 profile features, all 5,946 accounts) | yes (account-level) | 0.7 MB | 13 |
| `<source>_tweets.csv` (all tweets, `has_geo`, no geo) | **no, regenerate** | 513-976 MB each | 02 |
| `<source>_recent.csv` (latest 200 tweets per account) | **no, regenerate** | 62-73 MB each | 05 |
| `<source>_users.csv` (cleaned copy of raw users) | **no, regenerate** | 0.5-2.3 MB each | 02 |

`<source>` is `genuine_accounts`, `social_spambots_1` or `E13`. Without `pyarrow` installed the tables are CSV; with it they are Parquet (`.parquet`, same ignore rules). The Parquet path has not been run yet.

## 01_download.py: get the raw data
- **What:** downloads cresci-2017 and cresci-2015 from the Bot Repository and extracts only `users.csv` and `tweets.csv` for `genuine_accounts`, `social_spambots_1` and `E13`. Skips anything already on disk.
- **Why:** [D1](decisions.md#d1-use-only-three-sources).
- **In:** the two archive URLs. **Out:** `data/raw/cresci-2017/{genuine_accounts,social_spambots_1}/` and `data/raw/cresci-2015/E13/` (plus the two archives, ~665 MB).
- **Note:** uses `certifi` for TLS because python.org builds of Python on macOS ship no CA bundle.

## 02_load_clean.py: load, flag geo, clean
- **What:** loads users and tweets with `encoding_errors="replace"`, computes `has_geo` from the raw geo value with the csv module, drops the geo column, drops rows with a null `user_id`, and saves cleaned tables.
- **Why:** [D2](decisions.md#d2-read-raw-files-with-encoding_errorsreplace), [D3](decisions.md#d3-compute-has_geo-with-the-csv-module-not-pandas), [D4](decisions.md#d4-drop-rows-with-a-null-user_id).
- **In:** `data/raw/**/{users,tweets}.csv`. **Out:** `<source>_users.csv`, `<source>_tweets.csv`.
- **Key numbers:**

| Source | Users | Tweets read | Removed (null `user_id`) | Kept | Accounts with tweets |
|---|---|---|---|---|---|
| genuine_accounts | 3,474 | 2,839,362 | **1** (the PHP timeout line) | 2,839,361 | 1,083 |
| social_spambots_1 | 991 | 1,610,034 | 0 | 1,610,034 | 991 |
| E13 | 1,481 | 2,068,037 | 0 | 2,068,037 | 1,481 |

The genuine tweets file is truncated by that PHP timeout, see [D5](decisions.md#d5-the-genuine-tweets-file-is-truncated-treat-with-tweets-as-a-biased-subset).

## 03_country_labels.py: account-level country
- **What:** one row per user (`user_id, group, country, country_source`). Humans get the dataset's country. Bots get US/IT/unknown from `location`, `time_zone` and `lang`: US if time zone contains "US & Canada" or location names a US place; else IT if `lang="it"`, time zone "Rome" or location names an Italian place; else unknown. The word lists are in `config.py`.
- **Why:** [D6](decisions.md#d6-country-labels).
- **In:** `<source>_users.csv`. **Out:** `account_country.csv` (5,946 rows, no duplicate `user_id`).
- **Key numbers:** genuine 3,474 US; E13 1,481 IT; bots **912 IT / 11 US / 68 unknown**.

## 04_eda_checks.py: date ranges, geo coverage, charts, selection bias
- **What:** date range per source, monthly tweet chart, geo coverage from `has_geo`, and medians for genuine users with vs without any tweet.
- **Why:** the date windows barely overlap, so time-based features would separate groups by collection date; the medians table backs [D5](decisions.md#d5-the-genuine-tweets-file-is-truncated-treat-with-tweets-as-a-biased-subset).
- **In:** `<source>_tweets.csv`, `genuine_accounts_users.csv`. **Out:** `date_ranges.csv`, `geo_coverage.csv`, `monthly_tweets.png`, `genuine_selection_bias.csv`.
- **Key numbers:**

| Source | Earliest | Latest | Tweets with geo | Accounts with geo |
|---|---|---|---|---|
| genuine_accounts | 2007-03-10 | 2015-05-01 | 3.595% | 466 of 1,083 |
| social_spambots_1 | 2009-03-17 | 2014-11-13 | 0.154% | 12 of 991 |
| E13 | 2007-04-30 | 2013-03-30 | 3.803% | 516 of 1,481 |

| Genuine users | N | median followers | friends | statuses | age (days) |
|---|---|---|---|---|---|
| with tweets | 1,083 | 407 | 366 | 8,272 | 1,181 |
| without tweets | 2,391 | 319 | 304 | 5,705 | 1,196 |

## 05_recent_tweets.py: latest 200 tweets per account
- **What:** keeps each account's most recent `MAX_TWEETS_PER_ACCOUNT` (200) tweets and counts accounts with at least `MIN_TWEETS_FOR_ACCOUNT` (20).
- **Why:** [D7](decisions.md#d7-keep-each-accounts-most-recent-200-tweets-require-20-for-usable).
- **In:** `<source>_tweets.csv`. **Out:** `<source>_recent.csv`, `recent_tweets_summary.csv`.
- **Key numbers:**

| Source | Accounts with tweets | Accounts with ≥ 20 | Accounts capped at 200 | Tweets kept |
|---|---|---|---|---|
| genuine_accounts | 1,083 | 1,079 | 1,045 | 212,249 |
| social_spambots_1 | 991 | 991 | 990 | 198,110 |
| E13 | 1,481 | 1,456 | 1,213 | 268,040 |

## 06-09: cross-source bias test
Scripts `06_features.py` (source-artifact check, `features.csv`), `07_splits.py`, `08_cross_source.py` and `09_bias_checks.py` write to `results/` (all committed). Method and decisions: [decisions.md](decisions.md) D10-D36; each check's result: [bias_checks.md](bias_checks.md); plain-language read: [../results/summary.md](../results/summary.md). `06_features.py` skips if `data/processed/features.csv` exists (delete it to rebuild).

Scripts `10_time_features_sample.py` (time features on a 100-tweet sample per account) and `11_final_model.py` (final logistic regression, 20 splits, coefficients) extend the same flow; see [bias_checks.md](bias_checks.md) section 7 and decisions D24-D27.

`11_final_model.py` also fits the 14-feature variant (shared with Bluesky). `12_score_bluesky.py` scores the Bluesky pilot accounts with it and writes aggregates only to `results/`; it needs the locally fetched Bluesky cache (see the README), so it is not part of `run_all.py`. Decisions D29-D30.

`13_profile_features.py` (source-artifact check on users.csv, 10 profile-only features, account-level splits for all 5,946 accounts) and `14_profile_models.py` (single-feature baseline, human-vs-human, pooled logistic regression, cross-source A/B, comparison with the tweet model, coefficients) build the profile-only model; see [bias_checks.md](bias_checks.md) section 9 and decisions D31-D32. Both run from `run_all.py`.

`15_randomforest_svm.py` (thaiminhnguyen06-eng) and `my_random_forest.py` (ia2513-lang) are the teammates' models and are included in `run_all.py` unchanged. `team_models.py` and `16_compare_models.py` compare all final models, build the combined calibrated ensemble and the bias audit results; see [bias_checks.md](bias_checks.md) section 10 and decisions D33-D36. `17_final_report.py` adds the final-report analyses of model (e) (confusion matrix, error analysis, label shuffle, cost curve) in `results/report/`; see section 11 and D37. `18_report_figures.py` builds the eight report figures (`results/report/figures/`) from files already in the repo, with no hand-typed numbers, and prints each figure's numbers; fig 3 and fig 6 are copies of `data/processed/monthly_tweets.png` and `results/report/cost_curve.png`.
