# Decisions

Choices made while building the data pipeline, and why. `cleaning.md` links here.

## D1. Use only three sources
`genuine_accounts` and `social_spambots_1` from cresci-2017, `E13` from cresci-2015; users and tweets files only (no friends/followers). Everything else in the archives is deleted/never extracted.
**Why:** scope of the project: one US-human, one Italian-human and one bot population.

## D2. Read raw files with `encoding_errors="replace"`
The raw tweets files are not valid UTF-8: the `geo` column holds raw binary (WKB) bytes.
**Why:** strict UTF-8 reading crashes. The damage is confined to `geo`, which we drop.

## D3. Compute `has_geo` with the csv module, not pandas
Pandas' C parser stops a field at the first NUL byte, and WKB values start with NULs, so pandas reads every geo value as empty (0% coverage, which is wrong). The csv module sees them. `has_geo` = field is neither `""` nor `NULL`; we then drop the geo column itself (not decoded).
**Why:** correct coverage numbers. The script asserts the csv-module row count matches pandas' so the flag stays aligned with the rows.

## D4. Drop rows with a null `user_id`
In `genuine_accounts/tweets.csv` this is a single line: `Fatal error: Maximum execution time of 300 seconds exceeded in …phpmyadmin…/csv.php`.
**Why:** it is an error message, not a tweet.

## D5. The genuine tweets file is truncated; treat "with tweets" as a biased subset
The PHP error above means the export was cut off. Only 1,083 of 3,474 genuine users have any tweet; the rest are missing because of the export, not because they never tweeted (none has `statuses_count` 0). With-tweets users are modestly more active (higher median followers/friends/statuses).
**Why it matters:** restricting to users with tweets changes the genuine population; see the medians table in `cleaning.md`.

## D6. Country labels
Humans take the dataset's country (genuine = US, E13 = IT). Bots are inferred from the profile with a simple rule (US evidence first, then IT, else `unknown`); regexes live in `src/config.py`.
**Why:** these datasets have no per-account country; bots are almost all Italian. Known weak spots: 308 bots are IT on `lang="it"` alone; 6 bots with Italian language but a US-looking location (El Paso, Stockton, ...) are labelled US; unknown bots are mostly `lang=en` with Italian cities not in the list.

## D7. Keep each account's most recent 200 tweets, require 20 for "usable"
Caps (`MAX_TWEETS_PER_ACCOUNT`, `MIN_TWEETS_FOR_ACCOUNT`) are in `src/config.py`.
**Why:** bound per-account weight and drop accounts with too little text to characterize.

## D8. What is committed
Only code, docs, account-level tables, charts and summary tables. `data/raw/`, the cleaned tweet tables (`*_tweets.*`, `*_recent.*`) and the cleaned copies of the raw user files (`*_users.*`) are git-ignored and rebuilt by `run_all.py`.
**Why:** raw data is ~3 GB and re-downloadable; keep every committed file well under 50 MB (the `*_recent.*` files alone are 62-73 MB). The `*_users.*` files are small but are just cleaned copies of third-party profile data, so they stay out of the repo.

## D9. Parquet if available, else CSV
`pyarrow` is optional. The CSV fallback is what the committed numbers were produced with.
