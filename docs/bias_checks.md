# Bias checks

Result of each check, as it came out (run `python run_all.py`; code in `src/06`-`09`, outputs in `results/`, plain-language read in [results/summary.md](../results/summary.md), choices in [decisions.md](decisions.md) D10-D17). Nothing was tuned or changed after seeing these results.

## 0. Source-artifact check (06_features.py)
Compared % null / empty / zero for every field used, per source, plus how retweets and replies are marked (`results/source_artifact_check.csv`, `source_artifact_agreement.csv`, `excluded_fields.csv`).

| Finding | genuine | bots | E13 |
|---|---|---|---|
| `retweeted_status_id` null | 0% (0 = none) | 0% (0 = none) | **100%** |
| Retweets in column vs text "RT @" | 28.3% vs 28.6% | 0.6% vs 0.6% | **0% vs 30.8%** |
| Replies via `in_reply_to_status_id` > 0 | 24.3% | 0.2% | 23.3% (coded like the others) |
| `num_urls` agrees with text | **84%** | 99% | 94% |
| `num_hashtags` / `num_mentions` agree with text | 98% / 99% | 100% / 100% | 99% / 99% |
| text null | 0.5% | 0.01% | 0.04% |
| `reply_count` | 100% zero | 100% zero | 92% null |

**Result:** retweet marker and URL count are stored differently by source, so no feature uses them; retweets, URLs, hashtags and mentions are all derived from the tweet text with the same regexes for every source. Replies use `in_reply_to_status_id`, which is coded the same way in all three. Full exclusion list with reasons: `results/excluded_fields.csv`.

## 1. Features (06_features.py)
3,526 accounts (991 bot, 1,456 it_human, 1,079 us_human) with at least 20 tweets in their latest 200; 18 features; `data/processed/features.csv`. No missing values.

## 2. Splits (07_splits.py)
Seed 42, 70/30 by account within each population: bot 693/298, E13 1,019/437, American 755/324 (`results/splits.csv`).

## 3. Cross-source models (08_cross_source.py)
Tuned tree depth: Model A 2, Model B 3.

| Model | Classifier | Own F1 | Own ROC-AUC | Bots caught (298) | Own-human FP rate | Unseen humans correct | Unseen FP rate |
|---|---|---|---|---|---|---|---|
| A (bot + E13) | logistic | 0.978 | 0.995 | 98.0% | 1.6% | 89.2% (US, n=1,079) | 10.8% |
| A | tree | 0.983 | 0.985 | 98.0% | 0.9% | 98.2% | 1.8% |
| B (bot + American) | logistic | 0.980 | 0.994 | 97.0% | 0.9% | 95.5% (E13, n=1,456) | 4.5% |
| B | tree | 0.985 | 0.990 | 98.7% | 1.5% | 86.9% | 13.1% |

Full table: `results/cross_source_results.csv`. The own-test recall and the shared-bot-test "% caught" are the same 298 bots by construction.
**Result:** within-source performance is near-identical (F1 about 0.98); false positives on the unseen human source are higher than on the model's own humans in all four cases (1.8-13.1% vs 0.9-1.6%), and which source transfers better flips between logistic and tree.

## 4. Human vs human (09_bias_checks.py)
Logistic regression, E13 vs American, 5-fold CV: **ROC-AUC 0.963 (+/- 0.013)**. Top 5 (standardized coefficient, positive = American): `share_utc_00_06` +2.06, `share_utc_18_24` -1.15, `mean_tweet_len` -0.81, `followers_per_friend` +0.79, `share_utc_12_18` -0.70.
Supplementary, without the UTC hour-block features: AUC 0.861 (+/- 0.018); top: `followers_per_friend` +0.98, `mean_tweet_len` -0.87, `hashtag_rate` -0.68, `url_rate` +0.58, `statuses_per_follower` +0.56.
**Result:** the two human populations are easy to tell apart, mainly by time of day (time zone), and still fairly easy without it.

## 5. Single-feature baseline (09_bias_checks.py)
Best accuracy of one threshold, bot vs all humans (majority-class baseline 0.719); also vs each human source (`results/single_feature_baseline.csv`).

| Feature | vs all humans | vs E13 | vs American | Flag >95% |
|---|---|---|---|---|
| mention_rate | 98.9% | 98.6% | 98.4% | yes |
| reply_rate | 98.3% | 97.8% | 98.4% | yes |
| retweet_rate | 97.6% | 97.8% | 97.0% | yes |
| url_rate | 94.2% | 93.2% | 95.0% | no (0.950 vs American is not above 0.95) |
| share_utc_00_06 | 87.4% | 83.0% | **97.1%** | yes (American only) |
| hashtag_rate | 84.5% | **95.1%** | 76.9% | yes (E13 only) |

The other 12 features reach at most 90% in any comparison (best: `gap_mean_hours` / `tweets_per_day`, 89.5% vs E13). Thresholds are fit on all accounts, so these are optimistic upper bounds.
**Result:** flagged: `mention_rate`, `reply_rate`, `retweet_rate` (the bot family barely interacts), plus two source-specific shortcuts, `share_utc_00_06` (American only) and `hashtag_rate` (E13 only).

## 6. Top features, Model A vs B (09_bias_checks.py)
Logistic (standardized coefficient, `*` = in both top 10): A: reply_rate -2.69*, mention_rate -1.76*, hashtag_rate -1.53, retweet_rate -1.32*, url_rate -0.99*, followers_per_friend +0.38, gap_mean_hours -0.38, gap_std_hours -0.37*, statuses_per_follower -0.36*, tweets_per_day +0.34*. B: reply_rate -1.74*, mention_rate -1.49*, retweet_rate -1.08*, share_utc_00_06 -1.03, tweets_per_day -0.99*, mean_tweet_len +0.96, url_rate -0.91*, gap_std_hours -0.84*, share_utc_18_24 +0.70, statuses_per_follower -0.63*. Shared (7): reply, mention, retweet, url rates, gap_std_hours, statuses_per_follower, tweets_per_day (note `tweets_per_day` has opposite signs).
Tree importance (only non-zero counted; depth-2/3 trees): A: mention_rate 0.988, hashtag_rate 0.012. B: reply_rate 0.971, mention_rate 0.012, gap_std_hours 0.011, share_utc_00_06 0.006. Shared: `mention_rate` only.
**Result:** the logistic models agree on the interaction-rate features but diverge on shortcuts: A uses `hashtag_rate`, B uses `share_utc_00_06` and `mean_tweet_len`. Full table: `results/top_features.csv`.
