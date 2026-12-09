# Bias checks

Result of each check, as it came out (run `python run_all.py`; code in `src/06`-`09`, outputs in `results/`, plain-language read in [results/summary.md](../results/summary.md), choices in [decisions.md](decisions.md) D10-D23). Nothing was tuned or changed after seeing results. Round 2 repeated everything over 20 random splits and added the shape-time features; round-1 single-split numbers (seed 42) are superseded and noted where they differed.

Notation: "mean [2.5%, 97.5%]" = mean and 2.5th-97.5th percentile over the 20 splits (seeds 0-19). This is split-to-split variation on the same accounts, not a confidence interval. Feature sets: **a** = round-1 features (UTC hour blocks); **b** = UTC blocks replaced by `hour_entropy`, `max_6h_share`, `active_hours`; **c** = b without `hashtag_rate`; **d** = c without `mention_rate`, `reply_rate`, `retweet_rate`.

## 0. Source-artifact check (06_features.py) — unchanged from round 1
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

**Result:** retweet marker and URL count are stored differently by source, so no feature uses them; retweets, URLs, hashtags and mentions come from the tweet text with the same regexes for every source. Replies use `in_reply_to_status_id`.

## 1. Features (06_features.py)
3,526 accounts (991 bot, 1,456 it_human, 1,079 us_human) with at least 20 tweets in their latest 200; 21 feature columns (18 round-1 features + 3 shape-time features) in `data/processed/features.csv`, no missing values. Round-1 columns are byte-for-byte unchanged. Medians of the new features are similar across sources: `hour_entropy` 3.96 / 3.81 / 3.87 (bot / Italian / American), `max_6h_share` 0.50 / 0.51 / 0.52, `active_hours` 18 / 18 / 19.

## 2. Splits (07_splits.py)
20 seeds (0-19), 70/30 by account within each population: bot 693/298, E13 1,019/437, American 755/324 (`results/splits.csv`, long format with a `seed` column).

## 3. Cross-source models (08_cross_source.py), 20 splits x 4 feature sets
Full table with all metrics and ranges: `results/cross_source_results.csv`; per split: `cross_source_by_split.csv`.

**False-positive rate on ALL accounts of the human source the model never saw (%):**

| Set | A logistic (tested on American) | A tree | B logistic (tested on Italian) | B tree |
|---|---|---|---|---|
| a | 11.9 [7.7, 18.4] | 3.3 [0.3, 17.9] | 6.6 [4.6, 8.8] | 3.1 [0.6, 16.0] |
| b | 6.2 [4.3, 8.1] | 3.0 [0.3, 15.8] | 1.4 [0.9, 2.5] | 1.7 [0.5, 3.2] |
| c | 5.3 [4.1, 7.1] | 1.3 [0.3, 2.0] | 2.5 [1.8, 3.7] | 1.7 [0.5, 2.6] |
| d | 14.9 [9.9, 20.1] | 1.2 [0.5, 2.8] | 27.3 [24.2, 30.9] | 7.2 [5.0, 9.8] |

**Bots caught (same 298-bot test set per split) %:** a 97.4-98.3, b 97.4-97.9, c 97.4-97.9, d 95.5-96.8 (means; ranges in the csv).
**False-positive rate on the model's own human test set %:** a 0.5-1.5, b 0.9-1.6, c 0.9-1.8, d 0.8 (B tree) to 6.2 (A logistic).
**Own-test F1:** a 0.981-0.984, b 0.978-0.981, c 0.978-0.981, d 0.935 (A logistic), 0.967 (A tree), 0.956 (B logistic), 0.979 (B tree). **Own-test ROC-AUC:** logistic 0.995-0.998 in a-c (0.970 / 0.975 in d), trees 0.984-0.989 in a-c (0.978 / 0.982 in d).
**Tree depth chosen (mean):** a 2.6/2.6 (A/B), b 2.4/2.6, c 2.0/2.4, d 3.0/3.0.

**Paired change in unseen-human FPR, percentage points (same split), mean [2.5%, 97.5%]; splits better/worse of 20** (`fpr_change_between_sets.csv`):

| Change | A logistic | A tree | B logistic | B tree |
|---|---|---|---|---|
| b vs a | -5.7 [-11.6, -2.4] (20/0) | -0.2 [-11.5, +9.4] (4/3) | -5.2 [-6.7, -3.5] (20/0) | -1.4 [-14.5, +1.8] (8/9) |
| c vs b | -0.9 [-1.5, -0.1] (20/0) | -1.8 [-14.4, +1.0] (8/8) | +1.1 [+0.6, +1.7] (0/20) | 0.0 [-1.2, +1.2] (3/6) |
| d vs c | +9.6 [+5.3, +14.3] (0/20) | 0.0 [-1.6, +1.8] (9/11) | +24.7 [+21.8, +27.5] (0/20) | +5.5 [+3.0, +8.7] (0/20) |
| c vs a | -6.6 [-12.2, -3.0] (20/0) | -2.0 [-17.1, +0.9] (7/9) | -4.0 [-5.9, -2.1] (20/0) | -1.4 [-14.5, +1.8] (8/9) |
| d vs a | +3.0 [-3.7, +8.0] (3/17) | -2.0 [-16.8, +1.9] (11/9) | +20.7 [+17.6, +23.5] (0/20) | +4.2 [-8.2, +8.6] (1/19) |

(The two counts are splits with a lower / higher false-positive rate after the change; splits with an equal rate are in neither.)

**Result:** the UTC-to-shape swap lowered logistic false positives by 5-6 points in all 20 splits; hashtag removal had small, opposite-signed effects on A and B; removing the three interaction rates raised unseen-human false positives sharply for every classifier except Model A's tree (no change). Tree results are unstable across splits (ranges up to 18%). Round-1 single-split tree values (A 1.8%, B 13.1%, seed 42) fall inside these ranges; the round-1 reading that trees reverse the logistic ranking is withdrawn.

## 4. Human vs human (09_bias_checks.py)
Logistic regression, E13 vs American humans (1,456 vs 1,079), 5-fold CV repeated with 20 different fold assignments. The range here reflects fold randomness only (the accounts are the same), so it is narrow.

| Set | ROC-AUC mean [2.5%, 97.5%] | Top 5 features (coefficient, positive = American; fit on all humans) |
|---|---|---|
| a (UTC blocks) | 0.962 [0.961, 0.963] | share_utc_00_06 +2.06, share_utc_18_24 -1.15, mean_tweet_len -0.81, followers_per_friend +0.79, share_utc_12_18 -0.70 |
| b (shape time) | 0.869 [0.868, 0.871] | followers_per_friend +0.93, mean_tweet_len -0.84, active_hours +0.80, hashtag_rate -0.69, url_rate +0.58 |
| c (b - hashtag_rate) | 0.857 [0.855, 0.859] | mean_tweet_len -1.20, followers_per_friend +1.02, active_hours +0.76, url_rate +0.66, statuses_per_follower +0.56 |

**Result:** removing the clock-based features drops the human-vs-human AUC by 0.09, but the two populations remain clearly distinguishable (0.86-0.87). `active_hours` and `hour_entropy` depend on how many tweets are in the window, so part of that signal may be posting volume.

## 5. Single-feature baseline (09_bias_checks.py)
Best accuracy of one threshold per feature (fit on all accounts, so optimistic), bot vs all humans (majority-class baseline 0.719), vs E13, vs American. Unchanged for round-1 features: `mention_rate` 98.9%, `reply_rate` 98.3%, `retweet_rate` 97.6% are flagged (>95%), plus `share_utc_00_06` (97.1% vs American only) and `hashtag_rate` (95.1% vs E13 only); `url_rate` 94.2% (95.0% vs American, not above 0.95).
New shape-time features: `hour_entropy` at most 72.5%, `max_6h_share` 64.3%, `active_hours` 77.8% (best case across comparisons), none flagged. Full table (21 features): `results/single_feature_baseline.csv`.
**Result:** the time-zone-independent features are not shortcuts on their own.

## 6. Top features, Model A vs B across the 20 splits (09_bias_checks.py)
`results/top_features.csv`: for each feature set and classifier, in how many of 20 splits each feature is in the top 10 of Model A, of Model B, and of both in the same split (logistic: |standardized coefficient|; tree: importance, zero-importance features not counted).
- **Set a, logistic:** `mention_rate`, `reply_rate`, `url_rate` in both models' top 10 in 20/20 splits, `retweet_rate` 19/20, `mean_tweet_len` 17/20; `share_utc_00_06` is in Model B's top 10 in 20/20 but Model A's in only 10/20 (weight -1.16 for B, +0.27 for A).
- **Set a, tree:** `mention_rate` leads in 20/20 (A) and 17/20 (B); `hashtag_rate` in A's top 10 in 18/20 splits and never in B's; `share_utc_00_06` in B's in 20/20 and A's in 5/20.
- **Set b, logistic:** `mention_rate`, `reply_rate`, `retweet_rate`, `url_rate` in both in 20/20; `hashtag_rate` in A's 20/20 and B's 13/20.
- **Set d, logistic:** `active_hours`, `burstiness`, `gap_mean_hours`, `hour_entropy`, `tweets_per_day`, `url_rate` in both in 20/20 splits. **Set d, tree:** `url_rate` in both in 20/20.
**Result:** the interaction rates dominate both logistic models whenever they are available; each model's population-specific shortcut (`share_utc_00_06` for B, `hashtag_rate` for A) shows up in only one of the two.

## 7. Final model (10_time_features_sample.py, 11_final_model.py)
Time features on a fixed random sample of 100 tweets per account (`data/processed/time_features_sample100.csv`; the full-window recompute reproduces `features.csv` exactly). Accounts with fewer than 100 tweets in their window use all of them:

| Source | Accounts | < 100 tweets (use all) | Sampled down to 100 |
|---|---|---|---|
| bot | 991 | 0 | 991 |
| it_human | 1,456 | 111 | 1,345 |
| us_human | 1,079 | 21 | 1,058 |
| all | 3,526 | 132 | 3,394 |

Logistic regression on set (c), trained on bots + both human sources, 20 splits (mean [2.5%, 97.5%]; `results/final_model_results.csv`, per split `final_model_by_split.csv`):

| Test set | Precision | Recall | F1 | ROC-AUC | FPR % |
|---|---|---|---|---|---|
| Overall | 0.958 [0.946, 0.972] | 0.978 [0.958, 0.992] | 0.968 [0.956, 0.978] | 0.996 [0.993, 0.999] | 1.68 [1.11, 2.17] |
| Italian | 0.980 [0.973, 0.997] | 0.978 [0.958, 0.992] | 0.979 [0.967, 0.989] | 0.996 [0.993, 0.999] | 1.36 [0.23, 1.83] |
| American | 0.977 [0.962, 0.990] | 0.978 [0.958, 0.992] | 0.978 [0.967, 0.988] | 0.995 [0.990, 0.999] | 2.11 [0.93, 3.56] |

Paired Italian-minus-American FPR: -0.75 points [-2.78, +0.80]; Italian higher in 3 of 20 splits. Reference run with full-window time features: overall FPR 1.70% [1.11, 2.10], Italian 1.37%, American 2.13%, all other metrics within 0.002 of the above.
**Result:** both human groups are flagged at low and similar rates (about 1.4% and 2.1%) when both are in training; sampling made no material difference.

Final coefficients (fit on all accounts; standardized; positive = bot-like), sorted by |coef|: reply_rate -3.42, mention_rate -1.52, retweet_rate -1.49, gap_mean_hours -0.98, tweets_per_day -0.88, burstiness +0.79, gap_std_hours -0.78, url_rate -0.72, mean_tweet_len +0.59, followers_per_friend +0.37, statuses_per_follower -0.25, hour_entropy +0.12, has_geo_rate +0.09, active_hours -0.03, max_6h_share +0.01, duplicate_text_rate -0.01. The first 11 have the same sign in all 20 split fits; `hour_entropy` in 17, `has_geo_rate` 5, `active_hours` 11, `max_6h_share` 10, `duplicate_text_rate` 9 of 20. Table with ranges and plain-language readings of the top 10: `results/final_model_coefficients.csv`, `results/summary.md`.
**Result:** reply, mention and retweet rates dominate; the three time-shape features are effectively unused.

## 8. 14-feature model (shared with Bluesky) and Bluesky sanity check (11_final_model.py, 12_score_bluesky.py)
Same 20 splits and settings as section 7 but without `mean_tweet_len` and `has_geo_rate`. Mean (16 features -> 14 features), paired difference [2.5%, 97.5%] (`results/final_model_14_vs_16.csv`):

| Test set | F1 | ROC-AUC | False-positive rate % |
|---|---|---|---|
| Overall | 0.968 -> 0.962; -0.006 [-0.018, +0.005] | 0.996 -> 0.996; +0.0006 [-0.0004, +0.0023] | 1.68 -> 2.22; +0.54 [0.00, +1.40] (higher in 18/20) |
| Italian | 0.979 -> 0.979; +0.000 | 0.997 -> 0.997; +0.0006 | 1.36 -> 1.34; -0.02 [-0.46, +0.69] |
| American | 0.978 -> 0.971; -0.007 [-0.014, +0.001] | 0.995 -> 0.995; +0.0005 | 2.11 -> 3.41; +1.30 [+0.46, +2.50] (higher in 20/20) |

Recall unchanged (0.978); overall precision 0.958 -> 0.945, American precision 0.977 -> 0.964 (lower in 20/20).
**Result:** the 14-feature model is as good at ranking (AUC) but flags more American humans (+1.3 points); Italian humans are unaffected.

Bluesky pilot, aggregate only (the model fit on all Twitter accounts; 10 hand-picked accounts; sanity check, not an evaluation):
- self-labelled `bot` (4 accounts, 3 scored): mean bot probability 0.66, median 0.98, 2 of 3 at p >= 0.5;
- other (6 accounts, 5 scored): mean 0.41, median 0.06, 2 of 5 at p >= 0.5;
- not scored: 1 account with fewer than 20 items, 1 repost-only account (text features undefined);
- 5 of the 8 scored accounts have `followers_per_friend` outside the Twitter training range, and 1 has `statuses_per_follower` outside it.
**Result:** consistent with the labelled bots scoring higher, but the groups are tiny, the "other" group is not a human baseline (unlabelled does not mean human), and feature definitions and platform differ, so no accuracy claim is made. Aggregates: `results/bluesky_pilot_scores_summary.csv`.

## 9. Profile-only model (13_profile_features.py, 14_profile_models.py)
Ten `users.csv` features (decisions D31-D32); mean [2.5%, 97.5%] over 20 splits unless stated.

**Source-artifact check** (`results/profile_artifact_check.csv`): no used field stored differently by source; URL content differs (t.co: genuine 100%, bots 100%, E13 34% of non-null) so only presence is used; `default_profile_image` positives: genuine 13, bots 1, E13 4.

**Single-feature baseline** (all 5,946 accounts; majority baseline 0.833 bot vs all humans, 0.599 vs E13, 0.778 vs American): `favourites_per_status` 0.955 / 0.909 / 0.974 is **flagged (>95%)**; next best `statuses_per_follower` 0.885 / 0.750 / 0.856; no other field exceeds 0.89 against all humans (most sit at the majority baseline). 91.5% of bots have zero favourites vs 10.2% of Italian and 0.9% of American humans.

**Human vs human** (E13 vs American, all accounts, 5-fold CV x 20 fold assignments): ROC-AUC **0.869** [0.868, 0.870]; top 5 (positive = American): favourites_per_status +1.62, followers_per_friend +0.99, statuses_per_follower +0.78, description_length -0.50, listed_per_follower +0.41.

**Pooled logistic regression, both human sources in training** (`results/profile_model_results.csv`):

| Population | Test set | F1 | ROC-AUC | Recall | FPR % |
|---|---|---|---|---|---|
| all (5,946) | overall | 0.735 [0.716, 0.754] | 0.956 [0.949, 0.967] | 0.961 | 13.1 [11.6, 14.6] |
| all | Italian | 0.804 [0.790, 0.817] | 0.911 [0.896, 0.931] | 0.961 | 28.6 [25.8, 30.8] |
| all | American | 0.878 [0.854, 0.901] | 0.975 [0.968, 0.982] | 0.961 | 6.5 [5.1, 8.4] |
| all | American, with tweets / without tweets | | | | 6.8 [4.6, 9.6] / 6.4 [4.8, 8.0] |
| matched (3,526) | overall | 0.807 [0.791, 0.835] | 0.946 [0.937, 0.961] | 0.957 | 16.3 [13.8, 18.7] |
| matched | Italian | 0.833 [0.817, 0.860] | 0.931 [0.920, 0.953] | 0.957 | 23.2 [19.1, 27.0] |
| matched | American | 0.941 [0.929, 0.955] | 0.967 [0.957, 0.977] | 0.957 | 7.0 [5.3, 9.3] |

**Cross-source** (`results/profile_cross_source_results.csv`), FPR % on all accounts of the unseen human source, population all: Model A logistic 11.5 [9.3, 14.6], Model A tree 1.5 [0.8, 5.5], Model B logistic **41.5** [38.7, 43.7], Model B tree 10.3 [8.5, 13.2]. Own-source FPR: 15.4 / 4.9 / 7.8 / 1.6. Bots caught 94.7-96.2%. Matched population: 11.9, 1.2, 41.9, 11.5.

**Comparison with the 16-feature tweet model, paired on the matched population** (`results/profile_vs_tweet_comparison.csv`): overall F1 0.968 -> 0.807 (-0.161 [-0.185, -0.133], lower in 20/20), ROC-AUC 0.996 -> 0.946, FPR 1.68% -> 16.3% (+14.7 points); Italian FPR 1.36% -> 23.2%, American 2.11% -> 7.0%. Cross-source unseen-human FPR vs tweet set (c): +6.6 (A logistic), -0.03 (A tree, no difference), +39.4 (B logistic), +9.8 (B tree) points; higher in 20/20 splits except A tree.

**Coefficients** (`results/profile_model_coefficients.csv`, fit on all 5,946; positive = bot-like): favourites_per_status -5.31, has_url -1.43, name_similarity +1.24, statuses_per_follower -0.55, followers_per_friend +0.49, listed_per_follower -0.34, description_length -0.21, digits_in_screen_name -0.20, has_description +0.20, default_profile_image -0.00. Nine of ten keep the same sign in all 20 split fits (default_profile_image: 5).

**Result:** profile fields alone are a clearly weaker and more source-dependent basis for detection than behaviour. One field, favourites per status, does most of the work and is also the main difference between the two human populations, so Italian humans are flagged 23-29% of the time and an American-trained logistic model flags 41.5% of them.
