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

## 10. Team models: bias audit, head-to-head comparison, combined ensemble (src/team_models.py, src/16_compare_models.py)

Authors: (a) al8544, (b)/(c)/(d) thaiminhnguyen06-eng, (e) ia2513-lang, (f) and (g) built for the comparison (decisions D33-D36). Same 20 splits, nothing tuned on test data. Ranges are 2.5th-97.5th percentiles over the 20 splits.

### 10.1 Bias audit (done from the code before anything was run; last column added after running)
| Script | Author | Issue | Severity | Fix applied | After running |
|---|---|---|---|---|---|
| src/08, src/11 (16-feature logistic) | al8544 | Keeps four population-biased features (mean_tweet_len, followers_per_friend, statuses_per_follower, active_hours) among its 16; excludes clock-hour blocks and hashtag_rate. Also keeps has_geo_rate (0.6% of bots have any geotag vs 23% of humans). | Medium | none (design choice, already documented D18-D21); measured by the 14-feature test and model (e) | Checked: shuffling any of the five suspected features costs at most 0.001 AUC in every model (has_geo_rate about 0), so none drives bot-vs-human scoring; but the 16-feature set separates E13 from American humans with AUC 0.853 vs 0.713 for the 12-feature set, so they matter for population shift. |
| src/08, src/11 (16-feature logistic) | al8544 | class_weight='balanced' balances bots vs humans but not Italian vs American humans: in training the Italian group carries 57% of the human weight, the American 43%, so the pooled model optimizes mostly for Italian humans' errors. | Low | none; model (f) tests group weights | Checked: group weights (f) did NOT narrow the logistic FPR gap (2.0 points vs 0.75 for (a)); with the 12 features American humans are flagged 3.4% vs Italian 1.4%. |
| src/15 (RF, SVM, ensemble) | thaiminhnguyen06-eng | Uses the same 16 features as src/11, so it inherits the four population-biased features; a forest or RBF kernel can use them non-linearly (thresholds, interactions), not just linearly. | Medium | none (design choice; flagged) | Checked: shuffling any of the five suspected features costs at most 0.001 AUC in every model (has_geo_rate about 0), so none drives bot-vs-human scoring; but the 16-feature set separates E13 from American humans with AUC 0.853 vs 0.713 for the 12-feature set, so they matter for population shift. |
| src/15 (RF, SVM, ensemble) | thaiminhnguyen06-eng | class_weight='balanced_subsample' (RF) / 'balanced' (SVM): class-level only, same limitation as the logistic model (Italian humans 57% of human weight). | Low | none | Same class-level weighting as (a); no separate effect measured. |
| src/15 (RF, SVM, ensemble) | thaiminhnguyen06-eng | SVC(probability=True) Platt-scales on the unweighted training distribution (about 28% bots) although the SVM is trained with balanced weights, so 0.5 on SVM probabilities is a stricter operating point than 0.5 on the balanced logistic/RF probabilities. predict_proba can also disagree with predict. | Medium | none to the original; fixed-FPR recall added so models are compared at equal false-positive rates | Confirmed: SVM pooled FPR at 0.5 is 0.57% vs 1.68% for logistic, yet recall at a fixed 2% FPR is 0.978 vs 0.981: the 0.5 operating points differ, the ranking quality does not. |
| src/15 (RF, SVM, ensemble) | thaiminhnguyen06-eng | The ensemble averages raw logistic, RF and SVM probabilities that are not on a common scale (different calibration and implicit priors), so the 0.5 vote threshold is not a meaningful majority and the ensemble has no independent calibration. | Medium-High | original reported as written (model d); a calibrated version is built as the combined ensemble (g) | Confirmed: (d) averages members on different scales; its pooled F1 is below the forest alone, and the calibrated version (g) does not beat the best single model on cross-source FPR. |
| src/15 (RF, SVM, ensemble) | thaiminhnguyen06-eng | All three members share the same 16 features and the same preprocessing, and the logistic member is the same model as (a), so diversity is low and the ensemble cannot fix a bias shared by the features. | Low | none | Confirmed: (d) is no better than its best member on pooled F1 (0.979 vs 0.984 for the forest). |
| src/15 (RF, SVM, ensemble) | thaiminhnguyen06-eng | Splits are the team's 20 (seeds 0-19) by account; hyperparameters fixed a priori; log1p and StandardScaler are fit inside the training pipeline; asserts no NaN after merging the sampled time features; cross-source evaluates ALL accounts of the unseen human source. No leakage found. | OK | none needed | Confirmed: my reimplementation reproduces the script's own outputs split by split (max difference 0.00005, the rounding of the stored files). |
| src/15 (RF, SVM, ensemble) | thaiminhnguyen06-eng | No permutation importance or fixed-false-positive comparison; writes results/ensemble_*.csv. | Low | added in the comparison runner | Added in script 16. |
| my_random_forest.py | ia2513-lang | 12 features exclude the clock-hour blocks, hashtag_rate and the four population-biased features, but keep has_geo_rate (0.6% of bots have any geotag vs 23% of humans): a strong, easily exploited cue that is specific to 2012-2015 Twitter and cannot be computed on Bluesky. | Low | none (flagged; importance measured) | Checked: has_geo_rate importance is about 0 (-0.0004 to +0.0003 AUC) in forests and logistic alike, so the feared shortcut is not used; severity lowered to Low. |
| my_random_forest.py | ia2513-lang | The choice of which features to drop came from human-vs-human and single-feature analyses computed on ALL accounts, including the test accounts, so test data informed feature selection (on a bias criterion, not accuracy). | Low-Medium | none (cannot be undone without redoing the selection on training data only); flagged | nan |
| my_random_forest.py | ia2513-lang | Group weights (bots 50%, Italian 25%, American 25%) keep the bot/human balance of class_weight='balanced' but also equalize the two human groups; it optimizes each human group's errors equally. This is the one real difference from class weighting, and the reason model (f) exists. | Info | none | Checked: for forests the group weights make no measurable difference to the FPR gap (0.19 points for (e), 0.17 for (b)); the weighted logistic (f) has a larger gap (2.0 points) than (a) (0.75). |
| my_random_forest.py | ia2513-lang | Weights are defined only for the pooled model (three groups); with a single human group (cross-source) make_weights would divide by zero for the absent group. No cross-source test exists in the script. | Low | comparison runner uses bots 50% / the one human group 50% for cross-source | Handled in script 16: cross-source uses bots 50% / the single human group 50% (reproduces the pooled weights when both groups are present). |
| my_random_forest.py | ia2513-lang | Merges the three time features from time_features_sample100.csv with no NaN check; scikit-learn's forest accepts NaN silently, so a failed merge would go unnoticed. (No NaN today.) | Low | runner asserts no NaN | Script 16 asserts no NaN; none found. |
| my_random_forest.py | ia2513-lang | Reports impurity-based importance from a model fit on ALL accounts (including test accounts); impurity importance favours continuous features and is not a held-out measure. | Low-Medium | permutation importance on held-out test data in the runner | Permutation importance (held-out) agrees with the script's ranking at the top: mention_rate first, then reply/retweet rates. |
| my_random_forest.py | ia2513-lang | Uses the team's 20 splits by account, hyperparameters fixed a priori, no scaling needed; random_state=0 is fixed across all 20 splits (model randomness is not varied, so ranges are slightly narrower). | OK | none needed | Confirmed: reproduced exactly (max difference 0.00005 vs this script's rf_by_split.csv). |
| all scripts | all | One bot family (social_spambots_1) and two human populations from 2012-2015; all models share these limits. | Info | none | nan |

### 10.2 Pooled and cross-source results (threshold 0.5)
| Model | Author | Pooled F1 | ROC-AUC | FPR % overall | FPR % Italian | FPR % American | Recall at 2% FPR | Cross-source FPR %, Model A | Model B |
|---|---|---|---|---|---|---|---|---|---|
| (a) logistic, 16 features | al8544 | 0.968 [0.956, 0.978] | 0.996 | 1.68 [1.11, 2.17] | 1.36 | 2.11 | 0.981 | 5.4 [4.1, 7.1] | 2.4 [1.7, 3.6] |
| (b) random forest, 16 features | thaiminhnguyen06-eng | 0.984 [0.980, 0.989] | 0.995 | 0.27 [0.00, 0.46] | 0.34 | 0.17 | 0.982 | 0.8 [0.5, 1.2] | 0.6 [0.3, 1.1] |
| (c) SVM-RBF, 16 features | thaiminhnguyen06-eng | 0.975 [0.970, 0.982] | 0.995 | 0.56 [0.26, 0.86] | 0.66 | 0.43 | 0.978 | 1.6 [0.7, 2.7] | 1.3 [0.8, 2.2] |
| (d) ensemble as written (a+b+c, raw probabilities) | thaiminhnguyen06-eng | 0.979 [0.973, 0.987] | 0.996 | 0.56 [0.12, 0.86] | 0.59 | 0.52 | 0.982 | 1.8 [1.2, 2.7] | 0.9 [0.7, 1.1] |
| (e) random forest, 12 features, group weights | ia2513-lang | 0.983 [0.979, 0.990] | 0.996 | 0.30 [0.06, 0.53] | 0.38 | 0.19 | 0.982 | 0.7 [0.5, 1.1] | 0.5 [0.3, 0.8] |
| (f) logistic, 12 features, group weights | ia2513-lang design, al8544 estimator | 0.961 [0.952, 0.972] | 0.996 | 2.25 [1.45, 3.16] | 1.40 | 3.41 | 0.977 | 4.8 [4.0, 5.4] | 1.2 [0.9, 1.5] |
| (g) combined calibrated ensemble (a+b+c+e) | combined | 0.978 [0.971, 0.988] | 0.996 | 0.72 [0.33, 1.19] | 0.77 | 0.65 | 0.983 | 1.6 [1.0, 2.4] | 0.7 [0.5, 0.9] |

Per-split data: `results/team_pooled_by_split.csv`, `team_cross_by_split.csv`; summaries `team_pooled_results.csv`, `team_cross_results.csv` (all metrics with ranges).

### 10.3 Equal footing: threshold transfer at a fixed 2% false-positive rate
Recall at 2% FPR is read off each test set's ROC curve (pooled column above). For cross-source, the threshold giving 2% FPR on the model's own human test set is applied to the unseen human source:
| Model | Bots caught, Model A / B (%) | Unseen-human FPR %, Model A | Model B | Own-source human FPR % at 0.5, A / B |
|---|---|---|---|---|
| (a) logistic, 16 features | 98.2 / 98.0 | 6.4 [4.5, 8.3] | 3.6 [1.5, 6.2] | 1.6 / 1.7 |
| (b) random forest, 16 features | 98.3 / 98.2 | 7.1 [3.0, 13.6] | 3.0 [2.0, 4.5] | 0.6 / 0.3 |
| (c) SVM-RBF, 16 features | 97.6 / 97.8 | 6.8 [3.7, 10.3] | 3.7 [2.5, 5.7] | 0.6 / 0.6 |
| (d) ensemble as written (a+b+c, raw probabilities) | 98.3 / 98.3 | 6.5 [3.7, 9.2] | 3.1 [1.3, 5.4] | 0.7 / 0.6 |
| (e) random forest, 12 features, group weights | 98.5 / 98.2 | 4.6 [2.9, 6.0] | 2.7 [1.2, 3.5] | 0.8 / 0.4 |
| (f) logistic, 12 features, group weights | 98.0 / 97.5 | 5.8 [4.4, 8.1] | 1.0 [0.5, 1.9] | 1.7 / 3.0 |
| (g) combined calibrated ensemble (a+b+c+e) | 98.3 / 98.3 | 6.0 [3.9, 9.0] | 2.8 [1.2, 4.9] | 0.9 / 0.4 |

### 10.4 Paired comparison with (a) (`results/team_paired_vs_a.csv`)
| Model vs (a) | pooled F1 (higher = better) | pooled FPR % (lower = better) | cross-source FPR %, A | cross-source FPR %, B |
|---|---|---|---|---|
| (b) random forest, 16 features | +0.016 [+0.007, +0.026], better in 20/20 | -1.413 [-1.978, -0.851], better in 20/20 | -4.648 [-6.383, -3.191], better in 20/20 | -1.779 [-2.787, -1.027], better in 20/20 |
| (c) SVM-RBF, 16 features | +0.007 [-0.001, +0.017], better in 19/20 | -1.117 [-1.715, -0.457], better in 20/20 | -3.823 [-5.253, -2.493], better in 20/20 | -1.061 [-1.796, -0.170], better in 20/20 |
| (d) ensemble as written (a+b+c, raw probabilities) | +0.011 [+0.001, +0.024], better in 19/20 | -1.117 [-1.853, -0.526], better in 20/20 | -3.573 [-4.789, -2.727], better in 20/20 | -1.518 [-2.418, -0.893], better in 20/20 |
| (e) random forest, 12 features, group weights | +0.015 [+0.006, +0.027], better in 20/20 | -1.386 [-2.040, -0.650], better in 20/20 | -4.689 [-6.339, -3.283], better in 20/20 | -1.868 [-3.043, -1.023], better in 20/20 |
| (f) logistic, 12 features, group weights | -0.007 [-0.015, +0.001], better in 2/20 | +0.572 [+0.000, +1.120], better in 0/20 | -0.561 [-1.916, +0.283], better in 15/20 | -1.175 [-2.215, -0.409], better in 20/20 |
| (g) combined calibrated ensemble (a+b+c+e) | +0.010 [+0.002, +0.021], better in 20/20 | -0.966 [-1.652, -0.325], better in 20/20 | -3.841 [-4.974, -2.824], better in 20/20 | -1.683 [-2.764, -0.994], better in 20/20 |

Against the first-ranked model (e) (`results/team_paired_vs_top_ranked.csv`, chosen after seeing the ranking): the 16-feature forest (b) is indistinguishable at 0.5 (pooled F1 +0.001, cross-source A +0.04 [-0.23, +0.23], B +0.09 [-0.21, +0.55] relative to (e)); every other model except (b) is worse than (e) on pooled F1 in 18-20 of 20 splits, and on cross-source A at 0.5 in 19-20 of 20 splits (the SVM's range includes 0). At matched thresholds, (f) is better than (e) for Model B (-1.68 [-2.51, -0.36], 20/20) while (e) is better than all 16-feature models for Model A in 16-19 of 20 splits with ranges that include 0 except (a).

### 10.5 Permutation importance (held-out test sets, 3 shuffles per feature and split)
| Model | Top 5 features by permutation importance (mean AUC drop on held-out test sets) |
|---|---|
| (a) logistic, 16 features | reply_rate 0.077; mention_rate 0.010; retweet_rate 0.005; gap_mean_hours 0.001; url_rate 0.001 |
| (b) random forest, 16 features | mention_rate 0.026; reply_rate 0.003; retweet_rate 0.002; gap_std_hours 0.001; tweets_per_day 0.001 |
| (c) SVM-RBF, 16 features | mention_rate 0.025; reply_rate 0.008; retweet_rate 0.001; url_rate 0.001; mean_tweet_len 0.001 |
| (d) ensemble as written (a+b+c, raw probabilities) | mention_rate 0.012; reply_rate 0.009; retweet_rate 0.002; gap_std_hours 0.001; gap_mean_hours 0.001 |
| (e) random forest, 12 features, group weights | mention_rate 0.025; reply_rate 0.003; retweet_rate 0.002; gap_std_hours 0.002; tweets_per_day 0.001 |
| (f) logistic, 12 features, group weights | reply_rate 0.115; retweet_rate 0.010; mention_rate 0.008; gap_mean_hours 0.001; url_rate 0.001 |
| (g) combined calibrated ensemble (a+b+c+e) | mention_rate 0.012; reply_rate 0.005; retweet_rate 0.002; gap_std_hours 0.001; gap_mean_hours 0.001 |

Full table: `results/team_permutation_all_features.csv`. The five suspected-bias features (mean_tweet_len, followers_per_friend, statuses_per_follower, active_hours, has_geo_rate) cost at most 0.001 AUC in any model. Permutation importance understates features that are redundant with strong ones, so this says they do not drive the bot score, not that they are harmless for population shift.

### 10.6 Human vs human by feature set
E13 vs American humans, logistic regression, 5-fold CV x 20 fold assignments: **16 features** ROC-AUC 0.853 [0.851, 0.855] (top 5, positive = American: mean_tweet_len (-1.20); followers_per_friend (+1.03); active_hours (+0.67); url_rate (+0.65); statuses_per_follower (+0.58)); **12 features** ROC-AUC 0.713 [0.710, 0.715] (top 5: tweets_per_day (+0.78); mention_rate (-0.77); hour_entropy (+0.71); duplicate_text_rate (+0.64); reply_rate (+0.59)).

### 10.7 Ranking (`results/team_ranking.csv`)
| Model | Rank at 0.5 | Cross-source FPR % (mean of A, B) | FPR gap Italian vs American (pts) | Pooled F1 | Rank at matched thresholds | Cross-source FPR % at own-2% threshold (mean of A, B) |
|---|---|---|---|---|---|---|
| (e) random forest, 12 features, group weights | 1 | 0.62 | 0.19 | 0.983 | 2 | 3.62 |
| (b) random forest, 16 features | 2 | 0.69 | 0.17 | 0.984 | 6 | 5.07 |
| (g) combined calibrated ensemble (a+b+c+e) | 3 | 1.14 | 0.12 | 0.978 | 3 | 4.39 |
| (d) ensemble as written (a+b+c, raw probabilities) | 4 | 1.36 | 0.07 | 0.979 | 4 | 4.83 |
| (c) SVM-RBF, 16 features | 5 | 1.46 | 0.23 | 0.975 | 7 | 5.26 |
| (f) logistic, 12 features, group weights | 6 | 3.03 | 2.02 | 0.961 | 1 | 3.38 |
| (a) logistic, 16 features | 7 | 3.90 | 0.75 | 0.968 | 5 | 4.98 |

**Result:** all seven models discriminate equally (AUC 0.995-0.996, recall at 2% FPR 0.977-0.983); differences at 0.5 are mostly calibration; the 12-feature models transfer best at matched thresholds and make the two human populations hardest to tell apart (AUC 0.713 vs 0.853); the calibrated combined ensemble does not beat the best single model. Recommendation: (e) (decisions D36).
