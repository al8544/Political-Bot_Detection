# Cross-source bias test: what we found

**Question.** If a bot detector learns "human" from one human population, does it still treat a *different* human population fairly? We trained two detectors on the same bots (`social_spambots_1`, Italian) but different humans: Model A on Italian humans (E13), Model B on American humans (`genuine_accounts`). Then each model was tested on the human group it had never seen. Nothing was tuned to improve these numbers; they are reported as they came out.

**Data.** 3,526 accounts with at least 20 tweets, using each account's latest 200 tweets: 991 bots, 1,456 Italian humans, 1,079 American humans. 18 behavioural features (posting rhythm, retweet/reply/mention/URL/hashtag rates, duplicate text, tweet length, geotag rate, follower ratios). No dates, account age or location fields. Accounts were split 70/30 by account (seed 42), and both models use the same bot train/test sets.

## Headline results

| Model | Classifier | Bots caught (same 298 test bots) | F1 on own test set | False positives on its own humans | **Unseen humans labelled correctly** | **False positive rate on unseen humans** |
|---|---|---|---|---|---|---|
| A (bot + Italian) | logistic | 98.0% | 0.978 | 1.6% | 89.2% (US, n=1,079) | **10.8%** |
| A (bot + Italian) | tree (depth 2) | 98.0% | 0.983 | 0.9% | 98.2% (US) | **1.8%** |
| B (bot + American) | logistic | 97.0% | 0.980 | 0.9% | 95.5% (Italian, n=1,456) | **4.5%** |
| B (bot + American) | tree (depth 3) | 98.7% | 0.985 | 1.5% | 86.9% (Italian) | **13.1%** |

## What this means

1. **On familiar data everything looks excellent.** All four models score F1 about 0.98 and ROC-AUC 0.985-0.995 on their own test set, and catch 97-99% of test bots. By that measure there is nothing to choose between them.
2. **On humans from the other source, false positives range from 1.8% to 13.1%**, versus 0.9-1.6% on each model's own humans. The cross-source false-positive rate is higher than the same-source rate in all 4 cases (about 2x for Model A's tree, 5-8x for the other three).
3. **There is no consistent winner.** The logistic regressions say "American humans trained, Italian tested" is better (4.5% vs 10.8%); the trees say the opposite (13.1% vs 1.8%). So we cannot conclude that one training population is "more fair" than the other. What is robust is that unseen-population error is noticeably worse and varies a lot with the model type. We ran one split with one seed and have no confidence intervals, so differences of a few points should not be over-read.
4. **Italian and American humans really do look different to these features.** A logistic regression separates E13 from American humans with ROC-AUC 0.96 (5-fold CV). The strongest signal is the share of tweets posted 00:00-06:00 UTC (overnight in the US, deep night in Italy), i.e. essentially the time zone. Without the hour-of-day features the two populations are still separable (AUC 0.86), driven by follower/friend ratio, tweet length, hashtag use and URL use. A model trained on one population is therefore learning a definition of "human" that partly belongs to that population.
5. **Why bots are easy, and why that matters.** `social_spambots_1` accounts almost never mention, reply to or retweet anyone. Any one of mention rate, reply rate or retweet rate alone separates bots from humans with 97-99% accuracy (flagged >95% in `results/single_feature_baseline.csv`). So the high within-source scores say little about how well the models would handle different kinds of bots; this test only measures one bot family.
6. **Shortcuts that look source-specific.** The share of tweets posted 00-06 UTC alone separates bots from *American* humans 97% of the time (but only 83% for Italian humans). It is the 4th-ranked feature in Model B's logistic regression and used by Model B's tree. A model like that can partly learn "posts at night in US hours means human", which an Italian human does not do. This is consistent with Model B misjudging Italian humans, but we did not run an experiment that isolates it. Likewise `hashtag_rate` (Italian humans 36% median vs American 10%) is Model A's 3rd-ranked logistic feature and alone separates bots from Italian humans at 95%.
7. **Which features the models rely on.** Both logistic models rank reply rate, mention rate and retweet rate at the top; 7 of each model's top 10 coefficients are shared. The tuned trees are tiny (depth 2 and 3) and use only 2-4 features: Model A almost entirely mention rate, Model B almost entirely reply rate, so only `mention_rate` is shared in their non-zero importances.

## Caveats you should keep in mind

- The "American" label for `genuine_accounts` and "Italian" for E13 come from the dataset names, not from verified locations. The `genuine_accounts` tweet export was cut off by a server timeout (only 1,083 of 3,474 users have any tweets, 1,079 with at least 20), so this population may not represent all of them.
- Time of day is in UTC for all sources (no local time without location fields). That is what exposes the time-zone difference in point 4; it is both a real behavioural difference and a collection artifact we cannot separate.
- Fields stored differently by source (retweet marker, URL counts, reply counts) were not used; see `results/excluded_fields.csv`.
- Features come from each account's latest 200 tweets, taken in different periods (E13 ends March 2013, bots November 2014, genuine May 2015), so posting-rate features also reflect the era.
- One random split, one seed; small test sets (298 bots, 437 Italian and 324 American test humans).

Files: `cross_source_results.csv`, `human_vs_human.csv`, `single_feature_baseline.csv`, `top_features.csv`, `model_feature_weights.csv`, `splits.csv`, `source_artifact_*.csv`, `excluded_fields.csv`. Details per check: `docs/bias_checks.md`.
