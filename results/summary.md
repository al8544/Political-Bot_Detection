# Cross-source bias test: what we found (round 2: 20 splits, four feature sets)

**Question.** If a bot detector learns "human" from one human population, does it still treat a *different* human population fairly? Both models are trained on the same bots (`social_spambots_1`, Italian) but different humans: **Model A** on Italian humans (E13), **Model B** on American humans (`genuine_accounts`). Each is then tested on the human group it never saw. Nothing was tuned to improve cross-source numbers (the only tuning is the tree's depth, by cross-validation on the training data).

**What changed since round 1.** (1) The UTC hour-of-day features, which encode a person's time zone, were replaced by three features that describe the *shape* of the daily routine and not the clock: entropy of the hour distribution, largest share of tweets in any circular 6-hour window, and number of distinct active hours. (2) Everything was repeated over **20 random splits** instead of one. Every number below is a mean over the 20 splits, with the **2.5th-97.5th percentile range** across splits in brackets. That range shows how much results move when the train/test split changes; it is not a full confidence interval, because the splits reuse the same 3,526 accounts.

**Data.** 3,526 accounts with at least 20 tweets (latest 200 used): 991 bots, 1,456 Italian humans, 1,079 American humans. 70/30 split by account within each group.

The four feature sets: **(a)** the round-1 features, including UTC hour blocks; **(b)** UTC blocks swapped for the three shape features; **(c)** = (b) without `hashtag_rate`; **(d)** = (c) without mention, reply and retweet rate.

## Headline: false-positive rate on humans the model never saw (%)

| Feature set | A logistic (Italian-trained, tested on American) | A tree | B logistic (American-trained, tested on Italian) | B tree |
|---|---|---|---|---|
| (a) current | 11.9 [7.7, 18.4] | 3.3 [0.3, 17.9] | 6.6 [4.6, 8.8] | 3.1 [0.6, 16.0] |
| (b) shape time features | 6.2 [4.3, 8.1] | 3.0 [0.3, 15.8] | 1.4 [0.9, 2.5] | 1.7 [0.5, 3.2] |
| (c) (b) − hashtag_rate | 5.3 [4.1, 7.1] | 1.3 [0.3, 2.0] | 2.5 [1.8, 3.7] | 1.7 [0.5, 2.6] |
| (d) (c) − mention/reply/retweet | 14.9 [9.9, 20.1] | 1.2 [0.5, 2.8] | 27.3 [24.2, 30.9] | 7.2 [5.0, 9.8] |

For reference, the same models' false-positive rate on their *own* humans is 0.5-1.8% in sets (a)-(c) and 0.8-6.2% in (d). Bots caught (the same bot test set for both models) stays at 97-98% in (a)-(c) and 95.5-96.8% in (d).

## What changed, with paired splits (percentage points, same split before and after)

| Change | A logistic | A tree | B logistic | B tree |
|---|---|---|---|---|
| (a) → (b) swap UTC blocks for shape features | **-5.7** [-11.6, -2.4], better in 20/20 | -0.2 [-11.5, +9.4], 4 better / 3 worse | **-5.2** [-6.7, -3.5], 20/20 | -1.4 [-14.5, +1.8], 8 / 9 |
| (b) → (c) drop hashtag_rate | -0.9 [-1.5, -0.1], 20/20 | -1.8 [-14.4, +1.0], 8 / 8 | **+1.1** [+0.6, +1.7], *worse* 20/20 | 0.0 [-1.2, +1.2], 3 / 6 |
| (c) → (d) drop mention/reply/retweet | **+9.6** [+5.3, +14.3], worse 20/20 | 0.0 [-1.6, +1.8] | **+24.7** [+21.8, +27.5], worse 20/20 | **+5.5** [+3.0, +8.7], worse 20/20 |

## What this means

1. **The time-zone shortcut was real, for logistic regression.** Swapping the UTC hour blocks for time-zone-independent features cut false positives on unseen humans by about 5-6 points for both logistic models, and it did so in every one of the 20 splits. The American-trained logistic model went from 6.6% to 1.4% false positives on Italian humans. The human-vs-human check agrees: E13 and American humans separated with ROC-AUC 0.962 using the UTC blocks and 0.869 without them.
2. **Hashtag rate: mixed.** Removing it helped Model A slightly (-0.9 points) and hurt Model B slightly (+1.1). It is not a strong shortcut once the time-zone features are gone. Round 1 suggested it mattered for Model A; the data support only a small effect.
3. **Decision trees are unstable and the round-1 tree numbers were an extreme draw.** Tree false-positive rates range from under 1% to 18% depending on the split (for example 0.3-17.9% for Model A in set (a)), because a tiny tree (depth 2-3) may split on mention rate in one split and on reply rate or a time feature in another. The single seed used in round 1 gave 13.1% for Model B's tree, in the top tail of what we now see (mean 3.1%). **The round-1 conclusion that "the trees say the opposite of logistic regression about which training population is better" was an artifact of one split and is withdrawn.** Tree changes between feature sets are mostly inside the noise.
4. **Italian-trained looks worse than American-trained for logistic regression, in every feature set up to (c).** Model A (tested on American humans) has 5.3-11.9% false positives; Model B (tested on Italian humans) has 1.4-6.6%. With trees there is no reliable difference. We have not tested why; one possibility is that the American group is more varied than the Italian group, but that is a guess.
5. **When the strong signals are removed, bots are still separable, but humans start getting flagged much more.** With mention, reply and retweet rate gone (set (d)), models still catch 95.5-96.8% of bots and keep F1 of 0.94-0.98 on their own test sets. What separates bots then is a mix of timing features (mean gap between tweets, burstiness, hour entropy, active hours, tweets per day) and URL rate. The logistic models use all of these; the tree relies on URL rate alone in every split (bots almost never post links, and URL rate by itself gives a 94%-accurate rule). But false positives on the unseen human source jump (logistic: 14.9% and 27.3%; Model B's tree 7.2%) and on the model's own humans too (logistic 6.2% and 4.6%). So the timing and style features that remain are weaker and differ more between the two human populations; a detector built only on them would flag many ordinary users.
6. **Bots are easy here.** Mention, reply and retweet rate alone each separate bots from humans with 97-99% accuracy; high own-test scores say little about harder bots. Only one bot family is tested. The new shape-time features are not shortcuts on their own (best single-feature accuracy 78%, below the 95% flag line); the features that still exceed 95% alone are mention rate, reply rate, retweet rate, and (as before) UTC overnight share against American humans and hashtag rate against Italian humans.

## Caveats

- An ablation shows that removing a feature changes results; it does not by itself prove *why*. Other features can stand in for a removed one, and the new features are noisier. The time-zone conclusion is strongest because removal helped consistently and the human-vs-human check points the same way.
- The shape features depend on how many tweets an account has in its window (fewer tweets means fewer active hours and lower entropy), and `active_hours` is a top human-vs-human feature (+0.80 towards American humans), so part of what it picks up may be posting volume.
- Even with time zone removed, the two human groups differ clearly (AUC 0.869 in set (b), 0.857 in set (c)), mostly through follower/friend ratio, tweet length, `active_hours` and URL rate. A model trained on one group still learns a definition of "human" partly specific to it.
- "American" and "Italian" come from dataset names, not verified locations; the genuine tweet export was cut off by a timeout (1,083 of 3,474 users have tweets, 1,079 with at least 20).
- Ranges are across random splits of the same accounts; the test sets are small (298 bots, 437 Italian and 324 American test humans), and we have not measured uncertainty from the accounts themselves.

Files: `cross_source_results.csv` (all metrics, mean and range), `cross_source_by_split.csv`, `fpr_change_between_sets.csv`, `human_vs_human.csv`, `single_feature_baseline.csv`, `top_features.csv`, `splits.csv`, `model_feature_weights_by_split.csv`. Detail per check: `docs/bias_checks.md`.
