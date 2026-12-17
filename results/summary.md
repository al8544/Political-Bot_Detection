# Bot detection across two human populations: summary

### Final-report analyses of model (e) (`src/17_final_report.py`, outputs in `results/report/`)
Model (e) = ia2513-lang's 12-feature group-weighted random forest, 20 splits, cutoff 0.5, nothing tuned on test data.

**1. Confusion matrix** (test accounts summed over the 20 splits; each account is in the test set in about 30% of splits, so these are account-tests, not distinct accounts)

| Test set | Bots flagged | Bots missed | Humans flagged | Humans not flagged | Recall | FPR | Precision |
|---|---|---|---|---|---|---|---|
| Overall | 5,807 | 153 | 45 | 15,175 | 97.4% | 0.30% | 99.2% |
| Bots + Italian humans | 5,807 | 153 | 33 | 8,707 | 97.4% | 0.38% | 99.4% |
| Bots + American humans | 5,807 | 153 | 12 | 6,468 | 97.4% | 0.19% | 99.8% |

**2. Error analysis** (by user_id; `account_error_rates.csv`, `most_often_wrong_*.csv`, `error_feature_comparison.csv`). Of 2,534 humans tested, 13 were wrongly flagged at least once (7 Italian of 1,455, 6 American of 1,079) and 8 in at least half their tests (5 Italian, 3 American). Of 989 bots tested, 31 were missed at least once and 29 in at least half their tests. Medians, wrongly classified (>= 50% of tests) vs never wrong:
- **Humans flagged** look like link broadcasters: mention rate 0.015 vs 0.655, reply rate 0.00 vs 0.20, retweet rate 0.00 vs 0.26, url rate 0.82 vs 0.23, burstiness 0.22 vs 0.38. They post links and do not talk to anyone.
- **Bots missed** look like conversational accounts: mention rate 0.26 vs 0.00, retweet rate 0.11 vs 0.00, reply rate 0.04 vs 0.00, url rate 0.13 vs 0.02, mean gap 3.3 h vs 1.5 h, hour entropy 3.6 vs 3.9. The model's signal is "interaction rate"; a bot that mentions, replies or retweets, or a human that only posts links, is on the wrong side. Several missed bots score near 0 (e.g. 0.003), so these are confident misses, not borderline ones.
- Caveat: the wrongly classified groups are small (8 humans), so their means are unstable; medians are shown for that reason. The same accounts recur across splits, so the 44 errors are not 44 independent failures.

**3. Permutation importance** (mean ROC-AUC drop, 3 shuffles per split, mean [2.5%, 97.5%] over 20 splits): mention_rate 0.0246 [0.0101, 0.0636]; reply_rate 0.0033; retweet_rate 0.0018; gap_std_hours 0.0016; tweets_per_day 0.0014; gap_mean_hours 0.0011; url_rate 0.0008; burstiness 0.0007; hour_entropy 0.0002; duplicate_text_rate 0.0001; max_6h_share -0.0001; has_geo_rate -0.0001. One feature carries almost all the single-feature signal; the others are largely redundant with each other (shuffling one barely matters). `has_geo_rate` and `max_6h_share` are at zero. Full table with ranges: `permutation_importance_model_e.csv`, chart `permutation_importance.png`.

**4. Matched-cutoff figures.** Confirmed: 3.6% is model (e) and 5.1% is model (b) (3.622 and 5.070). Each is the unweighted mean of Model A (e 4.555, b 7.127) and Model B (e 2.689, b 3.012). It is the false-positive rate on ALL accounts of the human source not seen in training, at the cutoff that gives 2% false positives on the model's own human test set, averaged over 20 splits (`matched_cutoff_check.csv`; D36 compares them only to the other tree model, with (f) at 3.4% lower still).

**5. Label shuffle** (training labels permuted, tested on the true test labels, 20 splits): ROC-AUC mean 0.481, sd 0.065, 2.5-97.5% range [0.400, 0.609], min 0.398, max 0.653, against 0.996 with real labels. This is consistent with chance (0.481 is 1.3 standard errors below 0.5, 20 splits). The spread is wide because bots in the data are near-copies of each other, so test accounts are not independent; it shows no leak from features, splits or weights into the score.

**6. Cost curve** (`cost_curve.csv`, `cost_curve.png`): per 10,000 accounts, mean over 20 splits, humans flagged / bots missed (`cost_curve.csv` also has ranges and per-group human counts):

| Threshold | 5% bots: flagged / missed | 15% bots | 30% bots |
|---|---|---|---|
| 0.20 | 158 / 9.4 | 141 / 28 | 116 / 56 |
| 0.30 | 99 / 10.7 | 89 / 32 | 73 / 64 |
| 0.40 | 59 / 11.7 | 53 / 35 | 43 / 70 |
| **0.50** | **28 / 12.8** | **25 / 38.5** | **21 / 77** |
| 0.60 | 14 / 13.9 | 13 / 42 | 11 / 84 |
| 0.70 | 5.0 / 16.0 | 4.5 / 48 | 3.7 / 96 |
| 0.80 | 0 / 19.5 | 0 / 58 | 0 / 117 |

Human false positives fall steeply with the threshold (0.05: 919 per 10,000 at 5% bots, 0.50: 28, 0.80: 0) while missed bots rise slowly (6.5 to 12.8 to 19.5 per 10,000 at 5% bots), so raising the cutoff is cheap in missed bots until about 0.7. The curve is measured on this one bot family and these two human populations; the rates are per-account rates and are scaled to the stated bot shares, not measured at those shares.


## Team comparison: every final model, a combined ensemble, and a recommendation

**Who built what.** (a) the 16-feature logistic regression: al8544 (Arianna Li). (b), (c) random forest and SVM, and (d) their ensemble with the logistic model: thaiminhnguyen06-eng (`src/15_randomforest_svm.py`). (e) the 12-feature, group-weighted random forest: ia2513-lang (`my_random_forest.py`). (f) a logistic regression on (e)'s 12 features and weights, and (g) a combined, calibrated ensemble of (a), (b), (c) and (e), were added for a fair comparison. The three original scripts were not changed; I reproduced their own outputs split by split (largest difference 0.00005, the rounding of the saved files) before using the reimplementations. All seven models use the same 20 account-level splits, nothing tuned on test data, and every number below is a mean over the 20 splits with the 2.5th-97.5th percentile range in brackets.

### Headline table (pooled: trained on bots + both human sources; cross-source: trained on bots + one human source, false positives measured on ALL accounts of the other source; threshold 0.5)

| Model | Author | Pooled F1 | ROC-AUC | FPR % overall | FPR % Italian | FPR % American | Recall at 2% FPR | Cross-source FPR %, Model A | Model B |
|---|---|---|---|---|---|---|---|---|---|
| (a) logistic, 16 features | al8544 | 0.968 [0.956, 0.978] | 0.996 | 1.68 [1.11, 2.17] | 1.36 | 2.11 | 0.981 | 5.4 [4.1, 7.1] | 2.4 [1.7, 3.6] |
| (b) random forest, 16 features | thaiminhnguyen06-eng | 0.984 [0.980, 0.989] | 0.995 | 0.27 [0.00, 0.46] | 0.34 | 0.17 | 0.982 | 0.8 [0.5, 1.2] | 0.6 [0.3, 1.1] |
| (c) SVM-RBF, 16 features | thaiminhnguyen06-eng | 0.975 [0.970, 0.982] | 0.995 | 0.56 [0.26, 0.86] | 0.66 | 0.43 | 0.978 | 1.6 [0.7, 2.7] | 1.3 [0.8, 2.2] |
| (d) ensemble as written (a+b+c, raw probabilities) | thaiminhnguyen06-eng | 0.979 [0.973, 0.987] | 0.996 | 0.56 [0.12, 0.86] | 0.59 | 0.52 | 0.982 | 1.8 [1.2, 2.7] | 0.9 [0.7, 1.1] |
| (e) random forest, 12 features, group weights | ia2513-lang | 0.983 [0.979, 0.990] | 0.996 | 0.30 [0.06, 0.53] | 0.38 | 0.19 | 0.982 | 0.7 [0.5, 1.1] | 0.5 [0.3, 0.8] |
| (f) logistic, 12 features, group weights | ia2513-lang design, al8544 estimator | 0.961 [0.952, 0.972] | 0.996 | 2.25 [1.45, 3.16] | 1.40 | 3.41 | 0.977 | 4.8 [4.0, 5.4] | 1.2 [0.9, 1.5] |
| (g) combined calibrated ensemble (a+b+c+e) | combined | 0.978 [0.971, 0.988] | 0.996 | 0.72 [0.33, 1.19] | 0.77 | 0.65 | 0.983 | 1.6 [1.0, 2.4] | 0.7 [0.5, 0.9] |

### Finding 1: all models rank accounts equally well; the big differences at 0.5 are about the threshold

ROC-AUC is 0.995-0.996 for every model, and the bot recall at a fixed 2% false-positive rate is 0.977-0.983 for all seven, i.e. effectively a tie. The forests, SVM and ensembles show 2-6 times fewer false positives than the logistic regression at the 0.5 cut-off (for example 0.27% vs 1.68% pooled), but that is mostly a property of their probability scales: the same models do not hold up better when each is set to the same false-positive rate on its own humans (next table). A forest's 0.5 and a logistic regression's 0.5 are different operating points.

### Finding 2: with thresholds matched, the 12-feature models transfer best

Threshold that gives 2% false positives on each model's own human test set, then applied to the humans it never saw:

| Model | Bots caught, Model A / B (%) | Unseen-human FPR %, Model A | Model B | Own-source human FPR % at 0.5, A / B |
|---|---|---|---|---|
| (a) logistic, 16 features | 98.2 / 98.0 | 6.4 [4.5, 8.3] | 3.6 [1.5, 6.2] | 1.6 / 1.7 |
| (b) random forest, 16 features | 98.3 / 98.2 | 7.1 [3.0, 13.6] | 3.0 [2.0, 4.5] | 0.6 / 0.3 |
| (c) SVM-RBF, 16 features | 97.6 / 97.8 | 6.8 [3.7, 10.3] | 3.7 [2.5, 5.7] | 0.6 / 0.6 |
| (d) ensemble as written (a+b+c, raw probabilities) | 98.3 / 98.3 | 6.5 [3.7, 9.2] | 3.1 [1.3, 5.4] | 0.7 / 0.6 |
| (e) random forest, 12 features, group weights | 98.5 / 98.2 | 4.6 [2.9, 6.0] | 2.7 [1.2, 3.5] | 0.8 / 0.4 |
| (f) logistic, 12 features, group weights | 98.0 / 97.5 | 5.8 [4.4, 8.1] | 1.0 [0.5, 1.9] | 1.7 / 3.0 |
| (g) combined calibrated ensemble (a+b+c+e) | 98.3 / 98.3 | 6.0 [3.9, 9.0] | 2.8 [1.2, 4.9] | 0.9 / 0.4 |

The two models using the 12 features (e, f) have the lowest unseen-human false-positive rates (3.6% and 3.4% averaged over A and B), against 4.8-5.3% for the four 16-feature models (and 4.4% for the combined ensemble). The forest on 16 features (b) is no better than the logistic regression (a) here (A: 7.1% vs 6.4%; B: 3.0% vs 3.6%), so the apparent advantage of the forest at 0.5 was mainly calibration. The 12 features also make the two human groups far harder to tell apart: E13 vs American humans, logistic regression, 5-fold CV x 20 fold assignments: **16 features** ROC-AUC 0.853 [0.851, 0.855] (top 5, positive = American: mean_tweet_len (-1.20); followers_per_friend (+1.03); active_hours (+0.67); url_rate (+0.65); statuses_per_follower (+0.58)); **12 features** ROC-AUC 0.713 [0.710, 0.715] (top 5: tweets_per_day (+0.78); mention_rate (-0.77); hour_entropy (+0.71); duplicate_text_rate (+0.64); reply_rate (+0.59)). Dropping population-sensitive features helps transfer for logistic regression and forest alike.

### Paired comparison with the 16-feature logistic regression (a), same splits

Difference (model minus (a)) with range, and in how many of the 20 splits the model is better:

| Model vs (a) | pooled F1 (higher = better) | pooled FPR % (lower = better) | cross-source FPR %, A | cross-source FPR %, B |
|---|---|---|---|---|
| (b) random forest, 16 features | +0.016 [+0.007, +0.026], better in 20/20 | -1.413 [-1.978, -0.851], better in 20/20 | -4.648 [-6.383, -3.191], better in 20/20 | -1.779 [-2.787, -1.027], better in 20/20 |
| (c) SVM-RBF, 16 features | +0.007 [-0.001, +0.017], better in 19/20 | -1.117 [-1.715, -0.457], better in 20/20 | -3.823 [-5.253, -2.493], better in 20/20 | -1.061 [-1.796, -0.170], better in 20/20 |
| (d) ensemble as written (a+b+c, raw probabilities) | +0.011 [+0.001, +0.024], better in 19/20 | -1.117 [-1.853, -0.526], better in 20/20 | -3.573 [-4.789, -2.727], better in 20/20 | -1.518 [-2.418, -0.893], better in 20/20 |
| (e) random forest, 12 features, group weights | +0.015 [+0.006, +0.027], better in 20/20 | -1.386 [-2.040, -0.650], better in 20/20 | -4.689 [-6.339, -3.283], better in 20/20 | -1.868 [-3.043, -1.023], better in 20/20 |
| (f) logistic, 12 features, group weights | -0.007 [-0.015, +0.001], better in 2/20 | +0.572 [+0.000, +1.120], better in 0/20 | -0.561 [-1.916, +0.283], better in 15/20 | -1.175 [-2.215, -0.409], better in 20/20 |
| (g) combined calibrated ensemble (a+b+c+e) | +0.010 [+0.002, +0.021], better in 20/20 | -0.966 [-1.652, -0.325], better in 20/20 | -3.841 [-4.974, -2.824], better in 20/20 | -1.683 [-2.764, -0.994], better in 20/20 |

Weighting both human groups equally (f vs (a) is not a pure test, it also drops four features) did not narrow the logistic false-positive gap between Italian and American humans: it widened to 2.0 points (Italian 1.4%, American 3.4%).

### Combined ensemble (g)

Soft vote of (a), (b), (c) and (e), each on its own features, equal weights fixed in advance, each member calibrated on training data only to one common prior (so the probabilities can be averaged). It is as good as the individual models on ranking (AUC 0.996, recall at 2% FPR 0.983, the highest by a hair), but it does not beat the best single model on any ranking criterion (cross-source FPR 1.14% vs 0.62% for (e); pooled F1 0.978 vs 0.983) and needs four models plus calibration. The ensemble as written by the teammate (d) averages uncalibrated probabilities; it scores lower pooled F1 (0.979) than its own forest alone (0.984).

### Ranking, and the recommendation

| Model | Rank at 0.5 | Cross-source FPR % (mean of A, B) | FPR gap Italian vs American (pts) | Pooled F1 | Rank at matched thresholds | Cross-source FPR % at own-2% threshold (mean of A, B) |
|---|---|---|---|---|---|---|
| (e) random forest, 12 features, group weights | 1 | 0.62 | 0.19 | 0.983 | 2 | 3.62 |
| (b) random forest, 16 features | 2 | 0.69 | 0.17 | 0.984 | 6 | 5.07 |
| (g) combined calibrated ensemble (a+b+c+e) | 3 | 1.14 | 0.12 | 0.978 | 3 | 4.39 |
| (d) ensemble as written (a+b+c, raw probabilities) | 4 | 1.36 | 0.07 | 0.979 | 4 | 4.83 |
| (c) SVM-RBF, 16 features | 5 | 1.46 | 0.23 | 0.975 | 7 | 5.26 |
| (f) logistic, 12 features, group weights | 6 | 3.03 | 2.02 | 0.961 | 1 | 3.38 |
| (a) logistic, 16 features | 7 | 3.90 | 0.75 | 0.968 | 5 | 4.98 |

Ranking at 0.5 follows your rule (cross-source false-positive rate first, then the false-positive gap between human groups, then pooled F1); the last two columns repeat it with the matched-threshold cross-source rate because of finding 1.

**Recommended final model: (e), ia2513-lang's 12-feature group-weighted random forest.** It ranks first by the stated rule (mean cross-source false positives 0.62%: 0.71% for A and 0.54% for B), though it is statistically tied at 0.5 with the 16-feature forest (b): the paired difference in cross-source rate is 0.04 points [-0.23, +0.23] for A and 0.09 [-0.21, +0.55] for B, pooled F1 differs by 0.001. The tie breaks in (e)'s favour at matched thresholds (3.6% vs 5.1% unseen false positives; for Model A the forest on 16 features is 2.6 points worse, range -0.7 to +8.4, worse in 16 of 20 splits, so suggestive and not conclusive) and on the human-vs-human check. It has the same discrimination as everything else with the lowest dependence on features that identify the human population.

**When simpler is better.** Since every model ranks accounts equally well, what is being chosen is mostly calibration, robustness to population shift, and explainability. If you need coefficients to explain decisions, or the Bluesky analysis, a plain logistic regression is a defensible choice: the 12-feature logistic regression (f) has the best matched-threshold transfer for Model B (1.0%) and the same bot recall, but its default 0.5 threshold flags 2.3% of humans pooled and 3.4% of American humans, so it would need a threshold chosen on training data (not tested here). The combined ensemble (g) is not worth the added complexity. The most useful lever in this data was pruning population-sensitive features, not the choice of algorithm.

### What the bias audit found in each script (details and fixes in `docs/bias_checks.md` section 10, `results/team_model_audit.csv`)

- **16-feature logistic (al8544):** keeps four population-sensitive features (tweet length, followers per friend, statuses per follower, active hours); class weighting leaves Italian humans 57% of the human weight. Medium/Low.
- **Random forest, SVM, ensemble (thaiminhnguyen06-eng):** same 16 features; the SVM's probabilities are calibrated to the training prior, so its 0.5 is a stricter operating point; the ensemble averages probabilities on different scales (Medium-High). Splits, scaling, tuning and NaN handling are clean.
- **12-feature forest (ia2513-lang):** the choice of which features to drop was informed by analyses on all accounts including test accounts (Low-Medium); keeps `has_geo_rate` (we measured it as unused, about zero importance); impurity importance computed on all accounts; no NaN check after a merge; pooled-only (no cross-source test). Splits, group weights and fixed hyperparameters are sound.
- **Reliance on the suspected-bias features:** shuffling any of the five suspected features changes AUC by at most 0.001 in every model, so none of them drives the bot score; every model is driven by `mention_rate`, `reply_rate` and `retweet_rate`. That also means all models share the biggest limit: this bot family barely interacts with anyone, so high scores say little about other bots.

---


## Final model

**What it is.** One logistic regression (standardized features, `class_weight="balanced"`, nothing tuned) on feature set (c): 16 behavioural features, with no hashtag rate, no clock-based hour features, no dates, account age or location. Trained on bots plus **both** human sources (Italian E13 and American `genuine_accounts`), 70/30 by account, repeated over **20 random splits**. The three time-of-day-shape features (`hour_entropy`, `max_6h_share`, `active_hours`) were recomputed on a fixed random sample of 100 tweets per account, so they no longer depend on how many tweets an account has. 132 accounts have fewer than 100 tweets and use all of them (111 Italian, 21 American, no bots); the other 3,394 were sampled down to 100.

Numbers are the mean over the 20 splits with the 2.5th-97.5th percentile range across splits in brackets (split-to-split variation on the same accounts, not a confidence interval). "Overall" tests on the held-out bots plus both human test sets; "Italian" and "American" test on the same held-out bots plus only that human group. Recall is the same in all three (same bots).

| Test set | Precision | Recall | F1 | ROC-AUC | False-positive rate |
|---|---|---|---|---|---|
| Overall | 0.958 [0.946, 0.972] | 0.978 [0.958, 0.992] | 0.968 [0.956, 0.978] | 0.996 [0.993, 0.999] | **1.7%** [1.1, 2.2] |
| Italian humans only | 0.980 [0.973, 0.997] | 0.978 [0.958, 0.992] | 0.979 [0.967, 0.989] | 0.996 [0.993, 0.999] | **1.4%** [0.2, 1.8] |
| American humans only | 0.977 [0.962, 0.990] | 0.978 [0.958, 0.992] | 0.978 [0.967, 0.988] | 0.995 [0.990, 0.999] | **2.1%** [0.9, 3.6] |

- **Both human groups are treated about equally.** The false-positive rate is 1.4% for Italian and 2.1% for American humans; the American rate is higher in 17 of the 20 splits (paired difference Italian minus American: -0.75 points [-2.8, +0.8]). Overall precision is lower than the per-group precision only because the pooled test set has more humans per bot.
- **Sampling 100 tweets made no practical difference.** The same model with time features from all of an account's tweets gives overall false positives of 1.70% vs 1.68%; every other metric agrees to the third decimal (`results/final_model_results.csv`).
- **Caution.** This is not a cross-source test: both human sources are in the training data, so these numbers describe populations like these two. Round 2 (below) showed that a model trained on only one human group can flag anywhere from about 1% to 27% of the other group, depending on the model and features. The bots are one family (`social_spambots_1`) that barely replies, mentions or retweets, so high scores do not say how a detector handles other kinds of bots.

### Final coefficients

Fit on all 3,526 accounts. Features are standardized (and log-transformed for heavy-tailed ones), so a coefficient is the change in log-odds of "bot" per one standard deviation; **positive = more bot-like**. Odds ratio = exp(coefficient). Full table with the mean and range over the 20 splits: `results/final_model_coefficients.csv`. The top 11 keep the same sign in all 20 splits; the bottom five do not (they are effectively unused).

| # | Feature | Coef. | Odds ratio | Plain-language reading |
|---|---|---|---|---|
| 1 | reply_rate | -3.42 | 0.03 | Accounts that reply to other people are very unlikely to be bots; this is the strongest signal. |
| 2 | mention_rate | -1.52 | 0.22 | Tagging other users in tweets points to a human. |
| 3 | retweet_rate | -1.49 | 0.22 | Retweeting other people points to a human (these bots almost never retweet). |
| 4 | gap_mean_hours | -0.98 | 0.38 | Longer average time between tweets points to a human; bots post with short gaps. |
| 5 | tweets_per_day | -0.88 | 0.42 | Negative only after accounting for the gap features it is correlated with; do not read it alone (bots do post more per day on average). |
| 6 | burstiness | +0.79 | 2.20 | Clumpy, irregular posting (bursts then silence) points to a bot. |
| 7 | gap_std_hours | -0.78 | 0.46 | Large variation in gaps (long overnight/offline breaks) points to a human; read together with ranks 4-6 as "timing". |
| 8 | url_rate | -0.72 | 0.49 | Posting links points to a human; the bots almost never do. |
| 9 | mean_tweet_len | +0.59 | 1.81 | Longer tweets point to a bot, but American humans tweet much shorter than Italians, so this partly reflects the human populations. |
| 10 | followers_per_friend | +0.37 | 1.45 | Weakly, more followers per account followed points to a bot; Italian humans have the lowest ratio, so this partly encodes the Italian population. |

Ranks 4-7 (gaps, tweets per day, burstiness) are correlated, so their individual signs should not be interpreted separately; together they say bots post in rapid, bursty runs. The three time-of-day-shape features carry almost no weight (`hour_entropy` +0.12, `active_hours` -0.03, `max_6h_share` +0.01, with inconsistent signs across splits), so the final model does not lean on when in the day an account posts.

### Using only the 14 features shared with Bluesky

Same 20 splits and settings, but without `mean_tweet_len` and `has_geo_rate` (the two features that cannot be used on Bluesky). Mean over splits; difference is paired by split with the 2.5th-97.5th percentile range (`results/final_model_14_vs_16.csv`).

| Metric | 16 features | 14 features | 14 minus 16 (paired) |
|---|---|---|---|
| Overall F1 | 0.968 | 0.962 | -0.006 [-0.018, +0.005], lower in 18 of 20 splits |
| Overall ROC-AUC | 0.996 | 0.996 | +0.0006 [-0.0004, +0.0023] (no real change) |
| Overall false-positive rate | 1.68% | 2.22% | +0.54 points [0.00, +1.40], higher in 18, never lower |
| Italian humans: false-positive rate | 1.36% | 1.34% | -0.02 points [-0.46, +0.69] (no change) |
| American humans: false-positive rate | 2.11% | 3.41% | **+1.30 points** [+0.46, +2.50], higher in 20 of 20 |
| Italian humans: F1 | 0.979 | 0.979 | +0.000 |
| American humans: F1 | 0.978 | 0.971 | -0.007 [-0.014, +0.001] |

Recall (bots caught) is unchanged at 0.978. Dropping the two features costs little overall, but all of the cost falls on American humans (false positives 2.1% to 3.4%), which fits the earlier observation that tweet length partly separates the shorter-tweeting American humans from the bots. The Italian-American gap in false-positive rates therefore widens (1.3% vs 3.4%). The 14-feature model's strongest coefficients are `reply_rate` (-3.9), `retweet_rate` (-1.7), `mention_rate` (-1.2) and `gap_mean_hours` (-1.0); full list in `results/final_model14_coefficients.csv`.

### Bluesky sanity check (not an evaluation)

The 14-feature model, fit on all Twitter accounts, was applied to the 10 Bluesky pilot accounts (features defined in `bluesky/feature_mapping.md`; account-level numbers are kept locally, only aggregates are reported). Two accounts could not be scored: one has fewer than 20 items, one is repost-only so its text features are undefined.

| Group | Accounts | Scored | Mean bot probability | Median | Range | Share with p >= 0.5 |
|---|---|---|---|---|---|---|
| Self-labelled `bot` | 4 | 3 | 0.66 | 0.98 | 0.00-1.00 | 2 of 3 |
| Other (no self-applied label) | 6 | 5 | 0.41 | 0.06 | 0.00-1.00 | 2 of 5 |

The self-labelled bots score higher on average (median 0.98 vs 0.06), but with three and five accounts this says almost nothing. The "other" group is not a human baseline: an account without the label is not necessarily human, and that group includes accounts that are automated or run by organisations without declaring it, which may explain why two of five get p >= 0.5. Also, the Twitter-trained model is being applied to features defined differently (for example a Twitter-style `mention_rate` rebuilt from replies and reposts), a different platform and era, and benign declared automation rather than spam bots. For 5 of the 8 scored accounts `followers_per_friend` lies outside the range seen in the Twitter training data (declared bots often follow almost no one). Treat this only as a check that the pipeline runs end to end.

## Profile-only model (users.csv fields only)

**What it is.** The same kind of logistic regression (balanced classes, nothing tuned, threshold 0.5), but using only ten fields from each account's profile: followers per friend, statuses per follower, favourites per status, listed per follower, has a description, description length, has a profile URL, default profile image, digits in the screen name, and similarity between display name and screen name. No tweets, dates, account age, raw counts or location fields. Over the same 20 random splits. Two populations: **all 5,946 accounts** (including the 2,391 American humans with no exported tweets) and the **3,526 accounts of the tweet model**, with the tweet model's own splits, so the two models can be compared split by split.

**Source-artifact check first.** None of the ten underlying fields is stored differently by source (counts are integers with no gaps; missing description or URL is null everywhere; `default_profile_image` is null/1 everywhere). Two cautions: the profile `url` is a `t.co` link for 100% of the 2017 datasets but only 34% of E13's, so only whether a URL exists is used; and `default_profile_image` has only 18 positives in total, so it carries almost no information.

### Comparison with the 16-feature tweet model (pooled model, both human sources in training)

Mean over 20 splits, 2.5th-97.5th percentile range in brackets. "Matched" = the same accounts and splits as the tweet model, so the paired difference is split by split.

| Metric | Tweet model (16 features) | Profile-only, matched | Profile-only, all 5,946 | Paired difference (matched minus tweet) |
|---|---|---|---|---|
| Overall F1 | 0.968 | 0.807 [0.791, 0.835] | 0.735 [0.716, 0.754] | -0.161 [-0.185, -0.133], lower in 20/20 |
| Overall ROC-AUC | 0.996 | 0.946 [0.937, 0.961] | 0.956 [0.949, 0.967] | -0.049 [-0.060, -0.035] |
| Recall (bots caught) | 0.978 | 0.957 | 0.961 | -0.021 [-0.039, -0.003] |
| Overall precision | 0.958 | 0.697 | 0.595 | -0.261 |
| **False-positive rate, overall** | 1.7% | 16.3% [13.8, 18.7] | 13.1% [11.6, 14.6] | +14.7 points [+12.1, +17.2] |
| **False-positive rate, Italian humans** | 1.4% | 23.2% [19.1, 27.0] | 28.6% [25.8, 30.8] | +21.9 points [+17.2, +25.5] |
| **False-positive rate, American humans** | 2.1% | 7.0% [5.3, 9.3] | 6.5% [5.1, 8.4] | +4.9 points [+2.8, +7.4] |
| Italian F1 / American F1 | 0.979 / 0.978 | 0.833 / 0.941 | 0.804 / 0.878 | |

Precision is lower on the full population partly because humans are 83% of its accounts, so each false positive costs more. Among American test humans, the false-positive rate is 6.4% [4.8, 8.0] for those with no exported tweets and 6.8% [4.6, 9.6] for those with tweets, so leaving out the no-tweet accounts did not hide a different error rate.

**In short:** profile fields alone separate bots from humans fairly well (ROC-AUC 0.95) but at the default threshold they flag about one human in seven, and most of that falls on Italian humans (23-29% flagged). The tweet model is clearly better on every metric in all 20 splits.

### Cross-source test, profile-only

False-positive rate on ALL accounts of the human source the model never saw (%), mean [2.5%, 97.5%] over 20 splits. Population: all accounts. In brackets after the arrow: the tweet model's feature set (c) from round 2, with the paired difference on the matched population.

| | Model A logistic (Italian-trained, tested on American) | Model A tree | Model B logistic (American-trained, tested on Italian) | Model B tree |
|---|---|---|---|---|
| Profile-only, unseen humans | 11.5 [9.3, 14.6] | 1.5 [0.8, 5.5] | **41.5** [38.7, 43.7] | 10.3 [8.5, 13.2] |
| Same models, own-source humans | 15.4 | 4.9 | 7.8 | 1.6 |
| Tweet set (c), unseen humans | 5.3 | 1.3 | 2.5 | 1.7 |
| Profile minus tweet, matched | +6.6 [+3.7, +9.8], 20/20 | -0.03 [-1.3, +1.3], no difference | +39.4 [+36.6, +43.3], 20/20 | +9.8 [+5.9, +20.3], 20/20 |

Bots caught stay at 94.7-96.2%. A model trained on American profiles flags **41.5%** of Italian humans, so profile fields carry a much stronger human-source shortcut than tweet behaviour does.

### Checks

- **One flagged single feature.** `favourites_per_status` alone separates bots from all humans with 95.5% accuracy (97.4% against American humans, 90.9% against Italian); no other profile field exceeds 89% (the next best is `statuses_per_follower` at 88.5%). 91.5% of bots never favourited a tweet, against 10% of Italian and 1% of American humans.
- **The same feature separates the two human groups.** E13 vs American humans can be told apart from profile fields with ROC-AUC **0.869** [0.868, 0.870] (the same as the tweet features without time-of-day), led by `favourites_per_status` (median 0.03 for Italian vs 0.25 for American humans), followers per friend and statuses per follower.

### Final profile-only coefficients

Fit on all 5,946 accounts; standardized (log-transformed for heavy-tailed fields); positive = more bot-like. Nine of ten keep the same sign in all 20 split fits. Full table: `results/profile_model_coefficients.csv`.

| # | Feature | Coef. | Plain-language reading |
|---|---|---|---|
| 1 | favourites_per_status | -5.31 | Accounts that favourite tweets are much more likely human; bots almost never do. But Italian humans favourite far less than American ones, which is why they get flagged. |
| 2 | has_url | -1.43 | A link in the profile points to a human (2% of bots have one, against 31-36% of humans). |
| 3 | name_similarity | +1.24 | A display name that matches the screen name points to a bot (59% of bots, 20% of Italian and 10% of American humans match almost exactly). |
| 4 | statuses_per_follower | -0.55 | More tweets per follower points to a human (medians: bots 1.9, Italian 8.8, American 16.5). |
| 5 | followers_per_friend | +0.49 | Weak: many followers relative to accounts followed leans bot; Italian humans have the lowest ratio (0.46). |
| 6 | listed_per_follower | -0.34 | Being on other people's lists points to a human (58% of bots are on none vs 27% of American humans). |
| 7 | description_length | -0.21 | Weak: a longer bio leans human. |
| 8 | digits_in_screen_name | -0.20 | Weak and counter-intuitive: more digits in the name leans slightly human (21-22% of humans vs 9% of bots have any). |
| 9 | has_description | +0.20 | Weak and offsetting description_length (they are correlated); read the two together as "bio present and long = human". |
| 10 | default_profile_image | -0.00 | Unused: only 18 accounts in total have it. |

### Caveats

- The count-based fields (favourites, statuses, followers) were read at different crawl dates (E13 in 2013, bots 2014, genuine 2015), so part of the Italian-American gap in `favourites_per_status` and `statuses_per_follower` may be crawl timing and not people; we cannot separate the two.
- `name_similarity` is probably a feature of how this bot family was created (display name set equal to screen name), not a general bot signal, and `has_url` is about the same family.
- One bot family, two human populations, fields as of 2013-2015; no tuning of any kind. These results say profile fields alone are a weaker and more source-dependent basis for detection than behaviour in this data.

---

## Earlier results (round 2): what happens when the model sees only one human source

**Question.** If a bot detector learns "human" from one human population, does it still treat a *different* human population fairly? Both models are trained on the same bots (`social_spambots_1`, Italian) but different humans: **Model A** on Italian humans (E13), **Model B** on American humans (`genuine_accounts`). Each is then tested on the human group it never saw. Nothing was tuned to improve cross-source numbers (the only tuning is the tree's depth, by cross-validation on the training data).

**What changed since round 1.** (1) The UTC hour-of-day features, which encode a person's time zone, were replaced by three features that describe the *shape* of the daily routine and not the clock: entropy of the hour distribution, largest share of tweets in any circular 6-hour window, and number of distinct active hours. (2) Everything was repeated over **20 random splits** instead of one. Every number below is a mean over the 20 splits, with the **2.5th-97.5th percentile range** across splits in brackets. That range shows how much results move when the train/test split changes; it is not a full confidence interval, because the splits reuse the same 3,526 accounts.

**Data.** 3,526 accounts with at least 20 tweets (latest 200 used): 991 bots, 1,456 Italian humans, 1,079 American humans. 70/30 split by account within each group.

The four feature sets: **(a)** the round-1 features, including UTC hour blocks; **(b)** UTC blocks swapped for the three shape features; **(c)** = (b) without `hashtag_rate`; **(d)** = (c) without mention, reply and retweet rate.

### Headline: false-positive rate on humans the model never saw (%)

| Feature set | A logistic (Italian-trained, tested on American) | A tree | B logistic (American-trained, tested on Italian) | B tree |
|---|---|---|---|---|
| (a) current | 11.9 [7.7, 18.4] | 3.3 [0.3, 17.9] | 6.6 [4.6, 8.8] | 3.1 [0.6, 16.0] |
| (b) shape time features | 6.2 [4.3, 8.1] | 3.0 [0.3, 15.8] | 1.4 [0.9, 2.5] | 1.7 [0.5, 3.2] |
| (c) (b) − hashtag_rate | 5.3 [4.1, 7.1] | 1.3 [0.3, 2.0] | 2.5 [1.8, 3.7] | 1.7 [0.5, 2.6] |
| (d) (c) − mention/reply/retweet | 14.9 [9.9, 20.1] | 1.2 [0.5, 2.8] | 27.3 [24.2, 30.9] | 7.2 [5.0, 9.8] |

For reference, the same models' false-positive rate on their *own* humans is 0.5-1.8% in sets (a)-(c) and 0.8-6.2% in (d). Bots caught (the same bot test set for both models) stays at 97-98% in (a)-(c) and 95.5-96.8% in (d).

### What changed, with paired splits (percentage points, same split before and after)

| Change | A logistic | A tree | B logistic | B tree |
|---|---|---|---|---|
| (a) → (b) swap UTC blocks for shape features | **-5.7** [-11.6, -2.4], better in 20/20 | -0.2 [-11.5, +9.4], 4 better / 3 worse | **-5.2** [-6.7, -3.5], 20/20 | -1.4 [-14.5, +1.8], 8 / 9 |
| (b) → (c) drop hashtag_rate | -0.9 [-1.5, -0.1], 20/20 | -1.8 [-14.4, +1.0], 8 / 8 | **+1.1** [+0.6, +1.7], *worse* 20/20 | 0.0 [-1.2, +1.2], 3 / 6 |
| (c) → (d) drop mention/reply/retweet | **+9.6** [+5.3, +14.3], worse 20/20 | 0.0 [-1.6, +1.8] | **+24.7** [+21.8, +27.5], worse 20/20 | **+5.5** [+3.0, +8.7], worse 20/20 |

### What this means

1. **The time-zone shortcut was real, for logistic regression.** Swapping the UTC hour blocks for time-zone-independent features cut false positives on unseen humans by about 5-6 points for both logistic models, and it did so in every one of the 20 splits. The American-trained logistic model went from 6.6% to 1.4% false positives on Italian humans. The human-vs-human check agrees: E13 and American humans separated with ROC-AUC 0.962 using the UTC blocks and 0.869 without them.
2. **Hashtag rate: mixed.** Removing it helped Model A slightly (-0.9 points) and hurt Model B slightly (+1.1). It is not a strong shortcut once the time-zone features are gone. Round 1 suggested it mattered for Model A; the data support only a small effect.
3. **Decision trees are unstable and the round-1 tree numbers were an extreme draw.** Tree false-positive rates range from under 1% to 18% depending on the split (for example 0.3-17.9% for Model A in set (a)), because a tiny tree (depth 2-3) may split on mention rate in one split and on reply rate or a time feature in another. The single seed used in round 1 gave 13.1% for Model B's tree, in the top tail of what we now see (mean 3.1%). **The round-1 conclusion that "the trees say the opposite of logistic regression about which training population is better" was an artifact of one split and is withdrawn.** Tree changes between feature sets are mostly inside the noise.
4. **Italian-trained looks worse than American-trained for logistic regression, in every feature set up to (c).** Model A (tested on American humans) has 5.3-11.9% false positives; Model B (tested on Italian humans) has 1.4-6.6%. With trees there is no reliable difference. We have not tested why; one possibility is that the American group is more varied than the Italian group, but that is a guess.
5. **When the strong signals are removed, bots are still separable, but humans start getting flagged much more.** With mention, reply and retweet rate gone (set (d)), models still catch 95.5-96.8% of bots and keep F1 of 0.94-0.98 on their own test sets. What separates bots then is a mix of timing features (mean gap between tweets, burstiness, hour entropy, active hours, tweets per day) and URL rate. The logistic models use all of these; the tree relies on URL rate alone in every split (bots almost never post links, and URL rate by itself gives a 94%-accurate rule). But false positives on the unseen human source jump (logistic: 14.9% and 27.3%; Model B's tree 7.2%) and on the model's own humans too (logistic 6.2% and 4.6%). So the timing and style features that remain are weaker and differ more between the two human populations; a detector built only on them would flag many ordinary users.
6. **Bots are easy here.** Mention, reply and retweet rate alone each separate bots from humans with 97-99% accuracy; high own-test scores say little about harder bots. Only one bot family is tested. The new shape-time features are not shortcuts on their own (best single-feature accuracy 78%, below the 95% flag line); the features that still exceed 95% alone are mention rate, reply rate, retweet rate, and (as before) UTC overnight share against American humans and hashtag rate against Italian humans.

### Caveats

- An ablation shows that removing a feature changes results; it does not by itself prove *why*. Other features can stand in for a removed one, and the new features are noisier. The time-zone conclusion is strongest because removal helped consistently and the human-vs-human check points the same way.
- The shape features depend on how many tweets an account has in its window (fewer tweets means fewer active hours and lower entropy), and `active_hours` is a top human-vs-human feature (+0.80 towards American humans), so part of what it picks up may be posting volume.
- Even with time zone removed, the two human groups differ clearly (AUC 0.869 in set (b), 0.857 in set (c)), mostly through follower/friend ratio, tweet length, `active_hours` and URL rate. A model trained on one group still learns a definition of "human" partly specific to it.
- "American" and "Italian" come from dataset names, not verified locations; the genuine tweet export was cut off by a timeout (1,083 of 3,474 users have tweets, 1,079 with at least 20).
- Ranges are across random splits of the same accounts; the test sets are small (298 bots, 437 Italian and 324 American test humans), and we have not measured uncertainty from the accounts themselves.

Files: `cross_source_results.csv` (all metrics, mean and range), `cross_source_by_split.csv`, `fpr_change_between_sets.csv`, `human_vs_human.csv`, `single_feature_baseline.csv`, `top_features.csv`, `splits.csv`, `model_feature_weights_by_split.csv`. Detail per check: `docs/bias_checks.md`.
