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

## D10. Derive retweet/URL/hashtag/mention features from tweet text, not precomputed columns
The source-artifact check (`results/source_artifact_*.csv`) found `retweeted_status_id` is 100% null in E13 (retweets only visible as "RT @" in the text) and `num_urls` disagrees with the text by source (84% agreement in genuine, 94% E13, 99% bots). Replies use `in_reply_to_status_id > 0`, which is coded identically in all three.
**Why:** a feature stored differently by source would let a model learn the source's storage format instead of behaviour. Full list of excluded fields and reasons: `results/excluded_fields.csv`, `config.EXCLUDED_FIELDS`.

## D11. Hour-of-day blocks use UTC (round 1; the blocks are now feature set a only, see D18)
Four 6-hour UTC blocks for every source. "Local" time would need `time_zone`/`utc_offset`/location, which we excluded. The dataset's `timestamp` column appears to be Italian local time even for the American accounts (UTC+1/+2 in the sample rows we inspected), so it is not local either.
**Why:** one uniform clock. Consequence: the blocks encode time zone, and show up as the top human-vs-human feature (D16).

## D12. Feature definitions
Window = account's most recent 200 tweets; accounts with >= 20 tweets only. 18 features: tweets per day (span floored at 1 hour), mean/std of gaps in hours, burstiness (sigma-mu)/(sigma+mu), four UTC hour-block shares, retweet / reply / mention / URL / hashtag rates (share of tweets), duplicate-text rate (share of non-null tweets repeating another tweet's exact text in the window), mean tweet length (HTML-unescaped), has_geo rate, followers/friends and statuses/followers ratios (+1 smoothing: (followers+1)/(friends+1), statuses/(followers+1)). Tweets with null text (0.5% of genuine) count for rates of non-text features and are skipped for text features. Heavy-tailed features get log1p before standardizing in the logistic model (trees are unaffected).
**Why:** requested list; smoothing avoids division by zero (30-39% of bots have 0 followers/friends).

## D13. Splits (round 1 used seed 42; round 2 uses 20 seeds, see D20)
Random 70/30 by account within each population, seed 42 (`config.RANDOM_SEED`), not stratified by country. Both models share the bot split.
**Why:** as specified; accounts never appear in two sets.

## D14. Model settings; no tuning
Logistic regression: standardized features, `class_weight="balanced"`, default C. Tree: `class_weight="balanced"`, `max_depth` from {2,3,4,5,6,8,10} chosen by 5-fold CV ROC-AUC on the training set only. Decision threshold 0.5 everywhere. Nothing was changed after seeing the cross-source results.
**Why:** the test is about transfer, so we avoid giving any model an advantage.

## D15. "Unseen" evaluation uses all accounts of the other human source
Model A is scored on all 1,079 American humans, Model B on all 1,456 Italian humans (train and test splits alike), since the model never saw any of them.
**Why:** larger sample for the false-positive rate.

## D16. Bias-check conventions
Human-vs-human: logistic regression, 5-fold stratified CV, ROC-AUC; top features by absolute standardized coefficient; a supplementary run without the UTC hour blocks. Single-feature baseline: best one-threshold accuracy in either direction fit on all accounts (optimistic), flagged above 95%. Top-10 lists count only features with non-zero importance (the tuned trees are depth 2-3).
**Why:** simplest diagnostics that answer each question; zero-importance features are not "top".

## D17. What is committed from the bias test
`data/processed/features.csv` (account-level, 0.8 MB) and everything in `results/`. No `data/raw/` files.

## D18. Replace UTC hour blocks with time-zone-independent shape features (round 2)
`hour_entropy` (Shannon entropy in bits of the 24-bin UTC hour histogram), `max_6h_share` (largest share of the account's tweets in any of the 24 circular 6-hour windows) and `active_hours` (number of distinct hours of day with at least one tweet). All three are unchanged if the histogram is circularly shifted, i.e. by a different time zone. Gap and burstiness features are untouched. `features.csv` keeps the UTC blocks too (round-1 columns are unchanged) so set (a) stays reproducible; sets are defined in `config.py` / `common.feature_sets`.
**Why:** round 1 showed the UTC blocks were the top human-vs-human feature (AUC 0.962) and a source-specific shortcut. **Limitation:** all three depend on window size (20-200 tweets): fewer tweets, fewer active hours and lower entropy.

## D19. Four feature sets for the shortcut ablation
(a) round-1 features; (b) UTC blocks swapped for the shape features; (c) b without `hashtag_rate`; (d) c without `mention_rate`, `reply_rate`, `retweet_rate`. Each is evaluated with identical models and settings (D14).
**Why:** isolate one suspected shortcut at a time. An ablation shows what changes when a feature is removed, not why; other features can substitute for it.

## D20. Repeat everything over 20 splits; report mean and 2.5-97.5 percentile range
Seeds 0-19 (`config.SPLIT_SEEDS`); each seed gives a new 70/30 split per population and also seeds the tree's CV folds and tie-breaking. Paired differences between feature sets use the same split. Human-vs-human uses 20 different CV fold assignments. The range is the 2.5th-97.5th percentile across the 20 runs (with 20 values this is close to min-max).
**Why:** one split gave misleading tree results in round 1 (Model B's tree false-positive rate: 13.1% on seed 42 vs mean 3.1%, range 0.6-16.0%). **Limitation:** the splits reuse the same accounts, so the range reflects split noise only, not sampling uncertainty of the populations.

## D21. Round-1 conclusion withdrawn
Round 1 said logistic regression and trees disagree about which training population is fairer. With 20 splits trees A vs B are indistinguishable (3.3% vs 3.1%, both with ranges up to 16-18%), while logistic Model A (Italian-trained) is consistently worse on unseen humans than Model B in sets (a)-(c). The earlier statement came from a single split.

## D22. Top-feature reporting across splits
For each feature set and classifier, count the splits (of 20) in which a feature is in the model's top 10, for A, for B and for both in the same split; mean weight is averaged over all splits with absent features counted as 0. Zero-importance tree features are never "top".
**Why:** a single split's top 10 is unstable for tiny trees.

## D23. What is committed (round 2)
`data/processed/features.csv` (21 feature columns, ~0.9 MB) and everything in `results/` (largest: `splits.csv`, `cross_source_by_split.csv` and `model_feature_weights_by_split.csv`, each a few MB at most). Nothing under `data/raw/`.

## D24. Time-of-day shape features from a fixed 100-tweet sample (final model)
`hour_entropy`, `max_6h_share` and `active_hours` are recomputed on a uniform random sample of up to 100 tweets per account from its latest-200 window (seed 42; accounts with fewer than 100 tweets use all). Gap, burstiness and all other features still use the full window. 132 of 3,526 accounts have fewer than 100 tweets (111 Italian, 21 American, 0 bots); all 991 bots have at least 110.
**Why:** these three features depend on the number of tweets used (D18). **Residual limitation:** the 132 smaller accounts are all human and still have fewer active hours / lower entropy than they would with 100 tweets. Result: sampling changed no metric materially (overall false-positive rate 1.68% vs 1.70%), and the three features have near-zero weight in the final model.
`common.shape_time_features` holds the shared code; `10_time_features_sample.py` asserts that on the full window it reproduces `features.csv`.

## D25. Final model design
Logistic regression, `class_weight="balanced"`, default regularization, feature set (c) (D19), threshold 0.5, trained on bot_train + E13 train + American train from the same 20 splits as D20. No tuning of any kind. Reported on three test sets (overall, bots + Italian, bots + American) with mean and 2.5-97.5 range over the splits; the final-model false-positive rate is for humans from the two training populations, so it is not a cross-source test.
**Why:** as specified; a single, simple, interpretable model.

## D26. Final coefficients
Fit once on all 3,526 accounts for the reported coefficients, sorted by absolute value; also report the mean and range over the 20 split fits and in how many splits the sign is the same. Coefficients are per 1 SD of the standardized (log1p for heavy-tailed) feature. Correlated timing features (gaps, tweets per day, burstiness) are read as a group.
**Why:** a single fit for interpretation; split fits for stability.

## D27. What is committed (final model)
`data/processed/time_features_sample100.csv` (account-level, 0.2 MB) and the new files in `results/`.

## D28. Bluesky pilot (exploratory, separate from the main pipeline)
**Why Bluesky.** It has a free public API that needs no authentication (`public.api.bsky.app`) and is a current platform, unlike the 2012-2015 Twitter data, so it is a practical way to look at how the features would carry over. Scope is a pilot only: 10 hand-picked handles in `bluesky/`, no collection at scale, nothing scored; raw responses are cached in `bluesky/raw/` (git-ignored) and must be re-fetched with `bluesky/fetch.py`.
**Decision 1: Twitter-style `mention_rate`.** A Bluesky item counts as mentioning if it has an explicit mention facet, is a reply, or is a repost; `mention_rate_explicit` (facets only) is computed alongside for comparison. *Why:* in the Twitter data 83-87% of mentioning tweets were replies or "RT @" text, which Bluesky does not put in the text; facets alone would make ordinary accounts look mention-poor, and the Twitter-trained model weights mention rate heavily (coefficient -1.5). *Cost:* the feature becomes partly redundant with reply and retweet rate.
**Decision 2: drop `mean_tweet_len` and `has_geo_rate` for Bluesky.** Length is not comparable (300-grapheme limit vs 140 characters; it already partly encoded the human population on Twitter) and Bluesky posts carry no geotag (weight ~0.09 in the final model). The Bluesky set has 14 features; the 16-feature final model would need retraining on those 14 before any scoring.
**Decision 3: server timestamps for all time features.** `post.indexedAt` (posts and replies) and `reason.indexedAt` (reposts); never `record.createdAt`. *Why:* `createdAt` is set by the client and can be backdated: one cross-posting bot has posts 33 days earlier than `indexedAt`, a mirror bot 45 minutes.
**Label limitation.** Bluesky's `bot` label (`labels[].val == "bot"`) is self-applied (`src` equals the account's own DID): 137 of 137 in a search sample of ~2,000 accounts, none third-party. It therefore covers only *declared*, mostly benign automation (news/RSS bots, cross-posters, mirrors). An unlabeled account is not necessarily human: one self-described RSS bot has no label and one news organisation is likely partly automated. Malicious bots will not label themselves. Any evaluation on Bluesky needs other labelling; "labelled bot vs everything else" is not a human/bot ground truth.

## D29. Account-level Bluesky outputs stay out of the public repo
`bluesky/pilot_features.csv` (per-account features) and `bluesky/pilot_scores.csv` (per-account scores) are git-ignored (`bluesky/pilot_*.csv`) and kept locally only; results are reported in aggregate (`results/bluesky_pilot_scores_summary.csv`). *Why:* they describe behaviour of named third-party accounts and our ethics policy is not to publish per-account outputs about them, even for public data. **Limits:** `pilot_features.csv` was already pushed in commit `de48fc5`, so it remains in git history until that history is rewritten (not done: needs a force-push). The handle list and per-handle descriptions were committed earlier; from the commit that anonymized them onward the handle list is a git-ignored local file (`bluesky/handles_pilot.txt`, format in `handles_pilot.example.txt`) and `bluesky/feature_mapping.md` uses generic labels (Bot A-D, Account E-J).
**History note:** history before that commit still contains named-account details (the handle list, per-handle descriptions and `pilot_features.csv`). We chose **not** to rewrite history or force-push, because that would disrupt teammates' existing clones, and what is exposed is behaviour rates of public accounts (public figures, organisations and declared bots), without labels beyond the self-applied `bot` label already public on those profiles. The policy applies going forward.

## D30. 14-feature model and the Bluesky sanity check
The Twitter model is retrained on the 14 features shared with Bluesky (feature set (c) without `mean_tweet_len` and `has_geo_rate`, the two dropped in D28), with the same 20 splits, 100-tweet time features and settings as the final model (D25); the 16-feature results are untouched. The 14-feature model fit on all 3,526 accounts then scores the Bluesky pilot accounts that have at least 20 items and all features defined. This is a **sanity check, not an evaluation**: ten hand-picked accounts, no valid ground truth (the `bot` label is self-applied and incomplete, see D28), features defined differently from Twitter, and a different era and bot type. Only group aggregates are reported (self-labelled bots vs the rest). Accounts that cannot be scored (fewer than 20 items; repost-only so text features are undefined) are counted, not imputed.

## D31. Profile-only model: features and source-artifact check
Ten features from `users.csv` only, for all accounts: followers_per_friend `(f+1)/(fr+1)`, statuses_per_follower `s/(f+1)`, favourites_per_status `fav/(s+1)`, listed_per_follower `listed/(f+1)`, has_description, description_length (HTML-unescaped), has_url (presence only), default_profile_image, digits_in_screen_name (count of digit characters), name_similarity (difflib ratio of lower-cased, alphanumeric-only display name vs screen name; 0 if either is empty). Excluded by design: dates and account age, raw counts (used only inside ratios), all location fields. Heavy-tailed features get log1p before standardizing (`common.LOG_FEATURES`).
**Artifact check** (`results/profile_artifact_check.csv`, `profile_excluded_fields.csv`): no used field is stored differently by source (counts are integers with no nulls; none/missing is null for description and URL everywhere; `default_profile_image` is null/1.0 everywhere). The URL *content* differs (t.co in 100% of genuine and bot accounts, 34% of E13's), so only its presence is used. `default_profile_image` has 18 positives in total (13 / 1 / 4) and is kept as requested but is effectively unused. Fields present in only some sources and the E13-only `dataset` marker are not used.
**Not storage artifacts but confounders:** count fields were crawled at different dates (E13 2013, bots 2014, genuine 2015), so ratio features inherit era differences (notably favourites_per_status).

## D32. Profile-only evaluation design
Same settings as D25: logistic regression (balanced, default regularization), tree with CV-chosen depth for the cross-source test, threshold 0.5, 20 seeds, mean and 2.5-97.5 range. Two populations: **all** 5,946 accounts (new account-level splits, `results/splits_profile.csv`, includes the 2,391 American humans with no exported tweets) and **matched** (the 3,526 tweet-model accounts with the tweet model's own splits), so the comparison with the 16-feature model is paired split by split. The cross-source comparison uses the tweet model's set (c) from round 2. American test humans are also scored separately by whether they have any exported tweet, to check selection. `has_tweets` and `in_tweet_model` are bookkeeping columns, never features. No tuning of any kind after seeing results. Shared helpers (`make_tree`, `best_threshold_accuracy`) moved to `src/common.py`; 08 and 09 outputs were verified byte-identical after the move.

## D33. Team models: authorship, credit and what was changed
**Authors.** 16-feature logistic regression (`src/08_cross_source.py`, `src/11_final_model.py`): al8544 (Arianna Li). Random forest, SVM-RBF and their soft-vote ensemble (`src/15_randomforest_svm.py`): thaiminhnguyen06-eng. 12-feature group-weighted random forest (`my_random_forest.py`): ia2513-lang (it was committed to the repo by the al8544 account in `22fb6ee`, but the authorship is ia2513-lang's). Credit is recorded here, in the header comments of the new scripts (`src/team_models.py`, `src/16_compare_models.py`), in the `run_all.py` docstring, and as co-author trailers on the commit.
**Originals unchanged.** The four original files (`src/08`, `src/11`, `src/15`, `my_random_forest.py`) are byte-identical (checksums verified); adding an author comment at the top of an original would have changed it, so credit lives in the new files instead. No script needed a fix to run, so no fixed copy was made; the models were instead reimplemented in `src/team_models.py` with identical hyperparameters, and script 16 reproduces the original scripts' own outputs split by split (largest difference 0.00005 = rounding of the saved files; the originals were run unchanged for this check, producing `results/ensemble_*.csv` from script 15 and the git-ignored `results_mine/`).
**Changes relative to the teammates' designs (all flagged, none alters their reported models):** (1) (e) cross-source uses bots 50% / the single human group 50% (their script is pooled-only; with both groups it reproduces their weights exactly); (2) (e)'s random seed stays 0 for every split, as written; (3) a no-NaN assertion after merging the sampled time features; (4) (f) is new: the logistic regression on (e)'s 12 features with (e)'s group weights and `class_weight=None` (combining class balancing with group weights would count the class balance twice); (5) (g) is new (D34).

## D34. Comparison design
Seven models: (a) logistic 16; (b) RF 16 (300 trees, min_samples_leaf 3, balanced_subsample); (c) SVM-RBF 16 (C=1, gamma scale, balanced, probability=True); (d) the teammate's ensemble as written (equal average of the raw (a), (b), (c) probabilities); (e) RF 12 features, 500 trees, group weights; (f) logistic 12 features, group weights; (g) combined ensemble. All use the team's 20 splits, threshold 0.5 unless stated, no tuning on test data. Reported for each: pooled precision, recall, F1, ROC-AUC and FPR overall / Italian / American; cross-source Models A and B (FPR on ALL accounts of the unseen human source); recall at a fixed 2% FPR read off each test set's ROC curve (equal footing across weightings); a threshold-transfer check (the threshold giving 2% FPR on the model's own human test set, then FPR on the unseen humans); permutation importance (AUC drop on held-out test sets, 3 shuffles); paired differences vs (a) and vs the top-ranked model (the latter chosen after seeing the ranking, so exploratory).
**(g) combined ensemble.** Soft vote of (a), (b), (c), (e), each on its own features, weights 0.25 each fixed in advance. Each member is calibrated on the TRAINING accounts only: 5-fold stratified out-of-fold scores, then a Platt sigmoid fitted on those scores with weights putting every member on one common target prior (bots 50%, the human groups sharing the other 50%). `CalibratedClassifierCV` was not used because it cannot weight its calibrator separately from the estimator, which would mix priors across members. Sigmoid (not isotonic) and `C=1e6` were fixed in advance.
**Ranking rule (as requested):** cross-source FPR at 0.5 (mean of Models A and B) first, then the FPR gap between Italian and American humans, then pooled F1. Because the 0.5 operating points differ between models, the ranking is also given with the matched-threshold cross-source FPR.

## D35. Bias-audit findings (full table: `results/team_model_audit.csv`, `docs/bias_checks.md` section 10.1)
Main points: all three scripts use the team's splits by account with fixed hyperparameters and training-only scaling; no test-set leakage found in the pipelines. Issues: the 16-feature models keep four population-sensitive features; the SVM's Platt probabilities refer to the training prior, so 0.5 is a different operating point from the balanced models (Medium); the ensemble averages uncalibrated probabilities (Medium-High); (e)'s feature pruning used analyses on all accounts including test accounts (Low-Medium); `has_geo_rate` was suspected of being exploited but measured at about zero importance (Low). Not fixed in the originals; handled in script 16 by the fixed-FPR metrics, calibration in (g), the NaN assertion and permutation importance.

## D36. Recommended final model
**(e), ia2513-lang's 12-feature group-weighted random forest**, by the rule in D34: mean cross-source FPR 0.62% (A 0.71, B 0.54), FPR gap 0.19 points, pooled F1 0.983. It is statistically tied at 0.5 with the 16-feature forest (b) and is preferred because it also transfers best among tree models at matched thresholds (3.6% vs 5.1% unseen FPR) and uses features that tell the two human populations apart far less (E13-vs-American AUC 0.713 vs 0.853). All models have the same discrimination (AUC 0.995-0.996, recall at 2% FPR 0.977-0.983), so the decision is about calibration, population shift and explainability. Simpler option: the 12-feature logistic regression (f) with a threshold chosen on training data (untested); the combined ensemble (g) is not recommended (no gain, four models plus calibration). Caveats: one bot family; all models are driven by mention, reply and retweet rates; (e) keeps `has_geo_rate`, which cannot be computed on Bluesky (drop it there); feature pruning was informed by all accounts; ranges are split-to-split only.

## D37: Final-report analyses of model (e) (src/17_final_report.py)
- Model (e) refit on each of the 20 splits exactly as in script 16 (`team_models.fit_member("e", ...)`); cutoff 0.5; no tuning. Permutation importance is not recomputed: it is read from script 16's `team_permutation_all_features.csv`, restricted to (e)'s 12 features (3 shuffles per split).
- Error analysis uses user_id only. "Often wrong" = wrong in at least 50% of the splits where the account was tested; comparison group = accounts never wrong. Medians reported because the wrong groups are small (8 humans).
- Label shuffle permutes the training labels only (group weights stay tied to source); the test labels are real; shuffle seeds 1000+split.
- Cost curve: rates per split averaged over splits, then scaled to 10,000 accounts at bot shares 5/15/30%. The rates come from the study population (one bot family), not from those shares.
- D36 text "3.6% vs 5.1%" checked: it is (e) vs (b), the unweighted mean of Models A and B.
