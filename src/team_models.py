"""Final models of each team member, rebuilt with identical settings for the head-to-head comparison (script 16).

CREDIT (also recorded in docs/decisions.md D33)
  al8544 (Arianna Li)         16-feature logistic regression: src/08_cross_source.py, src/11_final_model.py
                              -> model (a); the same estimator is reused for (f) with other features and weights.
  thaiminhnguyen06-eng        Random Forest and SVM-RBF and the 'ensemble as written': src/15_randomforest_svm.py
                              -> models (b), (c) and (d). Hyperparameters below are copied from that script.
  ia2513-lang                 12-feature group-weighted Random Forest: my_random_forest.py
                              -> model (e). Features, hyperparameters and group weights are copied from that script.
The original scripts are NOT modified. Reimplementing them here (instead of importing them) is a copy; script 16
verifies that it reproduces their published numbers. Changes relative to the originals, all listed in docs/decisions.md:
  - (e) cross-source: with one human group the weights are bots 50% / that group 50% (the original is pooled-only);
  - no-NaN assertions after merging the sampled time features;
  - (f) is new: logistic regression on (e)'s 12 features with (e)'s group weights, class_weight=None so the class
    balance is not applied twice;
  - (g) is new: soft vote of (a), (b), (c), (e), each calibrated on training data only to one common target prior.
"""
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

import common
import config

KEYS = ["a", "b", "c", "d", "e", "f", "g"]
NAMES = {"a": "(a) logistic, 16 features", "b": "(b) random forest, 16 features", "c": "(c) SVM-RBF, 16 features",
         "d": "(d) ensemble as written (a+b+c, raw probabilities)", "e": "(e) random forest, 12 features, group weights",
         "f": "(f) logistic, 12 features, group weights", "g": "(g) combined calibrated ensemble (a+b+c+e)"}
AUTHOR = {"a": "al8544", "b": "thaiminhnguyen06-eng", "c": "thaiminhnguyen06-eng", "d": "thaiminhnguyen06-eng",
          "e": "ia2513-lang", "f": "ia2513-lang's design with al8544's estimator", "g": "combined"}
# ia2513-lang (my_random_forest.py): the 12 kept features
FEATURES_12 = ["tweets_per_day", "gap_mean_hours", "gap_std_hours", "burstiness", "retweet_rate", "reply_rate",
               "mention_rate", "url_rate", "duplicate_text_rate", "has_geo_rate", "hour_entropy", "max_6h_share"]


def feature_lists(f):
    f16 = common.feature_sets(f)[config.FINAL_FEATURE_SET]
    return {"a": f16, "b": f16, "c": f16, "e": FEATURES_12, "f": FEATURES_12}


def group_weights(d):
    """ia2513-lang's weights: bots get half of the total weight, the human groups present share the other half equally."""
    humans = [s for s in ("it_human", "us_human") if (d["source"] == s).any()]
    shares = {"bot": 0.5, **{s: 0.5 / len(humans) for s in humans}}
    w = np.zeros(len(d))
    for source, share in shares.items():
        m = (d["source"] == source).values
        w[m] = share / m.sum()
    return w * len(d)


def fit_member(key, tr, feats, seed):
    """Fit one of the members a, b, c, e, f on the training accounts `tr`."""
    y = tr["label"]
    if key == "a":                                      # al8544
        m, _ = common.make_lr(feats)
        return m.fit(tr[feats], y)
    if key in ("b", "c"):                               # thaiminhnguyen06-eng: same preprocessing, other final estimator
        lr, _ = common.make_lr(feats)
        m = clone(lr)
        m.steps[-1] = ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                                     n_jobs=1, random_state=seed) if key == "b" else
                       SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True, random_state=seed))
        return m.fit(tr[feats], y)
    if key == "e":                                      # ia2513-lang (random_state=0 for every split, as written)
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt", n_jobs=1,
                                      random_state=0).fit(tr[feats], y, sample_weight=group_weights(tr))
    if key == "f":
        lr, _ = common.make_lr(feats)
        lr.set_params(clf__class_weight=None)           # the group weights already balance bots and humans
        return lr.fit(tr[feats], y, clf__sample_weight=group_weights(tr))
    raise KeyError(key)


def member_score(model, d, feats):
    return model.predict_proba(d[feats])[:, 1]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(key, tr, feats, seed):
    """Sigmoid calibration of member `key` fitted on TRAINING data only: out-of-fold scores (5 stratified folds),
    then a Platt sigmoid weighted to ONE common target prior (bots 50%, human groups share 50%), so every member's
    calibrated probability refers to the same prior and can be averaged."""
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = np.zeros(len(tr))
    for a, b in skf.split(tr, tr["source"]):
        m = fit_member(key, tr.iloc[a], feats, seed)
        oof[b] = member_score(m, tr.iloc[b], feats)
    return LogisticRegression(C=1e6, max_iter=1000).fit(_logit(oof), tr["label"], sample_weight=group_weights(tr))


def score_all(members, platts, d, FE):
    """Scores of all seven models on accounts `d`: a, b, c, e, f direct; d = raw average of a, b, c;
    g = average of the calibrated a, b, c, e."""
    s = {k: member_score(members[k], d, FE[k]) for k in "abcef"}
    s["d"] = np.mean([s["a"], s["b"], s["c"]], axis=0)
    s["g"] = np.mean([platts[k].predict_proba(_logit(s[k]))[:, 1] for k in "abce"], axis=0)
    return s
