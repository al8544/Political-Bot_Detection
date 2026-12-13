"""
Random-forest bot detector (bias-pruned features, group-balanced weights).

HOW TO RUN (from the top folder of the repo, where README.md is):
    pip install pandas numpy scikit-learn
    python my_random_forest.py

WHAT IT DOES
  1. Loads the account-level feature table that is already in the repo (no download needed).
  2. Keeps 12 features: the clock-based hour blocks, hashtag_rate, and four features that tell Italian
     humans from American humans better than they tell bots from humans are all left out.
  3. Trains a random forest on bots + Italian humans + American humans.
     Weights: bots = half of the total weight, humans = the other half, split equally between Italian and American.
  4. Tests it on the held-out 30% of accounts, repeated over the team's 20 splits (so numbers are comparable).
  5. Prints precision / recall / F1 / ROC-AUC / false-positive rate, overall and per human group,
     then the feature importances of the final model (fit on all accounts) and saves them.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_mine"
OUT.mkdir(exist_ok=True)

# ------------------------------------------------------------------ 1. load data
features = pd.read_csv(ROOT / "data/processed/features.csv")
time_sample = pd.read_csv(ROOT / "data/processed/time_features_sample100.csv").set_index("user_id")
for col in ["hour_entropy", "max_6h_share", "active_hours"]:     # time-shape features computed from a 100-tweet sample
    features[col] = features["user_id"].map(time_sample[col])
splits = pd.read_csv(ROOT / "results/splits.csv")                 # the team's 20 train/test splits

# ------------------------------------------------------------------ 2. the 12 features I keep
FEATURES = [
    "tweets_per_day", "gap_mean_hours", "gap_std_hours", "burstiness",      # posting rhythm
    "retweet_rate", "reply_rate", "mention_rate", "url_rate",               # how the account behaves toward others
    "duplicate_text_rate", "has_geo_rate",                                  # other behaviour
    "hour_entropy", "max_6h_share",                                         # shape of the daily routine (not the clock)
]
# Removed on purpose: share_utc_* (time zone), hashtag_rate (shortcut for one group), and
# followers_per_friend, mean_tweet_len, statuses_per_follower, active_hours (separate Italians from Americans
# better than they separate bots from humans).

# ------------------------------------------------------------------ 3. model + weights
def make_model():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                                  n_jobs=-1, random_state=0)

def make_weights(d):
    """Bots get half of the total weight. Italian and American humans share the other half equally."""
    w = np.zeros(len(d))
    for source, share in [("bot", 0.5), ("it_human", 0.25), ("us_human", 0.25)]:
        mask = (d["source"] == source).values
        w[mask] = share / mask.sum()
    return w * len(d)

def evaluate(model, d):
    y = d["label"].values
    prob = model.predict_proba(d[FEATURES])[:, 1]
    pred = (prob >= 0.5).astype(int)
    return {"precision": precision_score(y, pred), "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, prob), "false_positive_rate_%": 100 * pred[y == 0].mean()}

# ------------------------------------------------------------------ 4. train and test on the 20 splits
rows = []
for seed in range(20):
    which = splits[splits["seed"] == seed].set_index("user_id")["split"]
    d = features.assign(split=features["user_id"].map(which))
    train = d[d["split"].isin(["bot_train", "it_human_train", "us_human_train"])]
    model = make_model().fit(train[FEATURES], train["label"], sample_weight=make_weights(train))
    bots_test = d[d["split"] == "bot_test"]
    for name, human_splits in [("overall", ["it_human_test", "us_human_test"]),
                               ("italian humans", ["it_human_test"]),
                               ("american humans", ["us_human_test"])]:
        test = pd.concat([bots_test, d[d["split"].isin(human_splits)]])
        rows.append({"seed": seed, "test_set": name, **evaluate(model, test)})

results = pd.DataFrame(rows)
results.round(4).to_csv(OUT / "rf_by_split.csv", index=False)

metrics = ["precision", "recall", "f1", "roc_auc", "false_positive_rate_%"]
g = results.groupby("test_set", sort=False)[metrics]
summary = g.mean().round(3).astype(str) + " [" + g.quantile(0.025).round(3).astype(str) + ", " + g.quantile(0.975).round(3).astype(str) + "]"
summary.to_csv(OUT / "rf_summary.csv")
print("Mean over 20 splits  [2.5th percentile, 97.5th percentile]\n")
print(summary.to_string())

# ------------------------------------------------------------------ 5. final model on all accounts + importances
final = make_model().fit(features[FEATURES], features["label"], sample_weight=make_weights(features))
importance = pd.Series(final.feature_importances_, index=FEATURES).sort_values(ascending=False)
importance.round(4).to_csv(OUT / "rf_feature_importance.csv", header=["importance"])
print("\nFeature importance of the final model (higher = used more):\n")
print(importance.round(3).to_string())
