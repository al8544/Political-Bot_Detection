"""Cross-source test. Model A: bot_train + E13 train. Model B: bot_train + US train.
Each is a logistic regression and a decision tree (max_depth by 5-fold CV on the training set only).
Nothing is tuned beyond that tree depth; no threshold changes (0.5).

Outputs: results/cross_source_results.csv, results/model_feature_weights.csv.
"""
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

import common
import config

MODELS = {"A": ("bot_train", "it_human_train", "us_human", "E13 (it_human)"),
          "B": ("bot_train", "us_human_train", "it_human", "American (us_human)")}


def make_tree():
    cv = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)
    return GridSearchCV(DecisionTreeClassifier(class_weight="balanced", random_state=config.RANDOM_SEED),
                        {"max_depth": config.TREE_DEPTHS}, cv=cv, scoring=config.TREE_CV_SCORING)


def main():
    f = pd.read_csv(config.FEATURES_PATH)
    sp = pd.read_csv(config.RESULTS / "splits.csv").set_index("user_id")["split"]
    feats = common.feature_columns(f)  # before adding the split column
    f["split"] = f["user_id"].map(sp)
    rows, weights = [], []
    for m, (bot_tr, hum_tr, unseen_src, hum_name) in MODELS.items():
        own_hum = hum_tr.replace("_train", "_test")
        tr = f[f["split"].isin([bot_tr, hum_tr])]
        te = f[f["split"].isin(["bot_test", own_hum])]
        bot_te = f[f["split"] == "bot_test"]
        unseen = f[f["source"] == unseen_src]  # ALL accounts of the human source the model never saw
        for clf_name in ("logistic", "tree"):
            if clf_name == "logistic":
                model, order = common.make_lr(feats)
                model.fit(tr[feats], tr["label"])
                predict = lambda d: (model.predict(d[feats]), model.predict_proba(d[feats])[:, 1])
                w = pd.Series(model.named_steps["clf"].coef_[0], index=order)
                depth = ""
            else:
                model = make_tree().fit(tr[feats], tr["label"])
                predict = lambda d: (model.predict(d[feats]), model.predict_proba(d[feats])[:, 1])
                depth = model.best_params_["max_depth"]
                w = pd.Series(model.best_estimator_.feature_importances_, index=feats)
            for feat, v in w.items():
                weights.append({"model": m, "classifier": clf_name, "feature": feat, "weight": v})
            pred, prob = predict(te)
            bot_pred, _ = predict(bot_te)
            un_pred, _ = predict(unseen)
            rows.append({
                "model": m, "classifier": clf_name, "train": f"bot_train + {hum_name.split()[0]} train",
                "tree_max_depth": depth, "n_train": len(tr), "n_own_test": len(te),
                "own_precision": precision_score(te["label"], pred), "own_recall": recall_score(te["label"], pred),
                "own_f1": f1_score(te["label"], pred),
                "own_false_positive_rate": 100 * (pred[(te["label"] == 0).values] == 1).mean(), "own_roc_auc": roc_auc_score(te["label"], prob),
                "bot_test_n": len(bot_te), "bot_test_pct_caught": 100 * (bot_pred == 1).mean(),
                "unseen_source": unseen_src, "unseen_n": len(unseen),
                "unseen_pct_correct_human": 100 * (un_pred == 0).mean(),
                "unseen_false_positive_rate": 100 * (un_pred == 1).mean()})
    res = pd.DataFrame(rows)
    res.round(4).to_csv(config.RESULTS / "cross_source_results.csv", index=False)
    pd.DataFrame(weights).to_csv(config.RESULTS / "model_feature_weights.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
