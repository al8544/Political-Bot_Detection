"""70/30 account-level splits, separately for bots, E13 humans and US humans (fixed seed).

Output: results/splits.csv (user_id, source, split) with split in
bot_train, bot_test, it_human_train, it_human_test, us_human_train, us_human_test.
Both models reuse the same bot_train / bot_test sets. No account is in two sets.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def main():
    config.RESULTS.mkdir(exist_ok=True)
    f = pd.read_csv(config.FEATURES_PATH, usecols=["user_id", "source"])
    parts = []
    for source, d in f.groupby("source"):
        train, test = train_test_split(d["user_id"], test_size=config.TEST_FRACTION, random_state=config.RANDOM_SEED)
        parts += [pd.DataFrame({"user_id": train, "source": source, "split": f"{source}_train"}),
                  pd.DataFrame({"user_id": test, "source": source, "split": f"{source}_test"})]
    s = pd.concat(parts, ignore_index=True)
    assert s["user_id"].is_unique and len(s) == len(f)
    s.to_csv(config.RESULTS / "splits.csv", index=False)
    print(s["split"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
