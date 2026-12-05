"""70/30 account-level splits over config.SPLIT_SEEDS (20 seeds), separately for bots, E13 humans and US humans.

Output: results/splits.csv (user_id, source, seed, split) with split in
bot_train, bot_test, it_human_train, it_human_test, us_human_train, us_human_test.
Within a seed no account is in two sets; both models reuse that seed's bot_train / bot_test.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

import config


def main():
    config.RESULTS.mkdir(exist_ok=True)
    f = pd.read_csv(config.FEATURES_PATH, usecols=["user_id", "source"])
    parts = []
    for seed in config.SPLIT_SEEDS:
        for source, d in f.groupby("source"):
            train, test = train_test_split(d["user_id"], test_size=config.TEST_FRACTION, random_state=seed)
            parts += [pd.DataFrame({"user_id": train, "source": source, "seed": seed, "split": f"{source}_train"}),
                      pd.DataFrame({"user_id": test, "source": source, "seed": seed, "split": f"{source}_test"})]
    s = pd.concat(parts, ignore_index=True)
    assert s.groupby("seed")["user_id"].apply(lambda x: x.is_unique).all() and len(s) == len(f) * len(config.SPLIT_SEEDS)
    s.to_csv(config.RESULTS / "splits.csv", index=False)
    print(f"{len(config.SPLIT_SEEDS)} seeds; sizes at seed {config.SPLIT_SEEDS[0]}:")
    print(s[s["seed"] == config.SPLIT_SEEDS[0]]["split"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
