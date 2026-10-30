"""
Step 3 - the small dataset of Stage 2 and the common train / validation / test split.

From the 399 pairs of ../../data/omop_features.csv it selects a balanced sample of 200 pairs
(100 positive + 100 negative, keeping the proportions of the 4 outcomes) and splits it
60 / 20 / 20 into train / val / test, stratified by label and outcome.

Output: ../../data/splits.csv with the columns  pair_id, split_stage2  (train / val / test / unused).
Everybody trains on "train", chooses hyperparameters on "val" and reports the final results on
"test", so the models of the team are compared on exactly the same pairs.
Stage 3 will use all 399 pairs.

Run:  python make_splits.py
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parents[2] / "data"
FEATURES_FILE = DATA / "omop_features.csv"
SPLITS_FILE = DATA / "splits.csv"
SEED = 42                # fixed, so the "random" choice is the same every time
PER_CLASS = 100          # 100 positive + 100 negative pairs


def sample_class(pairs, size):
    """Takes `size` pairs from one class, keeping the proportion of each outcome."""
    sample, _ = train_test_split(pairs, train_size=size, stratify=pairs["outcome"], random_state=SEED)
    return sample


def main():
    data = pd.read_csv(FEATURES_FILE)
    sample = pd.concat([sample_class(data[data.label == label], PER_CLASS) for label in (1, 0)])

    strata = sample["label"].astype(str) + "_" + sample["outcome"]   # label x outcome, 8 groups
    train, rest = train_test_split(sample, train_size=0.6, stratify=strata, random_state=SEED)
    val, test = train_test_split(rest, train_size=0.5, stratify=strata.loc[rest.index], random_state=SEED)

    splits = data[["pair_id"]].copy()
    splits["split_stage2"] = "unused"
    for name, part in (("train", train), ("val", val), ("test", test)):
        splits.loc[part.index, "split_stage2"] = name
    splits.to_csv(SPLITS_FILE, index=False)

    summary = data.join(splits["split_stage2"]).query("split_stage2 != 'unused'")
    print(f"Saved the Stage 2 split to {SPLITS_FILE}")
    print(pd.crosstab([summary.split_stage2, summary.label], summary.outcome, margins=True).to_string())


if __name__ == "__main__":
    main()
