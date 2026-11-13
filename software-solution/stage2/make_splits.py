"""
Step 3 - the common train / validation / test splits of Stage 2 and Stage 3.

Stage 2 (small data): from the 399 pairs of ../../data/omop_features.csv, a balanced sample of
200 pairs (100 positive + 100 negative, keeping the proportions of the 4 outcomes), split
60 / 20 / 20 into train / val / test, stratified by label and outcome.

Stage 3 (full benchmark): all 399 pairs, split 60 / 20 / 20 the same way.

Output: ../../data/splits.csv with the columns  pair_id, split_stage2, split_stage3
(train / val / test, and "unused" for the pairs outside the Stage 2 sample).
Everybody trains on "train", chooses hyperparameters on "val" and reports the final results on
"test", so the models of the team are compared on exactly the same pairs.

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


def split_60_20_20(pairs):
    """Train / val / test = 60 / 20 / 20, stratified by label x outcome (8 groups)."""
    strata = pairs["label"].astype(str) + "_" + pairs["outcome"]
    train, rest = train_test_split(pairs, train_size=0.6, stratify=strata, random_state=SEED)
    val, test = train_test_split(rest, train_size=0.5, stratify=strata.loc[rest.index], random_state=SEED)
    return {"train": train, "val": val, "test": test}


def main():
    data = pd.read_csv(FEATURES_FILE)
    splits = data[["pair_id"]].copy()

    # Stage 2: balanced sample of 200 pairs (unchanged, so the Stage 2 notebooks give the same results)
    sample = pd.concat([sample_class(data[data.label == label], PER_CLASS) for label in (1, 0)])
    splits["split_stage2"] = "unused"
    for name, part in split_60_20_20(sample).items():
        splits.loc[part.index, "split_stage2"] = name

    # Stage 3: all 399 pairs
    splits["split_stage3"] = ""
    for name, part in split_60_20_20(data).items():
        splits.loc[part.index, "split_stage3"] = name

    splits.to_csv(SPLITS_FILE, index=False)
    print(f"Saved the Stage 2 and Stage 3 splits to {SPLITS_FILE}")
    for stage in ("stage2", "stage3"):
        summary = data.join(splits[f"split_{stage}"]).query(f"split_{stage} != 'unused'")
        print(f"\n--- {stage}")
        print(pd.crosstab([summary[f"split_{stage}"], summary.label], summary.outcome, margins=True).to_string())


if __name__ == "__main__":
    main()
