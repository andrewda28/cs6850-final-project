
from pathlib import Path
import pandas as pd

from src.data_loader import HUMAN_LABEL_COLUMN


SEED = 6850
TEST_FRACTION = 0.20

DATA_DIR = Path("data/processed")


def stratified_split():

    df = pd.read_csv(
        DATA_DIR / "merged_hw1.csv",
        dtype=str,
        keep_default_na=False
    )

    df["subject_id"] = df["subject_id"].str.strip()
    if df["subject_id"].eq("").any():
        raise ValueError("Missing patient identifier")

    df[HUMAN_LABEL_COLUMN] = pd.to_numeric(
        df[HUMAN_LABEL_COLUMN],
        errors="raise"
    )

    if df["subject_id"].duplicated().any():
        raise ValueError("Duplicate patients found")

    # Keep only positive and negative labels
    binary = df[
        df[HUMAN_LABEL_COLUMN].isin([0, 1])
    ].copy()

    positive = binary[
        binary[HUMAN_LABEL_COLUMN] == 1
    ].sort_values("subject_id")

    negative = binary[
        binary[HUMAN_LABEL_COLUMN] == 0
    ].sort_values("subject_id")

    # Sample 20% from each class
    test_positive = positive.sample(
        frac=TEST_FRACTION,
        random_state=SEED
    )

    test_negative = negative.sample(
        frac=TEST_FRACTION,
        random_state=SEED
    )

    test = pd.concat(
        [test_positive, test_negative]
    ).sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    development = binary[
        ~binary["subject_id"].isin(test["subject_id"])
    ].sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    overlap = (
        set(development["subject_id"])
        & set(test["subject_id"])
    )

    if overlap:
        raise ValueError("Patient overlap detected")

    if development.empty or test.empty:
        raise ValueError("Stratified development and test sets must be nonempty")
    if len(development) + len(test) != len(binary):
        raise ValueError("Split does not account for every binary-labeled patient")

    development.to_csv(
        DATA_DIR / "stratified_development.csv",
        index=False
    )

    test.to_csv(
        DATA_DIR / "stratified_test.csv",
        index=False
    )

    print("\nSTRATIFIED SPLIT COMPLETE")
    print("Original patients:", len(df))
    print("Binary-labeled patients:", len(binary))
    print("Excluded patients:", len(df) - len(binary))

    for name, dataset in [
        ("Development", development),
        ("Test", test)
    ]:
        print(f"\n{name} set:")
        print("Total:", len(dataset))
        print(
            "Positive:",
            (dataset[HUMAN_LABEL_COLUMN] == 1).sum()
        )
        print(
            "Negative:",
            (dataset[HUMAN_LABEL_COLUMN] == 0).sum()
        )
        print(
            "Positive proportion:",
            f"{dataset[HUMAN_LABEL_COLUMN].mean():.2%}"
        )

    print("\nPatient overlap:", len(overlap))

    return development, test


if __name__ == "__main__":
    stratified_split()
