"""Data loading and preprocessing helpers."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (REAL_DATA, SAMPLE_DATA, TARGET, FEATURES,
                        RANDOM_STATE, TEST_SIZE)


def load_data() -> pd.DataFrame:
    """Load the real Kaggle file if present, otherwise fall back to synthetic sample data."""
    if REAL_DATA.exists():
        print(f"[data] Using real dataset: {REAL_DATA}")
        return pd.read_csv(REAL_DATA)

    print("[data] data/creditcard.csv not found -> using SYNTHETIC sample data.")
    print("       Download the real dataset from Kaggle for meaningful results.")
    if not SAMPLE_DATA.exists():
        from src.generate_sample_data import make_sample
        make_sample().to_csv(SAMPLE_DATA, index=False)
    return pd.read_csv(SAMPLE_DATA)


def split_data(df: pd.DataFrame):
    """Stratified train/test split (keeps the tiny fraud ratio in both sets)."""
    df = df.drop_duplicates().reset_index(drop=True)
    X = df[FEATURES]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE,
                            stratify=y, random_state=RANDOM_STATE)
