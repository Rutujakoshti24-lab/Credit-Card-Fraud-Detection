"""Generate a small SYNTHETIC dataset with the same schema as the Kaggle file.

Use it only to test the pipeline when you have not downloaded the real data.
Results on synthetic data are NOT meaningful - use the real dataset for the project.

Usage:  python -m src.generate_sample_data
"""
import numpy as np
import pandas as pd
from src.config import SAMPLE_DATA, FEATURES, TARGET, RANDOM_STATE


def make_sample(n_rows: int = 30000, fraud_rate: float = 0.0035, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = max(int(n_rows * fraud_rate), 40)
    n_genuine = n_rows - n_fraud

    genuine = rng.normal(0, 1, size=(n_genuine, 28))
    fraud = rng.normal(0, 1.6, size=(n_fraud, 28))
    # fraud shifts on a few components (mimics the strongest real PCA features)
    for col, shift in {13: -4.0, 9: -3.0, 11: -3.5, 3: 2.5, 16: -3.0}.items():
        fraud[:, col] += shift

    X = np.vstack([genuine, fraud])
    y = np.concatenate([np.zeros(n_genuine), np.ones(n_fraud)]).astype(int)

    amount = np.concatenate([
        rng.lognormal(3.3, 1.3, n_genuine),
        rng.lognormal(3.8, 1.6, n_fraud),
    ]).round(2)
    time = np.concatenate([
        rng.uniform(0, 172792, n_genuine),
        rng.uniform(0, 172792, n_fraud),
    ]).round(0)

    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", time)
    df["Amount"] = amount
    df[TARGET] = y
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df[FEATURES + [TARGET]]


if __name__ == "__main__":
    df = make_sample()
    df.to_csv(SAMPLE_DATA, index=False)
    print(f"Saved {len(df):,} rows ({df[TARGET].sum()} frauds) -> {SAMPLE_DATA}")
