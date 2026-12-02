"""Load the trained model and classify transactions as Fraud or Genuine.

CLI usage:
    python -m src.predict --csv data/new_transactions.csv
    python -m src.predict --demo
"""
import argparse
import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH, DEFAULT_THRESHOLD, TARGET


def load_model():
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError("No trained model found. Run:  python -m src.train")
    return joblib.load(BEST_MODEL_PATH)


def predict_df(df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    bundle = load_model()
    X = df[bundle["features"]]
    proba = bundle["model"].predict_proba(X)[:, 1]
    out = df.copy()
    out["Fraud_Probability"] = proba.round(4)
    out["Prediction"] = ["Fraud" if p >= threshold else "Genuine" for p in proba]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="CSV with Time, V1..V28, Amount columns")
    ap.add_argument("--demo", action="store_true", help="Score 10 random rows from the dataset")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = ap.parse_args()

    if args.csv:
        df = pd.read_csv(args.csv)
    elif args.demo:
        from src.data_utils import load_data
        df = load_data().sample(10, random_state=1)
    else:
        ap.error("Provide --csv FILE or --demo")

    res = predict_df(df, args.threshold)
    cols = ["Amount", "Fraud_Probability", "Prediction"] + ([TARGET] if TARGET in res else [])
    print(res[cols].to_string(index=False))


if __name__ == "__main__":
    main()
