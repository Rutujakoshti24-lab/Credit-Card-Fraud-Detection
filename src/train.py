"""Train and compare Logistic Regression, Decision Tree and Random Forest.

Usage:  python -m src.train
Outputs: models/best_model.joblib, reports/metrics.csv, reports/figures/*.png
"""
import time
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import (BEST_MODEL_PATH, DEFAULT_THRESHOLD, FEATURES, FIG_DIR,
                        METRICS_PATH, RANDOM_STATE, TARGET)
from src.data_utils import load_data, split_data


def build_models() -> dict:
    """Each model is a Pipeline: scale Time/Amount (V1-V28 are already PCA-scaled)."""
    def prep():
        return ColumnTransformer(
            [("scale", RobustScaler(), ["Time", "Amount"])],
            remainder="passthrough",
        )

    # class_weight handles the extreme class imbalance (~0.17% fraud in the real data)
    return {
        "Logistic Regression": Pipeline([
            ("prep", prep()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced",
                                       random_state=RANDOM_STATE)),
        ]),
        "Decision Tree": Pipeline([
            ("prep", prep()),
            ("clf", DecisionTreeClassifier(max_depth=8, min_samples_leaf=5,
                                           class_weight="balanced",
                                           random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("prep", prep()),
            ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                           class_weight="balanced_subsample",
                                           n_jobs=-1, random_state=RANDOM_STATE)),
        ]),
    }


def plot_eda(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    counts = df[TARGET].value_counts().sort_index()
    ax[0].bar(["Genuine", "Fraud"], counts.values, color=["#4c9be8", "#e8574c"])
    ax[0].set_yscale("log")
    ax[0].set_title("Class distribution (log scale)")
    for i, v in enumerate(counts.values):
        ax[0].text(i, v, f"{v:,}", ha="center", va="bottom")
    data = [df.loc[df[TARGET] == 0, "Amount"], df.loc[df[TARGET] == 1, "Amount"]]
    ax[1].boxplot(data, showfliers=False)
    ax[1].set_xticks([1, 2])
    ax[1].set_xticklabels(["Genuine", "Fraud"])
    ax[1].set_title("Transaction amount by class")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_eda.png", dpi=130)
    plt.close()


def evaluate(name, model, X_test, y_test, threshold=DEFAULT_THRESHOLD):
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "Model": name,
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
        "PR-AUC": average_precision_score(y_test, proba),
    }, proba, pred


def main():
    df = load_data()
    print(f"[data] shape={df.shape} | fraud={df[TARGET].sum()} "
          f"({df[TARGET].mean() * 100:.3f}%)")
    plot_eda(df)

    X_train, X_test, y_train, y_test = split_data(df)
    models = build_models()

    rows, probas = [], {}
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        row, proba, pred = evaluate(name, model, X_test, y_test)
        row["Train time (s)"] = round(time.time() - t0, 1)
        rows.append(row)
        probas[name] = proba
        print(f"\n=== {name} ===")
        print(classification_report(y_test, pred, target_names=["Genuine", "Fraud"], digits=4))

        cm = confusion_matrix(y_test, pred)
        plt.figure(figsize=(4.2, 3.6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Genuine", "Fraud"], yticklabels=["Genuine", "Fraud"])
        plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(name)
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"cm_{name.lower().replace(' ', '_')}.png", dpi=130)
        plt.close()

    metrics = pd.DataFrame(rows).round(4).sort_values("PR-AUC", ascending=False)
    metrics.to_csv(METRICS_PATH, index=False)
    print("\n" + metrics.to_string(index=False))

    # ROC + Precision-Recall curves
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
        p, r, _ = precision_recall_curve(y_test, proba)
        ax[1].plot(r, p, label=f"{name} (AP={average_precision_score(y_test, proba):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", alpha=.4)
    ax[0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].set(title="Precision-Recall curve", xlabel="Recall", ylabel="Precision")
    ax[0].legend(); ax[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_roc_pr_curves.png", dpi=130)
    plt.close()

    # Pick best model by PR-AUC (the right metric for heavily imbalanced data)
    best_name = metrics.iloc[0]["Model"]
    best = models[best_name]
    joblib.dump({"model": best, "name": best_name, "features": FEATURES}, BEST_MODEL_PATH)
    print(f"\nBest model by PR-AUC: {best_name}  ->  saved to {BEST_MODEL_PATH}")

    # Feature importance for tree models
    clf = best.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        # ColumnTransformer output order: scaled [Time, Amount], then the remaining features
        names = ["Time", "Amount"] + [f for f in FEATURES if f not in ("Time", "Amount")]
        imp = pd.Series(clf.feature_importances_, index=names).sort_values().tail(15)
        imp.plot.barh(figsize=(6, 5), color="#4c9be8")
        plt.title(f"Top features - {best_name}")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "03_feature_importance.png", dpi=130)
        plt.close()


if __name__ == "__main__":
    main()
