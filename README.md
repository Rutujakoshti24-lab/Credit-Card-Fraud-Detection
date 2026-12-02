# 💳 Credit Card Fraud Detection

Machine-learning project that classifies a credit-card transaction as **Fraud** or **Genuine**.

- **Dataset:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions, only 0.172% fraud)
- **Algorithms:** Logistic Regression, Decision Tree, Random Forest
- **Difficulty:** Intermediate
- **Output:** Fraud / Genuine + fraud probability

## Project structure

```
credit-card-fraud-detection/
├── app.py                    # Streamlit web app
├── requirements.txt
├── data/                     # put creditcard.csv here
├── models/                   # best_model.joblib is saved here
├── reports/                  # metrics.csv + figures/
└── src/
    ├── config.py             # paths, constants
    ├── data_utils.py         # loading + stratified split
    ├── generate_sample_data.py  # synthetic fallback data (for testing only)
    ├── train.py              # trains + compares 3 models, saves the best
    └── predict.py            # CLI prediction
```

## Setup & run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Download creditcard.csv from Kaggle into data/
# 2. Train and compare models
python -m src.train

# 3. Predict from the command line
python -m src.predict --demo
python -m src.predict --csv data/new_transactions.csv

# 4. Launch the web app
streamlit run app.py
```

## Methodology

1. **EDA** – extreme class imbalance (≈1 fraud per 580 transactions).
2. **Preprocessing** – duplicates removed; `Time` and `Amount` scaled with `RobustScaler` (robust to the large outliers in `Amount`); `V1–V28` are already PCA outputs. Scaling lives inside a scikit-learn `Pipeline`, so there is no data leakage.
3. **Split** – 80/20 *stratified* train/test split.
4. **Imbalance handling** – `class_weight="balanced"` for all three models.
5. **Evaluation** – accuracy is misleading here (predicting "Genuine" always gives 99.8%). Models are compared on **Precision, Recall, F1, ROC-AUC and PR-AUC**; the best model is chosen by **PR-AUC**.
6. **Deployment** – best model saved with joblib and served through Streamlit (single prediction, batch CSV upload, adjustable fraud threshold).

## Results

Run `python -m src.train` on the real dataset and paste your table here, e.g.:

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | | | | | |
| Decision Tree | | | | | |
| Random Forest | | | | | |

Typical outcome on this dataset: Random Forest has the best PR-AUC and precision; Logistic Regression has high recall but many false alarms; the Decision Tree is the most interpretable but the weakest.

## Tips / possible improvements

- Tune the threshold in the app: lower = catch more fraud, but more false positives.
- Try SMOTE / undersampling (`imbalanced-learn`), XGBoost/LightGBM, or `GridSearchCV` on the Random Forest.
- Add SHAP for explainability.

## Resume line

*Built a credit-card fraud detection system on 284K transactions (0.17% fraud) using Logistic Regression, Decision Tree and Random Forest with class-imbalance handling; evaluated with PR-AUC/recall and deployed as a Streamlit app.*
