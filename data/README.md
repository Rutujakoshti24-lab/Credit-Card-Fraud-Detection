# Data

Download **creditcard.csv** from Kaggle and place it in this folder:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

- 284,807 transactions by European cardholders (Sept 2013), 492 frauds (0.172%)
- Features: `Time`, `V1`–`V28` (PCA-anonymised), `Amount`; target `Class` (1 = Fraud, 0 = Genuine)

If the file is missing, the code falls back to a small synthetic dataset so you can test the pipeline.
