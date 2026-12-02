"""Central configuration for the Credit Card Fraud Detection project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

REAL_DATA = DATA_DIR / "creditcard.csv"          # Kaggle dataset (download manually)
SAMPLE_DATA = DATA_DIR / "sample_creditcard.csv"  # synthetic demo data (same schema)

TARGET = "Class"                                  # 0 = Genuine, 1 = Fraud
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Decision threshold on fraud probability (tune it in the Streamlit app)
DEFAULT_THRESHOLD = 0.5

BEST_MODEL_PATH = MODEL_DIR / "best_model.joblib"
METRICS_PATH = REPORT_DIR / "metrics.csv"

for d in (DATA_DIR, MODEL_DIR, REPORT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
