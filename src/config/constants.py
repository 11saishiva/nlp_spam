from pathlib import Path

# ==========================
# Project Root
# ==========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ==========================
# Data Directories
# ==========================

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
FINAL_DATA_DIR = DATA_DIR / "final"

SMS_DATA_DIR = RAW_DATA_DIR / "sms_spam"
PHISHING_DATA_DIR = RAW_DATA_DIR / "phishing_email"
FINANCIAL_DATA_DIR = RAW_DATA_DIR / "financial_scam"
ADVERSARIAL_DATA_DIR = RAW_DATA_DIR / "adversarial"

# ==========================
# Outputs
# ==========================

MODELS_DIR = PROJECT_ROOT / "models"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"

CHECKPOINT_DIR = OUTPUTS_DIR / "checkpoints"
LOG_DIR = OUTPUTS_DIR / "logs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PLOTS_DIR = OUTPUTS_DIR / "plots"

# ==========================
# Config Files
# ==========================

CONFIG_FILE = PROJECT_ROOT / "configs" / "config.yaml"
LABELS_FILE = PROJECT_ROOT / "configs" / "labels.json"

# ==========================
# Labels
# ==========================

SAFE = "SAFE"
SCAM = "SCAM"

LABEL_TO_ID = {
    SAFE: 0,
    SCAM: 1,
}

ID_TO_LABEL = {
    0: SAFE,
    1: SCAM,
}

# ==========================
# Dataset Columns
# ==========================

TEXT_COLUMN = "message"
LABEL_COLUMN = "label"
SOURCE_COLUMN = "source"
CATEGORY_COLUMN = "category"

FINAL_COLUMNS = [
    TEXT_COLUMN,
    LABEL_COLUMN,
    SOURCE_COLUMN,
    CATEGORY_COLUMN,
]