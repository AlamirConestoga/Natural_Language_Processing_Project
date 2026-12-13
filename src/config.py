
from pathlib import Path

# ==========================================
# Project Paths
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"


# ==========================================
# Dataset Settings
# ==========================================

DATASET_NAME = "fancyzhx/amazon_polarity"

SEED = 42
SAMPLES_PER_CLASS = 1000
TEST_SIZE = 0.25


# ==========================================
# Sentiment Labels
# ==========================================

NEGATIVE_LABEL = 0
POSITIVE_LABEL = 1

LABEL_NAMES = {
    0: "Negative",
    1: "Positive"
}


# ==========================================
# TF-IDF Settings
# ==========================================

MAX_FEATURES = 5000
MIN_DF = 2
MAX_DF = 0.95
STOP_WORDS = None


# ==========================================
# Dimensionality Reduction Settings
# ==========================================

N_COMPONENTS = 100


# Number of components for dimensionality reduction
K = 100