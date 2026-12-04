"""Central configuration values for data, models, optimizer, and secrets."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve project root cleanly regardless of where scripts are launched from
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load local .env variables once if present (ignored in Git)
load_dotenv(PROJECT_ROOT / ".env")

# Directory paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_POLYVORE_DIR = DATA_DIR / "polyvore_raw"
POLYVORE_SUBSET_DIR = DATA_DIR / "polyvore_subset"
DEEPFASHION_DIR = DATA_DIR / "deepfashion"
WARDROBE_IMAGES_DIR = DATA_DIR / "wardrobe_images"

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"

# File paths
FASHION_MNIST_PATH = DATA_DIR / "fashion_mnist.npz"
DB_PATH = DATA_DIR / "wardrobe.db"
WEATHER_CACHE_PATH = DATA_DIR / "weather_cache.json"
APP_LOG_PATH = LOGS_DIR / "app.log"

# Reproducibility and dataset sizing
RANDOM_SEED = 42
POLYVORE_REPO_ID = "Stylique/Polyvore"
POLYVORE_SUBSET_SIZE = 7500  # Configurable subset between 5,000 and 10,000 items

# Optional future-scope flag (kept False so no torch/CNN embeddings are used)
USE_CNN = False

# Image preprocessing defaults
IMAGE_SIZE = (224, 224)
FASHION_MNIST_SIZE = (28, 28)

# Outfit optimizer rules
COLD_TEMP_THRESHOLD_C = 18.0
WARM_TEMP_THRESHOLD_C = 24.0
HOT_TEMP_THRESHOLD_C = 28.0
REPEAT_WINDOW_DAYS = 7

# Standard wardrobe tags (used across classifier, features, optimizer, and UI)
CLOTHING_TYPES = ["top", "bottom", "footwear", "jacket"]
SEASONS = ["all-season", "summer", "winter", "rainy"]
OCCASIONS = ["casual", "college", "party", "formal", "interview", "wedding"]
FABRICS = [
    "cotton",
    "denim",
    "wool",
    "polyester",
    "leather",
    "silk",
    "linen",
    "canvas",
    "rubber",
    "sandal",
]
EVENTS = ["casual", "college", "party", "formal", "interview", "wedding"]

# Fashion-MNIST original 10 classes mapped to our 4 wardrobe types (drop 8: Bag)
FASHION_MNIST_CLASS_NAMES = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot",
}

FASHION_MNIST_TYPE_MAP = {
    0: "top",
    1: "bottom",
    2: "top",
    3: "top",
    4: "jacket",
    5: "footwear",
    6: "top",
    7: "footwear",
    8: None,  # Drop Bag because our optimizer expects apparel + footwear
    9: "footwear",
}


def get_secret(key: str, default: str = "") -> str:
    """Read a secret from environment/.env first, then Streamlit secrets."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    value = os.getenv(key)
    if value:
        return value.strip()

    # Streamlit Community Cloud stores secrets in st.secrets
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass

    return default


def ensure_directories() -> None:
    """Create standard output folders if they do not exist yet."""
    for folder in (
        DATA_DIR,
        WARDROBE_IMAGES_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        LOGS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)
