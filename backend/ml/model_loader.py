
from pathlib import Path
import json
import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "saved_models"


def load_pickle(filename):
    file_path = MODEL_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    return joblib.load(file_path)


def load_json(filename):
    file_path = MODEL_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# Load machine learning models
random_forest_model = load_pickle("random_forest.pkl")
xgboost_model = load_pickle("xgboost.pkl")

# Load preprocessing objects
scaler = load_pickle("scaler.pkl")
feature_names = load_json("feature_names.json")

# Load quantum configuration
quantum_config = load_json("quantum_config.json")

print("All models and configurations loaded successfully!")
print("Number of features:", len(feature_names))
