
import numpy as np

from .model_loader import (
    random_forest_model,
    xgboost_model,
    scaler,
    feature_names
)


def predict_transaction(transaction_data):

    if isinstance(transaction_data, dict):
        missing = [
            name for name in feature_names
            if name not in transaction_data
        ]

        if missing:
            raise ValueError(f"Missing features: {missing}")

        values = [transaction_data[name] for name in feature_names]

    else:
        values = list(transaction_data)

    if len(values) != 30:
        raise ValueError("Exactly 30 transaction features are required")

    input_array = np.asarray(values, dtype=float).reshape(1, -1)

    if not np.isfinite(input_array).all():
        raise ValueError("Invalid transaction values")

    # Apply the saved scaler to all 30 features
    scaled_data = scaler.transform(
        input_array,
        # Preserve the feature names used during scaler training
    )

    # Exclude Time for the 29-feature classifiers
    model_input = scaled_data[:, 1:]

    rf_prediction = int(random_forest_model.predict(model_input)[0])
    rf_probability = float(
        random_forest_model.predict_proba(model_input)[0][1]
    )

    xgb_prediction = int(xgboost_model.predict(model_input)[0])
    xgb_probability = float(
        xgboost_model.predict_proba(model_input)[0][1]
    )

    return {
        "random_forest": {
            "prediction": rf_prediction,
            "result": "Fraud" if rf_prediction == 1 else "Legitimate",
            "fraud_probability": round(rf_probability, 6)
        },
        "xgboost": {
            "prediction": xgb_prediction,
            "result": "Fraud" if xgb_prediction == 1 else "Legitimate",
            "fraud_probability": round(xgb_probability, 6)
        }
    }
