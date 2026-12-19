
from pathlib import Path
import json
import joblib
import numpy as np
import torch
import pennylane as qml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "saved_models"

# Load newly trained models
pca = joblib.load(MODEL_DIR / "quantum_pca_new.pkl")
classifier = joblib.load(
    MODEL_DIR / "quantum_rbm_classifier_new.pkl"
)

checkpoint = torch.load(
    MODEL_DIR / "quantum_rbm_new.pth",
    map_location="cpu",
    weights_only=False
)

state = checkpoint["state_dict"]

W = state["W"].float()
hidden_bias = state["hidden_bias"].float()

n_qubits = 4

device = qml.device("default.qubit", wires=n_qubits)


@qml.qnode(device)
def quantum_circuit(inputs):
    qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")

    for i in range(n_qubits):
        qml.CNOT(wires=[i, (i + 1) % n_qubits])

    return [
        qml.expval(qml.PauliZ(i))
        for i in range(n_qubits)
    ]


def predict_quantum_rbm(transaction_data):

    values = np.asarray(
        transaction_data,
        dtype=np.float32
    ).reshape(1, -1)

    if values.shape[1] != 30:
        raise ValueError("Exactly 30 features are required")

    if not np.isfinite(values).all():
        raise ValueError("Invalid transaction values")

    # PCA transformation
    pca_features = pca.transform(values)

    # Quantum angle encoding
    angles = np.pi * np.tanh(pca_features)

    # Quantum circuit
    quantum_features = np.asarray(
        quantum_circuit(angles[0]),
        dtype=np.float32
    ).reshape(1, 4)

    # Hybrid feature construction
    hybrid_features = np.concatenate(
        [values, quantum_features],
        axis=1
    )

    if hybrid_features.shape[1] != 34:
        raise ValueError("Expected 34 hybrid features")

    # RBM hidden probability
    x = torch.tensor(hybrid_features, dtype=torch.float32)

    hidden_probability = torch.sigmoid(
        torch.matmul(x, W) + hidden_bias
    ).detach().numpy()

    # Classification
    prediction = int(classifier.predict(hidden_probability)[0])

    probability = float(
        classifier.predict_proba(hidden_probability)[0][1]
    )

    return {
        "prediction": prediction,
        "fraud_probability": probability,
        "status": "Fraud" if prediction == 1 else "Legitimate"
    }
