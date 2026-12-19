
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "dataset" / "processed"
MODEL_PATH = PROJECT_ROOT / "saved_models"
RESULT_PATH = PROJECT_ROOT / "results"

MODEL_PATH.mkdir(parents=True, exist_ok=True)
RESULT_PATH.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("QUANTUM-ASSISTED RBM TRAINING")
print("=" * 60)
print("Device:", DEVICE)


# ==========================================
# 2. LOAD DATA
# ==========================================

X_train = np.load(DATA_PATH / "X_train.npy").astype(np.float32)
X_test = np.load(DATA_PATH / "X_test.npy").astype(np.float32)

y_train = np.load(DATA_PATH / "y_train.npy").ravel().astype(int)
y_test = np.load(DATA_PATH / "y_test.npy").ravel().astype(int)

feature_names = json.load(
    open(MODEL_PATH / "feature_names.json", encoding="utf-8")
)

assert X_train.shape[1] == 30
assert X_test.shape[1] == 30
assert len(feature_names) == 30

assert np.isfinite(X_train).all()
assert np.isfinite(X_test).all()

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# ==========================================
# 3. PCA DIMENSIONALITY REDUCTION
# ==========================================

N_QUBITS = 4

pca = PCA(
    n_components=4,
    random_state=42
)

X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

print("PCA training:", X_train_pca.shape)
print("PCA testing:", X_test_pca.shape)

print(
    "Explained variance:",
    np.sum(pca.explained_variance_ratio_)
)

joblib.dump(
    pca,
    MODEL_PATH / "quantum_pca_new.pkl"
)


# ==========================================
# 4. QUANTUM ANGLE ENCODING
# ==========================================

X_train_angles = np.pi * np.tanh(X_train_pca)
X_test_angles = np.pi * np.tanh(X_test_pca)

print("Quantum angles:", X_train_angles.shape)


# ==========================================
# 5. CREATE QUANTUM CIRCUIT
# ==========================================

dev = qml.device(
    "default.qubit",
    wires=N_QUBITS
)

@qml.qnode(dev)
def quantum_circuit(inputs):

    qml.AngleEmbedding(
        inputs,
        wires=range(N_QUBITS),
        rotation="Y"
    )

    qml.CNOT(wires=[0, 1])
    qml.CNOT(wires=[1, 2])
    qml.CNOT(wires=[2, 3])
    qml.CNOT(wires=[3, 0])

    return [
        qml.expval(qml.PauliZ(i))
        for i in range(N_QUBITS)
    ]


batched_quantum_circuit = qml.batch_input(
    quantum_circuit,
    argnum=0
)


# ==========================================
# 6. EXTRACT QUANTUM FEATURES
# ==========================================

def extract_quantum_features(X, batch_size=128):

    all_features = []

    for start in range(0, len(X), batch_size):

        end = min(start + batch_size, len(X))

        batch = X[start:end]

        output = batched_quantum_circuit(batch)

        output = np.asarray(output, dtype=np.float32)

        if output.shape == (N_QUBITS, len(batch)):
            output = output.T

        if output.shape == (N_QUBITS,) and len(batch) == 1:
            output = output.reshape(1, N_QUBITS)

        if output.shape != (len(batch), N_QUBITS):
            raise ValueError(
                f"Unexpected quantum output shape: {output.shape}"
            )

        all_features.append(output)

        if end % 10000 == 0 or end == len(X):
            print(f"Quantum processed: {end}/{len(X)}")

    return np.vstack(all_features).astype(np.float32)


print("\nExtracting quantum training features...")
start_time = time.time()

Q_train = extract_quantum_features(X_train_angles)

print("\nExtracting quantum testing features...")

Q_test = extract_quantum_features(X_test_angles)

print(
    "Quantum extraction minutes:",
    round((time.time() - start_time) / 60, 2)
)

print("Quantum training shape:", Q_train.shape)
print("Quantum testing shape:", Q_test.shape)


# ==========================================
# 7. HYBRID FEATURE CONSTRUCTION
# ==========================================

X_train_hybrid = np.concatenate(
    [X_train, Q_train],
    axis=1
)

X_test_hybrid = np.concatenate(
    [X_test, Q_test],
    axis=1
)

N_VISIBLE = X_train_hybrid.shape[1]
N_HIDDEN = 64

assert N_VISIBLE == 34
assert X_test_hybrid.shape[1] == 34

print("\nHybrid training:", X_train_hybrid.shape)
print("Hybrid testing:", X_test_hybrid.shape)


# ==========================================
# 8. GAUSSIAN-BERNOULLI RBM
# ==========================================

class GaussianBernoulliRBM(nn.Module):

    def __init__(self, n_visible, n_hidden):

        super().__init__()

        self.W = nn.Parameter(
            torch.randn(n_visible, n_hidden) * 0.01
        )

        self.visible_bias = nn.Parameter(
            torch.zeros(n_visible)
        )

        self.hidden_bias = nn.Parameter(
            torch.zeros(n_hidden)
        )

    def hidden_probability(self, visible):

        return torch.sigmoid(
            torch.matmul(visible, self.W)
            + self.hidden_bias
        )

    def visible_mean(self, hidden):

        return (
            torch.matmul(hidden, self.W.T)
            + self.visible_bias
        )

    def sample_hidden(self, visible):

        probability = self.hidden_probability(visible)

        sample = torch.bernoulli(probability)

        return probability, sample

    def sample_visible(self, hidden):

        mean = self.visible_mean(hidden)

        sample = mean + torch.randn_like(mean)

        return mean, sample

    def transform(self, visible):

        return self.hidden_probability(visible)


rbm = GaussianBernoulliRBM(
    N_VISIBLE,
    N_HIDDEN
).to(DEVICE)

print("\nRBM created.")
print("Visible neurons:", N_VISIBLE)
print("Hidden neurons:", N_HIDDEN)


# ==========================================
# 9. RBM TRAINING - CD1
# ==========================================

def train_rbm(
    model,
    X,
    epochs=30,
    batch_size=256,
    learning_rate=0.001
):

    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True
    )

    history = []

    model.train()

    for epoch in range(epochs):

        total_loss = 0
        total_samples = 0

        for (v0,) in loader:

            v0 = v0.to(DEVICE)

            ph0, h0 = model.sample_hidden(v0)

            _, v1 = model.sample_visible(h0)

            ph1 = model.hidden_probability(v1)

            count = v0.size(0)

            with torch.no_grad():

                model.W.add_(
                    learning_rate *
                    (
                        torch.matmul(v0.T, ph0)
                        - torch.matmul(v1.T, ph1)
                    ) / count
                )

                model.visible_bias.add_(
                    learning_rate *
                    torch.mean(v0 - v1, dim=0)
                )

                model.hidden_bias.add_(
                    learning_rate *
                    torch.mean(ph0 - ph1, dim=0)
                )

            loss = torch.mean((v0 - v1) ** 2).item()

            total_loss += loss * count
            total_samples += count

        epoch_loss = total_loss / total_samples

        history.append(epoch_loss)

        print(
            f"Epoch {epoch + 1}/30 "
            f"Loss: {epoch_loss:.6f}"
        )

    return history


print("\nStarting RBM training...")

training_history = train_rbm(
    rbm,
    X_train_hybrid,
    epochs=30,
    batch_size=256,
    learning_rate=0.001
)


# ==========================================
# 10. EXTRACT HIDDEN FEATURES
# ==========================================

def extract_rbm_features(model, X, batch_size=1024):

    model.eval()

    features = []

    with torch.no_grad():

        for start in range(0, len(X), batch_size):

            batch = torch.tensor(
                X[start:start + batch_size],
                dtype=torch.float32
            ).to(DEVICE)

            hidden = model.transform(batch)

            features.append(hidden.cpu().numpy())

    return np.vstack(features)


H_train = extract_rbm_features(
    rbm,
    X_train_hybrid
)

H_test = extract_rbm_features(
    rbm,
    X_test_hybrid
)

print("RBM hidden training:", H_train.shape)
print("RBM hidden testing:", H_test.shape)

assert H_train.shape[1] == 64
assert H_test.shape[1] == 64


# ==========================================
# 11. LOGISTIC REGRESSION CLASSIFIER
# ==========================================

classifier = LogisticRegression(
    class_weight="balanced",
    max_iter=2000,
    solver="liblinear",
    random_state=42
)

classifier.fit(H_train, y_train)

print("\nLogistic Regression trained.")


# ==========================================
# 12. MODEL EVALUATION
# ==========================================

y_pred = classifier.predict(H_test)

y_prob = classifier.predict_proba(H_test)[:, 1]

metrics = {
    "Model": "Quantum-Assisted RBM",
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "F1": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
    "PR-AUC": average_precision_score(y_test, y_prob)
}

print("\nMODEL PERFORMANCE")
print("=" * 50)

for name, value in metrics.items():
    print(name, ":", value)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ==========================================
# 13. SAVE NEW MODEL ARTIFACTS
# ==========================================

torch.save(
    {
        "state_dict": rbm.state_dict(),
        "n_visible": N_VISIBLE,
        "n_hidden": N_HIDDEN,
        "n_qubits": N_QUBITS,
        "epochs": 30,
        "batch_size": 256,
        "learning_rate": 0.001
    },
    MODEL_PATH / "quantum_rbm_new.pth"
)

joblib.dump(
    classifier,
    MODEL_PATH / "quantum_rbm_classifier_new.pkl"
)

joblib.dump(
    pca,
    MODEL_PATH / "quantum_pca_new.pkl"
)

quantum_config = {
    "simulator": "default.qubit",
    "number_of_qubits": 4,
    "embedding": "AngleEmbedding",
    "rotation": "Y",
    "entanglement": "CNOT",
    "measurement": "PauliZ expectation",
    "quantum_trainable_parameters": False,
    "original_features": 30,
    "quantum_features": 4,
    "hybrid_features": 34,
    "rbm_hidden_features": 64
}

with open(
    MODEL_PATH / "quantum_config_new.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        quantum_config,
        file,
        indent=4
    )

with open(
    MODEL_PATH / "quantum_feature_config_new.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        {
            "feature_names": feature_names,
            "original_feature_count": 30,
            "pca_components": 4,
            "quantum_feature_count": 4,
            "hybrid_feature_count": 34,
            "angle_encoding": "pi * tanh(PCA output)"
        },
        file,
        indent=4
    )

pd.DataFrame([metrics]).to_csv(
    RESULT_PATH / "quantum_rbm_new_metrics.csv",
    index=False
)

pd.DataFrame({
    "Epoch": range(1, len(training_history) + 1),
    "Reconstruction_MSE": training_history
}).to_csv(
    RESULT_PATH / "quantum_rbm_new_training_history.csv",
    index=False
)

print("\nAll new Quantum RBM artifacts saved successfully.")

print("RBM:", MODEL_PATH / "quantum_rbm_new.pth")
print("PCA:", MODEL_PATH / "quantum_pca_new.pkl")
print("Classifier:", MODEL_PATH / "quantum_rbm_classifier_new.pkl")
print("Configuration:", MODEL_PATH / "quantum_config_new.json")
