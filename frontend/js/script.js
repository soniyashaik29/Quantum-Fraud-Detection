
// ==========================================
// QUANTUM-FRAUD-DETECTION
// Frontend and FastAPI Integration
// ==========================================

const API_URL = "https://quantum-fraud-detection-sn2g.onrender.com/api";

// All 30 transaction features
const featureNames = [
    "Time",
    "V1", "V2", "V3", "V4", "V5",
    "V6", "V7", "V8", "V9", "V10",
    "V11", "V12", "V13", "V14", "V15",
    "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25",
    "V26", "V27", "V28",
    "Amount"
];


// ==========================================
// 1. INITIALIZE DASHBOARD
// ==========================================

document.addEventListener("DOMContentLoaded", () => {

    displayCurrentDate();
    createFeatureInputs();
    loadTransactions();

    document
        .getElementById("transactionForm")
        .addEventListener("submit", analyzeTransaction);

    document
        .getElementById("refreshTransactions")
        .addEventListener("click", loadTransactions);

});


// ==========================================
// 2. DISPLAY CURRENT DATE
// ==========================================

function displayCurrentDate() {

    const dateElement = document.getElementById("currentDate");

    dateElement.textContent = new Date().toLocaleDateString(
        "en-IN",
        {
            day: "numeric",
            month: "long",
            year: "numeric"
        }
    );

}


// ==========================================
// 3. CREATE 30 FEATURE INPUTS
// ==========================================

function createFeatureInputs() {

    const container = document.getElementById("featureInputs");

    container.innerHTML = "";

    featureNames.forEach((feature) => {

        const wrapper = document.createElement("div");
        wrapper.className = "feature-input";

        const label = document.createElement("label");
        label.textContent = feature;
        label.htmlFor = `feature-${feature}`;

        const input = document.createElement("input");

        input.type = "number";
        input.step = "any";
        input.required = true;
        input.value = "0";
        input.id = `feature-${feature}`;
        input.name = feature;

        wrapper.appendChild(label);
        wrapper.appendChild(input);

        container.appendChild(wrapper);

    });

}


// ==========================================
// 4. ANALYZE TRANSACTION
// ==========================================

async function analyzeTransaction(event) {

    event.preventDefault();

    const button = document.getElementById("analyzeButton");
    const resultContainer = document.getElementById("predictionResult");
    const resultContent = document.getElementById("predictionContent");

    button.disabled = true;
    button.textContent = "Analyzing Transaction...";

    resultContainer.classList.add("hidden");

    try {

        const features = {};

        for (const feature of featureNames) {

            const input = document.getElementById(`feature-${feature}`);
            const value = input.value.trim();

            if (value === "" || !Number.isFinite(Number(value))) {
                throw new Error(`Please enter a valid value for ${feature}`);
            }

            features[feature] = Number(value);

        }

        const response = await fetch(`${API_URL}/predict`, {

            method: "POST",

            headers: {
                "Content-Type": "application/json",
                "Accept": "application/json"
            },

            body: JSON.stringify({
                features: features
            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Prediction request failed");
        }

        displayPrediction(data);

        resultContainer.classList.remove("hidden");

        await loadTransactions();

    }

    catch (error) {

        resultContainer.classList.remove("hidden");
        resultContent.innerHTML = "";

        const errorMessage = document.createElement("p");
        errorMessage.className = "fraud";
        errorMessage.textContent = error.message;

        resultContent.appendChild(errorMessage);

        console.error("Prediction error:", error);

    }

    finally {

        button.disabled = false;
        button.textContent = "Analyze Transaction";

    }

}


// ==========================================
// 5. DISPLAY FOUR MODEL PREDICTIONS
// ==========================================

function displayPrediction(data) {

    const container = document.getElementById("predictionContent");

    container.innerHTML = "";

    const predictions = data.predictions || {};

    const models = [
        {
            key: "random_forest",
            name: "Random Forest"
        },
        {
            key: "xgboost",
            name: "XGBoost"
        },
        {
            key: "classical_rbm",
            name: "Classical RBM"
        },
        {
            key: "quantum_rbm",
            name: "Quantum-Assisted RBM"
        }
    ];

    models.forEach((model) => {

        const result = predictions[model.key];

        const item = document.createElement("div");
        item.className = "prediction-item";

        const modelName = document.createElement("strong");
        modelName.textContent = model.name;

        const prediction = document.createElement("span");

        if (!result) {

            prediction.textContent = "Prediction unavailable";
            prediction.className = "fraud";

        }

        else if (result.status === "error") {

            prediction.textContent =
                `Unavailable: ${result.message}`;

            prediction.className = "fraud";

        }

        else {

            const isFraud = result.prediction === 1;

            const resultText =
                result.result || result.status || "Unknown";

            prediction.className =
                isFraud ? "fraud" : "legitimate";

            prediction.textContent =
                `${resultText} | Fraud Probability: ${
                    (result.fraud_probability * 100).toFixed(2)
                }%`;

        }

        item.appendChild(modelName);
        item.appendChild(prediction);

        container.appendChild(item);

    });

    // Experimental model information
    const note = document.createElement("p");

    note.textContent =
        "Note: Classical RBM and Quantum-Assisted RBM are experimental models. Further validation and precision improvements are required.";

    note.style.marginTop = "12px";
    note.style.fontSize = "12px";

    container.appendChild(note);

    // MongoDB save confirmation
    if (data.database && data.database.transaction_id) {

        const savedMessage = document.createElement("p");

        savedMessage.className = "legitimate";
        savedMessage.style.marginTop = "15px";

        savedMessage.textContent =
            `Transaction saved successfully. ID: ${data.database.transaction_id}`;

        container.appendChild(savedMessage);

    }

}


// ==========================================
// 6. LOAD TRANSACTION HISTORY
// ==========================================

async function loadTransactions() {

    const table = document.getElementById("transactionTable");

    try {

        const response = await fetch(`${API_URL}/transactions`);

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Unable to load transactions");
        }

        const transactions = Array.isArray(data.transactions)
            ? data.transactions
            : [];

        table.innerHTML = "";

        if (transactions.length === 0) {

            const row = document.createElement("tr");
            const cell = document.createElement("td");

            cell.colSpan = 6;
            cell.textContent = "No transactions found.";

            row.appendChild(cell);
            table.appendChild(row);

        }

        transactions.forEach((transaction) => {

            const row = document.createElement("tr");

            const result = transaction.prediction_result || {};

            // Transaction ID
            const idCell = document.createElement("td");
            idCell.textContent = transaction._id || "N/A";

            // Random Forest
            const rfCell = createPredictionCell(
                result.random_forest
            );

            // XGBoost
            const xgbCell = createPredictionCell(
                result.xgboost
            );

            // Classical RBM
            const rbmCell = createPredictionCell(
                result.classical_rbm
            );

            // Quantum-Assisted RBM
            const quantumCell = createPredictionCell(
                result.quantum_rbm
            );

            // Date and time
            const dateCell = document.createElement("td");

            dateCell.textContent = transaction.created_at
                ? new Date(transaction.created_at).toLocaleString("en-IN")
                : "N/A";

            row.appendChild(idCell);
            row.appendChild(rfCell);
            row.appendChild(xgbCell);
            row.appendChild(rbmCell);
            row.appendChild(quantumCell);
            row.appendChild(dateCell);

            table.appendChild(row);

        });

        updateStatistics(transactions);

    }

    catch (error) {

        console.error("Transaction loading error:", error);

        table.innerHTML = "";

        const row = document.createElement("tr");
        const cell = document.createElement("td");

        cell.colSpan = 6;

        cell.textContent =
            "Unable to load transactions. Check backend connection.";

        row.appendChild(cell);
        table.appendChild(row);

    }

}


// ==========================================
// 7. CREATE TRANSACTION PREDICTION CELL
// ==========================================

function createPredictionCell(result) {

    const cell = document.createElement("td");

    if (!result) {

        cell.textContent = "N/A";

    }

    else if (result.status === "error") {

        cell.textContent = "Unavailable";
        cell.className = "fraud";
        cell.title = result.message || "Prediction error";

    }

    else {

        cell.textContent =
            result.result || result.status || "N/A";

        cell.className =
            result.prediction === 1 ? "fraud" : "legitimate";

    }

    return cell;

}


// ==========================================
// 8. UPDATE DASHBOARD STATISTICS
// ==========================================

function updateStatistics(transactions) {

    let fraudCount = 0;
    let legitimateCount = 0;

    transactions.forEach((transaction) => {

        const predictions = transaction.prediction_result || {};

        // Use Random Forest and XGBoost for statistics.
        const results = [
            predictions.random_forest,
            predictions.xgboost
        ].filter(result =>
            result &&
            result.status !== "error" &&
            Number.isInteger(result.prediction)
        );

        if (results.some(result => result.prediction === 1)) {

            fraudCount++;

        }

        else if (results.length > 0) {

            legitimateCount++;

        }

    });

    const total = transactions.length;

    const fraudRate = total > 0
        ? ((fraudCount / total) * 100).toFixed(2)
        : "0.00";

    document.getElementById("totalTransactions").textContent = total;

    document.getElementById("fraudTransactions").textContent = fraudCount;

    document.getElementById("legitimateTransactions").textContent =
        legitimateCount;

    document.getElementById("fraudRate").textContent = `${fraudRate}%`;

}
