# 🛡️ QuantumGuard – Quantum-Fraud-Detection

### AI-Powered Credit Card Fraud Detection Using Quantum-Assisted Restricted Boltzmann Machines

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen)](https://quantumguard-fraud-intelligence.onrender.com)
[![Backend API](https://img.shields.io/badge/API-FastAPI-009688)](https://quantum-fraud-detection-sn2g.onrender.com/docs)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Frontend](https://img.shields.io/badge/Frontend-HTML%20%7C%20CSS%20%7C%20JavaScript-orange)](https://developer.mozilla.org/)

## 🌐 Live Application

**Live Website:** https://quantumguard-fraud-intelligence.onrender.com

**Backend API Documentation:** https://quantum-fraud-detection-sn2g.onrender.com/docs

**GitHub Repository:** https://github.com/soniyashaik29/Quantum-Fraud-Detection

---

## 📌 Project Overview

QuantumGuard is an AI-powered credit card fraud detection web application designed to identify potentially fraudulent financial transactions using multiple machine learning and quantum-assisted learning models.

The system integrates four predictive models into a single platform to analyze transaction features, display prediction results, calculate fraud probabilities, and store transaction records in MongoDB.

The project explores the application of quantum-assisted machine learning alongside classical machine learning techniques for financial fraud detection.

## 🎯 Project Objectives

- Detect potentially fraudulent credit card transactions.
- Compare predictions from multiple machine learning models.
- Explore quantum-assisted Restricted Boltzmann Machine techniques.
- Provide an interactive fraud detection dashboard.
- Store and retrieve transaction records using MongoDB.
- Build a complete web application with a deployed backend and frontend.

## ✨ Key Features

- Interactive fraud intelligence dashboard.
- Input form supporting all 30 transaction features.
- Four-model prediction system.
- Fraud probability visualization through prediction results.
- Transaction history retrieved from MongoDB.
- Automatic transaction storage.
- Dashboard statistics for transaction monitoring.
- REST API integration using FastAPI.
- Publicly deployed frontend and backend.

## 🧠 Machine Learning Models

The application integrates four models:

| Model | Category | Purpose |
|---|---|---|
| Random Forest | Classical ML | Transaction classification |
| XGBoost | Classical ML | Gradient boosting-based fraud prediction |
| Classical RBM | Deep Learning | Restricted Boltzmann Machine-based classification |
| Quantum-Assisted RBM | Hybrid Quantum ML | Quantum-assisted feature processing with an RBM classifier |

Each model independently analyzes transaction data and returns its prediction and fraud probability.

**Note:** The models are experimental and require further validation using appropriate test datasets before making real-world performance claims.

## 🏗️ System Architecture

```text
              USER
                |
                v
       QUANTUMGUARD FRONTEND
          HTML / CSS / JS
                |
                v
          FASTAPI BACKEND
                |
        Transaction Features
                |
                v
       MACHINE LEARNING LAYER
                |
       +--------+--------+
       |        |        |
       v        v        v
   Random    XGBoost   Classical
   Forest               RBM
       |        |        |
       +--------+--------+
                |
                v
        Quantum-Assisted
              RBM
                |
                v
       Prediction Results
                |
                v
          MongoDB Atlas
                |
                v
      Transaction History
                |
                v
        FRONTEND DASHBOARD
```

## 🛠️ Technologies Used

### Frontend
- HTML5
- CSS3
- JavaScript

### Backend
- Python
- FastAPI
- Uvicorn
- Pydantic

### Machine Learning and Quantum Computing
- NumPy
- Pandas
- Scikit-learn
- XGBoost
- PyTorch
- PennyLane
- Joblib

### Database
- MongoDB Atlas
- PyMongo

### Deployment and Development
- Git
- GitHub
- Render
- VS Code

## 📂 Project Structure

```text
Quantum-Fraud-Detection/
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   └── routes.py
│   │
│   ├── database/
│   │   ├── connection.py
│   │   ├── database.py
│   │   └── operations.py
│   │
│   ├── ml/
│   │   ├── __init__.py
│   │   ├── model_loader.py
│   │   └── predict.py
│   │
│   ├── quantum/
│   │   ├── __init__.py
│   │   ├── classical_rbm_predict.py
│   │   ├── quantum_predict.py
│   │   └── train_quantum_rbm.py
│   │
│   ├── requirements.txt
│   └── .env
│
├── frontend/
│   ├── index.html
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
│
├── dataset/
├── notebooks/
├── results/
├── saved_models/
├── tests/
└── README.md
```

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/soniyashaik29/Quantum-Fraud-Detection.git
```

```bash
cd Quantum-Fraud-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv quantumguard
```

Activate the environment on Windows:

```bash
quantumguard\Scripts\activate
```

### 3. Install Backend Dependencies

```bash
cd backend
```

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file inside the `backend` folder.

Add the following configuration:

```env
MONGO_URI=your_mongodb_connection_string
DATABASE_NAME=your_database_name
```

Replace the placeholder values with your own MongoDB Atlas connection details.

**Important:** Never upload your actual `.env` file, database credentials, or secret keys to GitHub.

### 5. Start the Backend Server

Run this command from the `backend` directory:

```bash
uvicorn app.main:app --reload
```

Backend URL:

```text
http://127.0.0.1:8000
```

API Documentation:

```text
http://127.0.0.1:8000/docs
```

### 6. Run the Frontend

Open the `frontend` folder in Visual Studio Code.

Open `index.html` using the VS Code Live Server extension.

The frontend communicates with the configured FastAPI backend.

## 🔌 API Endpoints

The application provides the following REST API endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Backend health check |
| POST | `/api/predict` | Analyze a transaction |
| GET | `/api/transactions` | Retrieve transaction history |

### Example Prediction Request

```json
{
  "features": {
    "Time": 0,
    "V1": 0,
    "V2": 0,
    "V3": 0,
    "V4": 0,
    "V5": 0,
    "V6": 0,
    "V7": 0,
    "V8": 0,
    "V9": 0,
    "V10": 0,
    "V11": 0,
    "V12": 0,
    "V13": 0,
    "V14": 0,
    "V15": 0,
    "V16": 0,
    "V17": 0,
    "V18": 0,
    "V19": 0,
    "V20": 0,
    "V21": 0,
    "V22": 0,
    "V23": 0,
    "V24": 0,
    "V25": 0,
    "V26": 0,
    "V27": 0,
    "V28": 0,
    "Amount": 0
  }
}
```

This is an example request for API integration testing, not a representative real-world transaction.

## 📊 Prediction Output

The API returns individual prediction results from the integrated models, along with database storage information.

The frontend displays:

- Model name
- Prediction result
- Fraud probability
- Model availability or error status
- Transaction storage confirmation

## ☁️ Deployment

The project is deployed using Render.

### Frontend – Render Static Site

https://quantumguard-fraud-intelligence.onrender.com

### Backend – Render Web Service

https://quantum-fraud-detection-sn2g.onrender.com

### Database – MongoDB Atlas

MongoDB Atlas is used to store and retrieve transaction records.

## 🔬 Experimental Considerations

QuantumGuard is an academic and experimental project.

The predictions produced by the four models may differ because they use different learning approaches.

A successful API response confirms that the application integration is working; it does not establish predictive accuracy.

Further evaluation should include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC
- False Positive Rate
- False Negative Rate

The models should be evaluated using suitable held-out data and appropriate fraud-class imbalance handling.

## 🚀 Future Enhancements

- Improve fraud detection performance through model optimization.
- Perform detailed comparative evaluation of all four models.
- Add interactive prediction visualizations.
- Implement real-time transaction monitoring.
- Improve model explainability.
- Introduce user authentication and role-based access.
- Explore more advanced quantum machine learning techniques.
- Improve dashboard reporting and analytics.

## 👩‍💻 Developer

**Soniya Shaik**

B.Tech – Computer Science and Engineering (AI & ML)

GitHub: [soniyashaik29](https://github.com/soniyashaik29)

LinkedIn: [Connect with me](https://www.linkedin.com/)

## 📜 Disclaimer

This project is developed for academic, educational, and research purposes.

It is not a certified financial fraud prevention system and should not be used as the sole basis for real financial decisions.

---

⭐ If you find this project interesting, consider starring the repository!

**QuantumGuard – Exploring AI and Quantum-Assisted Learning for Financial Fraud Detection.**
