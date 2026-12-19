
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Dict

from quantum.classical_rbm_predict import predict_classical_rbm
from quantum.quantum_predict import predict_quantum_rbm

from ml.model_loader import feature_names
from ml.predict import predict_transaction

from database.operations import (
    save_transaction,
    get_all_transactions
)

router = APIRouter()


class TransactionRequest(BaseModel):
    features: Dict[str, float]


@router.post("/predict")
def predict_fraud(request: TransactionRequest):

    try:
        # Validate transaction features
        if set(request.features.keys()) != set(feature_names):
            raise HTTPException(
                status_code=400,
                detail="Please provide all required transaction features."
            )

        # Random Forest and XGBoost predictions
        result = predict_transaction(request.features)

        # Classical RBM prediction
        try:
            rbm_input = [
                request.features[name]
                for name in feature_names
                if name != "Time"
            ]

            result["classical_rbm"] = predict_classical_rbm(
                rbm_input
            )

        except Exception as error:
            result["classical_rbm"] = {
                "status": "error",
                "message": str(error)
            }

        # Quantum-Assisted RBM prediction
        try:
            quantum_input = [
                request.features[name]
                for name in feature_names
            ]

            result["quantum_rbm"] = predict_quantum_rbm(
                quantum_input
            )

        except Exception as error:
            result["quantum_rbm"] = {
                "status": "error",
                "message": str(error)
            }

        # Save all prediction results to MongoDB
        saved_record = save_transaction(
            request.features,
            result
        )

        return {
            "status": "success",
            "predictions": result,
            "database": saved_record
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


@router.get("/transactions")
def get_transactions():

    try:
        transactions = get_all_transactions()

        return {
            "status": "success",
            "total_transactions": len(transactions),
            "transactions": transactions
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
