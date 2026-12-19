
from datetime import datetime, timezone

from database.connection import transactions_collection


def save_transaction(transaction_data, prediction_result):
    record = {
        "transaction_data": transaction_data,
        "prediction_result": prediction_result,
        "created_at": datetime.now(timezone.utc)
    }

    result = transactions_collection.insert_one(record)

    return {
        "message": "Transaction saved successfully",
        "transaction_id": str(result.inserted_id)
    }


def get_all_transactions():
    transactions = list(
        transactions_collection.find().sort("_id", -1)
    )

    for transaction in transactions:
        transaction["_id"] = str(transaction["_id"])

    return transactions
