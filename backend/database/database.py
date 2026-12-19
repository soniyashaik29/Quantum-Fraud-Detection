
import os
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME")

client = MongoClient(MONGODB_URI)
db = client[DATABASE_NAME]

def test_connection():
    try:
        client.admin.command("ping")
        print("MongoDB Atlas connected successfully!")
        return True
    except Exception as e:
        print("MongoDB connection failed:", e)
        return False
def get_all_transactions():
    transactions = list(
        transactions_collection.find().sort("_id", -1)
    )

    for transaction in transactions:
        transaction["_id"] = str(transaction["_id"])

    return transaction