import random
import uuid
from datetime import datetime, timedelta
from faker import Faker
import pandas as pd
import json
import os

fake = Faker("en_IN")

BANKS = [
    "SBI", "HDFC", "ICICI", "AXIS", "KOTAK",
    "PNB", "BOB", "CANARA", "IDFC", "YES"
]

FAILURE_CODES = {
    "INSUFFICIENT_FUNDS": "Your account does not have enough balance.",
    "BANK_TIMEOUT": "Bank server did not respond in time.",
    "INVALID_VPA": "The UPI ID entered is invalid or does not exist.",
    "TRANSACTION_LIMIT_EXCEEDED": "Amount exceeds your daily UPI transaction limit.",
    "SUSPECTED_FRAUD": "Transaction blocked due to suspicious activity.",
    "ACCOUNT_BLOCKED": "Your account has been temporarily blocked.",
    "NETWORK_ERROR": "Network failure during transaction processing.",
    "BENEFICIARY_BANK_DOWN": "Recipient's bank is currently unavailable.",
}

FRAUD_PATTERNS = [
    "velocity",        # many txns in short time
    "large_amount",    # unusually large single txn
    "new_vpa",         # sending to unknown VPA first time
    "round_amount",    # suspiciously round numbers
    "odd_hours",       # transactions at 2-4 AM
    "mule_account",    # same receiver getting from many senders
]


def generate_vpa(name: str, bank: str) -> str:
    clean = name.lower().replace(" ", "")[:8]
    suffix = random.choice(["@upi", f"@{bank.lower()}", "@okaxis", "@okhdfcbank", "@oksbi"])
    return f"{clean}{random.randint(1, 99)}{suffix}"


def generate_transaction(
    payer_vpa: str = None,
    payee_vpa: str = None,
    force_fraud: bool = False,
    force_failure: bool = False,
    fraud_pattern: str = None,
) -> dict:

    payer_name = fake.name()
    payee_name = fake.name()
    payer_bank = random.choice(BANKS)
    payee_bank = random.choice(BANKS)

    payer_vpa = payer_vpa or generate_vpa(payer_name, payer_bank)
    payee_vpa = payee_vpa or generate_vpa(payee_name, payee_bank)

    # Amount logic
    if force_fraud and fraud_pattern == "large_amount":
        amount = round(random.uniform(90000, 200000), 2)
    elif force_fraud and fraud_pattern == "round_amount":
        amount = random.choice([10000, 25000, 50000, 100000])
    else:
        amount = round(random.uniform(10, 50000), 2)

    # Timestamp logic
    if force_fraud and fraud_pattern == "odd_hours":
        hour = random.randint(1, 4)
    else:
        hour = random.randint(8, 22)

    now = datetime.now()
    timestamp = now.replace(
        hour=hour,
        minute=random.randint(0, 59),
        second=random.randint(0, 59)
    ) - timedelta(days=random.randint(0, 30))

    # Status logic
    if force_fraud:
        status = "BLOCKED"
        failure_code = "SUSPECTED_FRAUD"
    elif force_failure:
        failure_code = random.choice([k for k in FAILURE_CODES if k != "SUSPECTED_FRAUD"])
        status = "FAILED"
    else:
        status = random.choices(
            ["SUCCESS", "FAILED", "BLOCKED"],
            weights=[75, 20, 5]
        )[0]
        failure_code = None
        if status == "FAILED":
            failure_code = random.choice([k for k in FAILURE_CODES if k != "SUSPECTED_FRAUD"])
        elif status == "BLOCKED":
            failure_code = "SUSPECTED_FRAUD"

    return {
        "txn_id": str(uuid.uuid4()),
        "timestamp": timestamp.isoformat(),
        "payer_name": payer_name,
        "payer_vpa": payer_vpa,
        "payer_bank": payer_bank,
        "payee_name": payee_name,
        "payee_vpa": payee_vpa,
        "payee_bank": payee_bank,
        "amount": amount,
        "status": status,
        "failure_code": failure_code,
        "failure_reason": FAILURE_CODES.get(failure_code, None),
        "fraud_pattern": fraud_pattern if force_fraud else None,
        "device_id": fake.uuid4(),
        "ip_address": fake.ipv4(),
        "location": fake.city() + ", " + fake.state(),
    }


def generate_velocity_cluster(payer_vpa: str) -> list:
    """Simulates a mule/fraud account doing rapid-fire transactions."""
    txns = []
    base_time = datetime.now() - timedelta(minutes=random.randint(5, 15))
    for i in range(random.randint(6, 12)):
        txn = generate_transaction(
            payer_vpa=payer_vpa,
            force_fraud=True,
            fraud_pattern="velocity"
        )
        txn["timestamp"] = (base_time + timedelta(minutes=i)).isoformat()
        txns.append(txn)
    return txns


def generate_dataset(n_normal: int = 200, n_fraud: int = 50) -> pd.DataFrame:
    transactions = []

    # Normal transactions
    for _ in range(n_normal):
        transactions.append(generate_transaction())

    # Fraud: velocity clusters
    for _ in range(5):
        fraudster_vpa = generate_vpa(fake.name(), random.choice(BANKS))
        transactions.extend(generate_velocity_cluster(fraudster_vpa))

    # Fraud: large amounts
    for _ in range(10):
        transactions.append(generate_transaction(
            force_fraud=True, fraud_pattern="large_amount"
        ))

    # Fraud: odd hours
    for _ in range(10):
        transactions.append(generate_transaction(
            force_fraud=True, fraud_pattern="odd_hours"
        ))

    # Fraud: round amounts
    for _ in range(10):
        transactions.append(generate_transaction(
            force_fraud=True, fraud_pattern="round_amount"
        ))

    # Forced failures (legitimate, not fraud)
    for _ in range(30):
        transactions.append(generate_transaction(force_failure=True))

    random.shuffle(transactions)
    return pd.DataFrame(transactions)


if __name__ == "__main__":
    print("Generating UPI transaction dataset...")
    df = generate_dataset(n_normal=200, n_fraud=50)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/transactions.csv", index=False)
    df.to_json("data/transactions.json", orient="records", indent=2)

    print(f"Total transactions generated: {len(df)}")
    print(f"\nStatus breakdown:")
    print(df["status"].value_counts())
    print(f"\nFraud patterns:")
    print(df["fraud_pattern"].value_counts())
    print(f"\nSample transaction:")
    print(json.dumps(df.iloc[0].to_dict(), indent=2, default=str))
    print("\nSaved to data/transactions.csv and data/transactions.json")