import json
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# ── Load transaction history for tool lookups ──────────────────────────────
def load_transactions() -> pd.DataFrame:
    try:
        return pd.read_csv("data/transactions.csv")
    except FileNotFoundError:
        return pd.DataFrame()


# ══════════════════════════════════════════════════════════════════════════════
# TOOLS — these are what the agent "thinks with"
# ══════════════════════════════════════════════════════════════════════════════

@tool
def check_velocity(payer_vpa: str) -> str:
    """
    Check how many transactions this VPA has made in the last 10 minutes.
    High velocity (6+ txns) is a strong fraud signal.
    """
    df = load_transactions()
    if df.empty:
        return "No transaction history available."

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    cutoff = datetime.now() - timedelta(minutes=10)

    recent = df[
        (df["payer_vpa"] == payer_vpa) &
        (df["timestamp"] >= cutoff)
    ]

    count = len(recent)
    total_amount = recent["amount"].sum() if not recent.empty else 0

    if count >= 6:
        risk = "HIGH"
    elif count >= 3:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return json.dumps({
        "payer_vpa": payer_vpa,
        "txn_count_last_10_min": count,
        "total_amount_last_10_min": round(total_amount, 2),
        "velocity_risk": risk
    })


@tool
def check_amount_anomaly(payer_vpa: str, amount: float) -> str:
    """
    Compare this transaction amount against the payer's historical average.
    Amount 5x above average is suspicious.
    """
    df = load_transactions()
    if df.empty:
        return "No transaction history available."

    history = df[df["payer_vpa"] == payer_vpa]

    if len(history) < 2:
        return json.dumps({
            "status": "insufficient_history",
            "message": "Not enough history to assess amount anomaly.",
            "amount": amount
        })

    avg = history["amount"].mean()
    max_seen = history["amount"].max()
    ratio = amount / avg if avg > 0 else 1

    if ratio >= 5:
        risk = "HIGH"
    elif ratio >= 2:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return json.dumps({
        "payer_vpa": payer_vpa,
        "current_amount": amount,
        "historical_avg": round(avg, 2),
        "historical_max": round(max_seen, 2),
        "amount_ratio": round(ratio, 2),
        "amount_risk": risk
    })


@tool
def check_odd_hours(timestamp: str) -> str:
    """
    Check if the transaction is happening at unusual hours (1 AM - 4 AM IST).
    Fraud transactions often happen when users are asleep.
    """
    try:
        dt = datetime.fromisoformat(timestamp)
    except Exception:
        dt = datetime.now()

    hour = dt.hour

    if 1 <= hour <= 4:
        risk = "HIGH"
        message = f"Transaction at {hour:02d}:00 AM — high-risk window (1-4 AM)."
    elif hour == 0 or hour == 5:
        risk = "MEDIUM"
        message = f"Transaction at odd hour ({hour:02d}:00)."
    else:
        risk = "LOW"
        message = f"Transaction at {hour:02d}:00 — normal hours."

    return json.dumps({
        "hour": hour,
        "odd_hours_risk": risk,
        "message": message
    })


@tool
def check_round_amount(amount: float) -> str:
    """
    Check if amount is suspiciously round (10000, 25000, 50000 etc).
    Fraudsters often test accounts with round numbers.
    """
    round_amounts = [500, 1000, 2000, 5000, 10000, 25000, 50000, 100000]
    is_round = amount in round_amounts or (amount % 1000 == 0 and amount >= 5000)

    return json.dumps({
        "amount": amount,
        "is_round_amount": is_round,
        "round_amount_risk": "MEDIUM" if is_round else "LOW"
    })


@tool
def check_known_fraud_vpa(payer_vpa: str) -> str:
    """
    Check if this VPA has prior BLOCKED or SUSPECTED_FRAUD transactions.
    """
    df = load_transactions()
    if df.empty:
        return "No history available."

    history = df[df["payer_vpa"] == payer_vpa]
    fraud_txns = history[history["status"] == "BLOCKED"]
    count = len(fraud_txns)

    return json.dumps({
        "payer_vpa": payer_vpa,
        "total_transactions": len(history),
        "prior_fraud_blocks": count,
        "prior_fraud_risk": "HIGH" if count > 0 else "LOW"
    })


# ══════════════════════════════════════════════════════════════════════════════
# AGENT SETUP
# ══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are UPI-Guard, an AI fraud detection agent for a payments platform.

Your job is to analyze UPI transactions and return a structured fraud verdict.

You have access to these tools:
- check_velocity: how many txns in last 10 min from this VPA
- check_amount_anomaly: is this amount unusual for this payer
- check_odd_hours: is this transaction at a suspicious time
- check_round_amount: is this a suspiciously round amount
- check_known_fraud_vpa: has this VPA been blocked before

ALWAYS use at least 3 tools before giving a verdict.

Your final response MUST be a valid JSON object in this exact format:
{
  "verdict": "SAFE" | "SUSPICIOUS" | "BLOCKED",
  "confidence": 0.0 to 1.0,
  "risk_score": 0 to 100,
  "reasons": ["reason 1", "reason 2"],
  "recommendation": "one line action to take",
  "signals": {
    "velocity_risk": "LOW|MEDIUM|HIGH",
    "amount_risk": "LOW|MEDIUM|HIGH",
    "odd_hours_risk": "LOW|MEDIUM|HIGH",
    "prior_fraud_risk": "LOW|MEDIUM|HIGH"
  }
}

Verdict rules:
- SAFE: risk_score < 30
- SUSPICIOUS: risk_score 30-69
- BLOCKED: risk_score >= 70

Do not add any text outside the JSON in your final response."""


def build_agent():
    llm = ChatOllama(model="mistral", temperature=0)
    tools = [
        check_velocity,
        check_amount_anomaly,
        check_odd_hours,
        check_round_amount,
        check_known_fraud_vpa,
    ]
    return create_react_agent(llm, tools)


def analyze_transaction(txn: dict) -> dict:
    """
    Run the fraud agent on a single transaction.
    Returns structured verdict dict.
    """
    agent = build_agent()

    user_message = f"""
Analyze this UPI transaction for fraud:

Transaction ID: {txn.get('txn_id')}
Payer VPA: {txn.get('payer_vpa')}
Payee VPA: {txn.get('payee_vpa')}
Amount: ₹{txn.get('amount')}
Timestamp: {txn.get('timestamp')}
Payer Bank: {txn.get('payer_bank')}
Payee Bank: {txn.get('payee_bank')}
Location: {txn.get('location')}

Use your tools to check velocity, amount anomaly, timing, and fraud history.
Then give me your verdict as JSON.
"""

    result = agent.invoke({
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_message)
        ]
    })

    # Extract final message
    final_message = result["messages"][-1].content

    # Parse JSON verdict
    try:
        # Handle case where model wraps JSON in markdown
        if "```json" in final_message:
            final_message = final_message.split("```json")[1].split("```")[0]
        elif "```" in final_message:
            final_message = final_message.split("```")[1].split("```")[0]

        verdict = json.loads(final_message.strip())
    except json.JSONDecodeError:
        verdict = {
            "verdict": "SUSPICIOUS",
            "confidence": 0.5,
            "risk_score": 50,
            "reasons": ["Could not parse agent response — flagged for manual review"],
            "recommendation": "Manual review required",
            "signals": {},
            "raw_response": final_message
        }

    verdict["txn_id"] = txn.get("txn_id")
    verdict["payer_vpa"] = txn.get("payer_vpa")
    verdict["amount"] = txn.get("amount")
    verdict["timestamp"] = txn.get("timestamp")

    return verdict


# ══════════════════════════════════════════════════════════════════════════════
# TEST RUN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import pandas as pd

    df = pd.read_csv("data/transactions.csv")

    # Test 1: a normal transaction
    normal_txn = df[df["status"] == "SUCCESS"].iloc[0].to_dict()
    print("=" * 60)
    print("TEST 1 — Normal transaction")
    print("=" * 60)
    result = analyze_transaction(normal_txn)
    print(json.dumps(result, indent=2))

    # Test 2: a blocked/fraud transaction
    fraud_txn = df[df["status"] == "BLOCKED"].iloc[0].to_dict()
    print("\n" + "=" * 60)
    print("TEST 2 — Fraud transaction")
    print("=" * 60)
    result = analyze_transaction(fraud_txn)
    print(json.dumps(result, indent=2))