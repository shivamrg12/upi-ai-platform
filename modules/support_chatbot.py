import os
import json
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma

from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
import pandas as pd

# ══════════════════════════════════════════════════════════════════════════════
# KNOWLEDGE BASE — UPI failure codes and resolution steps
# This replaces scraping actual NPCI docs — same content, no copyright issues
# ══════════════════════════════════════════════════════════════════════════════

UPI_KNOWLEDGE_BASE = """
FAILURE CODE: INSUFFICIENT_FUNDS
Description: The payer's bank account does not have enough balance to complete the transaction.
Customer Message: Your payment failed because your account balance is too low.
Resolution Steps:
1. Check your account balance via your bank app or ATM.
2. Add money to your account via net banking or cash deposit.
3. Try the transaction again once your balance is sufficient.
4. If balance is showing incorrectly, contact your bank helpline.
Common Causes: Low balance, pending debits, or minimum balance requirements.

---

FAILURE CODE: BANK_TIMEOUT
Description: The bank server did not respond within the required time window.
Customer Message: Your payment timed out due to a bank server delay.
Resolution Steps:
1. Wait 10-15 minutes before retrying — the server may be temporarily overloaded.
2. Check if your bank is under scheduled maintenance (usually announced on bank website).
3. Try again during non-peak hours (avoid 10 AM - 12 PM and 5 PM - 7 PM).
4. If money was debited but payee did not receive, it will auto-refund in 2-3 business days.
Common Causes: Bank server overload, maintenance windows, or network congestion.

---

FAILURE CODE: INVALID_VPA
Description: The UPI Virtual Payment Address entered does not exist or is incorrectly formatted.
Customer Message: The UPI ID you entered is invalid or does not exist.
Resolution Steps:
1. Double-check the UPI ID spelling — even one character difference causes failure.
2. Confirm the UPI ID with the recipient directly.
3. Ask the recipient to share their QR code instead of typing the ID manually.
4. Ensure the UPI ID ends with a valid handle like @okaxis, @oksbi, @ybl, @paytm etc.
Common Causes: Typo in VPA, recipient closed their UPI account, or invalid bank handle.

---

FAILURE CODE: TRANSACTION_LIMIT_EXCEEDED
Description: The transaction amount exceeds the payer's daily UPI limit set by NPCI or their bank.
Customer Message: Your payment failed because it exceeds your daily UPI transaction limit.
Resolution Steps:
1. NPCI default limit is Rs 1,00,000 per day per UPI ID.
2. Check your remaining daily limit in your UPI app settings.
3. Split the payment into multiple transactions across days if needed.
4. Contact your bank to request a higher limit (some banks allow up to Rs 2,00,000).
5. For large payments consider NEFT or RTGS instead.
Common Causes: Multiple large transactions in one day, or bank-imposed lower limits.

---

FAILURE CODE: SUSPECTED_FRAUD
Description: The transaction was blocked by the fraud detection system due to suspicious activity patterns.
Customer Message: Your payment was blocked as a security precaution.
Resolution Steps:
1. Do not retry the transaction immediately — repeated attempts increase block duration.
2. Call your bank's fraud helpline to verify your identity and unblock.
3. If you did not initiate this transaction, report it immediately to your bank.
4. Change your UPI PIN immediately via your bank app.
5. File a complaint on NPCI's UDIR portal if unauthorized.
Common Causes: Unusual velocity, large amounts, odd-hour transactions, or flagged device.

---

FAILURE CODE: ACCOUNT_BLOCKED
Description: The payer's bank account has been temporarily blocked by the bank.
Customer Message: Your account is temporarily blocked. Please contact your bank.
Resolution Steps:
1. Contact your bank branch or customer care immediately.
2. Carry your Aadhaar and PAN for KYC re-verification.
3. Common reasons: failed login attempts, KYC expiry, or RBI directive.
4. Do not share OTP or PIN with anyone claiming to help unblock.
Common Causes: Multiple failed UPI PIN attempts, KYC not updated, or suspicious activity flag.

---

FAILURE CODE: NETWORK_ERROR
Description: A network connectivity issue interrupted the transaction.
Customer Message: Your payment failed due to a network error.
Resolution Steps:
1. Check your internet connection — switch between WiFi and mobile data.
2. Retry the transaction — network errors are usually temporary.
3. If money was debited, check transaction status in 30 minutes before raising a dispute.
4. Avoid transacting in areas with poor network coverage.
Common Causes: Weak internet signal, VPN interference, or network switching mid-transaction.

---

FAILURE CODE: BENEFICIARY_BANK_DOWN
Description: The recipient's bank server is unavailable.
Customer Message: Payment failed because the recipient's bank is currently down.
Resolution Steps:
1. Ask the recipient if their bank is under maintenance.
2. Try again after 30-60 minutes.
3. Ask recipient if they have an alternate UPI ID from a different bank.
4. If urgent, use IMPS via net banking instead.
Common Causes: Scheduled bank maintenance, RBI system updates, or bank server outage.

---

GENERAL UPI SAFETY TIPS
- Never share your UPI PIN with anyone — not even bank employees.
- NPCI or banks will never call asking for your UPI PIN or OTP.
- Always verify the payee VPA before confirming high-value transactions.
- Enable transaction limits in your UPI app for added safety.
- Report fraud immediately on 1930 (National Cybercrime Helpline).
- For disputes, raise a ticket via your UPI app within 30 days of transaction.
"""


# ══════════════════════════════════════════════════════════════════════════════
# VECTOR STORE SETUP
# ══════════════════════════════════════════════════════════════════════════════

def build_knowledge_base() -> Chroma:
    """Split KB into chunks and embed into ChromaDB."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["---", "\n\n", "\n"]
    )

    docs = splitter.create_documents([UPI_KNOWLEDGE_BASE])
    print(f"Knowledge base split into {len(docs)} chunks.")

    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory="knowledge_base/chroma_db"
    )

    print("ChromaDB built and persisted.")
    return vectorstore


def load_knowledge_base() -> Chroma:
    """Load existing ChromaDB if it exists, else build it."""
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    db_path = "knowledge_base/chroma_db"

    if os.path.exists(db_path):
        print("Loading existing ChromaDB...")
        return Chroma(
            persist_directory=db_path,
            embedding_function=embeddings
        )
    else:
        print("Building ChromaDB for first time...")
        return build_knowledge_base()


# ══════════════════════════════════════════════════════════════════════════════
# CHATBOT
# ══════════════════════════════════════════════════════════════════════════════

SUPPORT_SYSTEM_PROMPT = """You are PayAssist, a friendly UPI payment support agent.

Your job is to help customers understand why their payment failed and how to fix it.

Guidelines:
- Be empathetic and clear — customers are often frustrated when payments fail.
- Always explain what happened in simple non-technical language.
- Always give concrete step-by-step resolution steps.
- If it looks like fraud, be firm about security without being alarming.
- Keep responses concise — 3 to 5 sentences max, then bullet points.
- Never ask for UPI PIN, OTP, or passwords.
- Always end with: "Is there anything else I can help you with?"

Use the context provided from our knowledge base to answer accurately."""


def get_support_response(
    customer_query: str,
    transaction_context: dict = None,
    vectorstore: Chroma = None
) -> str:
    """
    Generate a support response for a customer query.
    Uses RAG to fetch relevant KB content.
    """
    if vectorstore is None:
        vectorstore = load_knowledge_base()

    # RAG — retrieve relevant chunks
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    relevant_docs = retriever.invoke(customer_query)
    kb_context = "\n\n".join([doc.page_content for doc in relevant_docs])

    # Build transaction context string
    txn_context_str = ""
    if transaction_context:
        txn_context_str = f"""
Customer's Transaction Details:
- Transaction ID: {transaction_context.get('txn_id', 'N/A')}
- Amount: ₹{transaction_context.get('amount', 'N/A')}
- Status: {transaction_context.get('status', 'N/A')}
- Failure Code: {transaction_context.get('failure_code', 'N/A')}
- Failure Reason: {transaction_context.get('failure_reason', 'N/A')}
- Timestamp: {transaction_context.get('timestamp', 'N/A')}
- Payer VPA: {transaction_context.get('payer_vpa', 'N/A')}
- Payee VPA: {transaction_context.get('payee_vpa', 'N/A')}
"""

    llm = ChatOllama(model="mistral", temperature=0.3)

    messages = [
        SystemMessage(content=SUPPORT_SYSTEM_PROMPT),
        HumanMessage(content=f"""
Knowledge Base Context:
{kb_context}

{txn_context_str}

Customer Query: {customer_query}

Please provide a helpful, empathetic response.
""")
    ]

    response = llm.invoke(messages)
    return response.content


# ══════════════════════════════════════════════════════════════════════════════
# INTERACTIVE CHAT LOOP
# ══════════════════════════════════════════════════════════════════════════════

def run_chat(transaction_context: dict = None):
    """Run an interactive support chat session."""
    print("\n" + "=" * 60)
    print("PayAssist — UPI Support Chatbot")
    print("Type 'exit' to quit")
    print("=" * 60)

    if transaction_context:
        print(f"\nTransaction loaded:")
        print(f"  ID     : {transaction_context.get('txn_id')}")
        print(f"  Amount : ₹{transaction_context.get('amount')}")
        print(f"  Status : {transaction_context.get('status')}")
        print(f"  Reason : {transaction_context.get('failure_reason', 'N/A')}")
        print()

    vectorstore = load_knowledge_base()

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("PayAssist: Thank you for contacting support. Have a great day!")
            break

        print("\nPayAssist: ", end="", flush=True)
        response = get_support_response(
            customer_query=user_input,
            transaction_context=transaction_context,
            vectorstore=vectorstore
        )
        print(response)
        print()


# ══════════════════════════════════════════════════════════════════════════════
# TEST RUN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    df = pd.read_csv("data/transactions.csv")
    failed_txn = df[df["status"] == "FAILED"].iloc[0].to_dict()

    print("\nTesting RAG response for a failed transaction...\n")
    response = get_support_response(
        customer_query="Why did my payment fail? What should I do?",
        transaction_context=failed_txn
    )
    print("PayAssist response:")
    print(response)

    print("\n" + "=" * 60)
    run_chat(transaction_context=failed_txn)