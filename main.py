import streamlit as st
import pandas as pd
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from modules.transaction_generator import generate_transaction, generate_dataset
from modules.fraud_agent import analyze_transaction
from modules.support_chatbot import get_support_response, load_knowledge_base

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="UPI AI Platform",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ UPI AI Platform")
st.caption("Fraud Detection + Customer Support — powered by Mistral via Ollama")

# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_data():
    if os.path.exists("data/transactions.csv"):
        return pd.read_csv("data/transactions.csv")
    return pd.DataFrame()

@st.cache_resource
def load_kb():
    return load_knowledge_base()

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3 = st.tabs([
    "📊 Transactions",
    "🔍 Fraud Detection",
    "💬 Support Chatbot"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — TRANSACTIONS
# ══════════════════════════════════════════════════════════════════════════════

with tab1:
    st.subheader("UPI Transaction Dashboard")

    df = load_data()

    if df.empty:
        st.warning("No transactions found. Generate dataset first.")
        if st.button("Generate Dataset"):
            with st.spinner("Generating 300 synthetic UPI transactions..."):
                df = generate_dataset(n_normal=200, n_fraud=50)
                os.makedirs("data", exist_ok=True)
                df.to_csv("data/transactions.csv", index=False)
                st.success(f"Generated {len(df)} transactions.")
                st.cache_data.clear()
                st.rerun()
    else:
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Transactions", len(df))
        col2.metric("Successful", len(df[df["status"] == "SUCCESS"]))
        col3.metric("Failed", len(df[df["status"] == "FAILED"]))
        col4.metric("Blocked (Fraud)", len(df[df["status"] == "BLOCKED"]))

        st.divider()

        # Filters
        col_a, col_b = st.columns(2)
        with col_a:
            status_filter = st.multiselect(
                "Filter by status",
                options=["SUCCESS", "FAILED", "BLOCKED"],
                default=["SUCCESS", "FAILED", "BLOCKED"]
            )
        with col_b:
            search_vpa = st.text_input("Search by VPA", placeholder="e.g. john12@oksbi")

        filtered = df[df["status"].isin(status_filter)]
        if search_vpa:
            filtered = filtered[
                filtered["payer_vpa"].str.contains(search_vpa, case=False, na=False) |
                filtered["payee_vpa"].str.contains(search_vpa, case=False, na=False)
            ]

        st.dataframe(
            filtered[[
                "txn_id", "payer_vpa", "payee_vpa",
                "amount", "status", "failure_code",
                "timestamp", "location"
            ]].head(100),
            use_container_width=True
        )

        st.caption(f"Showing {min(100, len(filtered))} of {len(filtered)} transactions")

        # Regenerate button
        if st.button("Regenerate Dataset"):
            with st.spinner("Regenerating..."):
                df = generate_dataset(n_normal=200, n_fraud=50)
                df.to_csv("data/transactions.csv", index=False)
                st.cache_data.clear()
                st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — FRAUD DETECTION
# ══════════════════════════════════════════════════════════════════════════════

with tab2:
    st.subheader("AI Fraud Detection Agent")
    st.caption("Powered by Mistral + LangGraph ReAct — reasons through 5 tools before verdict")

    df = load_data()

    if df.empty:
        st.warning("Generate transaction data first in the Transactions tab.")
    else:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("**Select a transaction to analyze**")

            mode = st.radio(
                "Pick transaction",
                ["Random SUCCESS", "Random FAILED", "Random BLOCKED", "Enter TXN ID"]
            )

            txn = None

            if mode == "Random SUCCESS":
                pool = df[df["status"] == "SUCCESS"]
                if not pool.empty:
                    txn = pool.sample(1).iloc[0].to_dict()

            elif mode == "Random FAILED":
                pool = df[df["status"] == "FAILED"]
                if not pool.empty:
                    txn = pool.sample(1).iloc[0].to_dict()

            elif mode == "Random BLOCKED":
                pool = df[df["status"] == "BLOCKED"]
                if not pool.empty:
                    txn = pool.sample(1).iloc[0].to_dict()

            elif mode == "Enter TXN ID":
                txn_id_input = st.text_input("Transaction ID")
                if txn_id_input:
                    match = df[df["txn_id"] == txn_id_input]
                    if not match.empty:
                        txn = match.iloc[0].to_dict()
                    else:
                        st.error("Transaction ID not found.")

            if txn:
                st.markdown("**Transaction details**")
                st.json({
                    "txn_id": txn.get("txn_id"),
                    "payer_vpa": txn.get("payer_vpa"),
                    "payee_vpa": txn.get("payee_vpa"),
                    "amount": f"₹{txn.get('amount')}",
                    "status": txn.get("status"),
                    "timestamp": txn.get("timestamp"),
                    "location": txn.get("location"),
                })

        with col2:
            st.markdown("**Agent verdict**")

            if txn and st.button("Run Fraud Analysis", type="primary"):
                with st.spinner("Agent is reasoning through tools... (30-60 sec)"):
                    try:
                        result = analyze_transaction(txn)

                        verdict = result.get("verdict", "UNKNOWN")
                        risk_score = result.get("risk_score", 0)
                        confidence = result.get("confidence", 0)

                        # Verdict badge
                        if verdict == "SAFE":
                            st.success(f"✅ VERDICT: {verdict}")
                        elif verdict == "SUSPICIOUS":
                            st.warning(f"⚠️ VERDICT: {verdict}")
                        else:
                            st.error(f"🚫 VERDICT: {verdict}")

                        # Metrics
                        m1, m2 = st.columns(2)
                        m1.metric("Risk Score", f"{risk_score}/100")
                        m2.metric("Confidence", f"{int(confidence * 100)}%")

                        # Signals
                        st.markdown("**Risk signals**")
                        signals = result.get("signals", {})
                        for signal, level in signals.items():
                            if level == "HIGH":
                                st.error(f"🔴 {signal}: {level}")
                            elif level == "MEDIUM":
                                st.warning(f"🟡 {signal}: {level}")
                            else:
                                st.success(f"🟢 {signal}: {level}")

                        # Reasons
                        st.markdown("**Agent reasoning**")
                        for reason in result.get("reasons", []):
                            st.markdown(f"- {reason}")

                        # Recommendation
                        st.info(f"💡 {result.get('recommendation', '')}")

                        # Store for chatbot handoff
                        st.session_state["last_analyzed_txn"] = txn
                        st.session_state["last_verdict"] = result

                    except Exception as e:
                        st.error(f"Agent error: {str(e)}")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — SUPPORT CHATBOT
# ══════════════════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("PayAssist — UPI Support Chatbot")
    st.caption("RAG-powered support using ChromaDB + Mistral")

    # Load KB once
    vectorstore = load_kb()

    # Transaction context — carry over from fraud tab if available
    txn_context = st.session_state.get("last_analyzed_txn", None)

    if txn_context:
        st.success(
            f"Transaction context loaded from fraud analysis — "
            f"TXN {txn_context.get('txn_id', '')[:8]}... "
            f"₹{txn_context.get('amount')} | {txn_context.get('status')}"
        )
        if st.button("Clear transaction context"):
            st.session_state.pop("last_analyzed_txn", None)
            st.rerun()
    else:
        st.info("No transaction loaded. You can analyze one in the Fraud Detection tab first, or just chat freely.")

    st.divider()

    # Chat history
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input
    user_input = st.chat_input("Ask about your payment...")

    if user_input:
        # Show user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_input
        })
        with st.chat_message("user"):
            st.markdown(user_input)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("PayAssist is thinking..."):
                response = get_support_response(
                    customer_query=user_input,
                    transaction_context=txn_context,
                    vectorstore=vectorstore
                )
                st.markdown(response)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response
        })

    # Clear chat
    if st.session_state.chat_history:
        if st.button("Clear chat"):
            st.session_state.chat_history = []
            st.rerun()