# UPI AI Platform 🛡️

An AI-powered UPI transaction intelligence system combining real-time fraud detection and RAG-based customer support — built with LangChain, LangGraph, ChromaDB, and Mistral running locally via Ollama.

---

## What this does

Most payment platforms treat fraud detection and customer support as separate systems. This platform connects them — a transaction flagged by the fraud agent automatically becomes context for the support chatbot, so customers get specific answers instead of generic responses.

Three modules, one coherent pipeline:

- UPI Transaction feeds into Fraud Detection Agent
- Agent returns verdict: SAFE / SUSPICIOUS / BLOCKED
- Customer asks "why did my payment fail?"
- RAG Chatbot answers using transaction context + knowledge base

---

## Modules

### Module 1 — Transaction Generator
Generates realistic synthetic UPI transactions with fraud signals baked in — velocity clusters, large amounts, odd-hour transactions, round amounts, and mule account patterns. No real user data used.

### Module 2 — Fraud Detection Agent (ReAct)
A LangGraph ReAct agent that reasons through 5 tools before delivering a structured verdict:

- `check_velocity` — transactions in last 10 minutes from this VPA
- `check_amount_anomaly` — is this amount unusual vs historical average
- `check_odd_hours` — is this a 1-4 AM transaction
- `check_round_amount` — suspiciously round numbers
- `check_known_fraud_vpa` — prior blocked transactions from this VPA

Returns structured JSON: verdict, risk score, confidence, signals, and reasoning trace.

### Module 3 — RAG Support Chatbot
ChromaDB vector store over UPI failure code documentation. When a customer asks why their payment failed, the chatbot retrieves relevant KB chunks and answers with specific resolution steps — not generic responses.

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Mistral 7B via Ollama (fully local, no API costs) |
| Embeddings | nomic-embed-text via Ollama |
| Agent framework | LangChain + LangGraph ReAct |
| Vector store | ChromaDB |
| UI | Streamlit |
| Data generation | Faker + Pandas |

---

## Getting Started

### Prerequisites

- macOS with Apple Silicon (M1/M2/M3/M4) recommended
- Python 3.11+
- Ollama installed — https://ollama.com

### 1. Clone the repo

    git clone https://github.com/shivamrg12/upi-ai-platform.git
    cd upi-ai-platform

### 2. Set up Python environment

    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt

### 3. Pull Ollama models

    ollama pull mistral
    ollama pull nomic-embed-text

### 4. Generate transaction data

    python3 modules/transaction_generator.py

### 5. Run the app

    streamlit run main.py

Open http://localhost:8501

---

## Demo Flow

1. Transactions tab — view 300 synthetic UPI transactions with status breakdown
2. Fraud Detection tab — select any transaction, run the AI agent, see structured verdict with reasoning trace
3. Support Chatbot tab — transaction context auto-loads from fraud analysis, ask "why was my payment blocked?"

---

## Why this architecture

**ReAct agent over a rule engine** — A traditional fraud system uses hardcoded rules (amount > X = flag). This agent reasons across multiple signals together, explaining why it made a decision. That explainability matters in fintech — you cannot block someone's payment without a reason you can show a regulator.

**RAG over a static FAQ** — The chatbot does not just look up a failure code. It retrieves semantically relevant KB chunks and constructs a response using transaction context. A customer asking "will I get my money back?" gets a different answer than one asking "why was I blocked?" — same KB, different retrieval.

**Local LLM** — The entire system runs on-device. No data leaves the machine. In a real payments context, sending transaction data to an external API is a compliance risk.

---

## Author

Shivam Gupta — Backend Engineer (8 years) specialising in fintech and AI systems.
Currently building AI-powered tools at Airtel Payments Bank.

GitHub: https://github.com/shivamrg12