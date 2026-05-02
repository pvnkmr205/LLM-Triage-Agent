# Multi-Domain Triage Agent (HackerRank Orchestrate)

## Architecture & Approach
This agent utilizes a **Router-First Triage Architecture** with strict namespace isolation to prevent cross-domain hallucinations between HackerRank, Claude, and Visa.

* **Routing (`router.py`):** An LLM first evaluates the incoming ticket to classify intent, infer missing domains, and act as a **Security Tripwire**. High-risk tickets (e.g., fraud, PII leaks, malice) are flagged and escalated *before* any database search occurs.
* **Retrieval (`retriever.py`):** We explicitly chose **BM25 (TF-IDF)** over dense vector embeddings. Support tickets often contain exact product names, error codes, and alphanumeric IDs. Dense vectors often fail at exact keyword matching and can hallucinate similarities. BM25 ensures deterministic, exact-match retrieval isolated by the inferred company metadata.
* **Generation (`main.py`):** A strict, context-bound generation prompt forces the LLM to rely *only* on the retrieved chunks, ensuring 100% grounded justifications and zero hallucinated policies.
* **Observability:** Integrates a live `rich` CLI and generates an `audit_log.json` for full traceability of the agent's internal routing decisions.

## Setup & Execution
1. Ensure Python 3.9+ is installed.
2. Copy the environment variables: `cp .env.example .env` and add your API key.
3. Install dependencies: `pip install -r requirements.txt`
4. Run the pipeline: `python main.py`