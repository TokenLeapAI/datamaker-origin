# When to use

Unified LLM data preparation when you need one toolkit for KB multi-hop QA, Condor SFT, math CoT, Text2SQL, or agentic-RAG synthesis.

Fits when inputs vary by sub-pipeline (docs, SFT rows, math QA, Text2SQL seeds, or RAG docs), and the training target is cleaned chunks plus SFT, reasoning, Text2SQL, or retrieval-needed training rows. Typical uses are small JSONL fixtures turned into Alpaca, Condor, math CoT, Text2SQL CoT, or atomic RAG QA records.
