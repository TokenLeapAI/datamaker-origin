# When to use

Domain-specific RAG SFT data when you want oracle-plus-distractor contexts and oracle-grounded answers.

Fits when you have domain documents (JSONL or PDF) or Gorilla API Zoo JSON, and the training target is RAFT triplets plus completion-format JSONL for supervised fine-tuning. Typical inputs are domain papers, PDFs, or API catalogs you want chunked, questioned, and mixed into noisy RAG contexts at oracle-inclusion probability \(P\).
