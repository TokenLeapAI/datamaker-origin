# When to use

Use this offline filter when you have supervised generation pairs and want to drop the noisiest fraction **before** training. The LLM rater flags typos, wrong facts, and nonsense targets; `kept.jsonl` is the cleaned table.

It is a data-curation stand-in for Error Norm Truncation: an LLM rates example noisiness and the highest-scoring fraction is dropped before training. Prefer it for a cheap pass over a modest dump. Token-level L2 truncation during generator training lives in the paper’s training code.
