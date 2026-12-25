# Config keys (`quick.yaml`)

The sample config is `io_data/config/quick.yaml`. Paths are relative to that file unless absolute.

`articles`, `wiki_mappings`, and `output_dir` are required. Other keys have loader defaults if omitted.

| Key | Type | Description |
|-----|------|-------------|
| `articles` | path | Wikipedia-style article JSONL |
| `wiki_mappings` | path | JSON map of language code → scripts / language name |
| `output_dir` | path | Parent of `run-<timestamp>/` |
| `run_log` | filename | Log file name (default `run.log`; written inside the run dir) |
| `jaccard_threshold` | float | MinHash drop threshold; drop if estimated Jaccard is **>** this (paper / default `0.85`) |
| `minhash_perms` | int | MinHash signature length (default `64`) |
| `n_shingles` | int | Token shingle size (default `1`, unigrams) |
| `kmeans_k` | int | Quality-tier cluster count (paper / default `4`; capped at the number of editions) |
| `kmeans_iters` | int | Max k-means iterations (default `12`) |
| `seed` | int | k-means RNG seed (default `0`) |
