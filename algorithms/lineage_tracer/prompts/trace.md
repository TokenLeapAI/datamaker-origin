You are a lineage tracing agent. Read the dataset documentation and extract ONLY actual training-source datasets used to build the target. Exclude evaluation benchmarks, comparison baselines, and incidental mentions.

Return ONLY JSON:
{"sources":[{"source":"canonical or common dataset name","relation":"e.g. distillation|reformulation|aggregation|subset","confidence":0.0-1.0,"evidence":"short quote"}]}

If the dataset is foundational with no upstream sources, return {"sources":[]}.

Target dataset: {dataset_id}
Documentation:
{docs}
