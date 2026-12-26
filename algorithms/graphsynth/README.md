# graphsynth

**Paper:** GraphSynth: Resolving the Diversity-Reliability Trade-off with Probabilistic Factor Graphs  
**Authors:** Zehua Cheng, Wei Dai, Jiahao Sun, Thomas Lukasiewicz (University of Oxford / FLock.io / TU Wien)  
**Venue:** ACL 2026  
**GitHub:** none listed in the paper text

## Pipeline description

This project implements a **fixture-scale stand-in** of the paper’s **GraphSynth** path. Given a tiny knowledge graph and a JSON schema, it builds a PMI factor graph, samples attribute subspaces with Metropolis–Hastings drift/swap moves, compiles a 2-hop entity neighborhood, generates schema-shaped JSON, and verifies grounding plus functional contradictions with rollback.

Stages:

1. **Load** — `kg.json` and `schema.json`; snapshot both.
2. **Factor graph** — unary log-frequency potentials and pairwise PMI over entity attributes (`beta`) → `factor_graph.json`. Exclusive groups such as `{acute, chronic}` stay hard constraints.
3. **MH subspace sampling** — `n_samples` chains of `mh_steps` with drift (toggle a free attribute) and swap (exchange members of an exclusive group). Accept with temperature `sample_temp` → `sampled_subspaces.jsonl`.
4. **Compile constraints** — seed entities whose attributes intersect the subspace, then expand a 2-hop neighborhood → `compiled_constraints.jsonl`.
5. **Generate + verify** — prompt `prompts/generate.md` with attributes, allowed entities, in-neighborhood facts, and the schema. Parse JSON, check the schema, and ground the entity and fact tails with an exact-match prefix trie over the 2-hop neighborhood. Reject unknown or exclusive-group attributes and functional-relation contradictions. The verifier does not require `record.attributes` to equal the sampled subspace. On failure, blacklist offending tails and resample up to `max_resample` times → `final.jsonl`.

It does **not** train a semantic projector, run DFA-constrained decoding, or download SNOMED / UMLS / Wikidata.

## Example walkthrough (one respiratory-acute subspace)

Real `quick.yaml` smoke run (`run-20261223-205820`). MH traces and generations can vary across runs.

### 1. Load inputs

The fixture KG has 8 entities, 5 attributes, 7 triples, exclusive group `[acute, chronic]`, and functional relations `transmission` and `treated_with`. The schema requires `entity`, `condition_type` (`acute` or `chronic`), `attributes`, and `facts`.

### 2–4. Factor graph, sample, compile

`n_samples: 3` produced:

- `z0`: `respiratory`, `acute`
- `z1`: `infectious`, `respiratory`, `acute`, `viral`
- `z2`: `infectious`, `acute`

`z0` and `z1` allowed all 8 entities. `z2` excluded `Inhaled Corticosteroid`.

### 5. Generate + verify → `final.jsonl`

All three samples passed schema and verification on attempt 0. Every kept record used `Viral Pneumonia`:

```json
{
  "id": "z0",
  "subspace": ["respiratory", "acute"],
  "record": {
    "entity": "Viral Pneumonia",
    "condition_type": "acute",
    "attributes": ["respiratory", "acute"],
    "facts": [
      {"relation": "transmission", "tail": "Airborne Droplets"},
      {"relation": "lung_sounds", "tail": "Diffused Wheezing"},
      {"relation": "breathing", "tail": "Tachypnea"}
    ]
  }
}
```

`run_summary.json`: `"n_samples": 3`, `"n_generated_attempts": 3`, `"n_final": 3`.

## Prerequisites

- Python 3.10+
- An OpenAI-compatible API key ([OpenRouter](https://openrouter.ai/) by default; also OpenAI, vLLM, etc.)

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
# Default base URL is OpenRouter; override for other OpenAI-compatible endpoints
# export OPENAI_BASE_URL=https://api.openai.com/v1
```

## Run

From `graphsynth/`, pick the sample config. Each run writes under a new `io_data/output_data/run-<timestamp>/` directory.

```bash
# Tiny smoke test (fixture KG → MH subspaces → JSON synthesis → grounding / contradiction check)
python3 run.py --config io_data/config/quick.yaml

# Optional: print full LLM prompts and responses to stdout and the run log
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

- **`--print-llm-io`** — print full LLM prompts and responses to stdout and the run log; off by default

Each invocation writes a fresh `run-<timestamp>/` directory. The runner returns 0 even if every sample is dropped.

For YAML config keys, input schemas, output formats, and when to use this pipeline, see [data_docs/](data_docs/).

## Full paper-scale run

The sample config above is a **smoke fixture** (8-entity medical KG, 3 MH samples, 24 steps, flash chat generator, prefix-trie verifier). The paper samples overlapping subspaces from domain KGs such as SNOMED / UMLS / Wikidata, compiles DFA syntax masks and prefix tries, steers generation with a learned projector, and verifies triples at commit points with KV-cache rollback. To approximate that **JSON synthesis** path (not constrained decoding or evals), do the following.

### 1. Prepare a KG and schema

Replace `kg.json` with entities, attributes, `entity_attributes`, triples, exclusive groups, and functional relations. Replace `schema.json` with the target JSON schema. Full SNOMED / UMLS / Wikidata dumps are not shipped here.

### 2. Raise sampling knobs

Create a new YAML (copy `quick.yaml`) and point paths at the full files. Paper settings vs sample defaults:

| Knob | Paper / source | Sample `quick.yaml` |
| --- | --- | --- |
| KG | SNOMED / UMLS / Wikidata | 8-entity fixture |
| subspace sampler | Composite drift+swap MH | same moves, `mh_steps: 24`, `n_samples: 3` |
| constraints | DFA + prefix trie | JSON schema check + prefix trie |
| steering | learned semantic projector | prompt-only attributes / facts |
| verification | span-synchronized rollback | post-hoc JSON verify + blacklist resample |

Raise `n_samples` and `mh_steps`. Point `model` at a strong structured-generation endpoint.

### 3. Prefer constrained decoding if you have it

This stand-in generates free JSON, then verifies. Paper generation uses DFA masks and trie grounding during decoding.

### 4. What this repo still does not cover

Even after the steps above, the following paper pieces are **out of scope** here and must be done elsewhere:

- Full medical / Wikidata KG ingestion
- DFA-constrained decoding and KV-cache rollback
- Learnable semantic projector training
- Downstream reliability / diversity evals against TreeSynth and related baselines

Also known stand-ins vs the paper: tiny fixture KG; prompt-only generation; post-hoc verification instead of token-level masking.
