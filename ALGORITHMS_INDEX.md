# Algorithm index

Start from the training-data job, then open a package README.

Each entry is a smoke-scale reference pipeline. Paper-scale corpora, crawls, and training loops are out of scope; see the package README for scale notes.

This index covers the packages currently committed under [`algorithms/`](algorithms/). Citation list: [`ALGORITHMS_PAPERS.md`](ALGORITHMS_PAPERS.md). Shared layout: [`STRUCTURE.md`](STRUCTURE.md).

## Start here

| If you want to… | Try first | Also consider |
| --- | --- | --- |
| Clean a web crawl for pretraining | [`gneissweb`](algorithms/gneissweb/) | [`common_corpus`](algorithms/common_corpus/), [`prior_filter`](algorithms/prior_filter/), [`select`](algorithms/select/) |
| Get more pretraining signal from the same web dump | [`wrap`](algorithms/wrap/) | [`mgareformulate`](algorithms/mgareformulate/), [`sbp`](algorithms/sbp/) |
| Teach a model your wiki / company docs | [`synthetic_mixed_training`](algorithms/synthetic_mixed_training/) | [`active_reading`](algorithms/active_reading/), [`entigraph`](algorithms/entigraph/), [`ski`](algorithms/ski/) |
| Turn unstructured docs, PDF, or DOCX into SFT data | [`easy_dataset`](algorithms/easy_dataset/) | [`webr`](algorithms/webr/), [`genie`](algorithms/genie/), [`dataflow`](algorithms/dataflow/) |
| Build domain RAG SFT data | [`raft`](algorithms/raft/) | [`ragen`](algorithms/ragen/), [`instructrag`](algorithms/instructrag/), [`syn2id`](algorithms/syn2id/) |
| Filter or rewrite math / science pretraining text | [`openwebmath`](algorithms/openwebmath/) | [`nemotron_cc_math`](algorithms/nemotron_cc_math/), [`scipedia`](algorithms/scipedia/), [`swallow_rewrite`](algorithms/swallow_rewrite/) |

## Compare these

- [`wrap`](algorithms/wrap/) vs [`synthetic_mixed_training`](algorithms/synthetic_mixed_training/) vs [`active_reading`](algorithms/active_reading/): WRAP rephrases a web pool and mixes real + synthetic text. Active Reading writes document-specific study rewrites for domain CPT. Synthetic Mixed Training mixes explained QA with focal Active Reading rewrites, plus replay.
- [`easy_dataset`](algorithms/easy_dataset/) vs [`webr`](algorithms/webr/): Easy Dataset starts from your documents, including PDF/DOCX. WEBR reconstructs instruction data from raw web pages.
- [`raft`](algorithms/raft/) vs [`ragen`](algorithms/ragen/) vs [`gainrag`](algorithms/gainrag/) vs [`syn2id`](algorithms/syn2id/): RAFT trains RAG answers with oracle ± distractors. RAGen builds domain QAC with evidence and distractors. GainRAG synthesizes passage-selector preference data. Syn2ID targets generative retrieval IDs.
- [`openwebmath`](algorithms/openwebmath/) vs [`nemotron_cc_math`](algorithms/nemotron_cc_math/): both curate math web text; OpenWebMath is heuristic-heavy, Nemotron-CC-Math adds LLM cleaning, quality scoring, and decontamination.
- [`gneissweb`](algorithms/gneissweb/) vs [`prior_filter`](algorithms/prior_filter/) vs [`perplexity_pruning`](algorithms/perplexity_pruning/): GneissWeb is a FineWeb-style quality ensemble. Prior filter is a cheap statistical alternative to perplexity. Perplexity pruning keeps a PPL band from a tiny reference split.

## 1. Clean, filter, or audit a pretraining corpus

Use these when you already have documents and want a smaller, cleaner pool.

| Package | Stage | When to use |
| --- | --- | --- |
| [`gneissweb`](algorithms/gneissweb/) | pretrain | FineWeb-style quality filtering that balances quantity and quality. |
| [`common_corpus`](algorithms/common_corpus/) | pretrain | Open-license pretraining text with rights checks, OCR triage, PII, toxicity, and dedup. |
| [`silo`](algorithms/silo/) | pretrain | Drop restricted licenses, dedup, and tag rare domains for later upsampling. |
| [`bigdocs`](algorithms/bigdocs/) | pretrain | License-gated document / code curation into a fixed schema. |
| [`prior_filter`](algorithms/prior_filter/) | pretrain | Fast statistical filter when perplexity scoring is too expensive. |
| [`perplexity_pruning`](algorithms/perplexity_pruning/) | pretrain | Keep a low / medium / high perplexity band using a tiny reference split. |
| [`select`](algorithms/select/) | pretrain | Token-level deletion of webpage chrome, rather than dropping whole documents. |
| [`noise_robust_dedup`](algorithms/noise_robust_dedup/) | pretrain | Near-dedup for noisy OCR or abridged news text where n-gram LSH fails. |
| [`wiki_audit_filter`](algorithms/wiki_audit_filter/) | pretrain | Audit multilingual Wikipedia: script cleanup, dedup, edition survival ranking. |
| [`wimbd`](algorithms/wimbd/) | pretrain | Corpus audit: exact duplicates, frequent n-grams, PII regex, contamination upper bound. |
| [`cqf_pitfalls`](algorithms/cqf_pitfalls/) | pretrain | Check whether Wikipedia-style rephrasing would flip an educational keep / drop decision. |
| [`deep_ignorance`](algorithms/deep_ignorance/) | pretrain | Two-stage safety filtering to reduce hazardous knowledge in pretraining data. |
| [`synrank`](algorithms/synrank/) | pretrain | Low-resource target-language web curation with English knowledge injection. |
| [`openwebmath`](algorithms/openwebmath/) | pretrain | Math pretraining text from web HTML. |
| [`nemotron_cc_math`](algorithms/nemotron_cc_math/) | pretrain | Clean, score, dedup, and decontaminate math web pages. |
| [`scipedia`](algorithms/scipedia/) | pretrain | Clean extracted scientific books and papers for pretraining. |
| [`biomed_enriched`](algorithms/biomed_enriched/) | pretrain | Annotate PMC-style paragraphs for education, domain, and document type, then upsample clinical or French slices. |

## 2. Select, score, or mix pretraining data

Use these when the pool is already collected and the question is which slice or mixture to train on.

| Package | Stage | When to use |
| --- | --- | --- |
| [`dataman`](algorithms/dataman/) | pretrain | LLM quality + domain tags, then keep a balanced high-quality slice. |
| [`ask_llm_density`](algorithms/ask_llm_density/) | pretrain | Keep an informative slice and a coverage slice from the same pool. |
| [`diversity_selection`](algorithms/diversity_selection/) | pretrain | Select for both reference-set usefulness and cluster coverage. |
| [`diversity_diet`](algorithms/diversity_diet/) | pretrain | Grow a smaller high-entropy sentence subset instead of taking a random slice of the same size. |
| [`pds`](algorithms/pds/) | pretrain | Downstream-guided offline quality selection. |
| [`miniplm`](algorithms/miniplm/) | pretrain | Offline refined subsets that upsample hard informative text. |
| [`perplexity_correlations`](algorithms/perplexity_correlations/) | pretrain | Domain mixture weights from public-LM bits-per-byte and a target benchmark. |
| [`got_d`](algorithms/got_d/) | warmup | Cheap top-k warm-up subset close to a small target-task sample. |
| [`metaclip`](algorithms/metaclip/) | pretrain | Balance image-text pairs over curated metadata concepts. |
| [`dfn`](algorithms/dfn/) | pretrain | Drop weakly aligned image-text pairs before CLIP-style training. |

## 3. Rewrite or synthesize pretraining / CPT text

Use these when you want new text from existing documents, not only a filtered subset.

| Package | Stage | When to use |
| --- | --- | --- |
| [`wrap`](algorithms/wrap/) | pretrain | Rephrase C4-style web docs into WRAP styles and mix real + synthetic 1:1. |
| [`mgareformulate`](algorithms/mgareformulate/) | pretrain | Massive Genre–Audience reformulation of high-quality source docs. |
| [`sbp`](algorithms/sbp/) | pretrain | Synthesize related companion documents from nearest-neighbor pairs. |
| [`swallow_rewrite`](algorithms/swallow_rewrite/) | cpt | Rewrite noisy code or math pretraining data instead of discarding it. |
| [`mind`](algorithms/mind/) | cpt | Rewrite math passages as short instructional dialogues. |
| [`outlandish`](algorithms/outlandish/) | cpt | Keyword-centered synthetic paragraphs with controlled contexts. |
| [`quest`](algorithms/quest/) | cpt | Pack short docs into coherent long-context sequences by shared queries. |
| [`hspd`](algorithms/hspd/) | pretrain | Rewrite toxic text in place while keeping meaning. |
| [`scilitllm`](algorithms/scilitllm/) | cpt | Clean scientific excerpts, then synthesize task-conditioned instructions. |

## 4. Domain continued pretraining from your documents

Use these when the goal is to put a private or domain corpus into the weights.

| Package | Stage | When to use |
| --- | --- | --- |
| [`synthetic_mixed_training`](algorithms/synthetic_mixed_training/) | cpt | Domain docs + FineWeb-style replay → explained QA + focal rewrites. |
| [`active_reading`](algorithms/active_reading/) | cpt | Document-specific study rewrites mixed with a small replay fraction. |
| [`entigraph`](algorithms/entigraph/) | cpt | Entity-relation synthetic text when raw domain docs are too small. |
| [`ski`](algorithms/ski/) | cpt | Fine-grained hypothetical questions and interleaved QA over document windows. |
| [`rlpt`](algorithms/rlpt/) | cpt | Next-segment RL prompts from unlabeled text. |

## 5. Documents or seeds → SFT / instruction / QA

Use these when the target is instruction-tuning data.

| Package | Stage | When to use |
| --- | --- | --- |
| [`easy_dataset`](algorithms/easy_dataset/) | sft | Unstructured docs, PDF, or DOCX → QA / Alpaca / ShareGPT. |
| [`webr`](algorithms/webr/) | sft | Instruction data from scratch via web reconstruction. |
| [`dataflow`](algorithms/dataflow/) | sft | Toolkit-style quick runs: KB QA, Condor SFT, math CoT, Text2SQL, agentic RAG. |
| [`dataarc`](algorithms/dataarc/) | sft | Closed-loop domain QA with difficulty rewrite and solvability buckets. |
| [`genie`](algorithms/genie/) | sft | Content-grounded QA from passages when faithfulness matters. |
| [`difra`](algorithms/difra/) | sft | Diverse yet faithful QA from short source passages. |
| [`equal`](algorithms/equal/) | sft | Choose which docs to mine for instruction QA, aligned to a reference set. |
| [`instruction_backtranslation`](algorithms/instruction_backtranslation/) | sft | Extra `(instruction, output)` pairs from a small seed set plus unlabeled text. |
| [`hierarchical_synth`](algorithms/hierarchical_synth/) | sft | Long-context instruction conversations from long documents. |
| [`optimsyn`](algorithms/optimsyn/) | sft | Rubric-guided synthetic QA with influence-style refinement. |
| [`synthesizrr`](algorithms/synthesizrr/) | sft | Expand a small labeled classification seed set with retrieval-augmented synthesis. |
| [`adadpsyn`](algorithms/adadpsyn/) | sft | Private few-shot ICL demos when real labeled examples cannot go in the prompt. |
| [`fictionalqa`](algorithms/fictionalqa/) | sft | Fictional knowledge corpora and blind-infeasible QA / MCQs. |
| [`hopweaver`](algorithms/hopweaver/) | sft | Cross-document multi-hop questions over an unstructured corpus. |
| [`linkqa`](algorithms/linkqa/) | sft | Novel QA from seed questions linked by shared knowledge points. |
| [`boostqa`](algorithms/boostqa/) | sft | Mid-training QA: multi-grade or high-difficulty items from mixed seeds. |
| [`commonsyn`](algorithms/commonsyn/) | sft | Diverse commonsense sentences covering seed keyword sets. |
| [`rsda`](algorithms/rsda/) | sft | Renovate stale Alpaca-style instruction rows. |
| [`docta`](algorithms/docta/) | sft | Clean a labeled classification set with noisy labels. |
| [`error_norm_truncation`](algorithms/error_norm_truncation/) | sft | Drop the noisiest supervised generation pairs. |
| [`mds`](algorithms/mds/) | sft | Select a smaller multi-turn dialogue set that still covers intent bins. |
| [`cosy`](algorithms/cosy/) | sft | Multi-turn grounded QA conversations with coreference across turns. |
| [`grounded_dialog_graphs`](algorithms/grounded_dialog_graphs/) | sft | Multi-turn information-seeking transcripts from forum Q&A, following information precedence. |
| [`hss_synth`](algorithms/hss_synth/) | sft | Persona-conditioned humanities and social-science instruction pairs from web documents. |
| [`typed_position_unitization`](algorithms/typed_position_unitization/) | sft | Recover concept spans from cheaper typed-position labels plus a small gold seed. |
| [`lineage_tracer`](algorithms/lineage_tracer/) | sft | Sample SFT mixtures from upstream leaf sources instead of concatenating overlaps. |
| [`herald`](algorithms/herald/) | sft | Informalize Lean-like formal math statements into natural language. |
| [`openmathinstruct2`](algorithms/openmathinstruct2/) | sft | Extra math solutions and new questions from seed problems. |
| [`edumath`](algorithms/edumath/) | sft | Standards-aligned math word problems with readable solutions. |
| [`designer`](algorithms/designer/) | sft | Multidisciplinary reasoning QA grounded in retrieved documents. |
| [`cyphersmith`](algorithms/cyphersmith/) | sft | Text-to-Cypher tuples from relational schemas. |
| [`omniodata`](algorithms/omniodata/) | sft | Execution-checked Text-to-OData questions from flat tables. |
| [`graphsynth`](algorithms/graphsynth/) | sft | Fact-checked JSON records from a knowledge graph. |
| [`synthkg`](algorithms/synthkg/) | sft | Decontextualized propositions / KG triplets from documents. |
| [`microtheories`](algorithms/microtheories/) | sft | Distill a short list of generic topical facts from QA items. |
| [`sci2pol`](algorithms/sci2pol/) | sft | Scientific-to-policy brief SFT pairs. |

## 6. RAG training data

| Package | Stage | When to use |
| --- | --- | --- |
| [`raft`](algorithms/raft/) | sft | Domain RAG SFT with oracle ± distractor contexts and grounded answers. |
| [`ragen`](algorithms/ragen/) | sft | Domain QAC with supportive evidence and distractor contexts. |
| [`instructrag`](algorithms/instructrag/) | sft | Denoising rationales when you already have QA pairs and a passage corpus. |
| [`gainrag`](algorithms/gainrag/) | sft | Soft gain labels / selector data for RAG passage preference. |
| [`syn2id`](algorithms/syn2id/) | sft | Domain generative retrieval: Context2ID / Query2ID plus hard negatives. |
| [`mtr_suite`](algorithms/mtr_suite/) | sft | Multi-turn conversational retrieval benchmarks from a corpus. |
| [`infoseek`](algorithms/infoseek/) | sft | Multi-hop deep-research trees and filtered QA from linked wiki pages. |
| [`dp_synrag`](algorithms/dp_synrag/) | sft | Private synthetic RAG corpus from sensitive notes. |

## 7. Agents, RL, and tool use

| Package | Stage | When to use |
| --- | --- | --- |
| [`agent_trek`](algorithms/agent_trek/) | sft | Web-agent trajectories from public how-to pages. |
| [`learn_by_interact`](algorithms/learn_by_interact/) | sft | Instruction–trajectory pairs from environment docs. |
| [`gem_text2traj`](algorithms/gem_text2traj/) | sft | Multi-turn tool-use trajectories from procedural text. |
| [`extractor_instruct`](algorithms/extractor_instruct/) | sft | Tool-use ShareGPT trajectories for AI-paper QA agents. |
| [`graph_s3_instruct`](algorithms/graph_s3_instruct/) | rl | Stepwise supervision for agentic textual-graph retrieval. |
| [`spell`](algorithms/spell/) | rl | Grounded long-context QA from unlabeled document clusters. |
| [`webscale_rl`](algorithms/webscale_rl/) | rl | Verifiable QA RL data from pretraining-style web text. |
| [`synthetic_data_rl`](algorithms/synthetic_data_rl/) | rl | High-potential synthetic RL samples from a task definition and passages. |
| [`trouter`](algorithms/trouter/) | sft | Cold-start LLM-router data from domain descriptions. |

## 8. Medical, legal, and other domain SFT

| Package | Stage | When to use |
| --- | --- | --- |
| [`llm_care`](algorithms/llm_care/) | sft | Critic–adviser–reviser synthesis of EMR records. |
| [`dualalign`](algorithms/dualalign/) | sft | SOAP notes plus sentence-level symptom labels from cohort tables. |
| [`medssr`](algorithms/medssr/) | sft | Medical multiple-choice synthesis, optionally steered to rare diseases. |
| [`deepmed`](algorithms/deepmed/) | sft | Medical multi-hop search QA with obfuscated entity names. |
| [`ryze`](algorithms/ryze/) | sft | Biomedical QA grounded in figures, tables, and captions. |
| [`promedical`](algorithms/promedical/) | sft | Rubric-scored medical preference pairs. |
| [`medco`](algorithms/medco/) | sft | Medical concept KG edges from visit-level codes. |
| [`annohid`](algorithms/annohid/) | sft | Low-resource medical NER and concept linking on clinical posts. |
| [`emsdialog`](algorithms/emsdialog/) | sft | Multi-speaker EMS transcripts grounded in structured patient-care reports. |
| [`medvl_synther`](algorithms/medvl_synther/) | sft | Medical VQA multiple-choice items from document figures. |
| [`legaldrill`](algorithms/legaldrill/) | sft | Legal preference pairs that target diagnosed student errors. |
| [`quantumqa`](algorithms/quantumqa/) | sft | Task-typed scientific QA from textbook-style notes. |

## How to run a package

```bash
cd algorithms/<id>/
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml
```

LLM packages use an OpenAI-compatible client. Details: [`STRUCTURE.md`](STRUCTURE.md).
