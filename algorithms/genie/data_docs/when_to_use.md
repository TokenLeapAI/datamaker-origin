# When to use

Use Genie when you have grounding passages and need **content-grounded QA** (or similar) SFT rows without human annotation. The training table is `kept.jsonl`: each row ties a question and answer back to `document`.

It fits LFQA-style and domain passage QA where faithfulness matters more than open-ended chit-chat. Run the filters; do not train on unfiltered generations. Summarization and IE are in the paper but not in this package’s prompts.
