`io_data/input_data/docs.jsonl` holds tiny mixed-domain documents.

Fields: `doc_id`, `source`, `domain`, `text`.

`spam1` and `bad1` are dropped by uniqueness and harmful-domain checks. `pii1` is kept after email/phone redaction.
