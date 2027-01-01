# When to use

Synthetic de-identification training data when you have a small authorized or fictional NER gold set and want extra annotated notes without shipping the original sensitive corpus.

Fits when seeds can be taken from a validation split, generated notes can be machine-annotated, and the downstream task is PII NER rather than clinical QA. Typical inputs are short notes with PERSON / DATE / LOCATION / PHONE / ID spans.
