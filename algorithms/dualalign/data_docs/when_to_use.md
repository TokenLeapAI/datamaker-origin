# When to use

Synthetic clinical-note generation when you have cohort prevalence tables and a symptom lexicon, and you want SOAP notes plus sentence-level symptom labels rather than unconstrained clinical prose.

Fits when real EHR text cannot be shared and downstream training needs temporally staged symptom mentions. Typical inputs are small demographic tables, a visit calendar, and a categorized keyword list for a chronic disease such as Alzheimer's.
