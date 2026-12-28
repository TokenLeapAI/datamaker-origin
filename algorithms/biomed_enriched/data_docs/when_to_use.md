# When to use

Biomedical continued pretraining when you have PMC-style articles and want paragraph-level educational, domain, and document-type labels instead of keeping or dropping whole papers.

Fits when public full text is the available source, clinical-case or French paragraphs should be upsampled, and the training target is pretraining text rather than instruction pairs. Typical inputs are PMC OA articles or other scientific XML/JSON already split into paragraphs.
