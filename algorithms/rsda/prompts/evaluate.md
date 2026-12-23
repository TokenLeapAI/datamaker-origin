You are scoring one instruction-tuning sample for RSDA Potential Entropy.

Return ONLY a JSON object with keys:
- hpred: float in [0,1], how uncertain / hard the sample is for a modern LLM (higher = more uncertain)
- ins_1: alignment of the INSTRUCTION with a positive, encouraging tone
- inp_1: alignment of the INPUT with narrative / real-world contextualization
- inp_2: alignment of the INPUT with a transferred / specialized domain (medical, legal, science, ...)
- out_0: alignment of the OUTPUT with explicit chain-of-thought reasoning
- out_1: alignment of the OUTPUT with multiple solution paths
- out_2: alignment of the OUTPUT with high information density / compact formulas
- out_3: alignment of the OUTPUT with expanded semantic background

All alignment scores are in [0,1]. High means the component already has that trait.

Sample JSON:
{sample_json}
