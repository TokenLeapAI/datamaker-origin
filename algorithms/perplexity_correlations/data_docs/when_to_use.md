# When to use

Domain mixture selection without training new proxy models, using public-LM bits-per-byte and a target benchmark error vector.

Fits when you already have per-model domain losses plus downstream errors, and you want to keep pages from domains whose BPB tracks ability. Typical inputs are web pages labeled by domain and a small BPB matrix from existing LMs rather than a newly trained scorer.
