# When to use

Open-license pretraining curation when you want to drop restricted or copyrighted rows, remove near-duplicates, and tag rare domains for later upsampling.

Fits when each document already has a license string and a domain id, and the training target is a low-risk parametric corpus rather than instruction pairs. Typical inputs are mixed-license web, code, wiki, or book dumps you plan to filter before continued pretraining.
