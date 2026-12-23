# When to use

Two-stage safety filtering of pretraining data (blocklist escalate then classifier) to reduce hazardous knowledge.

Fits when you already have a document dump plus a keyword table, and the next step is to keep a general pretraining corpus rather than rewrite text. Typical inputs are web or book documents that may mention dual-use topics; this package’s smoke fixture uses invented `proxy_*` terms.
