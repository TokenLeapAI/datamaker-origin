# When to use

Use this when you have a labeled classification set whose observed labels may be wrong, and you want a cheap k-NN agreement pass that scores credibility, optionally corrects labels, and drops the lowest-credibility rows in each class.

It fits safety / harmlessness labeling (the paper’s setting) and other discrete label tasks with enough neighbors per class. Keep `kept.jsonl` (`final_label`) as the cleaned training table. On tiny corpora the bag-of-words k-NN stand-in is coarse; scale with a larger dump and a larger `k`.
