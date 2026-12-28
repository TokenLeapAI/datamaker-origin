# When to use

Low-resource concept annotation when full span unitization is expensive and you can mark typed positions instead of drawing every boundary by hand.

Fits when a small gold seed can teach span recovery, the rest of the budget is cheaper typed-position labels, and the target artifact is NER / concept spans rather than free-form instructions. Typical inputs are biomedical or other expert-domain sentences with a closed type set.
