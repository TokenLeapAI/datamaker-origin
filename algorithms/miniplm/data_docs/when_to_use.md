# When to use

Use MiniPLM difference sampling when you have (or can proxy) teacher and reference sequence likelihoods over a raw pretraining corpus and want an offline refined subset that up-samples hard informative text and drops noise, without online KD during student training.

Fits when the next step is continued or from-scratch pretraining on a smaller, harder slice rather than instruction-pair synthesis. Typical inputs are unlabeled web or mixed-domain documents. The smoke path substitutes a chat quality score and a unigram reference for the paper’s teacher and tiny LM log-probs.
