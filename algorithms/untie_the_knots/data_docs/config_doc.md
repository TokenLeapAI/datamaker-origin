`config_quick.yaml` uses `seq_len=80`, two packed sequences, `utk_prob=1.0`, and `max_hops=3`.

The paper trains at 128K / 192K with UtK probability 0.3 or 0.8. Those values are scaled down so a CPU quick run can inspect knotted sequences.
