**Paper:** YuLan-Mini: Pushing the Limits of Open Data-efficient Language Model  
**Authors:** Yiwen Hu, Huatong Song, Jie Chen, Jia Deng, Jiapeng Wang, Kun Zhou, Yutao Zhu, Jinhao Jiang, Zican Dong, Yang Lu, Xu Miao, Wayne Xin Zhao, Ji-Rong Wen  
**Venue:** ACL 2025

# YuLan-Mini (`yulan_mini`)

Minimal reimplementation of the YuLan-Mini data pipeline: near-dup removal, heuristic and quality filters, topic recall, reasoning synthesis (CoT, calculation procedures, Lean primitives, reflection), and n-gram decontamination.

Does **not** train the 2.4B model, run the 27-phase curriculum, or execute LESS annealing selection.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```

Run outputs land in `io_data/output_data/run-<timestamp>/`. `--print-llm-io` prints every quality and synthesis prompt/response.
