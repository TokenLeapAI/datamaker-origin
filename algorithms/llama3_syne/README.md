**Paper:** Towards Effective and Efficient Continual Pre-training of Large Language Models  
**Authors:** Jie Chen, Zhipeng Chen, Jiapeng Wang, Kun Zhou, Yutao Zhu, Jinhao Jiang, Yingqian Min, Wayne Xin Zhao, Zhicheng Dou, Jiaxin Mao, Yankai Lin, Ruihua Song, Jun Xu, Xu Chen, Rui Yan, Zhewei Wei, Di Hu, Wenbing Huang, Ji-Rong Wen  
**Venue:** ACL 2025

# Llama-3-SynE (`llama3_syne`)

Minimal reimplementation of the Llama-3-SynE continual-pretraining data pipeline: topic labeling, scientific and code QA synthesis, PPL-proxy curriculum sorting, and bilingual/synthetic mixture assembly.

Does **not** train Llama-3 or TinyBERT classifiers.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```
