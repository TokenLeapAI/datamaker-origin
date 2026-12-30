**Paper:** RAGEval: Scenario Specific RAG Evaluation Dataset Generation Framework  
**Authors:** Kunlun Zhu, Yifan Luo, Dingling Xu, Yukun Yan, Zhenghao Liu, Shi Yu, Ruobing Wang, Shuo Wang, Yishan Li, Nan Zhang, Xu Han, Zhiyuan Liu, Maosong Sun  
**Venue:** ACL 2025

# RAGEval (`rageval`)

Minimal reimplementation of RAGEval scenario-specific RAG evaluation data synthesis: schema summary, hybrid configs, document generation, QRA triples, reference/answer refinement, and keypoint extraction.

Does **not** run the RAG evaluation harness or download DragonBall.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python3 run.py --config io_data/config/quick.yaml --print-llm-io
```
