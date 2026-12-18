# DataMaker-Origin

A comprehensive, up-to-date collection of synthetic data generation (SDG) and data curation algorithms—implemented in one consistent style.

## Why this project?

High-quality data curation and SDG are central to building and supervised fine-tuning (SFT) your own models. Many of the strongest methods appear only in research papers, often with mismatched open-source code—or none at all. DataMaker-Origin gathers those methods into a single, uniform codebase.

## How to use it

- Learn SDG and data curation pipelines without digging through fragmented research repositories.
- When you train or SFT an LLM, reuse a pipeline here as-is, drop it into your own stack, or treat it as a reference for new designs.

## How it is built

We reproduce each paper’s SDG and data curation pipeline as closely as practical:

- **Open-source available** — extract and adapt the data-generation and curation code from the upstream repository.
- **No open-source release** — implement from the paper’s method description.

Upstream projects often ship far more than the data pipeline (training loops, experiments, evaluation harnesses). We keep only the SDG and data curation path.

Pipeline packages live under [`algorithms/`](algorithms/). For the shared directory layout (`run.py`, `lib/`, `io_data/`, …), see [`STRUCTURE.md`](STRUCTURE.md).

Questions or suggestions: TokenLeapAI@gmail.com

## Algorithms

| Directory | Paper | Authors | arXiv |
| --- | --- | --- | --- |
| [`pds/`](algorithms/pds/) | Data Selection via Optimal Control for Language Models | Gu et al. | https://arxiv.org/abs/2410.07064 |
| [`agent_trek/`](algorithms/agent_trek/) | AgentTrek | Xu et al. | https://arxiv.org/abs/2412.09605 |
| [`miniplm/`](algorithms/miniplm/) | MiniPLM: Knowledge Distillation for Pre-training Language Models | Gu et al. | https://arxiv.org/abs/2410.17215 |
| [`swallow_rewrite/`](algorithms/swallow_rewrite/) | Rewriting Pre-Training Data Boosts LLM Performance in Math and Code | Fujii et al. | https://arxiv.org/abs/2505.02881 |
| [`ask_llm_density/`](algorithms/ask_llm_density/) | How to Train Data-Efficient LLMs | Sachdeva et al. | https://arxiv.org/abs/2402.09668 |
| [`llm_care/`](algorithms/llm_care/) | Critic–Adviser–Reviser Cyclic Refinement: Towards High-Quality EMR Corpus Generation with LLMs | Ning et al. | https://openreview.net/forum?id=7y11BdJIOp |
| [`gneissweb/`](algorithms/gneissweb/) | GneissWeb: Preparing High Quality Data for LLMs at Scale | Emami Gohari et al. | https://arxiv.org/abs/2502.14907 |
| [`prior_filter/`](algorithms/prior_filter/) | Prior-based Noisy Text Data Filtering: Fast and Strong Alternative For Perplexity | Seo et al. | https://arxiv.org/abs/2509.18577 |
| [`optimsyn/`](algorithms/optimsyn/) | OptimSyn: Influence-Guided Rubrics Optimization for Synthetic Data Generation | Fan et al. | https://arxiv.org/abs/2604.00536 |
| [`deep_ignorance/`](algorithms/deep_ignorance/) | Deep Ignorance: Filtering Pretraining Data Builds Tamper-Resistant Safeguards into Open-Weight LLMs | O'Brien et al. | https://arxiv.org/abs/2508.06601 |
| [`noise_robust_dedup/`](algorithms/noise_robust_dedup/) | Noise-Robust De-Duplication at Scale | Silcock et al. | https://arxiv.org/abs/2210.04261 |
| [`metaclip/`](algorithms/metaclip/) | Demystifying CLIP Data | Xu et al. | https://arxiv.org/abs/2309.16671 |
| [`openwebmath/`](algorithms/openwebmath/) | OpenWebMath: An Open Dataset of High-Quality Mathematical Web Text | Paster et al. | https://arxiv.org/abs/2310.06786 |
| [`spell/`](algorithms/spell/) | SPELL: Self-Play Reinforcement Learning for Evolving Long-Context Language Models | Ziyi Yang, Weizhou Shen, et al. | [arXiv:2509.23863](https://arxiv.org/abs/2509.23863) |
| [`nemotron_cc_math/`](algorithms/nemotron_cc_math/) | Nemotron-CC-Math: A 133 Billion-Token-Scale High Quality Math Pretraining Dataset | Rabeeh Karimi Mahabadi, Sanjeev Satheesh, et al. | [arXiv:2508.15096](https://arxiv.org/abs/2508.15096) |
| [`synthkg/`](algorithms/synthkg/) | Scaling Knowledge Graph Construction through Synthetic Data Generation and Distillation | Prafulla Kumar Choubey et al. | [arXiv:2410.16597](https://arxiv.org/abs/2410.16597) |
| [`sbp/`](algorithms/sbp/) | Synthetic Bootstrapped Pretraining | Zitong Yang, Aonan Zhang, Hong Liu, et al. | [arXiv:2509.15248](https://arxiv.org/abs/2509.15248) |
| [`equal/`](algorithms/equal/) | Not All Documents Are What You Need for Extracting Instruction Tuning Data | Chi Zhang, Huaping Zhong, Hongtao Li, Chengliang Chai, et al. | [arXiv:2505.12250](https://arxiv.org/abs/2505.12250) |
| [`infoseek/`](algorithms/infoseek/) | Open Data Synthesis for Deep Research | Ziyi Xia, Kun Luo, Hongjin Qian, Zheng Liu | [arXiv:2509.00375](https://arxiv.org/abs/2509.00375) |
| [`synthetic_mixed_training/`](algorithms/synthetic_mixed_training/) | Synthetic Mixed Training: Scaling Parametric Knowledge Acquisition Beyond RAG | Seungju Han, Konwoo Kim, Chanwoo Park, Benjamin Newman, Suhas Kotha, Jaehun Jung, James Zou, Yejin Choi | [arXiv:2603.23562](https://arxiv.org/abs/2603.23562) |
| [`synthetic_data_rl/`](algorithms/synthetic_data_rl/) | Synthetic Data RL: Task Definition Is All You Need | Yiduo Guo, Zhen Guo, Chuanwei Huang, Zi-Ang Wang, Zekai Zhang, Haofei Yu, Huishuai Zhang, Yikang Shen | [arXiv:2505.17063](https://arxiv.org/abs/2505.17063) |
| [`wrap/`](algorithms/wrap/) | Rephrasing the Web: A Recipe for Compute & Data-Efficient Language Modeling | Pratyush Maini, Skyler Seto, He Bai, David Grangier, Yizhe Zhang, Navdeep Jaitly | [arXiv:2401.16380](https://arxiv.org/abs/2401.16380) |
| [`hierarchical_synth/`](algorithms/hierarchical_synth/) | Scaling Instruction-Tuned LLMs to Million-Token Contexts via Hierarchical Synthetic Data Generation | Linda He, Jue Wang, Maurice Weber, Shang Zhu, Ben Athiwaratkun, Ce Zhang | [arXiv:2504.12637](https://arxiv.org/abs/2504.12637) |
| [`raft/`](algorithms/raft/) | RAFT: Adapting Language Model to Domain Specific RAG | Tianjun Zhang, Shishir G. Patil, Naman Jain, Sheng Shen, Matei Zaharia, Ion Stoica, Joseph E. Gonzalez | [arXiv:2403.10131](https://arxiv.org/abs/2403.10131) |
| [`mtr_suite/`](algorithms/mtr_suite/) | MTR-Suite: A Framework for Evaluating and Synthesizing Conversational Retrieval Benchmarks | Junhao Ruan, Abudukeyumu Abudula, Bei Li, Yongjing Yin, Xinyu Liu, Kechen Jiao, Xin Chen, Jingang Wang, Xunliang Cai, Tong Xiao, Jingbo Zhu | ACL 2026 |
| [`hopweaver/`](algorithms/hopweaver/) | HopWeaver: Cross-Document Synthesis of High-Quality and Authentic Multi-Hop Questions | Zhiyu Shen, Jiyuan Liu, Yunhe Pang, Yanghui Rao, Fu Lee Wang, Jianxing Yu | [arXiv:2505.15087](https://arxiv.org/abs/2505.15087) |
| [`syn2id/`](algorithms/syn2id/) | On Synthetic Data Strategies for Domain-Specific Generative Retrieval | Haoyang Wen, Jiang Guo, Yi Zhang, Jiarong Jiang, Zhiguo Wang | [arXiv:2502.17957](https://arxiv.org/abs/2502.17957) |
| [`webr/`](algorithms/webr/) | Instruction-Tuning Data Synthesis from Scratch via Web Reconstruction | Yuxin Jiang, Yufei Wang, Chuhan Wu, Xinyi Dai, Yan Xu, Weinan Gan, Yasheng Wang, Xin Jiang, Lifeng Shang, Ruiming Tang, Wei Wang | [arXiv:2504.15573](https://arxiv.org/abs/2504.15573) |
| [`gainrag/`](algorithms/gainrag/) | GainRAG: Preference Alignment in Retrieval-Augmented Generation through Gain Signal Synthesis | Yi Jiang, Sendong Zhao, Jianbo Li, Haochun Wang, Bing Qin | [arXiv:2505.18710](https://arxiv.org/abs/2505.18710) |
| [`ski/`](algorithms/ski/) | Synthetic Knowledge Ingestion: Towards Knowledge Refinement and Injection for Enhancing Large Language Models | Jiaxin Zhang, Wendi Cui, Yiran Huang, Kamalika Das, Sricharan Kumar | [arXiv:2410.09629](https://arxiv.org/abs/2410.09629) |
| [`graph_s3_instruct/`](algorithms/graph_s3_instruct/) | Enhancing Agentic Textual Graph Retrieval with Synthetic Stepwise Supervision | Ge Chang, Jinbo Su, Jiacheng Liu, Pengfei Yang, Yuhao Shang, Huiwen Zheng, Hongli Ma, Yan Liang, Yuanchun Li, Yunxin Liu | [arXiv:2510.03323](https://arxiv.org/abs/2510.03323) |
| [`easy_dataset/`](algorithms/easy_dataset/) | Easy Dataset: A Unified and Extensible Framework for Synthesizing LLM Fine-Tuning Data from Unstructured Documents | Ziyang Miao, Qiyu Sun, Jingyuan Wang, Yuchen Gong, Yaowei Zheng, Shiqi Li, Richong Zhang | [arXiv:2507.04009](https://arxiv.org/abs/2507.04009) |
| [`dataflow/`](algorithms/dataflow/) | DataFlow: An LLM-Driven Framework for Unified Data Preparation and Workflow Automation in the Era of Data-Centric AI | Hao Liang, Xiaochen Ma, Zhou Liu, et al. | [arXiv:2512.16676](https://arxiv.org/abs/2512.16676) |
| [`dataarc/`](algorithms/dataarc/) | DataArc-SynData-Toolkit: A Unified Closed-Loop Framework for Multi-Path, Multimodal, and Multilingual Data Synthesis | Zhichao Shi, Cehao Yang, Hao Zhou, Xiaojun Wu, Huajie Li, Xuhui Jiang, Chengjin Xu, Yuanzhuo Wang, Jian Guo | [arXiv:2605.08138](https://arxiv.org/abs/2605.08138) |
| [`synthesizrr/`](algorithms/synthesizrr/) | SynthesizRR: Generating Diverse Datasets with Retrieval Augmentation | Abhyuday Divekar, Greg Durrett | [arXiv:2405.10040](https://arxiv.org/abs/2405.10040) |
| [`sci2pol/`](algorithms/sci2pol/) | Sci2Pol: Evaluating and Fine-tuning LLMs on Scientific-to-Policy Brief Generation | Weimin Wu, Alexander C. Furnas, Eddie Yang, Gefei Liu, Akhil Pandey Akella, Xuefeng Song, Dashun Wang, Han Liu | [arXiv:2509.21493](https://arxiv.org/abs/2509.21493) |
| [`extractor_instruct/`](algorithms/extractor_instruct/) | AirQA: A Comprehensive QA Dataset for AI Research with Instance-Level Evaluation | Tiancheng Huang, Ruisheng Cao, Yuxin Zhang, Zhangyi Kang, Zijian Wang, Chenrun Wang, Yijie Luo, Hang Zheng, Lirong Qian, Lu Chen, Kai Yu | [arXiv:2509.16952](https://arxiv.org/abs/2509.16952) |
| [`medvl_synther/`](algorithms/medvl_synther/) | Synthesizing High-Quality Visual Question Answering from Medical Documents with Generator-Verifier LMMs | Xiaoke Huang, Ningsen Wang, Hui Liu, Xianfeng Tang, Yuyin Zhou | [arXiv:2510.25867](https://arxiv.org/abs/2510.25867) |
| [`active_reading/`](algorithms/active_reading/) | Learning Facts at Scale with Active Reading | Jessy Lin, Vincent-Pierre Berges, Xilun Chen, Wen-Tau Yih, Gargi Ghosh, Barlas Oğuz | [arXiv:2508.09494](https://arxiv.org/abs/2508.09494) |
| [`fictionalqa/`](algorithms/fictionalqa/) | FictionalQA: A Dataset for Studying Memorization and Knowledge Acquisition | John Kirchenbauer, Janny Mongkolsupawan, Yuxin Wen, Tom Goldstein, Daphne Ippolito | [arXiv:2506.05639](https://arxiv.org/abs/2506.05639) |
| [`common_corpus/`](algorithms/common_corpus/) | Common Corpus: The Largest Collection of Ethical Data for LLM Pre-Training | Pierre-Carl Langlais, Pavel Chizhov, Catherine Arnett, et al. | [arXiv:2506.01732](https://arxiv.org/abs/2506.01732) |
| [`mgareformulate/`](algorithms/mgareformulate/) | Reformulation for Pretraining Data Augmentation | Xintong Hao, Ruijie Zhu, Ge Zhang, Ke Shen, Chenggang Li | [arXiv:2502.04235](https://arxiv.org/abs/2502.04235) |
| [`webscale_rl/`](algorithms/webscale_rl/) | Webscale-RL: Automated Data Pipeline for Scaling RL Data to Pretraining Levels | Zhepeng Cen, Haolin Chen, Shiyu Wang, Zuxin Liu, Zhiwei Liu, et al. | [arXiv:2510.06499](https://arxiv.org/abs/2510.06499) |
| [`designer/`](algorithms/designer/) | DESIGNER: Design-Logic-Guided Multidisciplinary Data Synthesis for LLM Reasoning | Weize Liu, Yongchi Zhao, Yijia Luo, Mingyu Xu, Jiaheng Liu, et al. | [arXiv:2508.12726](https://arxiv.org/abs/2508.12726) |
