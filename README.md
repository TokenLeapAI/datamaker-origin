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
| [`self_tuning/`](algorithms/self_tuning/) | Self-Tuning: Instructing LLMs to Effectively Acquire New Knowledge through Self-Teaching | Xiaoying Zhang, Baolin Peng, Ye Tian, Jingyan Zhou, Yipeng Zhang, Haitao Mi, Helen Meng | ACL 2025 |
| [`longfaith/`](algorithms/longfaith/) | LongFaith: Enhancing Long-Context Reasoning in LLMs with Faithful Synthetic Data | Cehao Yang, Xueyuan Lin, Chengjin Xu, Xuhui Jiang, Shengjie Ma, Aofan Liu, Hui Xiong, Jian Guo | ACL 2025 |
| [`orbit/`](algorithms/orbit/) | ORBIT: Cost-Effective Dataset Curation for Large Language Model Domain Adaptation with an Astronomy Case Study | Eric Modesitt, Ke Yang, Spencer Hulsey, Chengxiang Zhai, Volodymyr Kindratenko | ACL 2025 |
| [`datamorgana/`](algorithms/datamorgana/) | Generating Q&A Benchmarks for RAG Evaluation in Enterprise Settings | Simone Filice, Guy Horowitz, David Carmel, Zohar Karnin, Liane Lewin-Eytan, Yoelle Maarek | ACL 2025 |
| [`re3syn/`](algorithms/re3syn/) | Re3Syn: A Dependency-Based Data Synthesis Framework for Long-Context Post-training | Zhiyang Zhang, Ziqiang Liu, Huiming Wang, Renke Shan, Li Kuang, Lu Wang, De Wen Soh | ACL 2025 |
| [`mdcure/`](algorithms/mdcure/) | MDCure: A Scalable Pipeline for Multi-Document Instruction-Following | Gabrielle Kaili-May Liu, Bowen Shi, Avi Caciularu, Idan Szpektor, Arman Cohan | ACL 2025 |
| [`deid_synth/`](algorithms/deid_synth/) | Data-Constrained Synthesis of Training Data for De-Identification | Thomas Vakili, Aron Henriksson, Hercules Dalianis | ACL 2025 |
| [`mimg/`](algorithms/mimg/) | What are the Essential Factors in Crafting Effective Long Context Multi-Hop Instruction Datasets? Insights and Best Practices | Zhi Chen, Qiguang Chen, Libo Qin, Qipeng Guo, Haijun Lv, Yicheng Zou, Hang Yan, Kai Chen, Dahua Lin | ACL 2025 |
| [`condor/`](algorithms/condor/) | Condor: Enhance LLM Alignment with Knowledge-Driven Data Synthesis and Refinement | Maosong Cao, Taolin Zhang, Mo Li, Chuyu Zhang, Yunxin Liu, Haodong Duan, Songyang Zhang, Kai Chen | ACL 2025 |
| [`subpop/`](algorithms/subpop/) | Language Model Fine-Tuning on Scaled Survey Data for Predicting Distributions of Public Opinions | Joseph Suh, Erfan Jahanparast, Suhong Moon, Minwoo Kang, Serina Chang | ACL 2025 |
| [`big5_chat/`](algorithms/big5_chat/) | BIG5-CHAT: Shaping LLM Personalities Through Training on Human-Grounded Data | Wenkai Li, Jiarui Liu, Andy Liu, Xuhui Zhou, Mona Diab, Maarten Sap | ACL 2025 |
| [`nova/`](algorithms/nova/) | Aligning Large Language Models to Follow Instructions and Hallucinate Less via Effective Data Filtering | Shuzheng Si, Haozhe Zhao, Gang Chen, Cheng Gao, Yuzhuo Bai, Zhitong Wang, Kaikai An, Kangyang Luo, Chen Qian, Fanchao Qi, Baobao Chang, Maosong Sun | ACL 2025 |
| [`meta_rater/`](algorithms/meta_rater/) | Meta-rater: A Multi-dimensional Data Selection Method for Pre-training Language Models | Xinlin Zhuang, Jiahui Peng, Ren Ma, Yinfan Wang, Tianyi Bai, Xingjian Wei, Jiantao Qiu, Chi Zhang, Ying Qian, Conghui He | ACL 2025 |
| [`synth_questions/`](algorithms/synth_questions/) | From Real to Synthetic: Synthesizing Millions of Diversified and Complicated User Instructions with Attributed Grounding | Chiwei Zhu, Benfeng Xu, Xiaorui Wang, Zhendong Mao | 2506.03968 |
| [`rageval/`](algorithms/rageval/) | RAGEval: Scenario Specific RAG Evaluation Dataset Generation Framework | Kunlun Zhu, Yifan Luo, Dingling Xu, Yukun Yan, Zhenghao Liu, Shi Yu, Ruobing Wang, Shuo Wang, Yishan Li, Nan Zhang, Xu Han, Zhiyuan Liu, Maosong Sun | 2408.01262 |
| [`pugc/`](algorithms/pugc/) | Aligning Large Language Models with Implicit Preferences from User-Generated Content | Zhaoxuan Tan, Zheng Li, Tianyi Liu, Haodong Wang, Hyokun Yun, Ming Zeng, Pei Chen, Zhihan Zhang, Yifan Gao, Ruijie Wang, Priyanka Nigam, Bing Yin, Meng Jiang | ACL 2025 |
| [`prolong/`](algorithms/prolong/) | How to Train Long-Context Language Models (Effectively) | Tianyu Gao, Alexander Wettig, Howard Yen, Danqi Chen | ACL 2025 |
| [`llama3_syne/`](algorithms/llama3_syne/) | Towards Effective and Efficient Continual Pre-training of Large Language Models | Jie Chen, Zhipeng Chen, Jiapeng Wang, Kun Zhou, Yutao Zhu, Jinhao Jiang, Yingqian Min, Wayne Xin Zhao, Zhicheng Dou, Jiaxin Mao, Yankai Lin, Ruihua Song, Jun Xu, Xu Chen, Rui Yan, Zhewei Wei, Di Hu, Wenbing Huang, Ji-Rong Wen | ACL 2025 |
| [`gcse/`](algorithms/gcse/) | Enhancing Unsupervised Sentence Embeddings via Knowledge-Driven Data Augmentation and Gaussian-Decayed Contrastive Learning | Peichao Lai, Zhengfeng Zhang, Wentao Zhang, Fangcheng Fu, Bin Cui | ACL 2025 |
| [`yulan_mini/`](algorithms/yulan_mini/) | YuLan-Mini: Pushing the Limits of Open Data-efficient Language Model | Yiwen Hu, Huatong Song, Jie Chen, Jia Deng, Jiapeng Wang, Kun Zhou, Yutao Zhu, Jinhao Jiang, Zican Dong, Yang Lu, Xu Miao, Wayne Xin Zhao, Ji-Rong Wen | ACL 2025 |
| [`nemotron_cc/`](algorithms/nemotron_cc/) | Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset | Dan Su, Kezhi Kong, Ying Lin, Joseph Jennings, Brandon Norick, Markus Kliegl, Mostofa Patwary, Mohammad Shoeybi, Bryan Catanzaro | ACL 2025 |
| [`untie_the_knots/`](algorithms/untie_the_knots/) | Untie the Knots: An Efficient Data Augmentation Strategy for Long-Context Pre-Training in Language Models | Junfeng Tian, Da Zheng, Yang Chen, Rui Wang, Colin Zhang, Debing Zhang | ACL 2025 |
| [`kolegalqa/`](algorithms/kolegalqa/) | KoLegalQA: A Korean Legal QA Dataset for Trustworthy and Explanation-Grounded Legal AI | Yongtae Lee, Surin Lee, Sumin Kim, S M Wahidur Rahman, Heung-No Lee | ACL 2026 |
| [`wiki_of_graph/`](algorithms/wiki_of_graph/) | Ontology-Free General-Domain Knowledge Graph-to-Text Generation Dataset Synthesis using Large Language Model | Daehui Kim, Deokhyung Kang, Sangwon Ryu, Gary Geunbae Lee | ACL 2026 |
| [`cosy/`](algorithms/cosy/) | CoSy: Conversational Synthesis for Grounded Question Answering | Patrick Huber, Arash Einolghozati, Rylan Conway, Kanika Narang, Matt Smith, Waqar Nayyar, Adithya Sagar, Ahmed Aly, Akshat Shrivastava | ACL 2026 |
| [`grounded_dialog_graphs/`](algorithms/grounded_dialog_graphs/) | A First Step towards Dialog Simulation with Grounded Dialog Graphs | Michael Ginn, Matt Pauk, Tava Reese, Sameer Gupta, Giuseppe Castelucci, Kevin Small, Alessandro Moschitti, Derek Palmer, Martha Palmer, Alexis Palmer, Maria Leonor Pacheco | ACL 2026 |
| [`hss_synth/`](algorithms/hss_synth/) | HSS-Synth: Humanities and Social Sciences Data Synthesis for LLMs | Ru Peng, Tianyu Zhao, Xijun Gu, Zhiting Fan, Haokai Xu, Jinyang Zhang, Yawen Zeng, Yihong Zhuang, Kexin Yang, Junyang Lin, Dayiheng Liu, Junbo Zhao | ACL 2026 |
| [`emsdialog/`](algorithms/emsdialog/) | EMSDialog: Synthetic Multi-person Emergency Medical Service Dialogue Generation from Electronic Patient Care Reports via Multi-LLM Agents | Xueren Ge, Sahil Murtaza, Anthony Cortez, Homa Alemzadeh | ACL 2026 |
| [`typed_position_unitization/`](algorithms/typed_position_unitization/) | Decomposing Unitization and Typing for Efficient and Consistent Span-Bound Concept Annotation | Nupoor Gandhi, Michael Bada, Emma Strubell | ACL 2026 |
| [`biomed_enriched/`](algorithms/biomed_enriched/) | Biomed-Enriched: Data-Efficient Biomedical Pretraining via Paragraph-Level Annotation | Rian Touchent, Nathan Godey, Éric de la Clergerie | ACL 2026 |
| [`diversity_diet/`](algorithms/diversity_diet/) | A Diversity Diet for a Healthier Model: A Case Study of French ModernBERT | Louis Estève, Christophe Servan, Thomas Lavergne, Agata Savary | ACL 2026 |
| [`difra/`](algorithms/difra/) | DiFRa: A Unified Framework for Harmonizing Semantic Diversity and Factual Consistency in Question-Answer Generation | Zhenqin Li, Shengyong Ding, Shuangyin Li | ACL 2026 |
| [`dualalign/`](algorithms/dualalign/) | DualAlign: Generating Clinically Grounded Synthetic Data | Rumeng Li, Xun Wang, Hong Yu | ACL 2026 |
| [`ragen/`](algorithms/ragen/) | Domain-Specific Data Generation Framework for RAG Adaptation | Chris Xing Tian, Weihao Xie, Zhen Chen, Hui Liu, Zhengyuan Yi, Haoliang Li, Shiqi Wang, Siwei Ma | ACL 2026 |
| [`deepmed/`](algorithms/deepmed/) | DeepMed: Building a Medical DeepResearch Agent via Multi-hop Med-Search Data and Turn-Controlled Agentic Training & Inference | Zihan Wang, Hao Wang, Shi Feng, Xiaocui Yang, Daling Wang, Yiqun Zhang, Jinghao Lin, Xiaozhong Ji, Haihua Yang | ACL 2026 |
| [`boostqa/`](algorithms/boostqa/) | Large-Scale Diverse Synthesis for Mid-Training | Xuemiao Zhang, Chengying Tu, Can Ren, Rongxiang Weng, Hongfei Yan, Jingang Wang, Xunliang Cai | ACL 2026 |
| [`medssr/`](algorithms/medssr/) | Eliciting Medical Reasoning with Knowledge-enhanced Data Synthesis: A Semi-Supervised Reinforcement Learning Approach | Haolin Li, Shuyang Jiang, Ruipeng Zhang, Jiangchao Yao, Ya Zhang, Yanfeng Wang | ACL 2026 |
| [`mds/`](algorithms/mds/) | Data Selection for Multi-turn Dialogue Instruction Tuning | Bo Li, Shikun Zhang, Wei Ye | ACL 2026 |
| [`dp_synrag/`](algorithms/dp_synrag/) | Differentially Private Synthetic Text Generation for Retrieval-Augmented Generation (RAG) | Mori et al. | ACL 2026 |
| [`legaldrill/`](algorithms/legaldrill/) | LegalDrill: Diagnosis-Driven Synthesis for Legal Reasoning in Small Language Models | Li et al. | ACL 2026 |
| [`omniodata/`](algorithms/omniodata/) | OmniOData: Unleashing Small Language Models for OData Query Generation with Synthetic Data and Reinforcement Learning | Bai et al. | ACL 2026 |
| [`ryze/`](algorithms/ryze/) | Ryze: Evidence-Enriched Data Synthesis from Biomedical Papers | Huang et al. | ACL 2026 |
| [`annohid/`](algorithms/annohid/) | AnnoHID: LLM-Assisted Annotation Framework for Low-Resource Medical Texts | Ningtyas et al. | ACL 2026 |
| [`cqf_pitfalls/`](algorithms/cqf_pitfalls/) | Is a Document Educational or Just Wikipedia-Style? — Pitfalls of Classifier-Based Quality Filtering | Klimaszewski et al. | ACL 2026 |
| [`select/`](algorithms/select/) | SELECting over Tokens: Curating Pre-training Data at Scale via Token Classification | Tong et al. | ACL 2026 |
| [`scipedia/`](algorithms/scipedia/) | SciPedia: Unlocking the Value of Scientific Data for Pre-training | Qin et al. | ACL 2026 |
| [`edumath/`](algorithms/edumath/) | EDUMATH: Generating Standards-aligned Educational Math Word Problems | Christ et al. | ACL 2026 |
| [`graphsynth/`](algorithms/graphsynth/) | GraphSynth: Resolving the Diversity-Reliability Trade-off with Probabilistic Factor Graphs | Cheng et al. | ACL 2026 |
| [`promedical/`](algorithms/promedical/) | ProMedical: Hierarchical Fine-Grained Criteria Modeling for Medical LLM Alignment via Explicit Injection | Geng et al. | ACL 2026 |
| [`cyphersmith/`](algorithms/cyphersmith/) | CypherSmith: Transforming Text-to-Cypher Generation for LLMs with Synthetic Data | Zhang et al. | ACL 2026 |
| [`commonsyn/`](algorithms/commonsyn/) | Synthetic Data Generation for Training Diversified Commonsense Reasoning Models | Zhang et al. | ACL 2026 |
| [`quantumqa/`](algorithms/quantumqa/) | QuantumQA: Enhancing Scientific Reasoning via Physics-Consistent Dataset and Verification-Aware Reinforcement Learning | Qu et al. | ACL 2026 |
| [`wiki_audit_filter/`](algorithms/wiki_audit_filter/) | How Good is Your Wikipedia? Auditing Data Quality for Low-resource and Multilingual NLP | Tatariya et al. | ACL 2026 |
| [`hspd/`](algorithms/hspd/) | Detoxification for LLM: From Dataset Itself | Shao et al. | ACL 2026 |
| [`linkqa/`](algorithms/linkqa/) | LinkQA: Synthesizing Diverse QA from Multiple Seeds Strongly Linked by Knowledge Points | Zhang et al. | ACL 2026 |
| [`trouter/`](algorithms/trouter/) | Task-Aware LLM Routing with Multi-Level Task-Profile-Guided Data Synthesis for Cold-Start Scenarios | Liu et al. | ACL 2026 |
| [`synrank/`](algorithms/synrank/) | How Can Synthetic Data Improve Multilingual Language Model Pretraining? A Data Quality Perspective | Zhu et al. | ACL 2026 |
| [`medco/`](algorithms/medco/) | Text-Attributed Knowledge Graph Enrichment with Large Language Models for Medical Concept Representation | Kerdabadi et al. | ACL 2026 |
| [`rlpt/`](algorithms/rlpt/) | Reinforcement Learning on Pre-Training Data | Li et al. | ACL 2026 |
| [`gem_text2traj/`](algorithms/gem_text2traj/) | Unlocking Implicit Experience: Synthesizing Tool-Use Trajectories from Text | Xu et al. | ACL 2026 |
| [`lineage_tracer/`](algorithms/lineage_tracer/) | Tracing the Roots: A Multi-Agent Framework for Uncovering Data Lineage in Post-Training LLMs | Li et al. | ACL 2026 |
| [`rsda/`](algorithms/rsda/) | RSDA: Restoring Stale Data Affinity via Dynamic Renovation Strategy for Mitigating Data Scarcity | Liang et al. | ACL 2026 |
| [`wimbd/`](algorithms/wimbd/) | What’s In My Big Data? | Yanai Elazar, Akshita Bhagia, Ian Magnusson, Abhilasha Ravichander, Dustin Schwenk, Alane Suhr, Pete Walsh, Dirk Groeneveld, Luca Soldaini, Sameer Singh, Hannaneh Hajishirzi, Noah A. Smith, Jesse Dodge | [arXiv:2310.20707](https://arxiv.org/abs/2310.20707) |
| [`got_d/`](algorithms/got_d/) | Get More for Less: Principled Data Selection for Warming Up Fine-Tuning in LLMs | Feiyang Kang, Hoang Anh Just, Yifan Sun, Himanshu Jahagirdar, Yuanzhi Zhang, Rongxing Du, Anit Kumar Sahu, Ruoxi Jia | [arXiv:2405.02774](https://arxiv.org/abs/2405.02774) |
| [`instruction_backtranslation/`](algorithms/instruction_backtranslation/) | Self-Alignment with Instruction Backtranslation | Xian Li, Ping Yu, Chunting Zhou, Timo Schick, Omer Levy, Luke Zettlemoyer, Jason Weston, Mike Lewis | [arXiv:2308.06259](https://arxiv.org/abs/2308.06259) |
| [`silo/`](algorithms/silo/) | SILO Language Models: Isolating Legal Risk in a Nonparametric Datastore | Sewon Min, Suchin Gururangan, Eric Wallace, Weijia Shi, Hannaneh Hajishirzi, Noah A. Smith, Luke Zettlemoyer | [arXiv:2308.04430](https://arxiv.org/abs/2308.04430) |
| [`error_norm_truncation/`](algorithms/error_norm_truncation/) | Error Norm Truncation: Robust Training in the Presence of Data Noise for Text Generation Models | Tianjian Li, Haoran Xu, Philipp Koehn, Daniel Khashabi, Kenton Murray | [arXiv:2310.00840](https://arxiv.org/abs/2310.00840) |
| [`dfn/`](algorithms/dfn/) | Data Filtering Networks | Alex Fang, Albin Madappally Jose, Amit Jain, Ludwig Schmidt, Alexander Toshev, Vaishaal Shankar | [arXiv:2309.17425](https://arxiv.org/abs/2309.17425) |
| [`genie/`](algorithms/genie/) | Genie: Achieving Human Parity in Content-Grounded Datasets Generation | Asaf Yehudai, Boaz Carmeli, Yosi Mass, Ofir Arviv, Nathaniel Mills, Assaf Toledo, Eyal Shnarch, Leshem Choshen | [arXiv:2401.14367](https://arxiv.org/abs/2401.14367) |
| [`docta/`](algorithms/docta/) | Unmasking and Improving Data Credibility: A Study with Datasets for Training Harmless Language Models | Zhaowei Zhu, Jialu Wang, Hao Cheng, Yang Liu | [arXiv:2311.11202](https://arxiv.org/abs/2311.11202) |
| [`openmathinstruct2/`](algorithms/openmathinstruct2/) | OpenMathInstruct-2: Accelerating AI for Math with Massive Open-Source Instruction Data | Shubham Toshniwal, Wei Du, Ivan Moshkov, Branislav Kisacanin, Alexan Ayrapetyan, Igor Gitman | [arXiv:2410.01560](https://arxiv.org/abs/2410.01560) |
| [`entigraph/`](algorithms/entigraph/) | Synthetic continued pretraining | Zitong Yang, Neil Band, Shuangping Li, Emmanuel Candès, Tatsunori Hashimoto | [arXiv:2409.07431](https://arxiv.org/abs/2409.07431) |
| [`bigdocs/`](algorithms/bigdocs/) | BigDocs: An Open Dataset for Training Multimodal Models on Document and Code Tasks | Juan Rodriguez, Xiangru Jian, Siba Smarak Panigrahi, et al. | [arXiv:2412.04626](https://arxiv.org/abs/2412.04626) |
| [`instructrag/`](algorithms/instructrag/) | InstructRAG: Instructing Retrieval-Augmented Generation via Self-Synthesized Rationales | Zhepei Wei, Wei-Lin Chen, Yu Meng | [arXiv:2406.13629](https://arxiv.org/abs/2406.13629) |
| [`dataman/`](algorithms/dataman/) | DataMan: Data Manager for Pre-training Large Language Models | Ru Peng, Kexin Yang, Yawen Zeng, Junyang Lin, Dayiheng Liu, Junbo Zhao | [arXiv:2502.19363](https://arxiv.org/abs/2502.19363) |
| [`diversity_selection/`](algorithms/diversity_selection/) | Harnessing Diversity for Important Data Selection in Pretraining Large Language Models | Chi Zhang, Huaping Zhong, Kuan Zhang, Chengliang Chai, Rui Wang, et al. | [arXiv:2409.16986](https://arxiv.org/abs/2409.16986) |
| [`scilitllm/`](algorithms/scilitllm/) | SciLitLLM: How to Adapt LLMs for Scientific Literature Understanding | Sihang Li, Jin Huang, Jiaxi Zhuang, Yaorui Shi, Xiaochen Cai, Mingjun Xu, Xiang Wang, Linfeng Zhang, Guolin Ke, Hengxing Cai | [arXiv:2408.15545](https://arxiv.org/abs/2408.15545) |
| [`outlandish/`](algorithms/outlandish/) | How new data permeates LLM knowledge and how to dilute it | Chen Sun, Renat Aksitov, Andrey Zhmoginov, Nolan Andrew Miller, Max Vladymyrov, Ulrich Rueckert, Been Kim, Mark Sandler | [arXiv:2504.09522](https://arxiv.org/abs/2504.09522) |
| [`microtheories/`](algorithms/microtheories/) | From Models to Microtheories: Distilling a Model's Topical Knowledge for Grounded Question Answering | Nathaniel Weir, Bhavana Dalvi Mishra, Orion Weller, Oyvind Tafjord, Sam Hornstein, Alexander Sabol, Peter Jansen, Benjamin Van Durme, Peter Clark | [arXiv:2412.17701](https://arxiv.org/abs/2412.17701) |
| [`learn_by_interact/`](algorithms/learn_by_interact/) | Learn-by-interact: A Data-Centric Framework for Self-Adaptive Agents in Realistic Environments | Hongjin Su, Ruoxi Sun, Jinsung Yoon, Pengcheng Yin, Tao Yu, Sercan Ö. Arık | [arXiv:2501.10893](https://arxiv.org/abs/2501.10893) |
| [`adadpsyn/`](algorithms/adadpsyn/) | Data-adaptive Differentially Private Prompt Synthesis for In-Context Learning | Fengyu Gao, Ruida Zhou, Tianhao Wang, Cong Shen, Jing Yang | [arXiv:2410.12085](https://arxiv.org/abs/2410.12085) |
| [`quest/`](algorithms/quest/) | Quest: Query-centric Data Synthesis Approach for Long-context Scaling of Large Language Model | Chaochen Gao, Xing Wu, Qi Fu, Songlin Hu | [arXiv:2405.19846](https://arxiv.org/abs/2405.19846) |
| [`perplexity_pruning/`](algorithms/perplexity_pruning/) | Perplexed by Perplexity: Perplexity-Based Data Pruning With Small Reference Models | Zachary Ankner, Cody Blakeney, Kartik Sreenivasan, Max Marion, Matthew L. Leavitt, Mansheej Paul | [arXiv:2405.20541](https://arxiv.org/abs/2405.20541) |
| [`perplexity_correlations/`](algorithms/perplexity_correlations/) | Improving Pretraining Data Using Perplexity Correlations | Tristan Thrush, Christopher Potts, Tatsunori Hashimoto | [arXiv:2409.05816](https://arxiv.org/abs/2409.05816) |
| [`mind/`](algorithms/mind/) | MIND: Math Informed syNthetic Dialogues for Pretraining LLMs | Syeda Nahida Akter, Shrimai Prabhumoye, John Kamalu, Sanjeev Satheesh, Eric Nyberg, Mostofa Patwary, Mohammad Shoeybi, Bryan Catanzaro | [arXiv:2410.12881](https://arxiv.org/abs/2410.12881) |
| [`herald/`](algorithms/herald/) | Herald: A Natural Language Annotated Lean 4 Dataset | Guoxiong Gao, Yutong Wang, Jiedong Jiang, Qi Gao, Zihan Qin, Tianyi Xu, Bin Dong | [arXiv:2410.10878](https://arxiv.org/abs/2410.10878) |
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
