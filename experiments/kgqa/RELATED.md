# 与已有工作的关系

与本实验最接近的是 MetaKV（KDD 2026）。作者在 HotpotQA 和 MetaQA 上评估了按图边限制注意力的拓扑掩码，同时缓存可在不同查询间复用的图结构，再填入查询相关实体。图拓扑掩码与 KV 复用的组合已有直接先例。本实验考察另一个可测量的问题：冻结通用生成模型后，WebQSP 的真实实体连接能否比每行保留相同连接数的打乱对照更好地保留答案，以及这种稀疏性在硬件块尺度还剩多少。[MetaKV](https://doi.org/10.1145/3770855.3817942)

Graph-KV（NeurIPS 2025）让目标文本段只读取图中指定来源段的 KV，形成块稀疏注意力，并为来源段和目标段安排位置编码。它在 RAG、引文图问答和论文分类上做了评估。本实验维持原始序列位置，将连边细化到三元组中的实体 token。[Graph-KV](https://proceedings.neurips.cc/paper_files/paper/2025/hash/62caaa619dfa26bbc6eb7a0c1b8026f1-Abstract-Conference.html)

SubGCache（AAAI 2026）按查询子图聚类，预先计算代表子图的 KV，并在相似查询间复用。MGRAG（PVLDB 2026）按事件和实体关联选择要重新计算的 token。两者都直接评估缓存服务成本。本实验逐题重新编码相同证据，所以准确率与密度可以归因于本次掩码干预，跨请求复用收益需要单独测量。[SubGCache](https://ojs.aaai.org/index.php/AAAI/article/view/40827) · [MGRAG](https://www.vldb.org/pvldb/vol19/p2480-wang.pdf)

ReasoningLM（EMNLP 2023）在知识图谱问答中已经使用子图感知的自注意力，并以子图和合成问题适配模型。它提供了评估冻结模型之后可比较的训练方向。[ReasoningLM](https://aclanthology.org/2023.emnlp-main.228/)
