# 来源与许可说明

本项目使用以下公开研究产物中的部分核心源码及附带合成数据：

**Practically Secure Honey Password Vaults: New Design and New Evaluation against Online Guessing**

作者：Haibo Cheng、Fugeng Huang、Jiahong Yang、Wenting Li、Ping Wang。

发布地址：https://zenodo.org/records/15710727

DOI：10.5281/zenodo.15710727。

该研究产物在Zenodo发布页标注的许可为 **Creative Commons Attribution 4.0 International**。许可正文：https://creativecommons.org/licenses/by/4.0/legalcode 。

`vendor/honeyvault` 下保留的模型、配置、分布式工具和Transformer组件文件，内容保持上游原样；具体文件及SHA256见 `vendor/source_manifest.json`。仅选取本项目运行需要的文件，原有来源记录保留。

`data/source/synthetic_triples.txt` 来自同一公开代码包中的 `fake_triple_train.txt`，仅重命名，内容未改。它是作者提供的合成口令库，不是受限真实口令库数据集。

本项目另行实现了本地训练调度、时间与资源控制、检查点保存、生成适配、统计评估和报告。上游论文的安全性结论不能直接作为本项目生成结果的安全性结论。
