# 基于 Transformer 的口令库生成实验

基于 USENIX Security 2025 论文 *Practically Secure Honey Password Vaults* 的公开核心模型，实现口令库训练、生成与统计评估。模型为12层、768维、12个注意力头，共85,205,090个参数；数据为作者代码包附带的合成口令库。

本项目研究生成流程与数据分布，尚未执行论文中的区分攻击、在线猜测及蜜账号安全评估。生成结果不作为个人账号密码推荐。

## 安装与运行

需要 Windows PowerShell、NVIDIA显卡和可用驱动，环境安装使用 [uv](https://docs.astral.sh/uv/)。建议至少8 GB显存、16 GB系统内存和10 GB可用存储。

在项目目录中执行：

```powershell
.\setup_local.ps1
.\run_local.ps1
```

安装使用 Python 3.10、PyTorch 2.3.0和CUDA 11.8运行库。已有环境时可直接执行第二条命令。实际安装记录见 `requirements-gpu.lock.txt`。

默认训练32,768个口令库，验证和测试各1,024个，最多3轮，生成1,000个口令库。流程先测显存和速度，运行预算为120分钟，必要的检查点保存与收尾可能略微超时。

可在独立终端运行，无需保持聊天或编辑器打开。电脑应接通电源并避免睡眠；训练期间按一次 `Ctrl+C`，程序会完成当前参数更新并保存进度。强制关闭终端不能保证保存最近的训练。

## 常用命令

```powershell
# 查看参数
.\run_local.ps1 --help

# 短流程验证
.\run_local.ps1 --smoke --budget-minutes 5

# 从已有检查点继续训练
.\run_local.ps1 --stage train --resume '.\runs\运行目录\latest_checkpoint.pt'

# 使用已有最佳模型生成，再评估
.\run_local.ps1 --stage generate --run-dir '.\runs\运行目录'
.\run_local.ps1 --stage evaluate --run-dir '.\runs\运行目录'
```

续训沿用原来的总轮数，不会自动追加轮数。完整运行每次建立独立目录；对同一目录再次生成或评估，会更新该目录的对应结果。

## 项目结构

| 目录 | 内容 |
| --- | --- |
| `scripts` | 训练、生成、评估及终端入口 |
| `vendor` | 作者核心代码、来源与校验记录 |
| `data/source` | 公开代码包附带的合成数据 |
| `tests` | 数据隔离、因果遮挡、续训、缓存及指标检查 |
| `results` | 已完成实验的轻量结果与图表 |
| `docs` | 实验报告 |
| `runs` | 本机完整运行记录和权重，不纳入Git |

## 实验结果

在 RTX 4060 Laptop 8 GB、16 GB系统内存上完成3轮训练，全流程约28分钟，生成1,000个口令库、共2,992条口令。峰值显存预留约2.35 GiB。

| 指标 | 结果 |
| --- | ---: |
| 随机初始化模型测试NLL | 5.309 |
| 字符频率基线测试NLL | 3.436 |
| 训练后模型测试NLL | 1.877 |
| 参照数据平均库内复用率 | 24.69% |
| 生成数据平均库内复用率 | 25.64% |
| 参照数据近似变体比例 | 10.31% |
| 生成数据近似变体比例 | 23.38% |

NLL按有效字符汇总，越低表示对留出合成数据的预测越好。库内复用率按库平均；近似变体指不同口令对的归一化编辑距离不超过0.3。格式与库大小受到生成约束，不能据此证明生成质量。单条口令允许跨数据组重复，完整口令库在划分前去重。

结果表明模型学到了合成数据中的序列规律，但近似变体偏多。统计相近不等于可以抵抗区分攻击，也不代表已经匹配真实用户的口令库分布。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 论文与代码来源

Haibo Cheng, Fugeng Huang, Jiahong Yang, Wenting Li, Ping Wang. Practically Secure Honey Password Vaults: New Design and New Evaluation against Online Guessing. USENIX Security 2025, pp. 7781–7798.

- [论文与复现附录](https://www.usenix.org/conference/usenixsecurity25/presentation/cheng-haibo)
- [作者公开代码与合成数据](https://zenodo.org/records/15710727)
- 上游来源及许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
