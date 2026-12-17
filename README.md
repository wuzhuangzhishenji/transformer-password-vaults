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

## 蜜罐口令库编码解码演示

原模型在 128 个留出合成库上全部逐条还原，覆盖 398 条口令。另有 128 组等长随机种子通过格式检查。详见[编码解码实验记录](docs/dte-summary.md)。

从 GitHub 新克隆的项目不含本机权重、虚拟环境和训练划分文件。没有原始模型时，可先运行测试，或按上面的命令完成本地训练，再运行下面的短流程检查。复核历史演示需要原始模型和对应的数据划分。

双击项目根目录的 `DTE_demo.cmd` 可在本机直接演示。程序会从两个已保存的种子还原同一合成口令库，现场重新编码并解码，再显示一个随机种子的解码结果。无需训练，不修改已有实验文件。

### 从文件复核 128 个合成库

本次使用 `20261128_164307_c1a19d` 的模型和原实验选用的 1,024 个合成测试库，以抽样种子 20261216 无放回抽取 128 个库。编码后由独立 Python 进程重新加载权重，逐库比对列表内容、重复项和顺序。随机种子只检查条数、长度及字符范围。运行前请保留原有模型、数据划分和本机环境。

结果目录为 `results/dte_128_20261216`。其中 `summary.json` 为统计，`checks.csv` 为逐库记录，`manifest.json` 记录文件摘要、抽样索引和字节偏移。各阶段计时排除加载模型和文件读写。仅在原机器上验证。

在项目根目录用 PowerShell 重新做一次实验，请使用新的输出目录，避免覆盖现有结果。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\scripts\dte_experiment.py run --samples 128 --out .\runs\dte_repeat_01
```

抽样索引固定，编码和随机对照使用新随机数。仅对刚生成的副本重复解码时可用 `verify --out .\runs\dte_repeat_01` 替换上述 `run` 及后续参数，会更新该副本的统计和计时。

### 短流程检查

在本项目根目录用 PowerShell 运行。默认读取 `runs/latest_run.txt` 指向的本地训练结果，使用已训练的模型，无需重新训练。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\scripts\demo_dte.py
```

演示先把有重复项的三条合成口令编码两次，检查两个不同种子能否逐项还原同一列表。随后检查长度边界、留出合成库和随机种子。默认抽取测试集前 4 个库。复查本轮 32 个样本可运行以下命令。

```powershell
.\.venv\Scripts\python.exe -X utf8 .\scripts\demo_dte.py --run-dir .\runs\20261128_164307_c1a19d --samples 32
```

本轮统计保存在 `results/dte_checks.json`。加上 `--report .\results\dte_repeat.json` 可另存复查结果。每次重新随机选点，种子和随机解码内容会变化。

### 原理和范围

1. `scripts/vault_dte.py` 中的 `VaultDTE.encode(vault)` 保持输入顺序，使用已出现的所有字符和分隔符预测下一字符。它与训练脚本中仅做分词的 `encode` 功能不同。
2. 以模型权重分配概率区间。具体做法是先为每个可用符号预留一个整数，再按条件概率划分余下的 32 位整数空间。编码在目标符号区间内均匀选点，解码用同样的区间查回符号。每条首字符禁止分隔符，满 25 字符时强制结束。
3. 每条固定占 25 个大端 32 位整数，共 100 字节。提前结束的剩余位置随机填充，解码时跳过。`VaultDTE.decode(seed)` 从种子长度得到条数。支持 1 至 10 条，每条 1 至 25 个可打印 ASCII 字符。条数可见，不含网站和用户名。

这是独立的区间编码原型，未验证与作者种子格式互通。两端应使用相同权重、推理环境和计算路径，跨设备浮点差异可能改变边界。随机种子测试仅核对条数、长度和字符范围。原型未接入主口令或蜜加密，种子可直接解码，仅用于合成数据。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 论文与代码来源

Haibo Cheng, Fugeng Huang, Jiahong Yang, Wenting Li, Ping Wang. Practically Secure Honey Password Vaults: New Design and New Evaluation against Online Guessing. USENIX Security 2025, pp. 7781–7798.

- [论文与复现附录](https://www.usenix.org/conference/usenixsecurity25/presentation/cheng-haibo)
- [作者公开代码与合成数据](https://zenodo.org/records/15710727)
- 上游来源及许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
