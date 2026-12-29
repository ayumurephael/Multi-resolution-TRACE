# MR-TRACE(ZS) 评测与导出

## 19k 推理复核

[17 种方法论文表](docs/timercd/README.md) · [单变量协议差异](docs/timercd/paired/README.md) · [60 种榜单方法实测](docs/speed/README.md) · [整网测速复现](docs/speed/paired/README.md)

使用原 19k 检测权重和同一入口。H100 上首次运行可能触发编译和形状捕获。可复用同一 reader 处理多条序列，缓存不保存上一条序列的预测供下一条使用。比较速度时分别报告首次调用、固定形状稳态和变长输入。多变量和单变量使用各自的检测器参数量。

模型使用合成数据预训练。TSB-AD-U 和 TSB-AD-M 按完整文件评测，事件定位和 TimeRCD 各有独立接口。每份权重和每种协议请用独立输出目录。下文命令从本仓库根目录执行。

## 1　导出与严格加载

MR-TRACE(ZS) 19k 的预训练权重可直接用于第 2 节。这里介绍从本地训练快照另行导出的方法。

```bash
python -m pip install -e '.[benchmarks,industrial]'
python -m shifted_attention.evaluation export --checkpoint /path/to/best.pt --tasks both --output models/joint.pt
python -m shifted_attention.evaluation export --checkpoint /path/to/best.pt --tasks tsad --output models/detection.pt
```

训练快照含优化器和 NumPy 随机状态，仅加载受信任的本地文件。加载时根据架构 ID 构造模型，对完整权重采用 `strict=True`；若存在训练合同，同时核对配置。导出移除重建头，不携带训练和优化器状态。检测专用导出另移除定位器，保留三个统计特征分支、两阶段 ATF 和当前架构的全部检测头。MR-TRACE(ZS) 19k 只有一个细尺度检测头。不可对检测专用文件调用根因定位。

| 早期三检测头版本 | 参数量 | 用途 |
|---|---:|---|
| 训练快照 | 47,044,495 | 恢复训练、评测和导出 |
| 联合导出 | 46,518,414 | 诊断两任务 |
| 检测导出 | 37,060,101 | 仅异常检测 |

已导出的文件可用仅权重加载器读取。下例传入原始二维观测矩阵，不传入标签、文件名、时间戳或参考前缀。

```python
import numpy as np
from shifted_attention.evaluation.inference import Predictor

model = Predictor("models/detection.pt", "cuda", weights_only=True)
x = np.load("observations.npy", allow_pickle=False)
scores, native_counts = model.outer_scores(x, grid="six")
```

## 2　MR-TRACE(ZS) 的 TSB-AD 评测

下表使用冻结的 19k 权重。逐文件计算九项指标，在各组内等权平均。完整分数来自已有六路 logit 的重放，另用官方 U、M 脚本抽查原始输入到指标的完整路径。

| 指标 ↑ | TSB-AD-U · 350 | TSB-AD-M · 180 |
|:--|--:|--:|
| VUS-PR | **58.0537%** | **59.8487%** |
| VUS-ROC | 91.2765% | 91.8185% |
| AUC-PR | 52.4026% | 56.9420% |
| AUC-ROC | 88.7901% | 90.0529% |
| Standard-F1 | 55.0839% | 60.3929% |
| PA-F1 | 74.5610% | 79.6220% |
| Event-based-F1 | 66.1753% | 70.8824% |
| R-based-F1 | 51.7670% | 54.7347% |
| Affiliation-F | 90.6259% | 90.3621% |

[TSB-AD-U · 350 CSV rows](https://github.com/ayumurephael/TSB-AD/blob/5ede87ac45a10b3154580a6158f57c2c0774aa3d/benchmark_exp/leaderboard_results/Uni_MR-TRACE%28ZS%29.csv) · [TSB-AD-M · 180 CSV rows](https://github.com/ayumurephael/TSB-AD/blob/5ede87ac45a10b3154580a6158f57c2c0774aa3d/benchmark_exp/leaderboard_results/Multi_MR-TRACE%28ZS%29.csv) · [PR #108](https://github.com/TheDatumOrg/TSB-AD/pull/108) · [推理速度与参数](docs/speed/README.md)

从 [Hugging Face](https://huggingface.co/ayumurephael/MR-TRACE-19k) 下载 `MR-TRACE-19k.pt` 到 `models/`，使用新目录存放结果。单变量和多变量检测分别使用 11,773,360 和 23,176,951 个参数。

```bash
python -m pip install -e '.[benchmarks]'
python -m shifted_attention.evaluation prepare --data benchmarks --assets tsad metrics
python -m shifted_attention.evaluation tsb --checkpoint models/MR-TRACE-19k.pt --data benchmarks --split both --output results/mr-trace-zs-v2
```

换用 `--split U` 或 `--split M` 可单独评测。预测与评分也能分开执行，先在最后一条命令追加 `--predict-only`，再运行 `python -m shifted_attention.evaluation score-tsb --data benchmarks --output results/mr-trace-zs-v2`。检查 `prediction-manifest.json` 中的 `mr-trace-zs-v2` 标识和 `summary.json` 的 `file_macro_percent`，U 和 M 应分别有 350 和 180 条结果。

## 3　TimeRCD 表 1 与历史评测

新版 MR-TRACE(ZS) 19k 的论文协议请使用 [专用评测脚本](docs/timercd/run_timercd.py)。[结果表和复现命令](docs/timercd/README.md) 包含 11 个单变量来源、5 个多变量来源及 768 个文件的逐项指标。保留的历史命令使用另一条推理路径。

### 历史版本

```bash
python -m shifted_attention.evaluation prepare --data benchmarks --assets tsad metrics
python -m shifted_attention.evaluation timercd --checkpoint models/detection.pt --data benchmarks --output results/selected/timercd
```

[TimeRCD 表 1](https://github.com/thu-sail-lab/Time-RCD/tree/768bb4e2b019280bd47eb116ef976ca1b8360b0f) 仍按原 16 个来源，700 条单变量与 68 条多变量评测。以文件名给定的前缀拟合正常统计，在保留行上仅对后缀评分，默认 5,000 / 2,500 滑窗，重叠 logits 先平均后 sigmoid。默认采用作者 fast 网格。该协议与 TSB-AD 六外网格结果分开保存。

## 4　根因定位

```bash
python -m shifted_attention.evaluation prepare --data benchmarks --assets msds msds-services
python -m shifted_attention.evaluation rca --checkpoint models/joint.pt --data benchmarks --ledger benchmarks/rca/msds.json --output results/selected/msds
python -m shifted_attention.evaluation rca --checkpoint models/joint.pt --data benchmarks --ledger benchmarks/rca/msds-direct-service-logs.json --output results/selected/msds-services
```

已知事件的局部排名可在 `rca` 命令中指定 `--root-readout local-4x8`，需使用联合权重、至少两个通道、事件前历史且各时块有有效观测。此模式返回排名分数，不能同时传入 `--threshold`。默认 `--root-readout full` 保留完整事件读出。

事件定位按登记的正常参考段归一化，未给定时取事件前最多 512 行。事件内按 512 / 128 切窗，运行内部三分支和细尺度三轮 ACER-GRU，对每通道取有效窗内最大 sigmoid 根因概率。多根因同时允许。给出逐事件证据与 Hit@1、MRR、AP、Recall@k、AC@k 等排名指标。MSDS 的度量代理与直接注入服务分别按各自真值计算。

如另外传入 `--threshold`，使用冻结的合成校准概率阈值进行告警及匹配后定位。该路径使用事件协议的单外网格概率，不对 TSB-AD 的连续分数施加概率阈值。SWaT 或 WADI.A2 仍需授权数据和同一发行版的直接目标事件表。用 `python -m shifted_attention.evaluation industrial --spec release-spec.json --data benchmarks` 导入，再对输出的 ledger 运行相同的 `rca` 命令。具体字段和约束见 [导入器](shifted_attention/evaluation/adapters.py) 与 [事件评分](shifted_attention/evaluation/rca.py)。
