# MR-TRACE 评测与导出

训练使用合成数据选择快照。TSB-AD-M 按完整文件评测，事件定位和 TimeRCD 各有独立接口。每份权重和每种协议请用独立输出目录。下文命令从本仓库根目录执行。

## 1　导出与严格加载

MR-TRACE 19k 的预训练权重可直接用于第 2 节。这里介绍从本地训练快照另行导出的方法。

```bash
python -m pip install -e '.[benchmarks,industrial]'
python -m shifted_attention.evaluation export --checkpoint /path/to/best.pt --tasks both --output models/joint.pt
python -m shifted_attention.evaluation export --checkpoint /path/to/best.pt --tasks tsad --output models/detection.pt
```

训练快照含优化器和 NumPy 随机状态，仅加载受信任的本地文件。加载时根据架构 ID 构造模型，对完整权重采用 `strict=True`；若存在训练合同，同时核对配置。导出移除重建头，不携带训练和优化器状态。检测专用导出另移除定位器，保留三个统计特征分支、两阶段 ATF 和当前架构的全部检测头。MR-TRACE 19k 只有一个细尺度检测头。不可对检测专用文件调用根因定位。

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

## 2　MR-TRACE 的 TSB-AD-M 评测

### 2.1　提交结果

[TSB-AD PR #108](https://github.com/thedatumorg/TSB-AD/pull/108) 中的 MR-TRACE 19k 使用默认配置，在全部 **180 条多变量评测序列**上的 **VUS-PR 为 48.7658%**。下表对每个文件的指标等权求均值，两列均从未舍入的均值计算。九项指标均为越高越好。

| 指标 | 文件均值（0–1） | 文件均值（%） |
|:--|--:|--:|
| VUS-PR ↑ | **0.487658** | **48.7658%** |
| VUS-ROC ↑ | 0.867460 | 86.7460% |
| AUC-PR ↑ | 0.460150 | 46.0150% |
| AUC-ROC ↑ | 0.852769 | 85.2769% |
| Standard-F1 ↑ | 0.495022 | 49.5022% |
| PA-F1 ↑ | 0.654106 | 65.4106% |
| Event-based-F1 ↑ | 0.561440 | 56.1440% |
| R-based-F1 ↑ | 0.468844 | 46.8844% |
| Affiliation-F ↑ | 0.859746 | 85.9746% |

[逐文件指标 CSV](https://github.com/ayumurephael/TSB-AD/blob/4bb719fb46afb2f2f1952ac58420c9b5211a4e2a/benchmark_exp/leaderboard_results/Multi_MR-TRACE.csv) 和 [Run_Detector_M.py](https://github.com/ayumurephael/TSB-AD/blob/4bb719fb46afb2f2f1952ac58420c9b5211a4e2a/benchmark_exp/Run_Detector_M.py) 均指向提交时的代码版本。复现提交结果时，在该版本的 TSB-AD 仓库根目录执行 [PR 中的命令](https://github.com/thedatumorg/TSB-AD/pull/108)。评测对每条分数序列调用原版 `get_metrics`。

### 2.2　本仓库的评测流程

[19k 权重](https://huggingface.co/ayumurephael/MR-TRACE-19k) 是完整模型的 PyTorch 张量字典，包含训练期重建头，不含优化器、随机状态和训练数据。下载后保留文件名 `MR-TRACE-19k.pt`，放在 `models/` 下。推理接口校验 SHA-256，严格加载 379 个张量。联合推理保留 32,635,264 个参数，检测路径使用 23,176,951 个参数。

```bash
python -m pip install -e '.[benchmarks]'
python -m shifted_attention.evaluation prepare --data benchmarks --assets tsb-m
python -m shifted_attention.evaluation tsb --checkpoint models/MR-TRACE-19k.pt --data benchmarks --split M --outer-grid six --mode level --overlap 12 --output results/level-12
python -m shifted_attention.evaluation tsb --checkpoint models/MR-TRACE-19k.pt --data benchmarks --split M --outer-grid six --mode dual --overlap 4 --output results/dual-4
```

`--mode level` 和 `--mode dual` 分别启用原值和原值加差分。两种模式都接受 `--overlap 4` 或 `--overlap 12`。默认使用 `level` 和 `12`。每种组合使用独立目录，参数会写入预测清单并参与缓存校验。保留旧架构的历史评测接口，`native` 为单视图消融。

1. 从官方 Eva 清单读取 180 条多变量序列，删除缺失观测行并记录原行号。模型接收完整特征矩阵。文件名、标签和参考前缀均不进入评分。
2. 对每个 $d\in\{1,2,4,8,16,32\}$，从原始序列独立计算块均值。第 $j$ 块的原始点范围为 $[jd,\min((j+1)d,T))$，中心为首末有效下标的均值 $c_j$。差分在块均值上计算，取后一块减前一块，中心为两块中心的均值，长度比原值路少一。双路需要 $T>32$。
3. 每条视图按 2,048 点、步长 512 切窗，必要时加一个末端对齐窗。短于 2,048 的序列直接使用实际长度。每窗逐通道减去中位数，除以 IQR/1.349，尺度下限为 0.001，IQR 小于 0.001 时改用 1，裁剪至正负 30。每窗使用内部 1、8、32 倍特征和同一个细尺度检测头。对同一视图内覆盖相同位置的窗口 logits 求算术平均。
4. 在每个视图的原有网格上先做 Softplus。令 $k\in\{4,12\}$，将已激活分数覆盖到 $[c_j-kd/2,c_j+kd/2)$，每个原始时刻取所有实际覆盖分数的最大值。末块使用实际长度，区间左闭右开。原值 1 倍保持原位，差分 1 倍仍需恢复。每条路径分别将六个恢复后的向量等权平均。双路输出两条路径的原始均分之和。输出为长度 $T$ 的连续分数，数值越大异常证据越强。此算法适用于离线分析。
5. 全部预测完成后，由独立 CPU 进程读取标签。使用原 CSV 精度第一传感器和 `find_length_rank(...,rank=1)` 确定周期，调用 [TSB-AD 固定版本](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5) 的 `get_metrics`。主指标 VUS-PR ↑，同步报告 VUS-ROC ↑、AUC-PR ↑、AUC-ROC ↑、Standard-F1 ↑、PA-F1 ↑、Event-based-F1 ↑、R-based-F1 ↑、Affiliation-F ↑。九项均按文件等权平均，再乘 100。
6. 完整结果位于 `summary.json` 的 `file_macro_percent.M`，原始 0–1 宏平均位于 `split_series_weighted.M.metrics`。各来源及来源等权结果只用于诊断。分母不足、保留行上缺少任一标签类别、分数非有限或原生视图无覆盖均报错。

可将预测和评分分两次执行，提前释放 GPU 资源。

```bash
python -m shifted_attention.evaluation tsb --checkpoint models/MR-TRACE-19k.pt --data benchmarks --output results/selected/six --predict-only
python -m shifted_attention.evaluation score-tsb --data benchmarks --output results/selected/six
```

输出目录中的 `prediction-manifest.json` 记录代码哈希、模型及文件哈希、内外倍率、聚合顺序、归一化、指标版本、观测行号哈希和运行环境。每个 `.npz` 仅有 `score`、`valid_windows`、`source_rows`，分别为逐点 FP64 分数、原生视图命中数和丢弃缺失行之前的零基原始行号。逐文件 `.prediction.json` 记录耗时和显存，评分后的同名 `.json` 保存指标。重复执行相同命令可以复用校验一致的结果。若代码、权重、协议、文件或分数校验和变化，重新执行预测。判定运行完整时先确认清单中的 `complete` 和汇总文件中的 `manifest_sha256` 均与本次预测对应。

## 3　TimeRCD 与历史评测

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

事件定位按登记的正常参考段归一化，未给定时取事件前最多 512 行。事件内按 512 / 128 切窗，运行内部三分支和细尺度三轮 ACER-GRU，对每通道取有效窗内最大 sigmoid 根因概率。多根因同时允许。给出逐事件证据与 Hit@1、MRR、AP、Recall@k、AC@k 等排名指标。MSDS 的度量代理与直接注入服务分别按各自真值计算。

如另外传入 `--threshold`，使用冻结的合成校准概率阈值进行告警及匹配后定位。该路径使用事件协议的单外网格概率，不对 TSB-AD 六尺度的正证据施加概率阈值。SWaT 或 WADI.A2 仍需授权数据和同一发行版的直接目标事件表。用 `python -m shifted_attention.evaluation industrial --spec release-spec.json --data benchmarks` 导入，再对输出的 ledger 运行相同的 `rca` 命令。具体字段和约束见 [导入器](shifted_attention/evaluation/adapters.py) 与 [事件评分](shifted_attention/evaluation/rca.py)。
