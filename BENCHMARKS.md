# MR-TRACE(ZS) 评测与导出

模型使用合成数据预训练。TSB-AD-M 按完整文件评测，事件定位和 TimeRCD 各有独立接口。每份权重和每种协议请用独立输出目录。下文命令从本仓库根目录执行。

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

## 2　MR-TRACE(ZS) 的 TSB-AD-M 评测

### 2.1　提交结果

MR-TRACE(ZS) 使用第 19,000 步的冻结权重，在 TSB-AD-M 的 **180 条评测序列**上取得 **55.7912% VUS-PR**。各项指标先逐文件计算，再对所有文件等权求均值。两列数值分别由未舍入的均值计算。

| 指标 | 文件均值（0–1） | 文件均值（%） |
|:--|--:|--:|
| VUS-PR ↑ | **0.557912** | **55.7912%** |
| VUS-ROC ↑ | 0.884881 | 88.4881% |
| AUC-PR ↑ | 0.534383 | 53.4383% |
| AUC-ROC ↑ | 0.874146 | 87.4146% |
| Standard-F1 ↑ | 0.568170 | 56.8170% |
| PA-F1 ↑ | 0.730998 | 73.0998% |
| Event-based-F1 ↑ | 0.652042 | 65.2042% |
| R-based-F1 ↑ | 0.543618 | 54.3618% |
| Affiliation-F ↑ | 0.881644 | 88.1644% |

[逐文件指标 CSV](https://github.com/ayumurephael/TSB-AD/blob/2f1dde402ded4b2e8ca77703b7bd53e97c9bf102/benchmark_exp/leaderboard_results/Multi_MR-TRACE%28ZS%29.csv) · [官方评测入口](https://github.com/ayumurephael/TSB-AD/blob/2f1dde402ded4b2e8ca77703b7bd53e97c9bf102/benchmark_exp/Run_Detector_M.py) · [TSB-AD PR #108 与复现命令](https://github.com/thedatumorg/TSB-AD/pull/108)

### 2.2　本仓库的评测流程

从 [Hugging Face](https://huggingface.co/ayumurephael/MR-TRACE-19k) 下载 `MR-TRACE-19k.pt`，放在 `models/` 下。加载器校验文件的 SHA-256 并严格加载 379 个张量。权重包含重建头，共 33,161,345 个参数。移除重建头后，联合推理保留 32,635,264 个参数，检测路径使用 23,176,951 个参数。

```bash
python -m pip install -e '.[benchmarks]'
python -m shifted_attention.evaluation prepare --data benchmarks --assets tsb-m
python -m shifted_attention.evaluation tsb --checkpoint models/MR-TRACE-19k.pt --data benchmarks --split M --output results/mr-trace-zs
```

1. 读取官方 Eva 清单中的 180 个多变量文件，去除缺失观测行并记录原始行号。评分接口接收特征矩阵。
2. 分别按 1、2、4、8、16、32 点从原始序列独立计算块均值。每个视图使用 2,048 点窗口和 512 点步长。不足一窗时使用实际长度，末端未对齐时追加一个右对齐窗口。
3. 每窗逐通道减去中位数，再除以 `max(IQR/1.349, 0.001)`。IQR 小于 0.001 时除数取 1。将结果裁剪至 ±30，送入同一组网络权重。网络内部融合三个分辨率的特征，使用一个细尺度检测头。
4. 在每个视图内，对覆盖同一位置的窗口 logit 取均值。将各视图对齐到原始时间轴后，调用[逐点评分函数](shifted_attention/evaluation/_mr_trace_grid.py)输出长度与输入行数相同的 FP64 向量。
5. 全部预测完成后，独立的 CPU 进程读取标签。它以 CSV 原始精度读取第一通道，调用 `find_length_rank(..., rank=1)` 确定周期，然后使用 [TSB-AD 指标实现](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5) 的 `get_metrics` 计算九项指标。
6. 在 `summary.json` 中查看 `file_macro_percent.M` 的百分数和 `split_series_weighted.M.metrics` 的 0–1 均值。每项指标的文件分母都应为 180。

也可以分两步执行，预测完成后即可释放 GPU。

```bash
python -m shifted_attention.evaluation tsb --checkpoint models/MR-TRACE-19k.pt --data benchmarks --split M --output results/mr-trace-zs --predict-only
python -m shifted_attention.evaluation score-tsb --data benchmarks --output results/mr-trace-zs
```

输出目录中的 `prediction-manifest.json` 记录协议 `mr-trace-zs-v1`、代码和文件哈希、权重哈希、内外倍率、指标版本及运行环境。每份 `.npz` 保存逐点分数 `score`、原生视图命中数 `valid_windows` 和原始行号 `source_rows`。逐文件 `.prediction.json` 记录推理耗时与显存，评分后的同名 `.json` 保存指标。再次运行时，程序核对预测配置、输入和输出校验和，匹配的文件可以复用。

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
