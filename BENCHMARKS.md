# Multi-resolution TRACE 评测与导出

训练使用合成数据选择快照。TSB-AD-M 按完整文件评测，事件定位和 TimeRCD 各有独立接口。每份权重和每种协议请用独立输出目录。下文命令从本仓库根目录执行。

## 1　导出与严格加载

```bash
python -m pip install -e '.[benchmarks,industrial]'
python -m shifted_attention.evaluation export --checkpoint /path/to/best.pt --tasks both --output models/joint.pt
python -m shifted_attention.evaluation export --checkpoint /path/to/best.pt --tasks tsad --output models/detection.pt
```

训练快照含优化器和 NumPy 随机状态，仅加载受信任的本地文件。加载时根据架构 ID 构造模型，对完整权重采用 `strict=True`；若存在训练合同，同时核对配置。导出移除重建头，不携带训练和优化器状态。检测专用导出另移除定位器，三个统计特征分支、两阶段 ATF 和三个逐点头都保留。不可对检测专用文件调用根因定位。

| 标准分流版本 | 参数量 | 用途 |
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

## 2　TSB-AD-M 六外网格

```bash
python -m shifted_attention.evaluation prepare --data benchmarks --assets tsb-m
python -m shifted_attention.evaluation tsb --checkpoint models/detection.pt --data benchmarks --split M --outer-grid six --output results/selected/six
python -m shifted_attention.evaluation tsb --checkpoint models/detection.pt --data benchmarks --split M --outer-grid native --output results/selected/native
```

TRACE 和 Multi-resolution TRACE 的 `tsb` 命令默认执行 `--split M --outer-grid six`。对早期 TRACE 需要复现旧归一化时，明确传 `--outer-grid legacy`。早期 SRSA 权重选择六尺度时传 `--outer-grid six`，否则保留旧版默认评测。Multi-resolution TRACE 不开放旧前缀协议。可选 `--assets tsad` 下载含单变量和 TimeRCD 依赖的完整集合。

1. 固定官方 Eva 多变量 180 文件，排除 Tuning。预测仅按特征列丢弃缺失行，保存原始行号。没有按文件名参考前缀切分。
2. 以完整特征矩阵从第 0 行独立生成 1、2、4、8、16、32 倍非重叠均值视图，保留尾部不足段的真实中心。每个视图按 2,048 / 512 切窗，加一个不重复的末端对齐窗。短序列仅使用实际长度。
3. 在视图窗内逐传感器按中位数和 IQR 稳健归一，裁剪到正负 30。每窗都走模型内部 1、8、32 倍分支。各分支的八个显式统计量来自该窗内下采样前的对应区间，完整 patch 分别取 8、64、256 个视图行。统计量不跨外窗提取。
4. 对重叠窗口的等效 logits 求平均，再从视图块中心线性插值回原行号，两端恒定延拓。对各视图单独做 Softplus 再等权平均。最终输出为非负连续证据。外网格 `native` 只用 1 倍视图，模型内部三支全部保留。
5. 全部预测完成后，由独立 CPU 进程读取标签。使用原 CSV 精度第一传感器和 `find_length_rank(...,rank=1)` 确定周期，调用 [TSB-AD 固定版本](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5) 的 `get_metrics`。主指标 VUS-PR ↑，同步报告 VUS-ROC ↑、AUC-PR ↑、AUC-ROC ↑、Standard-F1 ↑、PA-F1 ↑、Event-based-F1 ↑、R-based-F1 ↑、Affiliation-F ↑。九项均按文件等权平均，再乘 100。
6. 完整结果位于 `summary.json` 的 `file_macro_percent.M`，原始 0–1 宏平均位于 `split_series_weighted.M.metrics`。各来源及来源等权结果只用于诊断。分母不足、保留行上缺少任一标签类别、分数非有限或原生视图无覆盖均报错。

可将预测和评分分两次执行，提前释放 GPU 资源。

```bash
python -m shifted_attention.evaluation tsb --checkpoint models/detection.pt --data benchmarks --output results/selected/six --predict-only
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
