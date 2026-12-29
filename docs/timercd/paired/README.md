# 单变量协议对照实验

[图表与完整分解（下载后打开）](index.html) · [17 种方法总表](../README.md)

论文协议按 11 个来源等权平均，MR-TRACE 为 48.68%，Time-RCD 论文为 50.55%。TSB-AD-U 的两份提交结果分别为 58.05% 和 52.24%，使用的预测区间不同。配对实验采用 TSB-AD 中的 Time-RCD 适配器，统一两个模型的区间和评分程序。其重测数值与论文原值分列。

| 统一口径 | 条数 | MR-TRACE VUS-PR ↑ | Time-RCD 重测 ↑ | 差值（百分点） |
|:--|--:|--:|--:|--:|
| 共有文件，整段 | 198 | 46.60 | 46.87 | −0.27 |
| 仅 TSB-AD-U，整段 | 152 | 72.97 | 51.94 | +21.04 |
| TSB-AD-U 全部整段 | 350 | 58.05 | 49.07 | +8.98 |
| 论文有效后缀，文件等权 | 694 | 48.18 | 55.63 | −7.45 |
| 论文有效后缀，来源等权 | 694 | 48.68 | 51.55 | −2.87 |

同一批 U 文件上，从 1× 到六倍率再加支持度，时长中位数大于 128 点的一组从 36.47% 提升到 61.55%、65.66%。中位数为 1 的一组从 55.72% 下降到 48.23%，再回升到 57.99%，仍落后于 Time-RCD 的 83.16%。建议先在独立验证集上检查点级还原和训练标签对单点的保真度。分组依据真实标签，只做诊断。

## 如何复核

在此目录运行 `python build_audit.py`。表格使用原始小数，乘 100 后展示。构建依赖 pandas 和 NumPy，会读取父目录的 `per_file.csv`。文件名是逐行关联键。脚本同时核对清单交集、VUS-PR 复算值、贡献之和及分母。

* [length.csv](length.csv) 包含 852 个文件的并集。tsb、paper 是清单标志。full 为整段，crop 为裁剪整段分数，test 为后缀独立推理按 TSB 周期计分，paper 为同一后缀用作者周期计分。tr_published 是 [原提交](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/benchmark_exp/leaderboard_results/Uni_Time_RCD.csv)，tr_samepub 是按提交给出的周期复测。mr_native 指本地支持度之前的融合。缺失的交叉项表示该文件不属于对应清单或后缀无正例。
* [four.csv](four.csv) 记录同一作者网格上的三个 F 指标。scenario=full 记录两种预测，suffix 下 MR-TRACE 已在 [per_file.csv](../per_file.csv)，这里只记录 Time-RCD 重测。
* [ablate.csv](ablate.csv) 记录 TSB-AD-U 的外部 1×、六倍率、最终分数与 Time-RCD。每次仅切换读出方式，冻结相同 19k。每个文件重新按完整原序列估计 TSB 周期，使用 250 个 VUS 阈值。
* [events.csv](events.csv) 记录 694 个有效后缀的离线事件诊断。normal 参考为同一文件中真值正常的点。比较中心点与正常点分数时平手计 0.5，中心附近仅比较有效正常点，百分位使用中秩。单点量仅对有单点的文件定义。未将诊断阈值交给模型。
* [Time-RCD 适配器](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/models/Time_RCD.py) 使用窗口上限 15,000，批量 4，单变量权重。完整协议复现见[上级目录](../README.md)。本目录提供配对结果重建，不分发原始基准或权重。

## 从原始时序复测一条序列

安装主仓库，按 [TimeRCD 说明](../README.md) 准备原始 CSV 和作者评分代码。另按 [H100 环境设置](../../speed/paired/README.md) 把包含 Time_RCD 模型的 TSB-AD 提交加入 PYTHONPATH。在本目录运行以下命令。默认示例为首条 NAB。可用 --file 切换到并集内其他文件，--f1 额外执行作者的阈值搜索，计算代价较高。

    python repeat_case.py --data "$BENCHMARKS" --mr-trace "$MR_TRACE_WEIGHTS" --time-rcd "$BENCHMARKS/author-weights/pretrain_checkpoint_best_uni.pth"

如已有历史 U 缓存，可追加 --frozen-views "$CACHE_U" 复核整段分数。每个和 CSV 同名的 .npz 文件需包含 s1、s2、s4、s8、s16、s32。读取前校验六路拼接后的摘要。后缀仍使用冻结权重独立推理。

| 001_NAB 验证 | 1× | 六倍率校准 | 完整支持度 | 先切后缀再推理 |
|:--|--:|--:|--:|--:|
| [历史六路缓存](cached-example.json) | 38.2529 | 49.8694 | 60.7975 | 61.9340 |
| [实时推理](live-example.json) | 38.3107 | 49.8788 | 60.7946 | 61.9340 |

单位为 VUS-PR 百分数。历史整段分数与实时分数的差异在 1× 已存在。实时最终向量 SHA 与优化前的 [mixed.jsonl](../../speed/paired/mixed.jsonl) 相同，历史视图重放 SHA 与 [full.jsonl](../../speed/support/full.jsonl) 相同。使用同一 19k 权重和同一执行路径比较优化前后，避免混用历史视图与新计算的视图。各后端的数值偏差不能由这一个文件估计上限。
