# TSB-AD 官方检测器的耗时与状态量审计

这里覆盖 30 种方法、46 项已上榜的「方法 × 数据类型」组合。每项长度各测 2,048 与 8,192 点，共 92 行、368 次有效调用。本组包含传统方法、混合方法和两种独立分发的二进制方法。Series2Graph 按要求跳过。其他神经网络方法由另一组计量。

## 怎么看结果

- **summary.csv** 是主表。seconds 是预热 1 次后 3 次完整检测调用耗时的中位数，单位秒。warmup_s、min_s 与 max_s 分列预热、最快和最慢实测时间。无数据加载、导入计时代码、外部评测、文件写入开销。官方封装内部的导入、模型初始化、拟合、校准、分数恢复均包含在调用中。
- **observations.jsonl** 保留预热和各次原始时长、输入文件名、超参数、版本、峰值、输出摘要。输出必须长度吻合且全部有限。GPU 计时前后显式同步。torch_peak_mib 仅是 PyTorch 已分配峰值，其他分配器不在内。
- **state** 说明非神经模型的状态量，数量与输入相关。states.json 及 state_probe.py 在计时外重放种子 2024 的同一调用，记录主成分、中心、直方图、支持向量、邻居矩阵、树数和节点数。其余按实现描述结构与限额。**parameters** 只计神经网络权重元素，0 不代表无需拟合、无索引或零计算量。
- **prefix** 表示传入的参考段长度，0 表示无参考段。**policy** 的 full-series 用整段计算，prefix+score 使用前缀再给整段打分。fit+score 的 MCD 与 OCSVM 可分开看 fit_s 和 decision_s。decision includes adaptation 的方法把部分甚至全部拟合放在 decision_function 中，如 NeuroPrism 每条序列训练一次，不能把该项当作纯前向。**joint** 表示官方入口混合执行，不臆测拆分时间。分段中位数之和不一定等于整次中位数。
- **hardware** 是实际执行路径。Xeon Platinum 8558 是 H100 服务器的 CPU。MMPAD 的官方自动模式在 U 的这两个长度调用 CPU 参考路径，在 M 调用 H100。其他 CUDA 方法也包含主机侧计算。PyTorch、Numba 0.61.2、OpenMP 和常见 BLAS 线程数设为 1，第三方实现内部的线程池可能有自己的默认值。主机与 GPU 共享，部分组并行，计时反映运行当时的负载。
- **输入** 取 003_NAB 的 1 列、040_GHL 的 19 列，按官方读取后只取首 2,048 或 8,192 点，传给半监督方法的前缀分别为 1,362 和 2,048 点。M 的短输入中参考段就是整段。时间比较不含精度评估，不能据此推断榜单得分。文件 SHA-256 见 bench_classical.py。压缩计时用的前缀与完整 GHL 的真实训练段长度不同。
- **重复性** 同一设置下 87/92 组的 3 次正式打分逐字节一致。HYDRA 近似索引的 4 组和 DualRefKNN 多变量 8,192 点的散列不完全相同。DualRefKNN 另做 12 次复测，复测内最大绝对差约 0.0001181，分数最大绝对值约 5.805。复测不覆盖全部原始摘要，不能把该差值当作全局上界。详情见 repeat_dual.json。

## 封闭实现与特殊方法

- [TopoVoid 的作者说明](https://github.com/TheDatumOrg/TSB-AD/pull/96) 给出两个编码器的近似规模。framework_probe.py 在计时外用标准 PyTorch 模块钩子，按对象身份去重，记录一次 2,048 点前向触达的参数。U 有 5,955,769 个，M 有 7,016,259 个。该编码器与长度无关。产品名中的 0.2B 不代表本次执行规模。见 framework.jsonl。
- [VERITY-AD 提交说明](https://github.com/TheDatumOrg/TSB-AD/pull/78) 明确为 CPU、NumPy/sklearn、无预训练权重。[官方排行榜](https://thedatumorg.github.io/TSB-AD/static/leaderboard/TSB-AD-updated.html) 把内部方法列为 Undisclosed。额外在两个长度观测公开 API，每次观测到 sklearn.linear_model 的拟合、变换或预测入口合计 332 次，sklearn.neural_network 零次、PyTorch 模块零个。证据支持传统线性模型路径，但无法从闭源接口证明实现内所有参数为零。parameters 保留 undisclosed，未将其当作 0 参与参数量排序。见 verity-framework.json。
- NeuroPrism 以预热调用的 ChannelMAEV2.parameters() 计数，U 99,986，M 100,178。五轴统计分数不算神经参数。
- [HYDRA](https://github.com/TheDatumOrg/HYDRA/tree/5f76abee37833eed0365c2da69f1afc2d22ef0ab) 使用独立仓库主程序中的实际窗口 64、步长 1、K=2，依次执行 compress_and_score_multi、ensemble_maxpool_windows。approx 模式确认为 HNSW，exact 模式为 sklearn 精确近邻。两者计时均不含计算指标前的额外缩放。

## 复现

将云端 TSB_AD 的 113 个 Python 文件逐一与所列快照核对，112 个一致。唯一不同的 _mr_trace_support.py 只由 MR_TRACE.py 导入，本组不调用 MR-TRACE。本组使用的官方注册、超参和检测器源码均与快照一致。

在本目录用 Python 3.10 或以上执行 `python collect.py` 即可从存档重建主表，仅需标准库。复算时间需另外准备以下环境和输入。

1. 使用 [TSB-AD 的本次快照](https://github.com/ayumurephael/TSB-AD/tree/5ede87ac45a10b3154580a6158f57c2c0774aa3d) 与上述 HYDRA 快照，Linux x86_64、CPython 3.10.12、PyTorch 2.10.0+cu128、SciPy 1.15.3、pandas 2.3.3、Numba 0.61.2、stumpy 1.13.0、arch 7.2.0、tslearn 0.6.4、hurst 0.0.5。具体版本见 versions.jsonl。两套依赖分别使用 NumPy 2.2.6 和 sklearn 1.7.2、NumPy 1.26.4 和 sklearn 1.5.2。后一环境提供 hnswlib 0.8.0，编译使用 pybind11 2.13.6。旧实现对 NumPy 2 和新版 sklearn 不完全兼容，切换到相容环境后从头计时，未拼接失败重试的样本。
2. 把 BENCHMARKS 设为含 TSB-AD-U 和 TSB-AD-M 两个数据目录的根，TSB_CHECKOUT 与 HYDRA_CHECKOUT 设为两个克隆目录，PY_DEFAULT 与 PY_COMPAT 设为两套解释器可执行文件，GPU 设为可用卡号。变量使用绝对路径。运行 `bash rerun.sh`。本脚本为避免干扰串行复算各组，写入新目录。
3. TopoVoid 和 VERITY-AD 需官方发行的二进制。不随包提供权重、二进制或用户数据。使用具备只读代码、只读数据、断网、最小容器权限和独立输出目录的可信隔离环境。只向 TopoVoid 暴露一张 GPU。用官方 [v0.8.0 发行版](https://github.com/tirpitzia/TopoVoid-0.2B-Acoustic/releases/tag/v0.8.0) 的本地文件设置 TOPOVOID_ACOUSTIC_WEIGHT_PATH。二进制与权重的 SHA-256 见 binaries.sha256。以 PY_COMPAT 对应环境在复算目录执行下列命令，结果目录需要可写。两种模式分别执行。

```bash
# 以 topo 或 verity 作为 GROUP，分别在其隔离环境中运行
python bench_classical.py --group "$GROUP" --benchmarks "$BENCHMARKS" --out "raw/$GROUP-out/$GROUP.jsonl"
python framework_probe.py --group "$GROUP" --benchmarks "$BENCHMARKS" --out "raw/$GROUP-out/$GROUP-params.jsonl"
# 以下一行仅在 verity 环境中运行
python verity_check.py --benchmarks "$BENCHMARKS" --out verity-framework.json
```

4. 在新目录执行 `python collect.py --directory raw`。脚本校验方法、输入形状、调用次数、计时和观测参数量，再导出 summary.csv。复算时间取决于负载，不应预期待测毫秒完全相同。
