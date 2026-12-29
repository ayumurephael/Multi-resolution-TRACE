# MR-TRACE(ZS) · H100 推理效率

[交互表](index.html) · [实测 CSV](measurements.csv) · [上游清单](inventory.csv) · [论文协议](../timercd/README.md)

## 端到端速度

同一进程交替执行优化前后两版。每个形状第 1、2 轮单列，包含首次触发的编译、执行图捕获或复用。第 3 至 5 轮取中位数，第 6 轮翻转输入检查复用。首轮冷启动由先执行的一方承担，不能据此公平计算加速比。计时从主机数组开始，到主机完整分数返回为止，含同步、六倍率处理和最终读出。

| 形状 | 原版 / 秒 | 优化 / 秒 | 稳态加速 | 优化首轮 / 秒 | 优化次轮 / 秒 |
|:--|--:|--:|--:|--:|--:|
| U · 2,048 | 0.4209 | 0.1572 | 2.68× | 1.9538 | 0.9395 |
| U · 8,192 | 0.8147 | 0.2828 | 2.88× | 0.6197 | 0.5487 |
| M · 2,048 | 1.8050 | 0.5644 | 3.20× | 1.9593 | 2.6189 |
| M · 8,192 | 9.3003 | 3.5236 | 2.64× | 5.4918 | 3.5056 |

另起进程对 16 条不同长度的完整文件各跑一次，按实际顺序累加，计入首次调用及形状变化。1,827 × 55 的 MSL 与 46,650 × 7 的 Exathlon 均纳入。它反映这组输入的实际吞吐，不能用固定形状的倍数推算完整榜单。

| 文件序列 | 文件数 | 原版 / 秒 | 优化 / 秒 | 总耗时加速 | 更快的文件 |
|:--|--:|--:|--:|--:|--:|
| U | 9 | 8.6634 | 8.2193 | 1.05× | 8 |
| M | 7 | 58.2333 | 37.0645 | 1.57× | 6 |
| 总体 | 16 | 66.8967 | 45.2838 | 1.48× | 14 |

24 次固定形状整网、16 条不同长度整网、100 组随机窗口均与原实现逐点相同。全部 530 条还复用了原六路 logits 单独验证支持度读出，U/M 的 VUS-PR 仍为 58.0537% 和 59.8487%。原 CUDA 逐点核对与历史 C++ 缓存对照分开记录。

优化在冻结的 Hopper 检测器上保存 BF16 矩阵乘法操作数，保持残差和路由精度。按形状缓存 CUDA Graph，首次回放必须和即时执行逐点一致。重复使用时复制新输入，图缓存最多 12 项，按显存预留增量估计的目标预算为 3 GiB，并非进程总显存上限。分组独立的时间查询，保留原始键分块与归约顺序。Triton 支持度核合并通道与倍率的搬运，保持邻域隔离及 CUDA 距离的浮点求和顺序。扩大点解码分块曾在 2,041 × 7 的压力输入上改变一个 logit，最终保留原分块。

[加速前后对照与复现](paired/README.md) · [530 条读出核对](support/README.md) · [旧三模型基准及运行方式](historical.md)

## 榜单方法实测

在同一台共享 NVIDIA H100 PCIe 80 GB 服务器上测试。60 个上榜方法共有 96 个有效组合，其中 60 个运行 GPU 路径，1 个混合使用 GPU 和 CPU，35 个按官方实现使用 CPU。用 003_NAB 的 1 个通道和 040_GHL 的 19 个通道，各取前 2,048 点和 8,192 点。需要训练前缀时使用 U 的 1,362 点和 M 的 2,048 点。表中 VUS-PR 来自完整评测文件，与两段测速输入无关。

“评分”排除可分离的加载和拟合。“整流程”是官方入口整次调用，可能包含加载、训练或在线索引构建。“含适配”和“含参考”在决策时执行额外操作。次数为预热后的实测次数，顺序对应两个长度，3 次取中位数，1 次直接报告。前缀与测速输入可以重叠，不能用这些输入重估检测效果。CPU 表示该方法在 H100 服务器上实际走 Xeon Platinum 8558 路径。不同计时范围、设备和共享负载会影响横向比较。

神经参数统计使用实际装载或调用的模型参数，不含训练优化器、索引、树节点和参考样本。非神经方法计 0，拟合状态另存。VERITY-AD 的“观测 0”仅指公开接口观测到 0 个神经网络参数。该闭源实现调用了 sklearn 线性模型，内部参数总量未公开。Time-RCD 列装载量，扣掉重建模块后检测路径为 U 35,742,594、M 35,742,722。MAFT 含适配器的共享参数。

† MR-TRACE(ZS) 为 PR #108 的提交结果，未计入榜单方法数。其余方法的 VUS-PR 按上游清单对齐后，从各自 350 或 180 条原始结果求均值。保留原提交评分区间，不将效率测试当成同协议精度重测。已按要求排除 CHARM 两版和 Series2Graph。

[传统与混合方法](traditional/README.md) · [神经网络方法](neural/README.md) · [榜单](https://thedatumorg.github.io/TSB-AD/#leaderboard)

### TSB-AD-U · 54 种上榜方法与 MR-TRACE

| 方法 | VUS-PR % ↑ | 设备 | 神经参数 ↓ | 2,048 点耗时 (s) ↓ | 8,192 点耗时 (s) ↓ | 计时范围 | 次数 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| [MR-TRACE(ZS) †](https://github.com/TheDatumOrg/TSB-AD/pull/108) | 58.0537 | H100 | 11,773,360 | 0.1572 | 0.2828 | 评分 | 3 / 3 |
| [TopoVoid-0.2B-Acoustic](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TopoVoid_02B_Acoustic.cpython-311-x86_64-linux-gnu.so) | 73.0812 | H100 | 5,955,769 | 8.5970 | 9.1787 | 整流程 | 3 / 3 |
| [DualRefKNN](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/DualRefKNN.py) | 71.9246 | H100 | 0 | 0.0889 | 0.3539 | 含适配 | 3 / 3 |
| [DR-kNN](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/DRkNN.py) | 71.7170 | H100 | 0 | 0.6155 | 23.1243 | 整流程 | 3 / 3 |
| [MSGeomAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/MSGeomAD.py) | 70.1098 | CPU | 0 | 0.3017 | 0.7711 | 整流程 | 3 / 3 |
| [Syntropic-MP](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/Syntropic_MP.py) | 68.8568 | H100 | 37,056,387 | 0.1282 | 0.1655 | 含参考 | 3 / 3 |
| [TiFAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TiFAD.py) | 68.4055 | H100 | 7,974,784 | 0.0833 | 0.0880 | 评分 | 3 / 3 |
| [NeuroPrism](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/NeuroPrism.py) | 67.1323 | H100 | 99,986 | 3.1316 | 3.1364 | 含适配 | 3 / 3 |
| [Syntropic](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/Syntropic.py) | 66.9197 | H100 | 37,056,387 | 0.0580 | 0.1389 | 含参考 | 3 / 3 |
| [PrismAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/PrismAD.py) | 66.0985 | H100 | 0 | 0.5096 | 0.4674 | 含适配 | 3 / 3 |
| [HYDRA (Exact)](https://github.com/thedatumorg/HYDRA/blob/main/HYDRA/models/HYDRA_exact.py) | 65.3023 | CPU | 0 | 0.0563 | 1.0421 | 整流程 | 3 / 3 |
| [HYDRA](https://github.com/thedatumorg/HYDRA/blob/main/HYDRA/models/HYDRA_approx.py) | 65.2748 | CPU | 0 | 0.1436 | 0.4260 | 整流程 | 3 / 3 |
| [KNN-MeanRef](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/KNN_MeanRef.py) | 64.1005 | CPU | 0 | 0.0558 | 1.4582 | 整流程 | 3 / 3 |
| [VERITY-AD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/VERITY_AD.cpython-311-x86_64-linux-gnu.so) | 60.6071 | CPU | 观测 0 | 0.6320 | 1.5481 | 整流程 | 3 / 3 |
| [Anlu](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/Anlu.py) | 59.9281 | H100 | 94,863,243 | 0.0574 | 0.0883 | 评分 | 3 / 3 |
| [Time-RCD+MAFT (FT)](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TimeRCD_MAFT.cpython-311-x86_64-linux-gnu.so) | 58.5595 | H100 + CPU | 37,185,677 | 126.5558 | 234.8929 | 整流程 | 1 / 1 |
| [TiFAD (ZS)](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TiFAD.py) | 57.8486 | H100 | 7,974,784 | 0.0300 | 0.0550 | 评分 | 3 / 3 |
| [VETime](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/VETime.py) | 56.7461 | H100 | 166,071,942 | 0.5997 | 0.6135 | 评分 | 3 / 3 |
| [TSPulse (FT)](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TSPulse.py) | 55.1588 | H100 | 1,084,330 | 4.1874 | 11.8621 | 评分 | 3 / 3 |
| [Time-RCD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/Time_RCD.py) | 52.2359 | H100 | 37,056,387 | 0.0154 | 0.0156 | 评分 | 3 / 3 |
| [TSPulse (ZS)](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TSPulse.py) | 48.0138 | H100 | 1,084,330 | 4.3478 | 10.5917 | 评分 | 3 / 3 |
| [StreamVAE](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/StreamVAE.py) | 45.0756 | H100 | 2,561,426 | 0.9710 | 3.8481 | 评分 | 3 / 3 |
| [MMPAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/MMPAD.py) | 43.9859 | CPU | 0 | 2.1030 | 2.8040 | 整流程 | 3 / 3 |
| [AxonAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/AxonAD.py) | 43.4197 | H100 | 388,612 | 0.1581 | 0.7435 | 评分 | 3 / 3 |
| [PCA](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L136) | 42.3385 | CPU | 0 | 0.0397 | 0.009609 | 整流程 | 3 / 3 |
| [KShapeAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L114) | 40.0772 | CPU | 0 | 1.0019 | 0.9185 | 整流程 | 3 / 3 |
| [xLSTMAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/xLSTMAD.py) | 39.8273 | H100 | 77,513 | 1.2882 | 2.7678 | 评分 | 3 / 3 |
| [POLY](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L83) | 38.9753 | CPU | 0 | 0.004232 | 0.0673 | 整流程 | 3 / 3 |
| [MOMENT (FT)](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L419) | 38.5707 | H100 | 109,641,608 | 7.7087 | 24.5137 | 评分 | 1 / 1 |
| [MOMENT (ZS)](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L388) | 37.9038 | H100 | 109,641,608 | 9.8154 | 38.6864 | 评分 | 3 / 3 |
| [KMeansAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L236) | 36.6434 | CPU | 0 | 0.0879 | 0.3460 | 整流程 | 3 / 3 |
| [USAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L332) | 36.1186 | H100 | 6,109 | 0.0775 | 0.3159 | 评分 | 3 / 3 |
| [KNN](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L208) | 35.0106 | CPU | 0 | 0.0672 | 0.3583 | 整流程 | 3 / 3 |
| [MatrixProfile](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L91) | 34.9627 | CPU | 0 | 0.0127 | 0.1908 | 整流程 | 3 / 3 |
| [SAND](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L106) | 34.3726 | CPU | 0 | 1.0314 | 1.4322 | 整流程 | 3 / 3 |
| [CNN](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L290) | 34.2856 | H100 | 7,289 | 0.2064 | 0.7536 | 评分 | 3 / 3 |
| [LSTMAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L297) | 32.5015 | H100 | 10,421 | 0.4107 | 1.5726 | 评分 | 3 / 3 |
| [SR](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L278) | 32.3786 | CPU | 0 | 0.000627 | 0.001843 | 整流程 | 3 / 3 |
| [TimesFM](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L381) | 30.0329 | H100 | 203,568,960 | 6.6379 | 27.2272 | 评分 | 3 / 3 |
| [IForest](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L61) | 29.7980 | CPU | 0 | 0.2498 | 0.3567 | 整流程 | 3 / 3 |
| [OmniAnomaly](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L325) | 29.1361 | H100 | 24,136 | 0.1450 | 0.5784 | 评分 | 3 / 3 |
| [Lag-Llama](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L367) | 27.3383 | H100 | 2,449,299 | 33.9089 | 135.1201 | 整流程 | 1 / 1 |
| [Chronos](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L374) | 27.2226 | H100 | 201,374,976 | 4.7785 | 19.7641 | 整流程 | 1 / 1 |
| [TimesNet](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L346) | 26.2386 | H100 | 73,449 | 0.2678 | 1.2700 | 评分 | 3 / 3 |
| [AutoEncoder](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L283) | 26.0949 | H100 | 43,044 | 0.1029 | 0.3761 | 评分 | 3 / 3 |
| [TranAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L304) | 25.7202 | H100 | 369 | 0.2153 | 0.7662 | 评分 | 3 / 3 |
| [FITS](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L353) | 25.5344 | H100 | 624 | 0.3368 | 1.2451 | 评分 | 3 / 3 |
| [LOF](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L68) | 25.3159 | CPU | 0 | 0.0490 | 0.3000 | 整流程 | 3 / 3 |
| [OFA](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L360) | 23.6956 | H100 | 81,920,257 | 1.6398 | 6.7339 | 评分 | 3 / 1 |
| [MCD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L193) | 23.6536 | CPU | 0 | 0.0196 | 0.0432 | 评分 | 3 / 3 |
| [HBOS](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L163) | 22.8311 | CPU | 0 | 0.0150 | 0.006080 | 整流程 | 3 / 3 |
| [OCSVM](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L178) | 22.5101 | CPU | 0 | 0.1148 | 0.2403 | 评分 | 3 / 3 |
| [Sub-IForest](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L53) | 22.3008 | CPU | 0 | 0.1322 | 0.1712 | 整流程 | 3 / 3 |
| [Donut](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L339) | 19.8018 | H100 | 20,736 | 0.2163 | 0.9802 | 评分 | 3 / 3 |
| [AnomalyTransformer](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L311) | 11.9539 | H100 | 4,752,409 | 0.3737 | 1.5809 | 评分 | 3 / 3 |

### TSB-AD-M · 42 种上榜方法与 MR-TRACE

| 方法 | VUS-PR % ↑ | 设备 | 神经参数 ↓ | 2,048 点耗时 (s) ↓ | 8,192 点耗时 (s) ↓ | 计时范围 | 次数 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| [MR-TRACE(ZS) †](https://github.com/TheDatumOrg/TSB-AD/pull/108) | 59.8487 | H100 | 23,176,951 | 0.5644 | 3.5236 | 评分 | 3 / 3 |
| [NeuroPrism](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/NeuroPrism.py) | 57.6441 | H100 | 100,178 | 6.0285 | 6.2907 | 含适配 | 3 / 3 |
| [TopoVoid-0.2B-Acoustic](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TopoVoid_02B_Acoustic.cpython-311-x86_64-linux-gnu.so) | 57.1636 | H100 | 7,016,259 | 30.9140 | 62.3629 | 整流程 | 3 / 3 |
| [DualRefKNN](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/DualRefKNN.py) | 56.9159 | H100 | 0 | 0.2147 | 0.5511 | 含适配 | 3 / 3 |
| [DR-kNN](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/DRkNN.py) | 56.5749 | H100 | 0 | 1.9227 | 21.0106 | 整流程 | 3 / 3 |
| [PrismAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/PrismAD.py) | 56.4466 | H100 | 0 | 0.6372 | 0.6243 | 含适配 | 3 / 3 |
| [TiFAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TiFAD.py) | 50.2054 | H100 | 7,974,784 | 0.0794 | 0.4600 | 评分 | 3 / 3 |
| [AxonAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/AxonAD.py) | 49.5389 | H100 | 395,542 | 0.1023 | 0.4322 | 评分 | 3 / 3 |
| [SRSA](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/SRSA.py) | 47.3132 | H100 | 22,413,505 | 0.4619 | 4.6179 | 评分 | 3 / 3 |
| [HYDRA](https://github.com/thedatumorg/HYDRA/blob/main/HYDRA/models/HYDRA_approx.py) | 44.5789 | CPU | 0 | 0.2367 | 0.7673 | 整流程 | 3 / 3 |
| [StreamVAE](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/StreamVAE.py) | 43.5348 | H100 | 2,642,264 | 0.8761 | 3.5411 | 评分 | 3 / 3 |
| [HYDRA (Exact)](https://github.com/thedatumorg/HYDRA/blob/main/HYDRA/models/HYDRA_exact.py) | 43.4774 | CPU | 0 | 0.7717 | 11.3849 | 整流程 | 3 / 3 |
| [TiFAD (ZS)](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TiFAD.py) | 40.7537 | H100 | 7,974,784 | 0.0371 | 0.3531 | 评分 | 3 / 3 |
| [xLSTMAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/xLSTMAD.py) | 39.2274 | H100 | 78,971 | 1.3313 | 2.5498 | 评分 | 3 / 3 |
| [VETime](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/VETime.py) | 38.8238 | H100 | 169,222,422 | 0.5242 | 1.2860 | 评分 | 3 / 3 |
| [TSPulse (FT)](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TSPulse.py) | 38.6577 | H100 | 1,084,330 | 10.4353 | 67.9385 | 评分 | 1 / 1 |
| [TSPulse (ZS)](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/TSPulse.py) | 36.0997 | H100 | 1,084,330 | 10.2833 | 76.7296 | 评分 | 1 / 1 |
| [MMPAD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/MMPAD.py) | 35.3893 | H100 | 0 | 6.0338 | 42.6565 | 整流程 | 3 / 3 |
| [GravBits](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/GravBits.py) | 33.5531 | CPU | 0 | 0.7463 | 2.9908 | 含适配 | 3 / 3 |
| [Time-RCD](https://github.com/thedatumorg/TSB-AD/blob/main/TSB_AD/models/Time_RCD.py) | 31.6755 | H100 | 37,056,515 | 0.0659 | 0.6956 | 评分 | 3 / 3 |
| [CNN](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L290) | 31.2985 | H100 | 9,755 | 0.1002 | 0.7025 | 评分 | 3 / 3 |
| [OmniAnomaly](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L325) | 31.2238 | H100 | 26,458 | 0.1165 | 0.4777 | 评分 | 3 / 3 |
| [PCA](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L144) | 30.9605 | CPU | 0 | 0.5625 | 3.0832 | 整流程 | 3 / 3 |
| [LSTMAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L297) | 30.6594 | H100 | 13,679 | 0.2249 | 1.2783 | 评分 | 3 / 3 |
| [USAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L332) | 30.4109 | H100 | 96,109 | 0.0483 | 0.2147 | 评分 | 3 / 3 |
| [AutoEncoder](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L283) | 29.5046 | H100 | 22,227 | 0.1406 | 0.6162 | 评分 | 3 / 3 |
| [KMeansAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L230) | 29.4895 | CPU | 0 | 0.1948 | 0.9450 | 整流程 | 3 / 3 |
| [CBLOF](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L250) | 27.3069 | CPU | 0 | 0.003746 | 0.0127 | 整流程 | 3 / 3 |
| [MCD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L201) | 27.1139 | CPU | 0 | 0.001281 | 0.003371 | 评分 | 3 / 3 |
| [OCSVM](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L186) | 26.4789 | CPU | 0 | 0.0191 | 0.0754 | 评分 | 3 / 3 |
| [Donut](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L339) | 26.0215 | H100 | 346,896 | 0.2568 | 1.0433 | 评分 | 3 / 3 |
| [RobustPCA](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L271) | 23.8704 | CPU | 0 | 0.8395 | 4.5692 | 整流程 | 3 / 3 |
| [FITS](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L353) | 21.4983 | H100 | 11,856 | 0.2888 | 0.9068 | 评分 | 3 / 3 |
| [OFA](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L360) | 21.0532 | H100 | 81,975,571 | 1.5975 | 6.0439 | 评分 | 3 / 1 |
| [EIF](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L264) | 20.9662 | CPU | 0 | 1.2140 | 6.1185 | 整流程 | 3 / 3 |
| [COPOD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L243) | 20.3231 | CPU | 0 | 0.004078 | 0.0167 | 整流程 | 3 / 3 |
| [IForest](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L61) | 20.2544 | CPU | 0 | 0.7900 | 3.6485 | 整流程 | 3 / 3 |
| [HBOS](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L171) | 19.0178 | CPU | 0 | 0.002827 | 0.006952 | 整流程 | 3 / 3 |
| [TimesNet](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L346) | 18.5465 | H100 | 74,043 | 0.2296 | 0.8435 | 评分 | 3 / 3 |
| [KNN](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L216) | 18.3890 | CPU | 0 | 0.0421 | 0.4956 | 整流程 | 3 / 3 |
| [TranAD](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L304) | 17.5512 | H100 | 34,191 | 0.1145 | 0.3229 | 评分 | 3 / 3 |
| [LOF](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L76) | 13.9209 | CPU | 0 | 0.0410 | 0.4899 | 整流程 | 3 / 3 |
| [AnomalyTransformer](https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/TSB_AD/model_wrapper.py#L311) | 11.8356 | H100 | 4,789,291 | 0.2784 | 1.2342 | 评分 | 3 / 3 |
