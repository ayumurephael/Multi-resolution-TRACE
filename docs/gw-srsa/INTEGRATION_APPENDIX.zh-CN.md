# 工程附录　从 Multi-resolution TRACE 接入新版 SRSA 与单细尺度读出

本附录以 `ayumurephael/Multi-resolution-TRACE` 的提交 `47e9113f2542b8f3daed7d3c48f0efb257df9d87` 为实现基线。下文文件名默认相对仓库的 `shifted_attention/`。所有“新增”“删除”和参数预算均指待实现的 v2。原提交、旧训练记录和 v1 权重保持独立可复现。路由亲和、MM 三步展开、虚拟轨迹和槽–时滞读取的数值定义见同目录的算子正文与附录。这里固定其调用边界和上下游行为。

## I.1　先固定训练图与检查点合同

干净窗在同一组编码参数下分别执行三个分辨率。第一级 ATF 同时更新细、中两个目标。第二级只生成最终细特征 $H$。该特征既用于逐点异常预测，也用于构造根因定位所需的系统证据。另一视图只做原生尺度的遮挡重建。外部六尺度只用于整文件异常评分。

| 项 | v2 必须保存和校验的值 |
|---|---|
| 架构、路由、点头、损失版本 | `mr-trace-w256-atf-gw-srsa-fine-v2`、`gain-weighted-mm3-v1`、`native-fine-only-v1`、`mr-fine-root-bce-point-bce-mask-mse-v2` |
| 编码 | `system=F`，输入 32，patch 宽 8，双流各 256，8 层不共享深度参数，8 时间头、8 关系头，每关系头 2 槽，路由维度 32，时滞半径 8 |
| 分辨率与特征 | 内尺度 $(1,8,32)$，`fusion_mode=split`，`statistics_version=native-support-mean-std-min-max-diff1-diff2-median-iqr-v1` |
| 读出 | `final_width=512`，`readout_heads=8`，`point_seeds=2`，`decoder_version=shared-unpatch-point-mlp-v1`，`evidence_mode=point_ordered_corrected` |
| 根因 | `normalization_mode=slot_channel_time`，`acer_iterations=3`，`acer_radius=8`，`pool_inverse_temperature=1.0`，`update_mode=gru_iteration` |
| 记忆 | `gru_hidden_size=512`，`gru_bias=True`，`gru_init=pytorch_uniform`，`gru_precision=fp32` |
| 训练与导出 | 完整训练 `aux_reconstruction=True`，诊断导出 `False`。模型参数、所有影响数值的算子常数、执行配置、数据与采样版本、训练合同分别序列化 |

在 `config.py` 增设 `MultiResolutionConfig` 子类 `GainMultiResolutionConfig`，覆盖 `expected_architecture` 和 `architecture_id`，保留 `TraceConfig` 与 `SlotACERConfig` 的继承链，限制上述固定值。同步更新 `config_from_checkpoint` 和包级导出。按完整 ID 分派，缺键、未知键、错误的 GRU 宽度、旧损失版本或跨架构恢复一律报错。v1 中 `fusion_mode` 存在即构建 `coarse` 的逻辑必须改为按**读出版本**构建。`SRSAACER` 仍是模型入口，`is_trace` 必须为真。用配置单测证明生产路径没有落到普通 `SRSA.root_head`、单次 ACER 或旧路由。

### I.1.1　接口与返回值

- `forward(values, observed, time, channel_valid, row_valid=None, reconstruction_mask=None, *, reconstruction_only=False, tasks="both")`。类型和布局见 I.2。`tasks` 只允许 `both`、`tsad`、`rca`。
- `both` 返回 `anomaly_logits` 和 `anomaly_valid`，形状均为 $[B,T]$，以及 `root_logits` 和 `root_valid`，形状均为 $[B,N]$。无效 logit 填零，概率用 `where(valid, sigmoid(z), 0)`。`tsad` 跳过根因专用子图，`rca` 跳过异常标量映射，仍计算共享逐点摘要。
- 提供 `reconstruction_mask` 时额外返回标量 `reconstruction_sse`。`reconstruction_only=True` 只返回此项，此时必须提供掩码。导出模型拒绝重建，纯 TSAD 导出拒绝定位。每项损失的计数由训练器在微批前求出。
- 所有训练前向只返回任务结果。常规分析使用独立无梯度接口。诊断特征梯度时仅对固定小批启用自动微分并单独求导，记录去梯度的统计后释放计算图，不更新参数。

### I.1.2　参数预算与删除清单

下表以原代码的参数枚举为起点，按新版每层每头每槽各新增一个门槛参数和一个冗余强度参数计算。保留既有 LME 温度参数，按 **8 层共享给三尺度** 计数，不能按三个独立主干计数。

| 组成 | 参数变化 | 实现依据 |
|---|---:|---|
| v1 训练模型 | 47,044,495 | 含两个额外检测器、完整 ATF、重建与定位 |
| 删除 `coarse.8`、`coarse.32` | −13,138,946 | 每个含 `unpatch`、`point_pool`、`point_compress`、`point_score`，各 6,569,473 |
| 删除 `atf.layers.1.8`、`atf.layers.1.32` | −744,460 | 第二级中、粗目标分别 365,062、379,398。保留第二级细目标的所有输入投影 |
| 增加独立的两组头槽参数 | +256 | $2\cdot8\cdot8\cdot2$。MM 三步复用参数 |
| v2 完整训练预算 | **33,161,345** | 其中 ATF 共 759,094，含原始降采样核 40 |
| v2 双任务导出预算 | **32,635,264** | 删除 `mask_embedding` 和 `reconstructor`，共 526,081 |
| v2 仅检测导出预算 | **23,176,951** | 再删除定位专用 9,458,313，保留细头与 ATF |

上述数量已与 CPU 接入样例的参数枚举和检测前缀预算交叉核对。正式实现后分别对训练模型、双任务导出重载模型、仅检测导出重载模型执行 `sum(p.numel() for p in model.parameters())`，逐前缀对账。不要通过冻结两个旧解码器、为它们挂零梯度或仅在推理时短路来满足删除要求。旧架构的参数清单只用于回归测试。

## I.2　输入、三个尺度和两类时钟

### I.2.1　观测几何

$B,T,N$ 分别为批大小、批内补齐的时间长度和通道数。每个样本保留真实长度。输入 `values` 和 `observed` 为 $[B,T,N]$，`time` 和 `row_valid` 为 $[B,T]$，`channel_valid` 为 $[B,N]$。所有掩码均为布尔，真表示有效。真实行构成连续前缀，时间在前缀内有限且严格递增。观测可任意缺失，通道可以整窗不可读。时间先转 FP64 再减样本首时刻，填充时间置零。真实观测必须有限。

定义 $O_{bit}=\mathrm{observed}_{bti}\land\mathrm{row\_valid}_{bt}\land\mathrm{channel\_valid}_{bi}$。以 `where` 把无效值清零并转置为 $X[B,N,T]$，避免 NaN 乘零。训练语料已经按 `sster-prefix64-median-iqr-clip30-v1` 归一化，进入模型时直接使用。推理的预处理见 I.8。后文省略批下标，区间左闭右开。

### I.2.2　内部可学习降采样

沿用 `multiresolution.prepare`、`down`、`centers` 和 `tokenize_at`。对 $d\in\{1,8,32\}$，尺度行数 $L_d=\lceil T/d\rceil$，patch 数 $P_d=\lceil L_d/8\rceil$。每尺度都直接读 $X$。令块 $I_{du}=[du,\min(T,du+d))$，$A_{idu}=\{t\in I_{du}:O_{it}\}$。尺度值和观测位为

$$
x^{d}_{iu}=\sum_{t\in A_{idu}}
\frac{\exp \theta^d_{t-du}}{\sum_{s\in A_{idu}}\exp\theta^d_{s-du}}X_{it},
\qquad o^d_{iu}=\mathbf 1\{A_{idu}\ne\varnothing\}.
$$

空块输出零。$d=1$ 为恒等，另两尺度各有一个 $[d,1]$ 的零初始化可学习核，在通道和样本间共享，初值即有效均值。等式中的空和用安全掩码实现，下同。尺度行存在位 $\rho^d_u$ 只看块内是否有真实行。尺度时间 $t^d_u$ 是所有真实行时间的算术均值，独立于观测缺失和可学习权重。只有最右端补齐到 $8P_d$。保留 `obs_pad[d]` 的逐点观测位 $[B,N,8P_d]$。token 有效位 $m^d_{ip}=\bigvee_{a=0}^{7}o^d_{i,8p+a}$。

### I.2.3　原始支撑上的统计量和投影

对每个 $(d,i,p)$ 在 $[8dp,\min(T,8d(p+1)))$ 的**归一化原始观测**上独立计算以下八项，顺序固定。

1. 有效观测均值、总体标准差、最小值、最大值。方差分母为观测数。常数块的标准差置零，先把非正方差改成 1 再开方，最后按原条件置零，防止反向出现无穷。
2. $\operatorname{mean}|X_{t+1}-X_t|$ 与 $\operatorname{mean}|X_{t+2}-2X_{t+1}+X_t|$。各自只统计同一支撑内原始行连续且全部被观测的二元组和三元组，各除自己的有效组数。禁止跨空洞或 patch 边界连接，不除以真实时间间隔。
3. 中位数、四分位距。排序后对零基坐标 $(n-1)q$ 的左右次序统计量作线性插值，$q=1/4,1/2,3/4$。每项无可用观测或有效组时取零。

按 `[8 个尺度值, 8 个观测位, 8 个行存在位, 8 个统计量]` 拼成 $u\in\mathbb R^{32}$。全模型中的修正投影统一定义为

$$
F_{a,b}(u)=W_ru+b_r+W_2\operatorname{GELU}(W_1u+b_1)+b_2,
\qquad W_r,W_1\in\mathbb R^{b\times a},\quad W_2\in\mathbb R^{b\times b}.
$$

$W_2,b_2$ 初始化为零，其他线性层默认 Xavier uniform、零偏置。使用精确 GELU。带偏置的归一化为普通 LayerNorm，$\operatorname{LN}_0$ 仅有缩放参数，均取 $\epsilon=10^{-5}$，初值缩放一、偏移零。不同位置的 LN 和 FFN 各自独立。默认 FFN 为 $a\to4a\to a$，中间 GELU，无 dropout。

### I.2.4　位置编码与融合几何分开计算

尺度行相邻正时间差的中位数记为 $\Delta_d$，空集回退 1。对 patch 内所有真实**尺度行**的中心 $t^d_u$ 等权平均，减去第一个尺度行中心，再除以 $8\Delta_d$ 得到 $z^d_p$。`model.patch_positions` 取 $j=0,\ldots,127$，相邻维依次写入 $\sin(z^d_p 10000^{-2j/256})$、$\cos(z^d_p 10000^{-2j/256})$。计算完毕转为特征精度。初始时间流为 $F_{32,256}(u)+\mathrm{PE}$，无效 token 归零。

ATF 对齐中心 $c^d_p$ 单独以 `centers(clock, rows, 8*d)` 计算，使用该 patch 支撑内所有真实**原始行**时间的均值。尾块不齐时，尺度行的等权均值和原始行均值通常不同。例如 $T=9,d=8$，时钟为 $0,\ldots,8$，两个尺度中心为 $3.5,8$，位置编码使用的未平移均值是 $5.75$，ATF 中心为 $4$。不可复用同一个中心数组。几何有效位只由真实行决定。

## I.3　共享双流编码器与 SRSA 的边界

`SRSA.encode` 在每个尺度独立调用同一组模块，三个尺度的批、时间、通道索引绝不混合。$U_0$ 是上节 token，$R_0=0$。用 $Q=m^d$ 表示目标有效位，$V$ 表示源可见位。干净图 $V=Q$，重建图设置见 I.6。$\mathcal M_Q$ 将无效行清零。每层按下式执行，所有流张量形状均为 $[B,N,P_d,256]$。

$$
\begin{aligned}
A&=\mathcal M_Q\big[U+\operatorname{MHA}_{\rm time}
(\operatorname{LN}_t(U),\operatorname{LN}_t(U);Q,V)\big],\\
Z&=\operatorname{LN}_c(A),\\
B_c&=\mathcal M_Q\big[R+\operatorname{GW\!-\!SRSA}(Z,R,Q,V)\big],\\
U'&=\mathcal M_Q\big[A+\operatorname{FFN}_t(\operatorname{LN}_{tf}(A))\big],\\
R'&=\mathcal M_Q\big[B_c+\operatorname{FFN}_{c,0}(\operatorname{LN}_{cf,0}(B_c))\big].
\end{aligned}
$$

时间注意力展平前两轴，每个通道内双向访问全部可见 patch。8 头，每头 32 维，点积除以 $\sqrt{32}$。保留 `MultiHeadAttention` 的时间键偏置规范固定，即键偏置参数保留在状态字典中，计算时其贡献为零。若查询无源，输出投影之后仍返回零。关系流 FFN 两个线性层均无偏置。第八层后输出

$$
H^d=\mathcal M_Q[\operatorname{concat}(\operatorname{LN}_{t,\rm out}(U_8),
\operatorname{LN}_{c,\rm out,0}(R_8))]\in\mathbb R^{B\times N\times P_d\times512}.
$$

新算子在 `model.DualStreamBlock` 中接收 `channel_attention(z, c_prev, query_valid, source_visible, tile_remat=...)`。`c_prev` 是本层进入时的关系流。路由与匹配分离，匹配值投影输入为 `cat([z, value_norm(c_prev)], -1)`，其中 `value_norm` 无偏置。返回值为包含 G1 和输出投影的**增量**，残差只在块外加一次。时间流不会把当前关系流加回来。检查原先按 `isinstance(..., SoftRoutedChannelAttention)` 传 `tile_remat` 的分支，确保新类亦收到此参数。

以下三点影响行为和反向正确性。

- 同期共见用两端 `source_visible` 做交集，并分别排除该头槽查询或键范数小于 $10^{-6}$ 的端点。这里的共同可用位置会随头槽变化。查询有效位与源可见位不对称时，重建目标可以读其他位置，本身不能进入路由亲和、冗余统计和源值集合。源时刻按实际可见位再筛。`query_valid` 只决定目标行是否可写。
- $N=1$ 或无有效外源时，该头或该行的关系增量为零。关系流不清空已累积的其他层信息。单通道全程无跨通道增量，零初值经无偏分支仍为零。早退应把相关参数与输入的零长切片求和连接到图上，让 DDP 收到定义良好的零梯度。
- 新路由的可见轨迹位按头、槽、目标和时间独立。不得复用 `srsa._trajectories` 从第一个头槽取 `live` 后广播的 v1 路径。设 $m_v$ 是当前头槽可见供体质量，$\nu$ 为空源质量。令 $g_v=m_v/(\nu+m_v+10^{-6})$，将 $\log g_v$ 加到同一头的联合槽–时滞注意力 logits 中，$g_v=0$ 的位置直接屏蔽。该项仅用于新版 SRSA，I.5 的 ACER 证据位 $g_p$ 另有定义。持久化的是小块必要状态，不能缓存所有层、所有尺度的完整配对时间张量。

## I.4　两阶段 ATF 的最小等价特征图

用 $\mathcal F_{k,d}$ 表示第 $k$ 级、目标为 $d$ 的两路融合。括号中是**固定有序**的源。三个输出都保留目标自己的几何和有效位。

$$
H'_1=\mathcal F_{1,1}(H^1,H^8),\qquad
H'_8=\mathcal F_{1,8}(H^1,H^8),\qquad
H=\mathcal F_{2,1}(H'_1,H'_8,H^{32}).
$$

第一级两个目标读取同一输入快照。若先原位改写 $H^1$ 再计算 $H'_8$，将引入额外路径。第二级的细目标使用未经第一级改动的 $H^{32}$。v1 的第二级中、粗目标从同一快照并行生成，仅流向各自解码器。删掉这两个目标不会改变上式及其对保留参数的导数。此等价性仅适用于固定编码特征和保留权重的 ATF 细输出，不能据此推断新路由或新训练损失与 v1 等价。

`multiresolution.Fusion.layers` 建议按如下字典创建。每个键对应一对独立 `StreamGate`，顺序是时间流、关系流。计划只需 `(8,1)` 和 `(32,1)`。

```python
def pair(scales, target):
    return nn.ModuleList([StreamGate(scales, target, 256) for _ in range(2)])

layers = nn.ModuleList([
    nn.ModuleDict({"1": pair((1, 8), 1), "8": pair((1, 8), 8)}),
    nn.ModuleDict({"1": pair((1, 8, 32), 1)}),
])
# fuse reads gates, masks, plans and positional source tensors.
h1 = fuse(layers[0]["1"], masks, plans, features[1], features[8])
h8 = fuse(layers[0]["8"], masks, plans, features[1], features[8])
h = fuse(layers[1]["1"], masks, plans, h1, h8, features[32])
```

### I.4.1　对齐与门控

对每一路分别从 512 维张量中取对应的连续 256 维。以下操作在同一传感器内完成。

1. 同尺度直接取目标特征。细到中仅有第一级 $1\to8$，按每组 8 个细 patch 做与 I.2.2 同形的掩码加权，核为 $[8,256]$，逐维学习，每路各自零初始化。聚合单位是有效 token，尾部 token 的权重不额外乘观测点数。
2. 粗到细使用 `brackets` 在真实几何中心上查找相邻左右中心。区间外钳制到端点，恰好落在源中心时该点权重为 1。对不同中心计算 $\lambda=(c_{\rm dst}-c_L)/(c_R-c_L)$，相等时取 0。令 $a=(1-\lambda)m_L,b=\lambda m_R$。若 $a+b>0$，则输出 $(aX_L+bX_R)/(a+b)$，否则输出零且源不可用。不跳过空洞另找远邻。几何查找保持 FP64。
3. 所有跨尺度边各自施加无偏 $256\to256$ 线性投影，权重初始化为单位阵。同尺度无投影。把每个对齐源的可用位与目标 $m^d$ 相交，缺失候选向量清零。记候选为 $v_s$，位为 $a_s$。
4. 按源顺序拼接候选，设来源数为 $m$，门控网络 $256m\to64\to m$，中间 GELU。第一层 Xavier uniform，偏置零。末层权重和非自身偏置为零，自身偏置为 $\log(3(m-1))$。对可用源做掩码 softmax，再输出 $\sum_s\alpha_s v_s$，没有额外残差。全部可用时初始自身权重为 $3/4$，只剩自身时为 1。最后拼回 512 维，全空位置恒为零。

共有 6 个门、8 个跨尺度投影、2 个细到中逐维核。原类的 `_initialize` 会遍历所有 `nn.Linear`，先完成主干初始化再构造 ATF，或在遍历后重置这些特殊权重，避免破坏单位阵和初始门偏置。

### I.4.2　必须删除的旧读出

v2 不实例化 `ExtraDecoder`，不生成中粗尺度分数、点级回插计划、覆盖堆栈或 `equivalent` 输出。清洁视图直接使用 `fine[:, :T]` 和 `seen.any(1)`。不能保留旧版三头 Softplus 后的等效 logit，不能把细 logit 除以 3，也不能用两个常数零分数凑三支平均。`tasks="rca"` 与 `tasks="tsad"` 共享同一最终 $H$。第一阶段的中目标、第二阶段的中粗源投影与两个原始核均参与梯度更新。

## I.5　细尺度双任务读出

### I.5.1　有序点证据和唯一的异常分类器

`SRSAACER.point_evidence` 按细 patch 分条。条长为 `min(config.patch_chunk_size, max(1, 8192 // (B*N*8)))`，每条都包含所有通道。每个 $H_{ip}$ 经有偏 `unpatch` 从 512 映射至 4096，按顺序拆成 8 个 512 维点。真实点 $t=8p+a$ 的可见集合由 `obs_pad[1][:,:,t]` 确定，不能复制 patch 掩码。记 $o_t=\bigvee_i O_{it}$。

给定按通道排列的点特征 $X_t$，`SeedPool` 使用共享的两个可学习 512 维种子 $S$，初值独立正态、标准差 0.02。令

$$
\begin{aligned}
A_t&=S+\operatorname{MHA}(\operatorname{LN}_q(S),\operatorname{LN}_{kv}(X_t);o_t,O_{:t}),\\
D_t&=\mathcal M_{o_t}[A_t+\operatorname{FFN}(\operatorname{LN}_f(A_t))],\\
e_t&=\mathcal M_{o_t}[\operatorname{LN}_{\rm point}(F_{1024,512}(\operatorname{vec}(D_t)))],\\
z_t&=\mathcal M_{o_t}[w_a^\top e_t+b_a].
\end{aligned}
$$

MHA 的第一个参数是查询，第二个参数同时用于键、值。8 头各 64 维，点积除以 8。点池化保留原 `gauge_fix_key_bias=False`。按种子顺序展平，$e_t$ 经过的是 `point_score[0]`，标量映射是 `point_score[1]`。$z_t$ 为训练 BCE 的直接输入，单窗异常概率为 $\sigma(z_t)$。逐条串接、裁回 $T$。最后一条的填充只在构造有序证据时保留，掩码为假。

定位共享 $e_t$，但不消费 $z_t$。令 $g_p=\bigvee_i m^1_{ip}$，则

$$
E_p=\mathcal M_{g_p}\!\left[
F_{4104,512}([e_{8p},\ldots,e_{8p+7},o_{8p},\ldots,o_{8p+7}])
\right].
$$

拼接顺序为所有点向量在前、八个有效位在后。`evidence_compress` 与 `point_compress` 独立。定位仍可在没有异常标签时更新这条共享表征路径。

### I.5.2　三轮 TRACE 定位器

本节只在细 patch 网格上工作。令 $m=m^1$、$P=P_1$。初始化 $D^0=H$，$M^0=0$。对所有证据先做 `acer_enorm`，分别投影为 $K,V\in\mathbb R^{B\times8\times P\times64}$，跨三个迭代轮次与全部目标块共享。第 $j=1,2,3$ 轮都用同一组参数重算 $Q_0=\operatorname{LN}_{q}(D^{j-1})$，投影拆头为 $Q[B,8,N,P,64]$。固定头 $h$、目标 patch $p$、证据 patch $v$，令

$$
\begin{aligned}
s_{ipv}&=\langle Q_{ip},K_v\rangle/8,\\
\ell_{ipv}&=s_{ipv}-\operatorname{LSE}_{i':m_{i'p}}s_{i'pv},\\
w_{ipv}&=\operatorname{softmax}_{v:g_v}
\big(\ell_{ipv}+b^h_{\operatorname{clip}(p-v,-8,8)+8}\big),\\
C_{ip}^h&=\sum_{v:g_v}w_{ipv}V_v .
\end{aligned}
$$

只计算 $m_{ip}\land g_v$ 有效的元素。先在所有有效通道上做 log-softmax，再沿证据时间轴归一化。偏置表形状 $[8,17]$、初值零，必须加在通道竞争之后，提前加会被同一 $(p,v)$ 的通道归一化消去。偏置索引截断不限制读距。单有效接收通道时 $\ell=0$，时间权重只由偏置和证据有效位决定。全空组用零占位再清零，禁止直接对全负无穷求差。8 头拼成 $C$，更新

$$
A=\mathcal M_m[D^{j-1}+W_o(\sigma(W_g Q_0)\odot C)],\qquad
x=\mathcal M_m[\operatorname{LN}_{\rm gru}(A)].
$$

`acer_q`、`acer_k`、`acer_v`、`acer_gate`、`acer_out` 均为独立的无偏 $512\to512$ 线性层。对每个接收位置独立使用同一 `nn.GRUCell(512,512,bias=True)`，门顺序遵循 PyTorch。

$$
\begin{aligned}
(i_r,i_z,i_n)&=W_{ih}x+b_{ih},\quad(h_r,h_z,h_n)=W_{hh}M^{j-1}+b_{hh},\\
r&=\sigma(i_r+h_r),\quad z=\sigma(i_z+h_z),\quad n=\tanh(i_n+r\odot h_n),\\
M^j&=\mathcal M_m[n+z\odot(M^{j-1}-n)],\quad J=\mathcal M_m[A+M^j],\\
D^j&=\mathcal M_m[J+\operatorname{FFN}(\operatorname{LN}_{\rm ff}(J))].
\end{aligned}
$$

两个 GRU 权重均为 $1536\times512$，两个偏置各 1536，均按 PyTorch 默认均匀分布 $[-1/\sqrt{512},1/\sqrt{512}]$ 初始化。门、隐状态和矩阵运算均 FP32。记忆只沿这三轮传递，不跨时刻、窗口或外尺度复用。只在末轮以 `root_score` 的 LN 和有偏标量投影计算 $a_{ip}$。对 $n_i=\sum_pm_{ip}>0$ 的通道输出

$$
r_i=\operatorname{LSE}_{p:m_{ip}}a_{ip}-\log n_i .
$$

其余输出零且 `root_valid=False`。每通道独立 sigmoid 允许多根因。单个 patch 的通道返回自身标量。推理的窗口间合并见 I.8。

`acer_slot.slot_reference` 仅作小形状稠密基准，生产调用 `slot_attention`。目标条长 64、证据分块 32，每条的绝对偏置索引要加 `query_start`。所有接收通道必须共同竞争，沿证据分块要合并同一全局分母。只有竞争完成后的局部 GRU、FFN 可按 32 通道切分，下一轮前拼回。CUDA 评测通道数超过 128 时 `auto` 路径切到 `tiled`，保留全部通道。三轮均有 $O(NP^2D)$ 级配对运算，不能物化所有轮次的稠密矩阵。训练按条重算，端到端探针须包含根因路径。

## I.6　原生遮挡重建、任务损失与分布式反传

### I.6.1　精确遮挡和防泄漏

`train.reconstruction_coordinates` 在 CPU 使用实际观测位生成布尔 $S[B,N,P_1]$。每原窗和每真实通道独立列出按时间排序的非空 patch。`ordinal` 从零计，`pass_id=ordinal//len(train)`。窗口 ID 按十六进制解成整数，通道 ID 用置换前的规范编号。把五段 `srsa-mask-v1`、十进制训练种子、`pass_id`、窗口整数和通道整数依序用 ASCII 竖线连接。取 UTF-8 字节串的 SHA-256 前八字节按小端无符号数播种 CPU `torch.Generator`。一次性对该通道的 $n$ 个非空 patch 生成 FP32 均匀数，小于 0.15 即选中。若 $n>0$ 且全选，用同一生成器的 `torch.randint` 均匀恢复一个。保留真实提议量和恢复量，不强迫每个窗口遮一个。

遮挡视图只调用 $d=1$ 的 tokenizer。对选中位置把**整个投影 token**替换为共享的 256 维 `mask_embedding` 加位置，初始向量独立正态、标准差 0.02。设置 $Q=m^1,\ V=m^1\land\neg S$，所有层保持此位。禁止访问干净图的编码结果、ATF、中粗特征、未替换的统计量或任何跨边界差分。允许复用不跨 patch 计算的原生 tokenizer 输出，前提是每个选中位置在第一次交互前已完全替换。测试时固定归一化后的观测输入和掩码，只扰动被遮挡位置数值，重建预测应不变，目标与 SSE 可变。

`SRSA._reconstruction_sum` 只取选中编码输出，经共享 `unpatch` 展开后用独立有偏 MLP $512\to512\to512\to1$、两次 GELU 产生逐点重建。损失只覆盖原始实际观测的选中标量，包含异常点。目标为归一化后的原生值。全无选中坐标时允许零长切片走完整辅助路径，得到图连接的零。

### I.6.2　三项损失

`R,R_known,E` 形状 $[B,N]$，分别为根因标签、标签已知和候选资格。批记录 `E` 与 I.5 的证据向量 $E_p$ 含义不同。`Y,Y_known` 形状 $[B,T]$。训练分母按下列坐标分别独立计数。

$$
\begin{aligned}
\mathcal I_r &=\{(b,i):\mathrm{channel\_valid}_{bi}\land R^{\rm known}_{bi}\land E_{bi}\land\bigvee_t O_{bit}\},\\
\mathcal I_a &=\{(b,t):\mathrm{row\_valid}_{bt}\land Y^{\rm known}_{bt}\land\bigvee_i O_{bit}\},\\
\mathcal I_m &=\{(b,i,t):O_{bit}\land S_{bi,\lfloor t/8\rfloor}\}.
\end{aligned}
$$

令 $\ell(z,y)=\operatorname{softplus}(z)-yz$。每次全局更新最小化

$$
\mathcal L=\operatorname{mean}_{\mathcal I_r}\ell(r_i,R_{bi})+
\operatorname{mean}_{\mathcal I_a}\ell(z_t,Y_{bt})+
\operatorname{mean}_{\mathcal I_m}(\widehat X_{bit}-X_{bit})^2.
$$

实现用 `binary_cross_entropy_with_logits(reduction="none")`，未知标签先替换为零，之后只对有效元素求和。无正例权重、无额外分辨率损失、无 ZLPR、无显式 MM 目标加项。隐含权重是坐标等权，长窗和多通道窗可能贡献更多有效标量。空分母项取可反传的零，三项全空时跳过该组，不增加优化步并记录游标。

令 $A_{rmt}$ 为卡 $r$、微任务 $m$、任务 $t$ 的损失和。先汇总本次更新各卡各微任务的计数，以 int64 全归约得到 $C_t$。每卡对每微任务反传 $\sum_{t:C_t>0}6A_{rmt}/C_t$。DDP 的 6 卡平均给出全局梯度，之后不再除以梯度累积次数、视图数或批量。诊断日志对原始分子再次全归约，除以各自的 $C_t$。记录 `rca_bce`、`tsad_bce`、`recon_mse` 和计数。

每个原窗恰好贡献一次干净任务和一次遮挡任务。可在一次前向合并或按原调度器拆开，保持样本 ID、遮挡 ID 与任务归属。非末微任务的前向和反向一起包在 `no_sync()` 下。若末次同步是拆分视图，给所有可训练参数附加图连接零项，保证先前累积的梯度都触发归约。该技术只服务于按需执行的路径，不能掩盖结构性死参数。测试同时覆盖单通道、全空路由、局部无重建、末视图单任务和全局某项计数为零。

## I.7　预训练、选模和验收

### I.7.1　数据与优化

复用 `launch_trace/mr_node.sh` 所列数据根 `/data1/${USER}/2026-12-04/release-2016k-data-generator`，读缓存 `/data1/${USER}/2026-12-04/reader-cache`。启动前校验实际 `train/_SUCCESS` 的 `training_edition=replacement-2016k-v2`、分片哈希和读者凭证。路径属于原启动合同，不代表本次已登录或确认服务器状态。

| 项 | 约定 |
|---|---|
| 数据 | 训练 2,016,000 个原窗，$N=1,4,8,16,32,64,128$ 各 288,000。健康 403,200，故障 1,612,800。合成验证、测试各 336,000 |
| 采样 | `replacement-window-stratified-v1`，复用 `replacement_order` 和现有四阶段分层不放回逻辑。30,000 步共消费 720,000 个原窗。健康与故障目标为 144,000 和 576,000。实际分层取整与窗口 ID 哈希入账 |
| 初始化 | 从零，训练种子 17，数据、模型、NumPy、PyTorch、各 CUDA RNG 和遮挡派生状态均保存。复验种子 29、43 |
| 批与排序 | 6 张 H100 80 GB，全局批量 24，单卡微批 1，每次更新平均每卡 4 个原窗。可调整各卡计算顺序，不得截断 4,096 或 8,192 点原窗，不改变全局样本和视图集合 |
| 优化 | AdamW，$\beta_1=0.9,\beta_2=0.95,\epsilon=10^{-8}$。全局梯度范数裁剪至 1，非有限值立即报错。仅 `nn.Linear.weight` 与 GRU 两矩阵衰减 0.05。核 logits、偏置、种子、温度、门槛、冗余强度和归一化参数均不衰减 |
| 精度 | CUDA BF16 矩阵乘，`StateLinear` 乘积转 FP32 后加偏置。参数、残差、门控归约、MM、损失、GRU 及优化器状态 FP32。物理时钟 FP64。数值参考 FP64 |
| 快照 | 每 1,000 步保存恢复点。8,000、16,000、24,000、30,000 步进行完整合成选模。数据清单、视图回执、执行计划与源 SHA 均绑定检查点 |

更新 $j$ 从 1 开始，学习率为

$$
\eta_j=\begin{cases}
3\cdot10^{-4}j/3000,&j\le3000,\\
3\cdot10^{-5}+1.35\cdot10^{-4}(1+\cos(\pi(j-3000)/27000)),&3000<j\le30000.
\end{cases}
$$

`validation_halves` 在通道数和家族内按祖先分组并以原 SHA-256 键排序，前半祖先选模，后半校准。保存两份 ID 哈希。只用合成单窗，内尺度始终齐全，最大化 $(\mathrm{root\_mAP}+\mathrm{point\_AP})/2$，平局取较早步，指标未定义就排查。根因在有正、有负的合格故障窗内算 AP 再宏平均，点 AP 汇总全体已知真实行。评测不可读且标签已知的合格项贡献零分并单列数量，不能沿用训练的可观测过滤。校准半集取完整健康窗的逐窗最大异常概率之 95% 线性分位数，合成测试只评一次。该阈值不用于连续分数榜单或模型选择。

### I.7.2　执行和部署检查

1. 在 `train.py`、`profiling.py`、`activation_policy.py`、`acer_head_admission.py`、`acer_ddp_qualification.py` 与仓库根的 `launch_trace/{geometry,production,validation_timing}.py`、`launch_trace/mr_node.sh` 增设新版本分派。核对旧的 `47_044_495`、`MultiResolutionConfig.expected_architecture`、读出数量和损失合同等硬编码。保留旧版校验，同时为 v2 设置专属校验。新几何策略要覆盖完整 720,000 窗的真实形状。重新估计 MM 开销、最大暂存、ATF 和读出 FLOPs，禁止沿用旧模型的性能回执。
2. 初始微块可从原配方 `channel/source/time/patch = 16/128/64/8` 出发。`adaptive-lag-v1` 会覆盖某些分块，记录**实际生效**的分块和重算策略。v2 新增 `gw-srsa-tiled-v2`，禁用 v1 的静默覆盖。新路由另按算子附录配置，遇到内存压力依次缩小块、增大激活重算范围、拆开双视图。保留所有候选、MM 迭代次数、整窗、全局批和训练步数。重算时必须重现采样位与活动集合，禁止在重算块内重新随机遮挡。
3. 正式运行前将实际代码和启动参数推送目标仓库。远端 SHA、部署 SHA、探针 SHA 和训练 SHA 一致，工作区无未提交的有效改动。执行稠密与分块前反向、头部、六卡 DDP 对齐和最坏形状压力测试。探针从零开始，至少 8 步预热加 96 步真实双视图更新，记录各卡 UUID、步耗时、峰值 allocated 和 reserved 显存及并行占用。以整体平均和每步最慢卡耗时的均值二者中较大者为 $\bar t$，另测验证、校准、测试和落盘的预算 $h_{\rm extra}$。
4. 保守总时间为 $1.10\cdot30000\bar t/3600+h_{\rm extra}$ 小时。超过 48 小时、任一卡 OOM、数值不一致或探针与正式配置不匹配都不能通过原准入。瓶颈分项至少含数据、三尺度编码、重建、MM、槽时滞读取、ATF、点读出、ACER 与 GRU、DDP 等待。优化后重新提交和复测。正式训练从零开始，探针权重和游标不移入。
5. 原子写入模型、优化器、步数、样本游标、视图计划、阶段、RNG、选择历史和最佳快照引用。恢复时严格校验完整合同及 SHA，比较断点前后至少两步的样本、遮挡、分母、学习率与参数。`evaluation.inference.export_checkpoint` 先严格加载可信的完整检查点再删除重建组件，纯 TSAD 发布另调用 `_drop_localizer`。两种导出分别严格重载，输出与完整模型的对应子任务一致。

### I.7.3　真实形状与采样依据

**物理窗宽 $w$、保留行数 $T$、异常持续时长是三个不同的量。** 这里 $T$ 表示单个样本在批内补齐前的实际行数。I.2 的 token 数和计算负载依赖 $T$。分片合同与采样分层中的 `w` 是物理时钟上的裁剪长度。主事件可以比截取窗口更长。

以下依据为 [Data-Generator 的固定提交](https://github.com/ayumurephael/Data-Generator/tree/3b31e5a33301e04f8606b601302814d08711d55e/sster_data) 中的 `config/replacement.json`、`replacement_plan.py::_draw_views`、`replacement_audit.py::ReleaseAudit.finish`、`planning.py::Episode.clock` 和 `episodes.py::observe`。七个通道数 $N\in\{1,4,8,16,32,64,128\}$ 逐个执行同一配额。每个 $N$ 下参考配方 240,000 窗，含健康 48,000 和故障 192,000。物理宽度从 256、512、1,024、2,048 中等概率抽出，**没有逐宽恰好 60,000 窗的保证**。每个 $N$ 下持续扩展配方 48,000 窗，分解如下。持续故障票按主事件时长和宽度的联合表配额分配，边缘宽度比例与健康票相同。

| 物理宽度 $w$ | 扩展配方占比 | 每个 $N$ 的扩展健康 | 每个 $N$ 的扩展故障 | 每个 $N$ 的扩展合计 | 七个 $N$ 扩展合计 |
|---:|---:|---:|---:|---:|---:|
| 512 | 19% | 1,824 | 7,296 | 9,120 | 63,840 |
| 1,024 | 22% | 2,112 | 8,448 | 10,560 | 73,920 |
| 2,048 | 27% | 2,592 | 10,368 | 12,960 | 90,720 |
| 4,096 | 21% | 2,016 | 8,064 | 10,080 | 70,560 |
| 8,192 | 11% | 1,056 | 4,224 | 5,280 | 36,960 |
| 合计 | 100% | 9,600 | 38,400 | 48,000 | 336,000 |

两个配方共用抽稀逻辑。以 0.25 概率启用整行抽稀，此时每窗抽一个保留概率 $q\sim U[0.65,0.95)$，各行按该概率保留并强制首末行保留。给定 $w,q$ 和已启用抽稀，$T$ 服从 $2+\operatorname{Binom}(w-2,q)$，未启用时 $T=w$。逐传感器缺失位另行生成，不会直接删行。因此不能把上表当作实际 $N\times T$ 的联合直方图。

**正式清单上的训练几何重放。** 本地 `runs/2026-12-05-srsa-speed/` 的 `geometry_audit.py`、`geometry_detail.py`、`interval_geometry.py` 分别留下 `geometry-comparison.json` 的 `new/30000`、`geometry-detail.json`、`interval_geometry.json` 的 `full`。最后一份中的每 50 步平均计数乘 $30000/50=600$ 还原总数，交叉核对前两份的长窗与极端窗。已逐文件核对该次重放仓库与 MR 基线的 `shifted_attention/data.py` 和 `replacement_sampling.py` 内容相同。下面是正式发行清单上按种子 17 和 720,000 窗预算生成的训练顺序几何，不能用来宣称 v2 已实际训练。

| 物理宽度 $w$ | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 全部 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 采样窗数 | 150,440 | 172,595 | 176,260 | 182,315 | 25,189 | 13,201 | 720,000 |
| 占比 | 20.8944% | 23.9715% | 24.4806% | 25.3215% | 3.4985% | 1.8335% | 100% |

- 这些窗共有 847,560,364 个实际保留行，平均 $T=1177.1672$，平均 $NT=42525.9385$。后者包括未观测的传感器单元，不能充当已知标签或重建项的分母。
- $T>2048$ 共 38,390 窗，占 5.3319%，共 200,695,786 行，占实际行数 23.6792%。它们分布在 21,908 次更新中，占 73.0267%。其中恰好 $T=4096$ 的有 18,899 窗，恰好 $T=8192$ 的有 9,863 窗。其余 9,628 个长窗取其他实际长度。按物理宽度计数会误把 25,189 和 13,201 当作两个实际形状的样本量。
- $N=128$ 共抽中 102,856 窗，$T>2048$ 有 5,485 窗，$w=8192$ 有 1,886 窗。实际 $T=8192,N=128$ 同时成立的有 1,420 窗，分布在 1,388 次更新。整个训练发行版中满足该极端形状的有 3,970 窗。测试最坏显存时要覆盖它，同时用原始顺序做吞吐评估。
- 本地重放汇总未保存全部 $N\times T$ 单元。`runs/2026-12-04-native-release-training/sampler-plan-720k.json` 将参考票的 `w` 临时设为 256，不能用它补表。正式运行时可在仓库根、已设置 I.7.1 两个环境变量 `CORPUS`、`SRSA_INDEX_CACHE` 后运行下面的只读统计逻辑。它打印全发行和训练前缀的每个非空 $N\times w\times T$ 单元。省略的组合计数为零。核验哈希分别对应 MR 训练 `run.json` 的训练清单、`geometry.json` 的 `schedule.canonical_sha256` 和旧重放的 `new.id_digest`。索引顺序摘要和窗口 ID 摘要的序列化方式不同。

```python
import hashlib
import os
from pathlib import Path
import numpy as np
from shifted_attention.data import Corpus, consumption_order
from shifted_attention.train import id_sequence_digest

train = Corpus(Path(os.environ["CORPUS"]) / "train")
table = train.table
assert len(table) == 2_016_000
assert train.meta["manifest_sha256"] == (
    "8e527773cae64f80dfce9d2269bad4ba8da79831942166640df58f7889cda97d"
)
budget = 30_000 * 24
idx = consumption_order(table, 17, budget, epoch=0)[:budget]
assert len(np.unique(idx)) == budget
assert hashlib.sha256(np.asarray(idx, dtype="<u4").tobytes()).hexdigest() == (
    "bb264ad0f95454cd56e5dede029b217f2d29caa36adc2d1829d61240f088849d"
)
assert id_sequence_digest(table, idx) == (
    "02968b53ef27f302618368a5b890c1234496e8d9c4563dbf7e1dcd0aecfaee0a"
)
print("population,N,w,T,count")
for label, sub in (("release", table), ("seed17_720k", table[idx])):
    shape = np.column_stack([sub[f] for f in ("n", "w", "t")])
    cells, counts = np.unique(shape, axis=0, return_counts=True)
    assert counts.sum() == len(sub)
    for (n, w, t), count in zip(cells, counts):
        print(label, int(n), int(w), int(t), int(count), sep=",")
```


## I.8　推理与诊断

### I.8.1　外部六尺度与内部三尺度明确分离

`evaluation/softplus.py::SixScaleSoftplus` 的 `grid="six"` 用于整文件回顾式 TSAD，`grid="native"` 仅关闭外部上下文扩展。两者每次模型调用都保留三个内尺度。外部输入是 $[T_{\rm file},N]$ 原始记录。每个外倍率 $r\in\{1,2,4,8,16,32\}$ 独立从完整原序列按连续 $r$ 行求逐通道有限值均值，块内全缺置 NaN。尾块保留。块中心为 $(a+b-1)/2$，$[a,b)$ 为其实际原始行区间。

在每个外视图内用长度 2,048、步长 512，若末端未覆盖则追加右对齐窗口且去重。短视图单次使用实际长度。每窗每通道仅用有限值求中位数和 IQR。若 IQR 小于 $10^{-3}$，尺度取 1，否则取 $\max(10^{-3},\mathrm{IQR}/1.349)$。整窗全缺通道中心零、尺度一。减中心除尺度后裁至 $[-30,30]$，无效值填零保留掩码。使用窗内行号作 FP64 时钟，`eval()` 加 `inference_mode()`，调用 `tasks="tsad"`。

外视图每个位置把所有覆盖它且输出有效的细 logit 用 FP64 求算术平均，无覆盖置零并记录计数。将该 logit 曲线按真实块中心线性插值回原始行，端点外取最近端点。原实现中无覆盖的视图位置保留零 logit 参与插值，不能在复现时悄悄变更分母。原生视图无覆盖的原始行最终强制得分零。其余行的连续异常分数为

$$
s_t=\frac{1}{|\mathcal G|}\sum_{r\in\mathcal G}\operatorname{softplus}
\left[\operatorname{interp}_{r\to1}\left(\operatorname{mean}_{w} z^{(r,w)}\right)_t\right].
$$

使用 `np.logaddexp(0., x)`。分数没有 1 的上界。运算顺序为重叠窗合并、时间对齐、Softplus、外视图平均。仅有内部细头，不再执行内部 Softplus 变换。原生外网格是 $\mathcal G=\{1\}$ 的同口径对照。`Predictor.anomaly` 另用了参考段或前 512 行归一化及 sigmoid 输出，不能充当这个对照。评测两个网格时固定同一权重、文件和缺失处理，记录文件哈希、覆盖率和逐文件指标。禁止按真实标签逐文件选倍率。

### I.8.2　给定事件的通道定位

`evaluation/inference.py::Predictor.root` 对事件 $[a,b)$ 使用提供的参考观测，否则取 $[\max(0,a-512),a)$ 的事件前历史。空参考按中心零、尺度一处理。统计量计算方式同上，整起事件共用一次。事件内长度 512、步长 128、末窗右对齐去重，短事件按实长。以真实相对时间调用 `tasks="rca"`。逐通道在有效窗口上取 $\max_w\sigma(r_{wi})$，记录有效性并集和窗数，无法读取的候选保留零分。输出所有合格通道的降序排名，按既有协议处理并列。该协议给定事件边界，不把事件表传入模型，也不使用六外尺度融合根因分数。

### I.8.3　可观测性和故障诊断

`mechanism.py`、`precision.py` 中的诊断钩子要能标识 `(window_id, view, external_grid, internal_scale, block)`。由于主干共享，单用层号将覆盖前两次调用。默认只保存分组统计与分母，确需分析单窗时才保存去梯度的详细张量。诊断仅在评测或明确指定的微批开启，避免重算多次触发钩子。

| 层面 | 最低记录内容 | 判读 |
|---|---|---|
| 路由 | `weights[B,8,2,N,N]`、`pair_valid[B,8,2,N,N]`、`common_visible_count[B,8,2,N,N]`、`candidate_count[B,8,2,N]`、空源质量、活动数、正权源数 | 共见计数按路由端点范数过滤后统计。实源权重和可小于 1。记录零候选行、可选但空路由行、每头槽的支持率与质量。明确空源和数值容差，不再断言每行实源和为 1 |
| 轨迹 | 每头槽有效率和接收位置全空率，按层、内尺度、有效通道数及缺测率分组 | 候选存在不保证某时刻可用。分母区分有效查询和全部存储位 |
| ATF | 每级、目标、流、来源的可用次数、门值和、全源可用条件下的均值。另在固定诊断小批记录各尺度特征对点损失的梯度范数 | 缺失带来的归零与门控偏好分开。门值不能单独证明因果贡献。若要判断来源贡献，屏蔽该边并重新归一后用固定权重成对复测 |
| 检测 | 细 logit、有效点计数、各外网格合并前后分数、异常区间首中尾覆盖、持续长度分层和正常点误报率 | 不再生成中粗独立检测曲线。相同误报预算下比较排序与覆盖，避免把绝对分数尺度变化误认成区分能力变化 |
| 定位 | `root_from_evidence(..., return_blocks=True)` 的末轮 patch 分数、有效位、事件候选与有效通道覆盖 | 另用小批稠密参考核对两次归一化。无需全量保存 $[B,8,N,P,P]$ |

### I.8.4　已核对的裁剪与实现后验收

本次用上述旧提交的真实 `Fusion` 做了独立 CPU FP64 子图检查。固定 `torch.manual_seed(17)`，构建默认 `SRSAACER(MultiResolutionConfig())` 后取 `atf.double()`。批大小 2，3 通道，时钟为 517 个 `0.5+Uniform(0,1)` 的累加和，真实长度 517、417。依次对三尺度按几何有效位与 `torch.rand(...) > 0.25` 相交，另使首样本首通道始终无效，输入独立 FP64 标准正态特征。将该模块深拷贝后仅删除第二级目标键 `8` 和 `32`。原图和裁剪图细输出最大绝对差为 **0**。在同一随机余切下，三路输入和 34 个保留融合参数张量的向量–雅可比积最大绝对差为 **0**。三路输入梯度范数约为 215.95、84.27、34.70。原始降采样核位于此次固定特征输入之前，未纳入这 37 个导数。该检查只支持 ATF 裁剪等价性，不能替代新算子的联合前反向、显存或精度评测。

实现后继续执行以下回归，验收记录保存精度、容差、形状、随机种子与失败索引。

1. $T=1,7,8,9,63,64,65,255,256,257$、不等长批、非等间隔时钟、全缺通道、内部缺口、末端填充、常数块逐项对照 I.2。改变填充槽和无效观测的值，所有有效输出不变。
2. 通道置换使定位结果同置换、点结果不变。完整 `both` 和分任务结果一致。单通道关系增量为零但时间流仍可工作。根因稠密和分块模式比较前向、参数及输入梯度。
3. 固定模型输出 $z$，核对 `anomaly_logits==fine[:, :T]`。对有效点的 BCE 导数应为 $(\sigma(z)-y)/|\mathcal I_a|$。确认训练状态字典中不存在中粗解码或第二级中粗目标，保留的两级 ATF 可从点损失收到梯度。门网络末层零初始化时第一层初始梯度可为零，可先做一次实际更新再查。
4. 遮挡泄漏、视图分拆与合并、空任务、六卡与单进程全局分母、训练与导出同任务、恢复与不间断运行分别成对比较。末尾不整窗和稀疏观测的整文件结果按 I.8.1 独立枚举核对。
5. 基准对照分开记录原 v1、新细头配原路由、新细头配新路由。冻结 v1 只读细头作为读出诊断，与从头训练的细头分开标注。按同一训练预算、样本、选模与外网格比较，避免把删除两个头、路由改变和外部多尺度的贡献混为一项。


## I.9　裁剪检查的独立复现脚本

在上面固定的旧仓库根目录、具有 PyTorch 的环境中执行下段。使用 CPU，无需数据集或检查点。两个图均调用原 `Fusion.forward`，仅改变目标模块注册集合。原函数仍可能预计算一项不用的插值计划，这不影响所验输出。新实现可一并删除该计划。

```python
import copy
import torch
from shifted_attention.model import SRSAACER
from shifted_attention.config import MultiResolutionConfig
from shifted_attention.evaluation.inference import _drop_localizer
from shifted_attention.multiresolution import centers

torch.set_num_threads(1)
torch.manual_seed(17)
model = SRSAACER(MultiResolutionConfig()).eval()
assert sum(p.numel() for p in model.parameters()) == 47_044_495
old = model.atf.double()
B, N, T = 2, 3, 517
clock = torch.cumsum(0.5 + torch.rand(B, T, dtype=torch.double), 1)
rows = torch.arange(T)[None, :] < torch.tensor([T, T - 100])[:, None]
clocks, grid, masks, features = {}, {}, {}, {}
for d in (1, 8, 32):
    clocks[d], grid[d] = centers(clock, rows, d * 8)
    masks[d] = grid[d][:, None, :] & (torch.rand(B, N, grid[d].shape[1]) > 0.25)
    masks[d][0, 0, :] = False
    features[d] = torch.randn(*masks[d].shape, 512, dtype=torch.double,
                              requires_grad=True)
new = copy.deepcopy(old)
for key in ("8", "32"):
    del new.layers[1][key]

def fine(net):
    return net(features, masks, clocks, grid, model._run, False, False)[1]

def vjp(net, out, cotangent, names):
    named = dict(net.named_parameters())
    args = [*features.values(), *(named[k] for k in names)]
    return torch.autograd.grad(out, args, cotangent)

left, right = fine(old), fine(new)
torch.testing.assert_close(left, right, rtol=0, atol=0)
cotangent = torch.randn_like(left)
names = [k for k, _ in new.named_parameters() if not k.startswith("raw.")]
gl = vjp(old, left, cotangent, names)
gr = vjp(new, right, cotangent, names)
assert len(gl) == len(gr) == 37
for a, b in zip(gl, gr):
    torch.testing.assert_close(a, b, rtol=0, atol=0)
print([float(a.norm()) for a in gl[:3]])

del model.coarse
model.atf = new
for mode, expected in [("train", 33_161_089), ("dual", 32_635_008),
                       ("tsad", 23_176_695)]:
    if mode == "dual":
        model.remove_reconstruction_head()
    if mode == "tsad":
        _drop_localizer(model)
    count = sum(p.numel() for p in model.parameters())
    assert count == expected
    print(mode, "pruned v1", count, "planned v2", count + 256)
```
