# 实现附录 A–H　Multi-resolution TRACE

[论文正文](PAPER_METHOD.zh-CN.md) · [机器可读配置](spec.json)

本文中固定主实现。基线为 `ayumurephael/TRACE@aaf1f755388514304378f97e0ef1f16b42a48daf`，以下相对源码路径以该仓库的 `shifted_attention/` 为根。正式模型使用 `MultiResolutionConfig(TraceConfig)` 派生配置，架构 ID 为 `mr-trace-w256-atf-stats-v1`，`token_input_features=32`，`fusion_mode="split"`。`common` 用共门，`none` 仅合分数。生产实现见 [multiresolution.py](../shifted_attention/multiresolution.py)，保留原工程的批处理、检查点重算和分布式调度。

## A　数据合同及几何

### A.1　张量和掩码

下表按批优先排列。$B$ 是微批样本数，$T,N$ 为填充后的长度和宽度，实际长度记 $T_b,N_b$。以下 $i,p,q,v,h,k$ 分别表示传感器、patch、尺度行、证据位置、注意力头与路由槽。所有下标从零开始，区间左闭右开。

| 名称 | 形状与类型 | 约定 |
|---|---|---|
| `values`、`observed` | $B\times T\times N$，FP32、bool | 真实观测值及单元可见性，缺失处先用 `where` 清零 |
| `time`、`row_valid` | $B\times T$，FP64、bool | 真实行在前，右侧批填充；真实行可全部缺测 |
| `channel_valid` | $B\times N$，bool | 批内真实通道；允许整列没有观测 |
| `R`、`R_known`、`E` | $B\times N$，二值 | 根标签、是否已知、是否为评测候选。`E` 与证据向量是不同对象 |
| `Y`、`Y_known` | $B\times T$，二值 | 全系统点标签及已知位，未知处先清零再计算损失 |
| `canonical_channel_id` | $B\times N$，整数 | 掩码抽样跟随原始通道身份，不进网络 |
| `anomaly_logits`、`anomaly_valid` | $B\times T$ | 等效 logit 和输入可评分位 |
| `root_logits`、`root_valid` | $B\times N$ | 通道 logit 和通道可读位，单独返回有效位 |
| `reconstruction_sse` | 零维 FP32 | 遮挡且观测到的标量平方误差和 |

真实时刻必须有限并严格递增。非递增属于输入错误，不能静默重排标签。无时刻则用行号。对自带缺失的外部接口先用 `isfinite` 建观测位，发行版中声明观测但非有限的值应报错。训练掩码如下。

```python
seen = observed & row_valid[:, :, None] & channel_valid[:, None, :]
clean = torch.where(seen, values, 0.)
point_ok = seen.any(2)
root_ok = seen.any(1)
point_train = point_ok & row_valid & Y_known
root_train = root_ok & channel_valid & E & R_known
```

全体有效观测决定编码和注意力的合法位置。根因资格、标签已知位、异常起止均不可用于构造网络输入或缩小 ACER 的竞争集合。无效 logit 占位为零，使用概率时须在 sigmoid **之后**将无效位置清零。推理禁止把根因分类器改成跨通道 softmax。

### A.2　长度、中心与补齐

1. 每个真实样本先以 FP64 扣除首个时刻。对每个 $d$，原始行直接按 $d$ 分组，不从上一个粗尺度继续下采样。实际 $L_{bd}=\lceil T_b/d\rceil$。先向右补到 $d$ 的倍数，补位不可见，卷积本身 `padding=0, dilation=1, stride=kernel=d, bias=False`。原始输入只有 8、32 两组核，共 40 个自由 logit，允许块内非对称取值。
2. 粗行有效位是组内任一真实行存在，粗观测位是该组该传感器任一 `seen`。真实但全缺测的行仍参与时间坐标。为 patch 再右补到 8 的倍数，得到 `obs_pad`，形状 $[B,N,8P_d]$，$P_d=\lceil L_d/8\rceil$。按每八个观测位取或，生成 $m_d[B,N,P_d]$。每个样本的插值搜索仅在本样本真实中心内进行。不能把批填充当成最后中心。
3. 记 $\bar t_j=t_j-t_0$，定义 $\mu_a(q)$ 为区间 $[aq,\min(a(q+1),T_b))$ 内 $\bar t_j$ 的算术平均。点中心 $c_{dq}=\mu_d(q)$，对齐 patch 中心 $u_{dp}=\mu_{8d}(p)$。后者直接按真实原始行计数，不能对不等长子块的均值再次无权求均值。例如 $T=35,d=8$，末块中心 33，全 patch 中心 17，简单平均五个子块中心为 19。单行或单中心输入使用常量延拓。
4. 编码位置沿用 TRACE 对本尺度采样时钟的定义。令 $\delta_d$ 为真实 $c_d$ 的相邻正差中位数，偶数个取中间两数均值，缺省为 1。令 $Q_{dp}$ 为该 patch 内的实际尺度行集合。位置 $a_{dp}$ 为这些行的 $(c_{dq}-c_{d0})$ 的均值除以 $8\delta_d$。第 $2j,2j+1$ 个维度分别填入 $\sin$ 和 $\cos$，相位均为 $a_{dp}10000^{-2j/256}$，$j=0,\ldots,127$。位置编码描述尺度内坐标，对齐使用共同的原行坐标。二者尾组含义不同。
5. 标准输入尺寸从 256 到 8,192 物理步均可，实际保留行数由发行版决定，长度小于 8 也必须合法。检查 $T=2049$ 时三支 $L=(2049,257,65)$，$P=(257,33,9)$，最后一点仍有预测。长度 $T=8192$ 时 $P=(1024,128,32)$。

### A.3　掩码归一化和插值

令 $M$ 为候选掩码。先把无效位置设成负无穷，整行全空则在 softmax **之前**临时设成零，最后再将无效权重清零。归一计算 FP32，FP64 数值核验保留双精度。各层值输入都先消除无效 NaN。不能使用零乘 NaN。

```python
def masked_softmax(a, m, dim=-1):
    nonempty = m.any(dim, keepdim=True)
    safe = torch.where(nonempty, a.masked_fill(~m, -torch.inf), 0.)
    return torch.softmax(safe, dim).masked_fill(~m, 0.)
```

对 $x[C,L,H]$ 分块后形状为 $[C,L',k,H]$。原始卷积核 logits 形状 $[k,1]$，对齐卷积核形状 $[k,256]$，在第 3 维即零基轴 2 上归一。等价的优化可用分子、分母两次分组卷积，但须和局部掩码归一等价。若先全局指数化，某块仅有极小权重位置可见时会下溢，必须保留有效位置最大值平移。对一个隐藏维的输出 $y$，核参数的梯度为 $\partial y/\partial\theta_l=w_l(x_l-y)$，只有一个观测或全常值时为零，不能据此判错。

插值采用 `searchsorted(left)` 在公共几何中心找左右邻点，而非在压缩后的可见点列表中找。几何系数 $\lambda_l$ 乘有效位后归一。分母为零则边缺席。精确命中无效中心时，不从两侧遥远观测补值。升采样按流的特征维共享同一几何系数。下采样的目标第 $p$ 组对应来源索引 $[pk,(p+1)k)$；无效处不参与归一。末块部分源 patch 与其他有效源 patch 按同一核规则处理，不按原始有效行数二次加权。

### A.4　从原始支撑计算统计特征

共享 `CorrectedProjection(32, 256)` 的最后八个输入坐标始终按下表排列。$X$ 使用训练发行版的归一化数值或当前外网格局部归一化后的数值。`seen` 已经包含观测位、通道有效位与真实行位。严禁在内部池化、patch 级重归一化或卷积输出上计算统计量。先为每个尺度将 `[B,T,N]` 按通道换轴，沿时间右补到 $8d$ 的倍数，再重排为 `[B,N,P_d,8*d]`，补入的掩码均为假。

| 零基坐标 | 特征 | 有效样本与缺测规则 |
|---:|---|---|
| 0–7 | 当前倍率下的八个有序值 | 不可见位置清零 |
| 8–15 | 尺度行观测位 | 该通道对应的输入组至少一个可见值 |
| 16–23 | 尺度行有效位 | 该组至少一个真实行，允许对应传感器缺测 |
| 24 | Mean | 仅有效观测的均值 |
| 25 | Std | 总体标准差，`correction=0`，采用中心化平方和，单点为零 |
| 26–27 | Min、Max | 有效观测极值，不以补零充当极值 |
| 28 | MeanAbsDiff | 仅块内连续可见二元组，分母为二元组数 |
| 29 | MeanAbsDiff2 | 仅块内连续可见三元组，先求有符号二阶差再取绝对值，分母为三元组数 |
| 30–31 | Median、IQR | 线性分位，偶数个观测的中位数是中间两项均值，IQR 不除以 1.349 |

若有效观测数为零，八项都写零。若某阶差分候选为空，仅对应差分写零。原始输入和掩码均作为观测常量参与计算。统计量用 FP32 算术，独立测试可用 FP64。不可把 BF16 舍入后的序列用于分位数排序。统计量不依赖可学习核，对该支路无需保留反向图；可学习降采样输出和投影权重的梯度必须保留。

```python
def native_stats(clean, seen, d):
    k = 8 * d
    pad = (-clean.size(1)) % k
    def chunks(a):
        return F.pad(a.transpose(1, 2), (0, pad)).unflatten(-1, (-1, k))
    m = chunks(seen)
    x = torch.where(m, chunks(clean.float()), 0.)
    n = m.sum(-1)
    def mean(v, ok):
        return v.masked_fill(~ok, 0.).sum(-1) / ok.sum(-1).clamp_min(1)
    mu = mean(x, m)
    std = mean((x - mu[..., None]).square(), m).sqrt()
    pair = m[..., 1:] & m[..., :-1]
    triple = pair[..., 1:] & pair[..., :-1]
    d1 = mean(x.diff(dim=-1).abs(), pair)
    d2 = mean(x.diff(n=2, dim=-1).abs(), triple)
    # The empty group is sanitized before gathering or interpolating.
    ordered = x.masked_fill(~m, torch.inf).sort(-1).values
    ordered = torch.where((n > 0)[..., None], ordered, 0.)
    last = (n - 1).clamp_min(0)
    def at(j):
        return ordered.gather(-1, j[..., None]).squeeze(-1)
    def q(f):
        pos = last.float() * f
        lo, hi = pos.floor().long(), pos.ceil().long()
        return torch.lerp(at(lo), at(hi), pos - lo.float())
    return torch.stack((mu, std, ordered[..., 0], at(last), d1, d2,
                        q(.5), q(.75) - q(.25)), -1)
```

本段为便于对照的语义代码。可按传感器或完整 patch 组分片计算，不能在组内切断合法差分。排序结果只需一份，同时取得极值、两个四分位数及中位数。针对 $T=2048,N=128$，三个统计张量分别为 $[B,128,256,8]$、$[B,128,32,8]$、$[B,128,8,8]$，与前 24 项按同一 $i,p$ 拼接，投影后最后一维都是 256。

手工核对可用首块 `[0,1,NaN,7,10,11,NaN,0]`，可见数值为 0、1、7、10、11、0。均值为 $29/6$，标准差为 $\sqrt{(1+49+100+121)/6-(29/6)^2}$，极值为 0 和 11。三个有效相邻对贡献 1、3、1，所以一阶项为 $5/3$。唯一三元组 7、10、11 产生二阶项 2。中位数为 4，两个四分位数为 0.25 与 9.25。若下一块只剩 19，则统计量为 `[19,0,19,19,0,0,19,0]`，不能把上一块的 0 与 19 作差。

## B　复现共享主干

### B.1　投影、时间注意力和初始化

原生 `SRSAACER(TraceConfig())` 的八个 Block 共用结构但参数不同。新模型只注册一份 `tokenizer`、`blocks`、`t_final`、`c_final`。保持两流各 256 维，时间和关系注意力各八头、每头 32 维。读出注意力八头、每头 64 维。LayerNorm 的 $\epsilon=10^{-5}$，有仿射，标注为无偏者仅保留尺度。默认线性层权重 Xavier 均匀，偏置零，GELU 使用精确实现，无 dropout。所有修正投影按正文 $F_{a,b}$，非线性末层权重、偏置清零。普通 FFN 为 $a\to4a\to a$，中间 GELU。

`tokenize` 输入末维顺序为八个数值、八个观测位、八个真实行位、A.4 的八个原始区间统计量。逐 token 执行 $F_{32,256}$，加位置，按有效位清零。对每层，时间注意力将 $B,N$ 临时合为批，时间轴做普通缩放点积注意力，Q、K、V 共用 LN 后输入，投影各自独立，K 偏置保留注册和零梯度连接，计算中固定为零，与 `GaugeFixedKeyProjection` 一致。查询有效性和源可见性分开。无合法源时注意力增量为零。时间 FFN 有偏，关系 FFN 无偏，二者使用独立的前置 LN 和残差；每次残差后重新清零。两流末端归一化分别有偏、无偏。

### B.2　SRSA 的确切归一化轴

固定样本、尺度、层和头 $h$。$Z$ 为时间残差后的另一次 LN。可见位 $V_{ip}$ 在干净视图等于 $m_{ip}$，遮挡视图为 $m_{ip}$ 且未被选中。令 $J_{ij}$ 为 $V_{ip}V_{jp}=1$ 的 patch 集合，仅 $i\ne j$ 并且 $J_{ij}$ 非空时建边。路由 Q、K 由独立无偏投影 $256\to8\times2\times32$ 给出。每头两槽，分数为

$$
C_{ijpk}^{h}=\frac{\langle q^{r,hk}_{ip},k^{r,hk}_{jp}\rangle}{\sqrt{32}},\qquad
S_{ijk}^{h}=\frac{\operatorname{LSE}_{p\in J_{ij}}(\tau_{hk} C_{ijpk}^{h})-\log|J_{ij}|}{\tau_{hk}}.
$$

$\operatorname{LSE}$ 表示 logsumexp。$\tau=0.05+\operatorname{softplus}(\theta)$，初值按头优先将 16 个从 0.1 至 5.0 的线性等距数排成 $8\times2$，用逆 Softplus 初始化 $\theta$。对每个供体时间 $v$，在合法边且 $V_{jv}=1$ 的通道 $j$ 上对 $S$ 做 softmax 得 $\pi_{ijkv}^h$。每个时刻重新按仍可见的供体归一。独立匹配投影为 $Q=W_qZ$、$K=W_kZ$，$V^{\rm val}=W_v[Z\Vert\mathrm{LN}_0(R)]$。得到

$$
(\bar K,\bar V)_{ikv}^h=\sum_j\pi_{ijkv}^h(K_{jv}^h,V_{jv}^{\rm val,h}),
\quad
a_{ipkv}^h=\operatorname{softmax}_{(k,v)}
\left(\frac{\langle Q_{ip}^h,\bar K_{ikv}^h\rangle}{\sqrt{32}}+b^h_{\operatorname{clip}(p-v,-8,8)+8}\right).
$$

空轨迹从分母排除。将各头的 $\sum_{k,v} a_{ipkv}^h\bar V_{ikv}^h$ 拼接，逐坐标乘 $\sigma(W_g Z_{ip})$ 后再以 $W_o$ 映射。所有关系投影无偏，初始相对偏置为零，仅截断偏置索引，不截断读取范围。若 $N=1$ 或没有供体，输出为零并给各参数连接零梯度。相同通道编号在三个分支始终代表同一传感器。

## C　新模块的连接表

### C.1　参数归属

| 阶段 | 目标 | 门输入次序 | 非自边操作 | 重复 |
|---|---:|---|---|---|
| 一 | 1 | 1, 8 | 8 插值到 1 | 两流独立 |
| 一 | 8 | 1, 8 | 1 以 8 降采样 | 两流独立 |
| 二 | 1 | 1, 8, 32 | 8、32 各插值到 1 | 两流独立 |
| 二 | 8 | 1, 8, 32 | 1 以 8 降采样，32 插值到 8 | 两流独立 |
| 二 | 32 | 1, 8, 32 | 1 以 32、8 以 4 降采样 | 两流独立 |

每个非自边先沿时间对齐，再执行 $256\to256$ 无偏投影，矩阵初始为单位阵。不同阶段的同一方向不共享参数。逐维核 logits 初值为零，门第一层 Xavier、零偏置，末层按正文初始化。每个目标的来源有效位是该目标有效且对齐存在。无效占位向量清零，掩码只作用于最终门输出和输入占位，不拼到 MLP 末维。每一阶段更新后不再添加旁支、LN 或 FFN。权重在各流内部归一，时间流门不读取关系流特征，反之亦然。

```python
def clean_window(batch, tasks):
    old = {}
    for d in (1, 8, 32):
        xd, od, td, rd = make_view_from_native(batch, d)
        stat = native_stats(clean, seen, d)
        tok, m[d], obs[d] = tokenize_with_stats(xd, od, td, batch.channel_valid, rd, stat)
        old[d] = core.encode(tok, m[d], m[d]).chunk(2, dim=-1)
    for layer, targets in ((1, (1, 8)), (2, (1, 8, 32))):
        new = dict(old)
        for d in targets:
            new[d] = tuple(fuse(old, m, centers, layer, targets, d, b) for b in (0, 1))
        old = new
    H = {d: torch.cat(old[d], -1) for d in old}
    z1, E = fine.point_evidence(H[1], obs[1], need_tsad=tasks != "rca", need_rca=tasks != "tsad")
    if tasks != "tsad":
        out["root_logits"], out["root_valid"] = core.root_from_evidence(H[1], E, m[1])
    if tasks != "rca":
        z = {1: z1}
        for d in (8, 32):
            z[d] = coarse[d].point_evidence(H[d], obs[d], need_rca=False)[0]
        # Trim per-sample padded slots first. Align each logit, never the predictions' labels.
        Z, ok = align_to_input(z, obs, centers, batch.time)
        out["anomaly_logits"], out["anomaly_valid"] = equivalent(Z, ok & point_ok[..., None])
    return out
```

上面是数据流伪代码，映射容器、中心、`clean`、`seen`、`point_ok` 和输出在函数开始时按 A 节建立。`tokenize_with_stats` 依 A.4 形成 32 维输入，按 B.1 投影并加位置。参考代码中 `coarse` 的键为字符串。仅定位时第二阶段允许只算目标 1，不能略过第一个阶段的目标 8 或粗分支编码。仅检测时跳过证据压缩和根因读出。若单独执行 `reconstruction_only=True`，直接调用原生被遮挡路径，不执行本段。

### C.2　独立读出与有序证据

每个点头包含以下四个可学习部件。先完成原 TRACE 初始化，再将细头四个部件分别深拷贝到 8、32 两支。核对数值相同且参数地址不同。复制后不得对整网再统一初始化。三个头的两个种子在每个位置复用，不跨头共享参数。

| 部件 | 规格 | 每份参数 |
|---|---|---:|
| `unpatch` | 含偏置，$512\to4096$，末维按连续八个 512 向量解释 | 2,101,248 |
| `point_pool` | 两个种子、三个 LN、八头 PMA、残差 FFN | 3,154,432 |
| `point_compress` | $F_{1024,512}$，种子在前、特征在后展平 | 1,312,256 |
| `point_score` | LN 和 $512\to1$ | 1,537 |
| **总计** | 每分辨率一份 | **6,569,473** |

将局部 $[B,N,p,8,512]$ 展平成 $[B\cdot8p,N,512]$，逐行掩码来自 `obs_pad` 对应的原始八个位。不能用 patch 有效位一次复制八次。令帧内传感器向量为 $V$，种子 $S\in\mathbb R^{2\times512}$ 初始独立正态、标准差 0.02。PMA 使用含偏置的 Q/K/V/O。先 $J=S+\mathrm{MHA}(\mathrm{LN}_q(S),\mathrm{LN}_{kv}(V),\mathrm{LN}_{kv}(V))$，再 $P=J+\mathrm{FFN}(\mathrm{LN}_f(J))$。空集合整条种子残差也要清零。$e=\mathrm{LN}(F_{1024,512}(\operatorname{vec}(P)))$，无效行清零。标量头仅用于检测。

细尺度时，将八个 $e$ 先按时间展平，再拼八个浮点形式的有效位，长度 $8\cdot512+8=4104$。`evidence_compress` 与点头分开，输出无效 patch 清零。重建仅共享细头 `unpatch`，不复用两个粗头。

## D　ACER、损失和梯度

### D.1　三轮定位器

证据 $E[B,P_1,512]$ 在三个轮次和所有查询分片中共用。对其做 `acer_enorm`，无偏 `acer_k` 和 `acer_v` 各投影一次并排为 $[B,8,P_1,64]$。每轮对当前状态 $D[B,N,P_1,512]$ 做 `acer_qnorm`，经无偏 `acer_q` 排为 $[B,8,N,P_1,64]$。查询、门控、键、值、输出五个矩阵均为 $512\times512$。注意力采用正文第 4.2 节方程，严格执行以下次序。

1. $i$ 候选位是 $m_{1,i,p}$。$v$ 候选位是 $\bigvee_j m_{1,j,v}$。不要求接收者在证据时刻也可见。亲和形状 $[B,8,N,P_1,P_1]$ 仅用于描述。对固定 $h,p,v$ 的全体合法 $i$ 做 `log_softmax(dim=2)`，全空行先保护。此处不加相对偏置。
2. 在对数份额上加可训练 $8\times17$ 相对偏置，初始零。用**全局** patch 索引计算目标减证据的位置差。沿最后一维对有效 $v$ 求 softmax。禁止对已经指数化的份额重复指数化。一个有效通道时其对数竞争份额为零，时间偏置仍可分配证据。
3. 拼头、按当前查询归一化结果逐坐标门控、输出投影、残差注入。使用 `gru_norm` 后进 `GRUCell(512,512,bias=True)`。PyTorch 排列为重置、更新、候选，输入和隐藏仿射分开。令两组仿射分块为 $a=(a_r,a_z,a_n)$ 和 $b=(b_r,b_z,b_n)$，各含自身偏置，则

$$
r=\sigma(a_r+b_r),\quad z=\sigma(a_z+b_z),\quad n=\tanh(a_n+r\odot b_n),\quad
M^+=n+z\odot(M-n).
$$

4. 初始记忆全零，与状态同形，FP32。所有 GRU 权重和偏置按 PyTorch 的 $[-1/\sqrt{512},1/\sqrt{512}]$ 均匀初始化。注入状态加新记忆，接前置 LN 及有偏 $512\to2048\to512$ FFN 残差。无效条目每次清零。每轮共享所有接收器参数，共三次；记忆、状态及证据均不可 `detach`。只在最后一轮执行 LN 和标量层，以逆温度 1 在有效 patch 上做 log-mean-exp。空通道 logit 为零、有效位假。没有额外通道自注意力或逐轮标签。
5. 以 `acer_slot.slot_reference` 作为小形状真值。生产 `auto` 对超过 128 通道的推理回退 `tiled`。查询块上限 64，证据键块 32，先让所有通道竞争，后续逐槽 GRU/FFN 才可每 32 通道切片。禁止对各通道片各自归一。

### D.2　可微评分的稳定算法

记 $u_d=\operatorname{softplus}(z_d)$。以 $(1-p)=e^{-s}$ 可得 $\partial p/\partial s=1-p$，$\partial\ell/\partial p=(p-y)/(p(1-p))$，再乘 $\sigma(z_d)/K$ 即正文梯度。若所有有效头的 logits 都为 $z$，各头偏导均为 $(\sigma(z)-y)/K$。正点每头梯度的绝对值至多为 1，因为 $\sigma(z_d)=1-e^{-u_d}\le 1-e^{-Ks}\le K(1-e^{-s})$。梯度有界仍允许不同分支的相对梯度差很大。

对极端负数不能直接先求 $s$ 再取对数。内部使用 FP32 或 FP64。以下为三维末轴的向量化实现，`valid` 已含 `point_ok`。明确把空集合屏蔽在归约之前。所有无效占位和未知标签在算术前清零。

```python
def point_terms(Z, valid, point_train, Y):
    z = Z.float().masked_fill(~valid, 0.)
    k = valid.sum(-1)
    live = k > 0
    n = k.clamp_min(1).float()
    u = F.softplus(z, threshold=36.)
    log_u = torch.where(z < -30., z,
                        F.softplus(z.clamp_min(-30.), threshold=36.).log())
    a = log_u.masked_fill(~valid, -torch.inf)
    log_s = torch.logsumexp(torch.where(live[..., None], a, 0.), -1) - n.log()
    s = (u * valid / n[..., None]).sum(-1)
    small = log_s < -25.
    safe_s = torch.where(small, 1., s)
    log_p = torch.where(small, log_s, (-torch.expm1(-safe_s)).log())
    star = torch.where(k == 1, z.sum(-1), torch.where(small, log_s, s + log_p))
    star = torch.where(live, star, 0.)
    mask = point_train & live
    y = torch.where(mask, Y.float(), 0.)
    terms = torch.where(mask, (1. - y) * s - y * log_p, 0.)
    return terms.sum(), mask.sum(), star, live
```

实际代码在进入函数前断言所有有效 logits 有限，且 `live == point_ok`。分段用到 $\log(\operatorname{softplus}(z))=z+O(e^z)$ 和 $\log(1-e^{-s})=\log s-s/2+O(s^2)$。$s<e^{-25}$ 时以 $\log s$ 近似对数概率及逆映射，绝对误差约小于 $7\times10^{-12}$。这些分段仅用于浮点稳定性，与异常阈值无关。参考代码返回等效 logit 以复用原 `BCEWithLogits` 路径，两种实现二选一，不能各加一次。

### D.3　根因 BCE、重建与六卡归约

对每个微批，根因项与下例严格等价。`root_train` 来自 A.1。既不使用 `pos_weight`，也不对单根和多根重新配权。恢复 BCE 意味着有效通道多的窗口对总和贡献更大，需要分宽度报告。

```python
r = torch.where(root_train, out["root_logits"].float(), 0.)
labels = torch.where(root_train, batch["R"].float(), 0.)
elem = F.binary_cross_entropy_with_logits(r, labels, reduction="none")
root_sum = torch.where(root_train, elem, 0.).sum()
root_count = root_train.sum()
```

遮挡坐标保持 `train.reconstruction_coordinates` 的确定性约定。在 CPU 对每个样本每个真实通道列出按时间递增的非空 patch。训练序号 `ordinal` 从零开始，`pass_id = ordinal // len(train)`，`window_id` 是窗口十六进制 ID 对应整数的十进制字符串。构造 UTF-8 字符串 `srsa-mask-v1|seed|pass_id|window_id|canonical_channel_id`，替换对应字段，SHA-256 前八字节按小端无符号整数播种该通道 CPU `torch.Generator`。一次性生成每个合法 patch 的 FP32 均匀随机数，以小于 0.15 为选中。若全选，用同一生成器均匀恢复一个。若无有效 patch，则跳过。仅有一个时不会产生重建损失。分母是选中且真实观测的标量个数，含异常点。

遮挡视图只使用原生分支。进入第一层注意力前，把选中位置的整个投影 token（含统计信息）替换为共享的 256 维正态初值掩码向量（标准差 0.02）加位置。其查询位保持有效、源可见位关闭。其他原生 patch 的统计值只从各自互不重叠的原始支撑计算，因此不会通过跨边界差分读取被遮挡值。只盖住前八个数值而保留统计特征会泄漏目标。验收时固定归一化后的输入、原观测位及遮挡坐标，只改变所选 patch 的真值，检查重建网络的预测本身保持不变，SSE 可随目标变化。对被选中编码结果经细头 `unpatch` 恢复八个 512 维点，再用有偏 MLP $512\to512\to512\to1$，中间两次 GELU。只计算被选中且可观测标量的 SSE。严禁把同一窗的干净粗特征、干净编码缓存或真值标签传入此图。两个视图共享参数，不共享受污染的输入。

记每次全局更新各卡各微批的三项分子为 $A_{rmt}$，计数 $C_{rmt}$。干净视图贡献根因与点项，遮挡视图贡献重建项，联合调用则各一次。全卡以 int64 对计数求和得 $C_t$。第 $r$ 卡对微批 $m$ 反传

$$
\sum_{t:C_t>0} \frac{6A_{rmt}}{C_t}.
$$

DDP 平均后恰为三项全局均值。不能再除以 4、6、24 或视图数。零计数项提供图连接的零；若所有任务全空，沿用原跳过并记录逻辑。前若干微批用 `no_sync`，最后一批同步。若最后一批只覆盖一个视图，保留原代码对全部可训练参数的零值挂钩，避免前面局部梯度漏归约。多卡日志另行对分子全局求和再除以 $C_t$。日志显示 `rca_bce`、`tsad_bce`、`recon_mse` 及各自计数。健康全负和多根样本均有明确定义。

## E　预训练、选择和运行约束

### E.1　发行版与更新

使用历史记录中已验收的 `replacement-2016k-v2`。启动时通过 `data.Corpus` 和现有深度验证凭证读取，核对实际哈希和分片完整性。训练值按发行版 `sster-prefix64-median-iqr-clip30-v1` 读取，不给训练窗再做外网格的局部归一化。掩码视图和清洁视图使用同一规范。

| 项目 | 固定配置 |
|---|---|
| 训练全集 | 2,016,000 窗，$N=1,4,8,16,32,64,128$ 各 288,000，健康 403,200，故障 1,612,800 |
| 暴露量 | 30,000 次更新，每次 24 个原窗，合计 720,000 次，约为全集的 35.71%；双视图不翻倍计窗 |
| 采样 | `replacement-window-stratified-v1`，沿用 `replacement_order`，不放回；按配方与健康状态、通道数、故障数与模式、指定模板、强度、时长和物理长度分层取整，按四个训练阶段打散 |
| 硬件目标 | 6 张 H100 80 GB，单卡微批 1，平均每卡每更新 4 个原窗，允许现有排序器重排计算顺序，禁止改变全局成员 |
| 初始化 | 从零，首个种子 17，配对复验 29、43。不从旧模型移植或热启动 |
| AdamW | $\beta_1=0.9,\beta_2=0.95,\epsilon=10^{-8}$，全局梯度范数裁剪 1；仅线性层权重和 GRU 两个权重矩阵衰减 0.05，归一化、偏置、核 logits、温度、位置偏置及种子不衰减 |
| 精度 | CUDA BF16 矩阵乘、FP32 参数和状态、掩码归约与损失 FP32、GRU FP32、时间坐标 FP64；小形状参考 FP32 或 FP64 |
| 检查点 | 每 1,000 步可恢复；8k、16k、24k、30k 执行完整选模。正式训练前将实际源码与启动配置提交到对应仓库，远端 SHA 一致后部署并记入回执 |

更新 $j$ 从 1 开始。前 3,000 步学习率 $3\cdot10^{-4}j/3000$，其后为 $3\cdot10^{-5}+1.35\cdot10^{-4}(1+\cos(\pi(j-3000)/27000))$。训练数据两类配方总量 168 万和 33.6 万，按同一采样器抽取时目标为 60 万和 12 万。健康共 14.4 万、故障 57.6 万。七种宽度的 72 万配额不能整除，实际分层取整以采样表为准。不可宣称一次训练看过全部 201.6 万窗或所有窗长均为 2,048。

### E.2　选模与独立校准

沿用冻结的合成验证与测试，各 336,000 窗。`validation_halves` 按通道数、家族、祖先分组，在每个通道数与家族内按原 SHA-256 键排序，前半祖先用于选择，后半用于校准。复用既有函数与其 `PROFILE`，记录两份 ID 清单哈希。禁止按窗口随机拆分同一祖先。选择时只跑原生外网格，模型内始终三支，直接使用发行版的单窗。最大化 $(\mathrm{root\_mAP}+\mathrm{point\_AP})/2$，严格更好才替换，平局取最早，任一项未定义则中止排查。不能拿 TSB-AD 的最好一步替换此选择。

保留 `validation.py` 的全分母规则，避免观测覆盖差时悄悄删掉难例。所有已知真实行参与汇总 AP，所有符合资格且已知的通道进入根因评测，不可读项分数为零并单列缺读数量。故障窗中存在正负两类根因候选时才贡献单窗 AP，再等权求 mAP；纯正、纯负、未知和健康另记。点 AP 先汇总全体已知点再计算。以 FP32 sigmoid 后的分数按同分组累积精确率乘召回增量。训练仅对可见坐标回传，两者不能混用分母。

在校准半集上，从标签完整、确为健康的窗口取逐窗最大异常概率，再按线性插值的 95% 分位数确定健康窗阈值。合成测试只评一次，根因默认阈值 0.5，主报告仍为排序。这个阈值控制的是合成健康窗统计量，和机制诊断的 5% 正常**点**预算、TSB-AD 的连续分数均分开。

### E.3　恢复及部署合同

保存模型、优化器、步数、全局 `cursor`、采样计划与已消费序号、双视图回执、各 RNG、选模历史、最佳快照引用、架构与损失版本、数据凭证、参数清单、代码 SHA、运行参数、库版本、六卡计划与日志。临时文件写完后原子替换。恢复时检查模型结构和训练合同完全相同，旧 TRACE 权重只允许由旧架构严格加载作对照。禁止 `strict=False` 静默忽略两个新头。恢复测试需比较前后至少两个更新的样本顺序、遮挡哈希、学习率、三分母和参数差。

## F　完整文件推理与基准

### F.1　按两张补充图执行

训练图中的 2,048 是示例长度。一次干净调用在同一窗内形成 2,048、256、64 行，三次执行共享主干及一次两阶段融合，输出 2,048 个逐点结果。重建是独立的训练辅助视图。推理图先降采样整条 65,536 行记录。每个外窗均独立执行上述完整内部模型，同一份权重跨外网格反复使用，不跨窗传状态。

| 外倍率 $r$ | 整文件视图长度 | 窗数 | 2,048 视图行对应原始行 | 内部 $d=32$ 的一个完整 patch 支撑原始行 |
|---:|---:|---:|---:|---:|
| 1 | 65,536 | 125 | 2,048 | 256 |
| 2 | 32,768 | 61 | 4,096 | 512 |
| 4 | 16,384 | 29 | 8,192 | 1,024 |
| 8 | 8,192 | 13 | 16,384 | 2,048 |
| 16 | 4,096 | 5 | 32,768 | 4,096 |
| 32 | 2,048 | 1 | 65,536 | 8,192 |

图示三外倍率共 139 窗。正式六外倍率为 234 窗，即 234 次单窗模型调用、702 次分支编码，执行时可组成批。仅原生外倍率为 125 窗。不能用 18 倍作为端到端耗时估计。$r=32,d=32$ 时一个内部行汇总至多 1,024 个原始行，只有八个粗 patch。如此粗的路径可能稀释短事件，测试必须分长度报告。不能先切 2,048 个原始点再做六次缩放，否则最长上下文仍然只有 2,048 行。

### F.2　从观测文件到分数的固定顺序

1. 在 `TSB-AD-M-Eva.csv` 的官方 180 个文件上运行，先校验唯一性、与 `Tuning` 不交叉。只读特征列，按特征任一列为缺失值删除该行，保留原始行号映射。其余非有限值报错。标签仅评估进程按同一索引读取。原精度用于官方周期估计，神经网络输入矩阵先转 FP32。不能按文件名中的训练前缀切掉行或选参考区间。
2. 从同一份特征矩阵的零行开始，分别以 $r=1,2,4,8,16,32$ 做固定无重叠有限均值，累加 FP64，结果 FP32。第 $j$ 块 $[a,b)$ 的坐标是 $(a+b-1)/2$，末块保留。外层无学习参数且不递归。外网格内的模型输入时钟为局部 `arange(L, dtype=float64)`，不能把外部插值的尾块中心当成额外时间特征。
3. 对视图长 $L$，定义 $q=\max(0,L-2048)$。起点为 $0,512,\ldots,512\lfloor q/512\rfloor$，若最后一项不等于 $q$ 再追加 $q$。短视图只用一次真实长度。不可对尾部产生空窗，不能重复末窗或跳过不足 512 的末步。
4. 每窗、每列仅在有限观测上用线性分位数求 $Q_{.25},m,Q_{.75}$。设 $a=Q_{.75}-Q_{.25}$。若 $a\ge10^{-3}$，取 $v=\max(10^{-3},a/1.349)$，否则 $v=1$；整列空时 $m=0,v=1$。中心和尺度转 FP32，缺测填中心，变换为 $\operatorname{clip}((x-m)/v,-30,30)$，保留观测位。内部三分支和 A.4 的八项统计特征均从这份归一化窗口生成，不逐分支重新估计归一化参数。外倍率大于 1 时，统计量只访问当前外网格窗口；不能回读高频原始文件。该算法使用整个观察窗，只适用于离线评估。
5. `eval()`、`inference_mode()`、`tasks="tsad"`。新模型每窗返回 `anomaly_logits`，对应 $z_*$，旧 TRACE 返回其单头原始 logit。不得返回概率或已取 Softplus 的分数。有效 logit 非有限则该文件失败。GPU 可使用 BF16，回传 logits 转 FP32。CPU 参考批长为一。批量优化需用同窗单推校验；不足批量可补复制但不能重复累加。显存不足先减批，禁止静默减分辨率。
6. 每外网格建立 FP64 总和及整数命中数。按起点写回有效 logits，各行除以对应命中数。沿用 SRSA 对零命中视图行填中性 logit 0 的规则。用 `numpy.interp` 依中心坐标插回完整文件行号，端点延拓。对每个外网格取 `numpy.logaddexp(0., z)`，六个结果等权算术平均。原生倍率无命中的原始行最终分数归零并返回原生命中数。官方完整样本应全部命中。内层掩码插值与外层历史代码对零命中的处理有意区分。
7. 每文件按原保留行顺序存 FP64 分数、原生命中数、模型及文件哈希、评分协议、耗时与卡信息。校验长度、有限性和总文件数，再由独立评测程序使用原 CSV 精度的第一传感器 $[L,1]$ 调用 `find_length_rank(first_channel, rank=1)`，将其原样传给 `get_metrics(scores, y, slidingWindow=period)`。锁定 [TSB-AD 指标代码](https://github.com/TheDatumOrg/TSB-AD/tree/303dffbfc11612995b17b06633f8c9d0ea0e38e5/TSB_AD/evaluation)，沿用其阈值遍历实现。按文件等权求九指标均值，最后乘 100。缺文件、异常值、两类不齐或无有效分数均中止，不能删掉后求均值。

九项均越高越好。主项 VUS-PR ↑，其余 VUS-ROC ↑、AUC-PR ↑、AUC-ROC ↑、Standard-F1 ↑、PA-F1 ↑、Event-based-F1 ↑、R-based-F1 ↑、Affiliation-F ↑。禁止逐文件挑倍率、最好平滑、用标签选择分支或调步长。不将补充诊断的误报预算用于这九项。

### F.3　其他接口隔离

合成验证保持 E.2，不对训练样本再套六外网格。根因外部事件评测沿用 `Predictor.root`。对事件 $[a,b)$ 使用指定正常参考段，未给定则取 $\max(0,a-512)$ 到 $a$ 前的历史。每事件内部切 512/128 窗，短窗保留，逐窗调用内部三分支模型的定位路径。对每个通道取有效窗口根因 sigmoid 最大值，跟踪是否有读数。这个参考规则仅适用于原根因协议。不得传给 TSB-AD-M。也不更改 TimeRCD 论文协议。

## G　参数、算量与显存

### G.1　精确参数账本

| 部分 | 计算 | 参数 |
|---|---|---:|
| 原 TRACE 训练模型 | 原代码实例计数，含原生点头与重建 | 32,397,899 |
| 共享投影由 24 扩至 32 维 | 跳连和非线性第一层各增加 $8\cdot256$，偏置与第二层保持不变 | 4,096 |
| 两套额外点头 | $2\times6,569,473$ | 13,138,946 |
| 原始降采样 logits | $8+32$ | 40 |
| 逐维对齐 logits | $2\cdot256(8+8+4+32)$ | 26,624 |
| 逐流跨边线性层 | $2(2+6)\cdot256^2$ | 1,048,576 |
| 门网络 | $4f(2)+6f(3)$，$f(m)=256m\cdot64+64+64m+m$ | 428,314 |
| **训练总计** | 含 3 头、定位器、重建器 | **47,044,495** |
| 联合诊断导出 | 删除掩码向量和重建器 526,081 | 46,518,414 |
| 仅异常检测导出 | 共享编码器 15,848,128、三点头、原始降采样和 ATF | 37,060,101 |

共享投影含 $2(32\cdot256+256)+256^2+256=82{,}688$ 个参数。统计量计算本身无可训练参数。仅合分数的对照为 45,540,981 参数，共门与分流门均为 47,044,495。核的 logit 整体平移不改变权重，表中统计的是实际可训练元素个数。三次调用共享主干只计一份。单条密集 $512\to512$、宽 32 的无偏卷积需 8,388,608 个参数。这里对应的两流分组路径只需 $2(256\cdot32+256^2)=147,456$ 个，代价是对齐时不做流间混合。新参数中约 89.7% 来自两套点头。

### G.2　计算、重算与准入

令单流宽 $D=256$，在所有 $P_d$ 上重复编码。固定八层、头数和槽数时，主要项为线性投影与 FFN 的 $O(BND^2\sum P_d)$，时间注意力及槽读取的 $O(BND\sum P_d^2)$，路由和供体混合的 $O(BN^2D\sum P_d)$。与单窗原生干净编码相比，整除时 token 因子为 $1+1/8+1/32=1.15625$，时间二次项因子为 $1+1/64+1/1024=1.0166015625$。重建仍是原生一次。单次测评六个外网格的代价要按 F.1 的实际窗数累加。

每个 token 投影额外增加 $2\cdot8\cdot256$ 次乘加。每尺度统计量的均值、极值与差分按输入线性扫描，分位数若采用逐块排序，比较开销上界为 $O(BNP_d\cdot8d\log(8d))$。临时成本还包括补齐、索引和排序工作区。性能分析须包含统计提取与数据传输，不能从微小的参数增量推断运行成本。

每阶段 $m$ 源、目标 $d$，双流跨边矩阵乘和门网络的乘加次数为 $2BNP_d[(m-1)D^2+64mD+64m]$，另有插值、深度卷积、归一化和加权开销。每个点头的展开矩阵乘为 $BNP_d\cdot8\cdot512^2$ 次乘加，其后每个尺度行仍有完整 PMA 与修正投影。ACER 只在细尺度执行，主注意力为 $O(3BNP_1^2\cdot512)$。这些不是完整步时模型，不能按参数比或某个二次项比直接推断用时。

- $B=1,N=128,T=8192$ 时，一张 $[1,8,128,1024,1024]$ 亲和量含 $2^{30}$ 个元素，BF16 2 GiB、FP32 4 GiB。三轮不得同时保留稠密亲和量。沿用现有全通道竞争、在线时间归约和重算反向。
- 点头分片以 patch 为单位，`step=min(8,max(1,8192//(B*N*8)))`。每片仍池化全部通道，立即压缩出点摘要与必要证据，重算覆盖 `unpatch` 和整个 PMA。不可同时缓存三支全长逐点隐藏张量。重建每块最多 `8*N` 个被选 patch。SRSA 目标通道块 16、供体块 64（启动配置为 128，保持同一全局归一化）、时间块 64；正式 adaptive-lag-v1 执行时将四个块大小调整为 64、512、256、64，并继续限制点级展开工作集。分块只能分解内存，必须合并全分母。
- 在 $T=8192,N=128$ 时，单份三尺度末端 $H$ 共 $128(1024+128+32)512$ 元素，FP32 为 296 MiB。按阶段输出及目标分片重算对齐和门网络，保留原快照至所有目标完成。跨分支共享参数不能把反向图断开。启用非重入式 checkpoint，禁止在闭包中晚绑定会变化的尺度、目标、掩码和循环变量。
- 负载估计使用实际有效行数、微批补齐和 $P_1,P_8,P_{32}$。按干净三路编码加三头、ATF、一次三轮定位及原生遮挡路径分别估价，按实测拟合调度常数。不得启用 `rank_balance.py` 中 `config=None` 的 2,048 上限历史回放。六卡容量检查含 4,096、8,192 点和 128 通道，先递减微批、调分片与重算，绝不裁短尾窗或跳过某一视图。
- 以原 96 步实测 4.967 秒/步为旧基线。新作业先预热 8 步，实测至少 96 个真实完整更新，另跑每宽度与长尾压力样本。以每步六卡最大完成耗时取均值，记录 P50/P95、峰值已分配及保留显存、设备实际空闲量、数据、通信与优化器耗时。首轮保守估时 $1.10\cdot30000\bar t/3600+h_{\rm extra}$。若沿用历史 $h_{\rm extra}=6.46$ 小时，门槛为 7.15 秒/步，正式判断必须替换为新验证吞吐、落盘和校准测试估时。超出 72 小时或最坏形状无余量则先优化并复测。测评时关闭诊断钩子。

## H　工程改造和验收边界

| 位置 | 必须改动或复用 | 漏改的后果 |
|---|---|---|
| `config.py`、构造器与导出加载器 | 新增派生配置、版本与分支工厂，按架构 ID 严格识别；检测旧权重只走旧工厂 | 原 `is_trace` 通过类型判断，直接改字符串可能错走旧头 |
| `model.py`、新增 `multiresolution.py` | 共享投影扩为 32 维，核对统计顺序和缺失位，保留主干和细头参数路径，新增两套点头、几何、双阶段门、三头评分；新模块在原初始化完成后注册 | 重复注册主干、误共享点头、读到未融合粗特征 |
| `srsa.py`、`acer_slot.py`、`acer_slot_triton.py` | 算子不改，逐尺度调用现有编码器，定位只接细流 | 改变竞争分母或将定位开销翻三倍 |
| `train.py`、`view_training.py`、`view_receipt.py` | 修改 `diagnostic_counts`、`scaled_loss`，将 `loss_denominators` 首项从 `root_windows` 改为 `eligible_known_seen_channels`，同步损失版本、指标名、回执与恢复校验；沿用视图排程和零梯度挂钩 | 新 BCE 除以旧窗口数、遮挡重复计数、不同卡缺失梯度 |
| `profiling.py`、`rank_balance.py`、`resources.py`、`activation_policy.py` | 新增分支和 ATF 计数，按新版深度及长度重测时间和容量 | 长尾放错卡，FLOPs 与耗时被低估 |
| `validation.py`、`evaluation/inference.py`、`evaluation/tsad.py` | 保持合成选择；新增独立六网格路径；同时修改上层默认 `width//2`、传入 `ref`、`first` 和首列精度的逻辑 | 只改底层仍会被上游覆盖或污染协议 |
| 发布、计时、测试与缓存 | 搜索旧架构 ID、`zlpr`、`root_zlpr_sum`、损失常量及固定参数量断言，保留旧模型兼容分支 | 旧结果串用、旧优化器状态混入 |

缓存身份至少包括架构 ID、统计项顺序与支撑定义、权重 SHA-256、配置及评估源码版本、分支模式、内外倍率、聚合顺序、窗口及步长、归一化、精度、文件内容哈希、保留行哈希、指标版本和分割名。哈希不符必须重算。导出检测器仅删除 `mask_embedding`、`reconstructor`、`evidence_compress`、`acer_*`、`gru_*`、`root_score`，并按实际注册名核对集合。联合与检测专用路径在相同精度、相同输入时应逐点一致。

运行 [单元测试](../tests/test_mr_model.py) 和 [生产验收](../launch_trace/mr_node.sh)。
