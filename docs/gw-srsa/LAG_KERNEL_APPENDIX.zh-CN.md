# 工程附录　逐头逐槽的虚拟轨迹与联合滞后读取

## 1　适用范围与源代码迁移

本附录给出一次路由完成后的跨通道关系增量。批内每条样本、主干每层、每次分辨率调用都独立执行。训练的遮罩重建视图单独路由。三种内部时间分辨率沿用本算子，只有细尺度输出逐点检测分数。下述槽索引不对应三种分辨率，也不对应根因定位的 ACER 竞争维。

审计基准为 [MR-TRACE 的固定源代码](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/47e9113f2542b8f3daed7d3c48f0efb257df9d87/shifted_attention)。文件路径在下表中相对于 `shifted_attention/`。旧实现的支持集可跨头槽复用，改成非负稀疏路由后该条件失效。以下变更需要同时完成。

| 位置 | 原先行为 | 新实现要点 |
|---|---|---|
| `srsa.py::_RouteLME` 与 `_route_rows` | 原始点积乘路由维度的逆平方根，前后向都包含此因子 | 路由改用单位向量，前后向同时去掉此缩放。传回归一化前参数的梯度还须经过归一化。匹配查询和匹配键依然使用缩放点积 |
| `srsa.py::_mix_tile`、`_trajectories` | 在当前可见源上重新指数归一，随后抽取 `mass[:,0,:,0,:,0]` | 直接使用三轮求解的非负权重，累加分子和质量，空源质量只加入一次，同时返回每个头、槽、供体时刻的支持位及对数质量 |
| `srsa.py::_read`、`_attention_tile` | 将 `[B,I,P]` 支持位用 `live.repeat(1,1,k)` 复制，并用 `allowed[:,None,:,None,:]` 跨头广播 | 轨迹、对数质量和有效位同步按槽优先展平，先将对数质量加入分数。源块掩码为 `allowed[...,None,:]`，仅在目标时间轴上广播 |
| `model.py::DualStreamBlock.forward` | 仅在模块是 `SoftRoutedChannelAttention` 实例时传 `tile_remat` | 原类内实现或采用其子类。若使用独立新类，同步修改分发、诊断钩子及精度基准，保证重计算开关有效 |
| `lag_vjp.py`、`_lag_triton.py` | 仅对滞后表的索引反向做直方图归约 | 保留旧接口和版本守卫。该核无权决定源是否可见。`acer_slot_triton.py` 是另一项任务的核，不用于此读取 |
| `mechanism.py`、`precision.py` | 独立参考重算旧 Softmax，钩子以层号作为唯一键 | 更换参考数学定义。按视图、尺度、层号记录，防止三次调用同一层时前两次记录被覆盖。精度检查需明确指定新配置或匹配权重 |
| `profiling.py::forward_flops` | 按旧路由、全量 ATF 目标和三个点解码器估计 | 计入新路由、冗余核与质量乘法。去掉两套粗读出，按真实执行的 ATF 目标计数。重建依然单计细尺度编码与重建损失 |

## 2　形状和掩码合同

记本尺度的块数为 $P$，匹配头数为 $H=8$，槽数为 $K=2$，每头宽度为 $d=32$。$I$ 是一块目标通道的数量，$J$ 是一块供体通道的数量，$P_q$、$P_s$ 是查询及展平后键的分块长度。所有索引从零开始。下面的布尔张量一律以真表示允许。

| 对象 | 张量布局 | 含义 |
|---|---|---|
| `z`、`c_prev` | `[B,N,P,256]` | 时间关注后的 `channel_norm` 输出和未加本次增量的关系态 |
| `query_valid`、`source_visible` | `[B,N,P]` | 查询有效性 $A$ 与源可见性 $V$，满足 $V\le A$ |
| `pi`、`null` | `[B,H,K,I,N]`、`[B,H,K,I]` | 路由结果与剩余预算，已屏蔽自身、无交集和非正收益源 |
| `q`、`kv` | `[B,H,I,P,d]`、`[B,H,N,P,2d]` | 匹配查询及供体键值，匹配键和值在槽间共用 |
| `mix`、`live` | `[B,H,I,K,P,2d]`、`[B,H,I,K,P]` | 逐槽虚拟键值和精确支持位 |
| `logg` | `[B,H,I,K,P]` | 逐时刻对数质量，空轨迹的占位值为零，由支持位排除 |
| `logits`、`bias` | `[B,H,I,Pq,Ps]`、`[H,Pq,Ps]` | 当前读取块内分数和共享滞后偏置 |
| `y`、`delta` | `[B,H,I,P,d]`、`[B,N,P,256]` | 门控前读出和整个关系增量 |

原 `_heads` 返回 `[B,H,P,N,d]`。取查询片后须 `q[:,:,:,i].transpose(2,3)`，键和值拼接后须 `kv.transpose(2,3)`。原 `source_visible.transpose(1,2)` 只适合旧路由时间优先接口。下文矩阵乘法使用 `[B,N,P]`。若仍传入时间优先布局，应在边界转回一次。每个目标片计算时要使用全部源的预算，不能在每个源片上重新求解单纯形。

干净视图 $A=V$。受损视图 $A$ 仍包含合法的遮挡目标，$V=A\land\neg\text{selected}$。时间编码前已经用遮罩向量加位置信息替换整个被挡 token。构造整窗路由时，先检查目标和源两端的 $V$，再分别检查路由查询和路由键的范数门槛。若按头槽排除退化投影，旧 `_RouteLME` 仅有 `[B,I,J]` 支持位的接口需要改成 `[B,H,K,I,J]`，分子和计数须共用同一逐块掩码。范数门槛只作用于计算整窗路由的匹配样本，虚拟轨迹使用另一套键值投影，不重复按路由键范数排除供体。读取时，当前目标仅受 $A_{ip}$ 限制，供体时刻仅受 $V_{jv}$ 和路由权重限制。若 $V_{iv}=0$，同一时刻其他供体仍可向该目标提供证据。若整窗中目标没有可见位置，则它无共同可见源，关系增量归零。遮罩目标允许用历史和未来上下文重建，输入标签始终不能进入评分。

## 3　先积累供体质量，再做一次条件化

以下略去批、层、尺度和头的索引。令 $F_{jv}=[K_{jv},U_{jv}]$，匹配键 $K$ 和多跳值 $U$ 分别来自 `k_proj(z)` 与 `v_proj(cat(z,value_norm(c_prev)))`。这里 `value_norm` 是带可学习增益、无偏置的 LayerNorm。匹配查询 $Q$ 来自 `q_proj(z)`。不对这三项应用路由的单位归一化。

$$
\begin{aligned}
m_{ikv}&=\sum_j\pi_{kij}V_{jv},&
T_{ikv}&=\sum_j\pi_{kij}V_{jv}F_{jv},\\
D_{ikv}&=m_{ikv}+\pi_{ki,\emptyset}+\varepsilon_c,&
M_{ikv}&=\mathbf{1}[m_{ikv}>0],\\
\bar F_{ikv}&=\begin{cases}
T_{ikv}/D_{ikv},&M_{ikv}=1,\\
0,&M_{ikv}=0.
\end{cases}
\end{aligned}
$$

固定 $\varepsilon_c=10^{-6}$，采用加法分母。这是轨迹条件化常数，独立于求解器稳定项。这里 $m$ 仅统计真实源，空质量与稳定常数不参与 $M$。约束过量而绑定的行直接取空质量零，未绑定行用 `(1-pi.sum(-1)).clamp_min(0)`，等号采用未绑定分支。不要对空质量截断梯度。假设所有源可见，则合成分母是 $1+\varepsilon_c$，总真实系数是 $(1-\pi_{\emptyset})/(1+\varepsilon_c)$。即使全观测也不能重新缩为和一。仅有一项很小的正质量可见且空质量为零时，该项可能接近单位权重，应监控 $m$ 极小处的输出与梯度。

定义条件化真实源总权重 $g_{ikv}=m_{ikv}/D_{ikv}$。每个有效虚拟向量等于可见供体的加权平均乘 $g_{ikv}$。联合注意力再使用 $\log g_{ikv}$ 作为先验，权重的系数固定为一。当 $m=0$ 时 $g=0$，该位置完全屏蔽。$g$ 与目标位置的 G1 接收门分别作用于 Softmax 前和输出投影前。

**为何要在注意力中加入质量。** 若两槽各一项、匹配内积和偏置均相同，第一槽全质量，第二槽仅有 $\delta$ 的整窗质量且全部可见，其余为空质量。仅用二值支持会让任意正 $\delta$ 分去一半权重。加入对数质量后第二槽只得 $\delta/(1+\delta)$。保持其他合法项及有界输入不变，单项 $m\to0$ 时其 $g\to0$，对分母的影响连续趋零。若所有项质量一起趋零，归一后的概率可与路径有关，但值向量均趋零，所以读出连续趋零。该性质仅针对固定 $\varepsilon_c>0$ 下从路由权重到读取结果的映射。若 $\pi_{\emptyset}=0$ 且 $m$ 虽小却远大于 $\varepsilon_c$，则 $g$ 仍接近一。不能声称所有小质量来源都被抑制。若键值恰因正负相消为零而 $m>0$，该位置仍按 $g$ 参与分母。

### 3.1　矩阵实现

将 `pi` 展为 `[B,H,K*I,N]`。可见掩码转累加精度，显式用 `where` 清零供体无效位置。对时间片 $L$ 个位置，可用两次批矩阵乘法。

1. 右乘 `visible[:,None,:,t]` 得 `[B,H,K*I,L]` 的 $m$。这一乘法与布尔判断都在 FP32 或 FP64 完成。
2. 右乘 `masked_kv[:,:,:,t].flatten(-2)` 得 `[B,H,K*I,L*2d]` 的 $T$。将最后一维还原后，二者都在第 2 轴拆为 `(K,I)`，再交换第 2、3 轴。若另外分源片，对 $m,T$ 各自求和，跨完全部源后才加入一次空质量与稳定项。归一后按时间轴拼接。
3. `mix.flatten(3,4)`、`logg.flatten(3,4)` 和 `live.flatten(3,4)` 的扁平下标均为 $\ell=kP+v$。可对三者做同一份连续化。用 `safe_m = where(m>0,m,1)`，再用 `logg = where(m>0,log(safe_m)-log(D),0)`。禁用先对零求对数、事后再用掩码覆盖的写法，避免反传未定义。直接计算两个对数之差可以保留极小正质量。禁用主模型的 `merge_slots`。原始 `Kmerge` 直接对槽均值会混入空槽，属于不同的消融定义。

路由和条件化中的非负质量、分子累加、门槛比较、归一化和日志统计都用 FP32 或更高精度。在验证阶段关闭自动混合精度以及 TF32 舍入。`autocast(enabled=False)` 不会自动把已保存的 BF16 张量转换到 FP32。应显式提升传入矩阵的类型。旧 `StateLinear` 可以在 BF16 投影之后返回 FP32 残差态。保留 BF16 的投影时，先固定同一份已投影数据检查归约精度，再单独测投影引起的支持变化。上述写法无需生成 `[B,H,K,I,N,P]` 权重。

## 4　联合注意力与在线归一

$$
\begin{aligned}
\ell&=kP+v,\qquad r_{pv}=\operatorname{clip}(p-v,-8,8)+8,\\
L_{ip\ell}&=\langle Q_{ip},\bar K_{ikv}\rangle/\sqrt{d}+b_{r_{pv}}+\log g_{ikv}\quad(M_{ikv}=1),\\
a_{ip\ell}&=\operatorname{SafeSoftmax}_{\ell}(L_{ip\ell}, A_{ip}\land M_{ikv}),\\
y_{ip}&=\sum_\ell a_{ip\ell}\bar U_{ikv}.
\end{aligned}
$$

`lag_bias` 形状为 `[H,17]`，每层独立，初始全零。偏置索引饱和不限制真实可读跨度。$p-v>0$ 对应读取过去，$p-v<0$ 对应读取未来。时间格点是本次内部尺度的块序号。每条合法查询一次性归一全部 $KP$ 项。可在查询无效时提前屏蔽，或对其输出最终清零，两者要求内核内部相应行始终有限。有效位全空必须得到零输出及零分数梯度。

每一源块传入 `[B,H,I,Ps]` 形状的 `allowed` 与 `logg_tile`。在 FP32 下将 `logg_tile[...,None,:]` 加到匹配分数与相对偏置之和，随后按支持位填负无穷，再求块最大值。将 `allowed[...,None,:]` 广播到查询时间轴。偏置 `bias[None,:,None,:,:]` 对批和通道广播。每个查询块初始化行最大值 $a=-\infty$、分母 $l=0$、分子 $u=0$。用无效位填 $-\infty$ 后按以下规则累积。

$$
\begin{aligned}
a'&=\max(a,\max_\ell L_{ip\ell}),\\
o&=\begin{cases}a',&a'\text{ 有限},\\0,&\text{其余情况},\end{cases}\\
s&=\exp(a-o),\qquad E_\ell=\exp(L_{ip\ell}-o),\\
l'&=sl+\sum_\ell E_\ell,\qquad
u'=su+\sum_\ell E_\ell \bar U_{ikv}.
\end{aligned}
$$

块最大值取 `detach()`，平移不改变精确 Softmax。仅允许合法输入有限。合法打分出现非有限数应报错。始终保存 $a'$，当首块全空时保留 $-\infty$ 供下一块合并。终值取 `u / where(l>0,l,1)`。原 `_origin_and_exp`、`_merge` 可继续使用。避免 `softmax([-inf,...,-inf])` 之后再乘零。查询的绝对位置须用块起点加局部序号，键时刻须用扁平绝对序号模 $P$。不同槽的同一时刻共享同一偏置。

按 `y.permute(0,2,3,1,4).flatten(-2)` 合并头，在通道维拼回全部目标。使用 `gate_proj(z).sigmoid()` 的逐坐标门控，再执行无偏 `out_proj`，最终按 `query_valid` 屏蔽。某头空读时进入拼接的该头切片严格为零，输出投影仍能混合其他非空头。所有头空读时本层 $\Delta R$ 严格为零。关系流的历史残差可继续有效，不能把关系态也清零。

## 5　反向、内核和显存约束

### 5.1　联合读取的反向

令 $h^{\rm up}_{ip}$ 为门控与输出投影传回的上游梯度。在固定支持集上，无效项的梯度置零，合法项满足

$$
\begin{aligned}
dL_{ip\ell}&=a_{ip\ell}\,\langle h^{\rm up}_{ip},\bar U_{ikv}-y_{ip}\rangle,\\
d\bar U_{ikv}&=\sum_p a_{ip\ell}h^{\rm up}_{ip},\\
dQ_{ip}&=\sum_\ell dL_{ip\ell}\bar K_{ikv}/\sqrt d,\qquad
d\bar K_{ikv}=\sum_p dL_{ip\ell}Q_{ip}/\sqrt d,\\
c_{ikv}&=\frac{\partial\mathcal L}{\partial\log g_{ikv}}=\sum_p dL_{ip,kP+v},\\
db_{hr}&=\sum_{b,i,p,k,v}\mathbf 1[r_{pv}=r]\,dL_{bhip,kP+v}.
\end{aligned}
$$

这里 $dL$ 指损失对分数的导数。手写联合核要额外返回 `dlogg`，形状与传入的对数质量相同。偏置梯度聚合批与通道，对数质量梯度仅沿查询时间轴归约。分块时累加各查询块的 `dlogg`，再恢复槽与供体时间轴，禁止在头、槽、接收通道或供体时刻间混合。保存行最大值、分母和输出即可分块重放概率，空行分母替换为一并使用零概率。自动微分版沿 `read_lag(table,offset)` 的广播路径先归约批与目标通道，传入 `ReadLag.backward` 的张量须为 `[H,Pq,Ps]`。手写联合内核若自行聚合 $db$，就不再额外调用一次该索引反向。

旧 `adaptive-lag-v1` 仅尝试加速偏置梯度。`lag_vjp.read_lag` 对 CUDA、SM90、`torch==2.10.0`、CUDA 12.8、`triton==3.6.0`、FP32 的 17 列偏置表、二维同设备 `int64` 偏移且 $1\le P_q\le256$ 和 $1\le P_s\le512$ 等条件做守卫。高阶导数、确定性计算、设备不符、禁用梯度、参数无需梯度或版本不符时按原守卫走原生索引或可微索引反向。可选 Triton `histogram` 每个查询行、每头先按 17 个桶求和，再在查询行上求和。必须向它传递已经包含联合掩码效果的梯度。

### 5.2　条件化的反向

对已支持的位置记 $g^F_{ikv}$ 为虚拟键值的上游梯度。定义

$$
dT_{ikv}=\frac{g^F_{ikv}}{D_{ikv}},\qquad
dD_{ikv}=-\frac{\langle g^F_{ikv},\bar F_{ikv}\rangle+c_{ikv}}{D_{ikv}},\qquad
dm_{ikv}=dD_{ikv}+\frac{c_{ikv}}{m_{ikv}}.
$$

空位置三者均为零。实现时先按 $m>0$ 得到 `safe_m`，用 `c/safe_m` 而非先显式形成 $1/m$，再将无效项清零。支持边界 $m=0$ 的反向统一取静默分支的零导数，该选择可以不同于从正质量趋零的一侧导数。不跨越支持切换点做中心差分。先将 $\pi$ 与 $\pi_{\emptyset}$ 作为独立输入处理。

$$
\begin{aligned}
dF_{jv}&=V_{jv}\sum_{i,k}\pi_{kij}\,dT_{ikv},\\
d\pi_{kij}^{\rm direct}&=\sum_v V_{jv}\left(\langle dT_{ikv},F_{jv}\rangle+dm_{ikv}\right),\\
d\pi_{ki,\emptyset}&=\sum_v dD_{ikv}.
\end{aligned}
$$

随后由求解器反传。未绑定且空质量未截断时，每条自由边的梯度应从直接项减去该行 $d\pi_{ki,\emptyset}$。预算绑定行的空质量恒零，直接项再通过带权投影的切向导数。若由自动微分连接空质量，手写局部反向仅返回直接项和空质量的独立梯度，避免双重扣减。支持位比较不传梯度，不能用 `detach` 截断连续的分子、分母或路由权重。全观测的未绑定行若选中同一自由边，分母的真实源和空源两项导数应当精确抵消，但 $c_{ikv}/m_{ikv}$ 这项仍应保留，可作为定向单测。

对 $N=1$ 沿用旧类的图连接策略。让输入和每个可训练参数的空切片求和，附到返回的全零增量，包含新增门槛与强度参数。单卡上若全部目标无源，也必须有相同图连接或通过零值计算路径自然连接。禁止只返回与参数无关的 `zeros_like`，否则多卡下可能缺少归约。不要根据每秩是否存在活跃边改变通信次序。

### 5.3　显存与算量

下列为单次、单层、单分辨率、所有目标通道的前向计数。含两个宽度为 $d$ 的键值时，轨迹分子为 $2BHKN^2Pd$ 次乘加，质量乘法为 $BHKN^2P$。联合匹配和读值合计 $2BHNKP^2d$ 次乘加。未计入投影、路由求解、逐元素归一化、主干、激活重计算和反向。去掉两个粗检测头不会去掉这些开销。

一次只保留 $I$ 个目标的完整虚拟轨迹，查询、键按 $P_q,P_s$ 切片。轨迹浮点数为 $2BHIKPd$ 个，有效位及额外的对数质量各为 $BHIKP$ 个，当前分数块为 $BHIP_qP_s$ 个浮点数。以 $B=1,N=128,P=1024$ 为形状示例，完整联合打分单张 FP32 张量需要 8 GiB。原 `train.execution_config` 的宽块参数 `I=64`、`Pq=256`、`Ps=512` 下，分数块单张需要 256 MiB，该目标片的完整轨迹再占 256 MiB。缩为 `I=16`、`Pq=64`、`Ps=128` 时分别为 4 MiB 与 64 MiB。这些仅是单张张量的算术估计，不能作为整网峰值或实测速率。后者可用于最初的长窗调试。

`_tile_call` 和外层 `_run` 重计算边界应保持独立。仅分块而不重计算时，自动微分可能保存全部指数、块合并中间量及轨迹，训练峰值仍随总块数增加。建议先把一个目标片的合成与读取封成纯函数，必要时对该片检查点重放，再按读取块重计算或保存行归一化统计并使用上文反向。避免在循环闭包中晚绑定切片。重放时不得重新随机抽取遮挡或按空闲显存改变分块。旧 `activation_policy.py` 中的预算分档来自原算子，须重新实测后才能用于新架构。

## 6　可运行的局部等价性检查

以下代码仅依赖 PyTorch。密集路径在供体维显式展开权重，将稳定化的指数乘条件化质量后统一归一。分块路径按矩阵乘法合成轨迹，加对数质量后逐块合并。两者使用相同投影后输入，将路由权重与空质量视为独立变量，以检查局部反向边界。

```python
import torch
torch.set_num_threads(1)


def reference(q, kv, pi, null, visible, valid, bias, tiled=True):
    # q [B,H,N,P,d], kv [B,H,N,P,2d], pi [B,H,K,N,N]
    b, h, n, p, d = q.shape
    k, r = pi.size(2), bias.size(1) // 2
    assert q.dtype == kv.dtype == pi.dtype == null.dtype == bias.dtype
    assert visible.dtype == valid.dtype == torch.bool
    assert visible.shape == valid.shape == (b,n,p)
    assert kv.shape == (b,h,n,p,2*d) and bias.shape == (h,2*r+1)
    assert pi.shape == (b,h,k,n,n) and null.shape == (b,h,k,n)
    kv = torch.where(visible[:,None,:,:,None], kv, 0.)
    if tiled:
        # Flatten k,i into rows and v,feature into columns.
        a = pi.flatten(2, 3)
        m = a @ visible[:,None].to(a.dtype)
        t = (a @ kv.flatten(-2)).unflatten(-1, (p,2*d))
        m = m.unflatten(2, (k,n)).transpose(2,3)
        t = t.unflatten(2, (k,n)).transpose(2,3)
    else:
        edge = pi[...,None] * visible[:,None,None,None].to(q.dtype)
        m = edge.sum(-2).transpose(2,3)
        t = torch.einsum('bhkijv,bhjvf->bhikvf', edge, kv)
    good = m > 0
    mass_den = m + null.transpose(2,3)[...,None] + 1.e-6
    mix = torch.where(good[...,None], t / mass_den[...,None], 0.)
    key, val = mix.flatten(3,4).chunk(2,dim=-1)
    mask = good.flatten(3,4)
    device = q.device
    u = torch.arange(p,device=device)
    v = u.repeat(k)
    if not tiled:
        lag = (u[:,None] - v[None,:]).clamp(-r,r) + r
        logits = (q @ key.transpose(-1,-2)) * d**-.5 + bias[:,lag][None,:,None]
        ok = valid[:,None,:,:,None] & mask[:,:,:,None,:]
        safe = logits.masked_fill(~ok, -torch.inf)
        safe = torch.where(ok.any(-1,keepdim=True), safe, 0.)
        e = (safe-safe.detach().amax(-1,keepdim=True)).exp().masked_fill(~ok,0.)
        w = e * (m/mass_den).flatten(3,4)[:,:,:,None,:]
        total = w.sum(-1,keepdim=True)
        return (w / torch.where(total>0,total,1.)) @ val, good
    logg = torch.where(good, m, 1.).log() - mass_den.log()
    logg = torch.where(good, logg, 0.).flatten(3,4)
    out = []
    for x in u.split(3):
        query = q.index_select(3,x)
        total = torch.zeros_like(query[..., :1])
        top = torch.full_like(total, -torch.inf)
        num = torch.zeros_like(query)
        for lo in range(0,k*p,4):
            sl = slice(lo,lo+4)
            lag = (x[:,None] - v[None,sl]).clamp(-r,r) + r
            z = query @ key[...,sl,:].transpose(-1,-2) * d**-.5
            z = z + bias[:,lag][None,:,None] + logg[:,:,:,None,sl]
            z = z.masked_fill(~mask[:,:,:,None,sl], -torch.inf)
            new = torch.maximum(top, z.detach().amax(-1,keepdim=True))
            origin = torch.where(torch.isfinite(new), new, 0.)
            scale = (top - origin).exp()
            e = (z-origin).exp()
            total = total * scale + e.sum(-1,keepdim=True)
            num = num * scale + e @ val[...,sl,:]
            top = new
        output = num / torch.where(total>0,total,1.)
        out.append(torch.where(valid[:,None,:,x,None],output,0.))
    return torch.cat(out,3), good


def run():
    torch.manual_seed(17)
    b,h,k,n,p,d = 2,3,2,5,11,4
    dt = torch.float64
    q = torch.randn(b,h,n,p,d,dtype=dt,requires_grad=True)
    kv = torch.randn(b,h,n,p,2*d,dtype=dt,requires_grad=True)
    bias = torch.randn(h,17,dtype=dt,requires_grad=True)
    valid = torch.rand(b,n,p)>.1
    visible = valid & (torch.rand(b,n,p)>.35)
    visible[0,:,0] = True
    valid[0,:,0] = True
    valid[0,0,4], visible[0,0,4] = True, False
    visible[1] = False
    pi = torch.rand(b,h,k,n,n,dtype=dt) / (2*n)
    pi.diagonal(dim1=-2,dim2=-1).zero_()
    pi[0,0,0] = 0.
    pi[0,2] = 0.
    pi[1] = 0.
    null = (1.-pi.sum(-1)).requires_grad_()
    pi = pi.requires_grad_()
    args = q,kv,pi,null,visible,valid,bias
    a,m = reference(*args, tiled=True)
    o,g = reference(*args, tiled=False)
    assert torch.equal(m,g)
    assert not m[0,0,:,0].any() and m[0,0,:,1].any()
    assert a[0,2].count_nonzero() == a[1].count_nonzero() == 0
    assert a[0,0,0,4].abs().sum() > 0
    torch.testing.assert_close(a, o, atol=1e-11,rtol=1e-10)
    grad = torch.randn_like(a)
    inputs = (q,kv,pi,null,bias)
    ga = torch.autograd.grad(a,inputs,grad)
    go = torch.autograd.grad(o,inputs,grad)
    for x,y in zip(ga,go):
        torch.testing.assert_close(x,y,atol=1e-10,rtol=1e-9)
    assert ga[0][1].count_nonzero() == ga[1][1].count_nonzero() == 0
    assert ga[1][0,:,0,4].count_nonzero() == 0
    q0 = torch.zeros(1,1,2,1,1,dtype=dt)
    kv0 = torch.zeros(1,1,2,1,2,dtype=dt)
    kv0[0,0,1,0,1] = 1.
    ok = torch.ones(1,2,1,dtype=torch.bool)
    for eps in (1., 1.e-3, 1.e-9, 0.):
        prob = torch.zeros(1,1,2,2,2,dtype=dt)
        prob[0,0,:,0,1] = torch.tensor([1.,eps],dtype=dt)
        prob.requires_grad_()
        both = q0,kv0,prob,1.-prob.sum(-1),ok,ok,bias[:1]
        res = reference(*both)[0][0,0,0,0,0]
        want = (1.+eps**2)/((1.+eps)*(1.+1.e-6))
        assert abs(float(res.detach())-want) < 1.e-12
        dp = torch.autograd.grad(res,prob)[0][0,0,1,0,1]
        want_dp = ((2*eps+eps**2-1)/((1+eps)**2*(1+1.e-6))) if eps else 0.
        assert abs(float(dp)-want_dp) < 1.e-12
    print(float((a-o).detach().abs().max()),
          max(float((x-y).abs().max()) for x,y in zip(ga,go)))


if __name__ == "__main__":
    run()
```

本次用项目解释器和 `torch==2.15.0+cpu`、单线程、FP64 运行上述固定样本。未门控输出最大绝对差为 $5.55\times10^{-17}$，五项输入梯度的最大绝对差为 $2.22\times10^{-15}$。另测第二槽质量为 1、千分之一、十亿分之一、零时的解析输出和梯度，均通过。该检查仅覆盖局部计算与独立输入的向量雅可比积。它不包含路由求解、投影与门控参数、完整训练图或 CUDA 核。

### 6.1　后续验收

| 检查 | 应观察到的结果 |
|---|---|
| 头 0 槽 0 全空、槽 1 有效，头 1 两槽有效，头 2 全空 | 输出与逐头逐槽枚举一致，头 2 的对应读出与本头偏置梯度为零。修改空槽预填数据不影响结果 |
| 单个供体只在一个非目标位置可见 | 有共同可见证据时，遮罩目标可读取该供体。无共同块时，即使供体有值也不能形成路由 |
| 相同零值轨迹，分别给零质量和非零质量 | 前者不进分母，后者正常竞争。两槽等分数时，弱槽权重按质量比趋近零。原点梯度按静默约定单列检查 |
| 全观测、部分缺测、全部源消失、分母只剩稳定项、预算绑定和未绑定 | 分母有限，空位返回零。空质量导数的抵消与约束投影一致 |
| $P=1$、跨槽分片、尾块、远距离及正负时滞 | 与全长参考的输出和 17 桶梯度一致。远距离只共享边界桶，不截去真实供体 |
| 单通道、通道整体置换、行及通道补齐、不同分块方案 | 单通道增量和梯度全零且参数图连通。其他用例对应位置在规定浮点容差内一致。单独记录发生支持改变的临界样本 |
| 合成与读取的分块重计算、非重计算、原生及可选 Triton 索引 | 在相同输入和精度下比较输出及所有一阶导数，另检查空行无非有限值。改变块大小导致的求和顺序差异允许数值容差 |
| `mechanism.dense_relation`、`route_weights` 与新正式前向 | 独立参考应使用新路由。熵或总变差若按概率分布报告，必须额外包含空源质量。局部剩余质量含稳定项。各头分母分别统计存在非空读出的合法查询数，零分母记缺失 |

原 `tests/test_srsa_operator.py` 中的再归一化下溢测试适用于旧 Softmax。新算子中零权重供体恰好是唯一可见源时应静默，不能强制恢复它。保留旧架构的回归用例，给新架构单设参考、路由与读出断言。精度门槛应按 FP64 固定支持、FP32、BF16 投影和实际内核分别设定，不能要求所有输入逐位相同。
