# 可拒绝且考虑源间冗余的多分辨率 TRACE

## 1　任务与设计动机

给定带缺测的 $N$ 通道观测窗 $X\in\mathbb R^{T\times N}$、观测位、通道位、真实行位和时钟，模型输出每个可读时刻的异常 logit $z_t$ 及每个可读通道的根因 logit $r_i$。异常概率为 $\sigma(z_t)$，根因以 $\sigma(r_i)$ 独立排序，允许同时出现多个根因。模型使用双向上下文，适用于离线检测和给定事件的定位。学习到的有向权重描述模型如何借用信息，不赋予干预因果解释。

原始 Soft-Routed Spatiotemporal Attention（SRSA）将跨通道选择和时滞匹配分开。对非空候选，源 Softmax 必须分完整个单位质量。若一条候选的得分为 $s$，其他来源的指数和为 $c>0$，把该候选复制成 $m$ 份后，它们共占 $m e^s/(c+m e^s)$。接收端的逐特征门可以衰减最终增量，却不能直接修正这个组内外比例。由此出现两个不同的问题。没有有用供体时，应允许空读。当相近供体大量出现时，还要比较供体彼此之间的关系。

我们将新算子称为 Gain-Weighted Anti-Redundancy SRSA（GW-SRSA）。我们在每个分辨率、层、头和槽内建立一个有剩余预算的凸分配问题。以接收者对来源的偏好作为收益，以来源间的平方余弦作为同时使用的代价。用三步净收益加权主化最小化（MM）构造可反传的近似解，再以可见质量调节槽和时间的联合读取。核心假设 **C1** 是在保留有用来源的前提下，这种分配能减轻重复来源导致的质量偏移，并允许无收益通道拒绝借用。该假设同时接受权重、关系增量和任务指标检验。

[旧模型的冻结诊断](https://github.com/ayumurephael/EXP_MR-TRACE_20261215/blob/7bc94dd6d07b64b7670ae43deb1e2157107a3404/docs/architecture.md)发现独立异常分数高度集中于细头。这里将独立解码器与上下文来源分开处理。保留三种分辨率和两级 ATF 特征融合，最终只在细网格解码。该改动单独设置对照，不将其效果计入 C1。

## 2　从观测到双流表示

### 2.1　共享投影与三个时间网格

令 $d\in\{1,8,32\}$。在当前窗口的归一化观测上，原生分支保持原值。其余分支以步长 $d$ 将连续 $d$ 行按可学习位置权重池化，权重只在该通道块内实际观测上做 Softmax。每尺度拥有自己的位置核，跨通道共享。保留不足一整块的尾段。每 8 个尺度点构成一个 patch，故 $P_d=\lceil T/(8d)\rceil$。输入向量依次拼接 8 个值、8 个观测位、8 个真实行位和 8 个统计量。统计量在降采样前的相应 $8d$ 行计算，含均值、总体标准差、最小值、最大值、一阶和二阶绝对差分均值、中位数及四分位距。差分不得跨越缺测。

所有尺度共用带非线性修正的投影

$$
F_{a,b}(u)=W_ru+b_r+W_2\operatorname{GELU}(W_1u+b_1)+b_2 .
$$

$F_{32,256}$ 与时钟位置编码产生初始时间流 $U^0$，关系流 $R^0=0$。记 $Q_{ip}$ 为目标块至少有一个有效观测，$V_{ip}$ 为该块可作为供体。干净视图 $V=Q$，遮挡视图的被遮块仍是可写目标，不能作为供体。下文省略批、分辨率和层下标，置零算子 $\mathcal M_Q$ 将无效目标清零。

### 2.2　每层的信息路径

八层之间参数独立，同一层在各尺度共享。每个通道先进行双向时间注意力。路由读取当前时间证据和更新前的关系流。两条流各 256 维，各自具有前馈残差。

$$
\begin{aligned}
A&=\mathcal M_Q[U+\operatorname{TimeAttn}(\operatorname{LN}_t U;Q,V)],\qquad Z=\operatorname{LN}_c A,\\
B&=\mathcal M_Q[R+\Delta R(Z,R,Q,V)],\\
U^+&=\mathcal M_Q[A+\operatorname{FFN}_t(\operatorname{LN}_{tf} A)],\\
R^+&=\mathcal M_Q[B+\operatorname{FFN}_{r,0}(\operatorname{LN}_{rf,0} B)] .
\end{aligned}
$$

下标 0 表示无偏置。层末关系流不回写时间流。第八层后对两流分别归一、拼接并清零，得 $H^d\in\mathbb R^{N\times P_d\times512}$。以下第 3 至 5 节定义每层中的 $\Delta R$。

## 3　目标与来源的亲和及来源之间的相似性

### 3.1　同期可见块上的有界亲和

每层两套独立无偏投影将 $Z$ **各自**映射到 512 维，拆为 8 头、每头 2 槽、每槽 32 维的路由查询 $q^r$ 与键 $k^r$。以下固定一个头槽。仅对可见且向量范数至少为 $10^{-6}$ 的端点按真实范数单位化，其余置零。记查询端和键端有效位为 $A^q,A^k$。这种路由归一化借鉴 [QKNorm](https://aclanthology.org/2020.findings-emnlp.379/)，后面的时滞匹配仍采用缩放点积。

$$
\begin{aligned}
J_{ij}&=\{p:A^q_{ip}A^k_{jp}=1\},\qquad \mathcal N_i=\{j:j\ne i,\ |J_{ij}|>0\},\\
c_{ijp}&=\langle\widehat q^r_{ip},\widehat k^r_{jp}\rangle,\qquad a=0.05+\operatorname{softplus}(\theta),\\
S_{ij}&=\frac{1}{a}\left(\operatorname{LSE}_{p\in J_{ij}}(a c_{ijp})-\log|J_{ij}|\right),\quad j\in\mathcal N_i .
\end{aligned}
$$

对于非法边只传递无效标志，不使用数值占位决定合法性。每层 16 个逆温度按头槽顺序从 0.1 至 5 等距初始化。此处不再除以 $\sqrt{32}$。由指数平均的上下界，$\min c\le S\le\max c$。当逆温度趋零，聚合趋向算术平均，逆温度增大则强调局部高亲和。该区间约束统一数值尺度，但不同共见数和逆温度下的无关源分布仍会不同。同期共见是进入路由的必要条件，纯异步且全窗没有共同可见块的来源无法由后续时滞注意力补回。

### 3.2　从来源表征到非负半正定代价

用相同的路由键保留原时间位置，不把缺测后的序列压紧。设 $n_j=\sum_p A^k_{jp}$，定义

$$
f_j=\frac{\operatorname{vec}(\widehat k^r_{j1},\ldots,\widehat k^r_{jP})}{\sqrt{\max(1,n_j)}},
\qquad C_{j\ell}=f_j^\top f_\ell,\qquad G_{j\ell}=C_{j\ell}^2 .
$$

每个有效源有 $\|f_j\|_2=1$，空源为零。由于 $G_{j\ell}=\langle f_j\otimes f_j,f_\ell\otimes f_\ell\rangle$，$G$ 半正定且逐元非负，有效对角为 1。即使若干列完全相同，构造依然成立。平方作用于**整窗内积之后**，因此完备反相与同相均被视为高相似，局部符号交替则可能相互抵消。若两源只有 $o$ 个共同键位置，$G_{j\ell}\le o^2/(n_jn_\ell)$。这种代价依赖可见性，度量表示重叠，不能判定信息在具体任务中一定可以互换。

## 4　带空质量的分配与三步近似求解

### 4.1　预算、拒绝和冗余

对接收者 $i$，记有符号收益 $s_j=S_{ij}-b$，$b=\tanh\eta$，$\gamma=10^{-4}+\operatorname{softplus}(\xi)$。每层每头槽各有一对独立标量，初值 $b=-0.2,\gamma=1$。可行域为合法来源上的截断单纯形，空源没有键值，保留未分配质量。

$$
\begin{aligned}
\mathcal D_i&=\{\pi\ge0:\ \mathbf1^\top\pi\le1,\ \pi_j=0\ \text{if } j\notin\mathcal N_i\},\\
\mathcal J(\pi)&=\tfrac{\gamma}{2}\pi^\top G\pi-s^\top\pi,\qquad
\pi^\star\in\arg\min_{\pi\in\mathcal D_i}\mathcal J(\pi),\qquad
\nu=1-\mathbf1^\top\pi .
\end{aligned}
$$

若 $s_j\le0$ 且 $\pi_j>0$，直接删除该分量仍可行，目标减少量为

$$
\gamma\pi_j\sum_{\ell\ne j}G_{j\ell}\pi_\ell+
\tfrac{\gamma}{2}\pi_j^2G_{jj}-s_j\pi_j>0 .
$$

故所有最优解均可限制在 $\mathcal A_i=\{j\in\mathcal N_i:s_j>0\}$，取 $u_j=[s_j]_+$ 并清零非法坐标。空集时 $\pi=0,\nu=1$。只有一个正收益源时精确最优质量为 $\min(1,u_j/\gamma)$。多源时若若干键完全共线、收益相同，其线性收益与二次代价只依赖组总质量。因此精确目标不按该组的复制次数奖励它，但组内具体分配可能不唯一。三步近似和网络其他部分都可能破坏这种对称性。

与 [sparsemax](https://proceedings.mlr.press/v48/martins16.html) 的单纯形稀疏选择、[SparseMAP](https://proceedings.mlr.press/v80/niculae18a.html) 的二次正则化结构推断相关，本层把不必用满的预算和由当前窗口生成的来源间代价直接用于轨迹合成。阈值初始化偏低有利于保留梯度，不能保证无关来源在初始化时被拒绝。

### 4.2　净收益加权的对角上界

以下只在正收益坐标运算。令 $\varepsilon_m=10^{-6}$，$D=\operatorname{diag}((Gu+\varepsilon_m\mathbf1)\oslash u)$。对任意 $v$，

$$
v^\top(D-G)v=
\frac12\sum_{j,\ell}G_{j\ell}u_ju_\ell
\left(\frac{v_j}{u_j}-\frac{v_\ell}{u_\ell}\right)^2+
\varepsilon_m\sum_j\frac{v_j^2}{u_j}.
$$

该式通过展开平方、利用对称性得到。这里使用与[对角辅助函数](https://proceedings.neurips.cc/paper_files/paper/2000/file/f9d1152547c0bde01830b7e8bd60024c-Paper.pdf)相关的构造，权重取固定净收益。非正源不贡献分母，单个微弱源的影响随其收益减小，许多弱源仍可能累积。稳定项仅改变上界。用 $\gamma D$ 替代局部二次展开的 Hessian 得到相切上界

$$
\mathcal Q(y\mid\pi)=\mathcal J(\pi)+(\gamma G\pi-u)^\top(y-\pi)+
\tfrac{\gamma}{2}(y-\pi)^\top D(y-\pi).
$$

每轮精确最小化该上界，有 $\mathcal J(\pi^+)\le\mathcal Q(\pi^+\mid\pi)\le\mathcal J(\pi)$。因 $D$ 正定，非固定步严格下降。这个结论适用于固定输入的内层目标，不保证训练损失单调，也不保证三步达到最优。

### 4.3　无需除以小收益的更新

预计算 $\beta=u\oslash(Gu+\varepsilon_m\mathbf1)$。以 $x^0=\pi^0=0$ 开始，保持 $\pi^t=\beta\odot x^t/\gamma$。将上界最小化的一阶条件整理为

$$
\begin{aligned}
r^t&=x^t+u-\gamma G\pi^t,\\
x^{t+1}&=[r^t-\mu^t\mathbf1]_+,\qquad
\pi^{t+1}=\beta\odot x^{t+1}/\gamma,\qquad t=0,1,2 .
\end{aligned}
$$

若 $\sum_j\beta_j[r^t_j]_+\le\gamma$，则 $\mu^t=0$。否则求唯一正根 $\sum_j\beta_j[r^t_j-\mu^t]_+=\gamma$。按断点降序排序，取满足 $r_{(k)}B_k>C_k-\gamma$ 的最后一个下标 $k$，其中 $B_k=\sum_{a\le k}\beta_{(a)}$、$C_k=\sum_{a\le k}\beta_{(a)}r_{(a)}$。此时 $\mu^t=(C_k-\gamma)/B_k$。每轮都重新确定支撑。返回 $\pi^3,\nu=1-\sum_j\pi_j^3$，三步全部展开求导。计算量、证书和分段导数见[算子附录](IMPLEMENTATION_APPENDIX.zh-CN.md)。

## 5　由分配权重构造可拒绝的跨时滞读取

每个匹配头从 $Z$ 生成无偏查询 $Q^m$ 与键 $K^m$，从 $[Z;\operatorname{LN}_0(R)]$ 生成值 $V^m$。每头各 32 维，两个槽共用匹配投影。固定接收者、头、槽和供体块 $v$，以实际供体可见位计算

$$
\begin{aligned}
m_v&=\sum_j\pi_j V_{jv},\qquad d_v=\nu+m_v+10^{-6},\qquad g_v=m_v/d_v,\\
[\bar K_v;\bar V_v]&=\frac{\sum_j\pi_j V_{jv}[K^m_{jv};V^m_{jv}]}{d_v}.
\end{aligned}
$$

无可见供体时轨迹为零。若空质量为零而恰有少量供体可见，条件化会放大幸存者，需单独监测。每个头的注意力同时在两个槽与全部供体时刻上归一化。令 $\rho$ 为可学习的 17 项偏置，初值零。恢复槽下标 $k$，

$$
\begin{aligned}
l_{ipkv}^h&=\langle Q^{m,h}_{ip},\bar K^{hk}_{iv}\rangle/\sqrt{32}+
\rho^h_{\operatorname{clip}(p-v,-8,8)+8},\\
a_{ipkv}^h&=\frac{g_{iv}^{hk}\exp l_{ipkv}^h}{\sum_{k',v'}g_{iv'}^{hk'}\exp l_{ipk'v'}^h},
\qquad y_{ip}^h=\sum_{k,v}a_{ipkv}^h\bar V^{hk}_{iv},\\
\Delta R_{ip}&=\mathcal M_Q\left[W_o\left(\sigma(W_g Z_{ip})\odot\operatorname{concat}_h y^h_{ip}\right)\right].
\end{aligned}
$$

分母为零时整个头输出零。偏置只截断索引，全部时间位置仍然可读。实现时只在 $m_v>0$ 的项加 $\log g_v$。这样做同时控制虚拟值的幅度和候选在分母中的份额。仅把零质量项移出分母，会使任意小的正质量在匹配相同的双槽中仍占一半。新式在其他项存活时让该项连续消失。所有项都趋零时，由 $\|y\|\le\max_{kv}g_{kv}\max_{jv}\|V^m_{jv}\|$ 得到零延拓。此论证针对固定端点及有限输入，不消除范数阈值处的离散变化。

所有操作共享通道参数。同步置换输入时，$S,G$ 的行列及分配矩阵同步置换，输出随接收者置换。$N=1$ 时关系增量恒为零。某层拒绝全部来源时，先前累积的关系状态仍可沿残差传播。

## 6　多分辨率融合、任务读出和学习

### 6.1　保留中粗特征路径

ATF 在每条流上独立将同一传感器的不同网格对齐。向粗网格使用逐特征掩码池化，向细网格按真实块中心线性插值，跨尺度再做恒等初始化的线性投影。各目标对可用来源做逐位置的门控凸组合。第一阶段两个目标读取同一份输入快照，第二阶段只生成细目标。

$$
H'_1=\mathcal F^{(1)}_1(H^1,H^8),\qquad H'_8=\mathcal F^{(1)}_8(H^1,H^8),\qquad
H=\mathcal F^{(2)}_1(H'_1,H'_8,H^{32}).
$$

第二阶段中、粗目标原先分别只服务于被移除的两个解码器。删去这些并行输出，保留全部流入 $H$ 的路径。两个粗网格都能通过 $H$ 接收检测与定位梯度。

### 6.2　唯一的检测头与共享证据

将每个细 patch 的 512 维表示投影回 8 个有序点表示。每时刻由两个可学习种子沿可见通道做多头池化，拼接后经 $F_{1024,512}$ 和层归一化得到 $e_t$。细头直接输出 $z_t=w_a^\top e_t+b_a$，不再执行内部三头分数平均、除三或反解等效 logit。

定位支路将每八个 $e_t$ 及对应的八个可读位按序拼接，经 $F_{4104,512}$ 生成系统证据。以 $H$ 初始化通道状态。三轮共享 ACER 在每个目标块和证据块固定时先沿所有有效通道计算 log-softmax，再加相对偏置，沿证据时间归一化。门控读入后以共享 GRU 更新各位置的迭代记忆，再经残差前馈。末轮对通道各块的标量用对数平均指数汇聚为 $r_i$。检测和定位共享分类前的有序证据，定位不消费阈值标签。

### 6.3　预训练与推理

干净三尺度视图负责两个分类任务。另一个视图只在原生尺度以 0.15 的概率选择整块替换，覆盖数值、位和统计量，保留位置，不读 ATF 或干净视图。重建只在被选且确实观测到的标量上监督。设 $\mathcal I_a,\mathcal I_r,\mathcal I_m$ 分别为全局批内已知可读点、可定位且已知可读通道、被遮观测标量。用 $\ell(z,y)=\operatorname{softplus}(z)-yz$，优化

$$
\mathcal L=\operatorname{mean}_{\mathcal I_a}\ell(z_t,y_t)+
\operatorname{mean}_{\mathcal I_r}\ell(r_i,c_i)+
\operatorname{mean}_{\mathcal I_m}(\widehat X_{ti}-X_{ti})^2 .
$$

各项独立计数，空项为图连接零。路由子问题只定义网络前向，无额外损失。整文件检测分别报告原生外视图及六外倍率。后者先对完整序列按 $1,2,4,8,16,32$ 倍分块求均值，每个视图以 2048 点窗口、512 步长推理，在视图内合并重叠窗的细 logit，插值回原始中心后取 Softplus，再跨视图等权平均。所有模型调用都使用内部三个特征网格。定位使用独立事件协议。完整算法、有效位与评估边界见[整网附录](INTEGRATION_APPENDIX.zh-CN.md)。
