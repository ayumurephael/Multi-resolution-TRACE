# TRACE · 两轮根因定位与多分辨率异常检测

本分支从 [MR-TRACE 的 331bace](https://github.com/ayumurephael/Multi-resolution-TRACE/tree/331bace4fc8f5f7aaabbd5bf4ab4abbc4c2c2678) 派生。训练模型标识为 `mr-trace-w256-atf-gw-srsa-rca2-v3`，含重建头共 33,161,347 个参数。去掉重建头后为 32,635,266 个，单独导出 TSAD 为 23,176,951 个。旧版 19k 权重与本分支的输入及读出契约不兼容。[历史说明](README-v2.md)、BENCHMARKS、docs/speed、docs/timercd 和旧论文附录均对应上游版本，复现实验请切回上述提交。

## 前向与训练目标

1. 入口 `SRSAACER(GainMultiResolutionConfig())` 接收未标准化观测 [B,T,C]、同形观测掩码、[B,T] 时钟、[B,C] 通道和 [B,T] 行掩码。仅对可见点以 FP64 求窗口中位数 c、IQR 和围绕 c 的均方根 R。尺度为 max(IQR/1.349,R/4)。非恒定通道输出 clip((x-c)/scale,−30,30)，空通道和常量置零。三路共享一次变换。遮挡视图重新用未遮挡点计算统计量和重建目标单位，可见参考没有变动的通道不计入重建 SSE 及其分母。详见 [归一化](shifted_attention/trace_normalization.py)。
2. 保持 1/8/32 三路编码、双流各 256 维、8 层、8 头、两级独立门控 ATF 和细尺度逐点 PMA。将单位键按 patch 先计算内积平方，再跨位置累加。G_ij = Σₚ ⟨kᵢₚ,kⱼₚ⟩² / √(nᵢnⱼ)，缺失键为零，nᵢ 为自身有效位置数，空行置零。这等价于归一化后按位置拼接键外积再求 Gram，保持半正定，避免异号相消。亲和度和三步 MM 延续原定义。[分块实现](shifted_attention/gw_gram.py)在反向重算局部内积。
3. [两轮 ACER-GRU](shifted_attention/model.py)从最终 ATF 表征出发，记忆初始化为零。两轮共享 K/V、GRU 和打分器。每个接收位置都保留全通道竞争和全证据时间范围。先固定目标与证据位置沿有效接收通道归一化，再对 log 竞争权重加时延偏置沿证据轴归一化。流式内核保留注意力质量的高低两部分，GRU 和最终标量打分使用 FP32。
4. `root_rounds` 为 [B,2,C,P]。每一轮每个位置有至少两个有效通道才减去有效通道均值，单通道保留原值。取全窗有效位置最大值得 `root_round_scores`。两个峰可在不同时刻。令 a = sigmoid(θ)，排名分数 s = a·peak₁ + (1−a)·peak₂。`root_scores` 返回 s，`root_logits` 返回 s+b₀。θ、b₀ 初值均为 0。空通道用 `root_valid` 排除。R_known 和 E 仅用于监督。事件级评测允许 `--root-readout equal-context` 或 `full`，都使用完整接收区间。
5. [训练](shifted_attention/train.py)将 BCE(s+b₀) 和 0.25·BCE(peak₁+b₀) 相加再除以 1.25。RCA、逐点 TSAD 和遮挡重建分别按六卡全局有效通道、点和标量数归一化，再等权相加。0.25 是本轮固定的首轮辅助系数。没有使用标注时刻筛选根因峰。

## 复现与验收

Linux，6×H100，PyTorch 2.10、CUDA 12.8、Triton 3.6。云端环境由 `TRACE_ENV` 指定，其默认值、数据目录与启动流程在 [gw_node.sh](launch_trace/gw_node.sh)。数据不随代码分发。使用 201.6 万窗正式版索引与同 UID 的 `raw-replay-v1` 原始观测。seed 17 的固定顺序覆盖 720,000 个训练窗，四次选模各覆盖相同的 168,000 个独立验证窗。[读取器](shifted_attention/raw_replay.py)校验索引、清单及逐窗 SHA-256，缺失即失败。校准和合成测试分区尚无原始观测缓存，训练结束后保留为待评测，禁止以旧裁剪值替代。

~~~bash
# 从核验过的 GitHub 分支提交启动，选择空的输出目录
export EXPECTED_SHA="$(git rev-parse HEAD)"
export ARTIFACTS="/data1/$USER/2027-01-01/TRACE/runs/$EXPECTED_SHA"
bash launch_trace/gw_node.sh qualify-and-train
~~~

- 依次运行 CUDA 对照、六卡头部梯度与 DDP 重放、显存和形状测量、全 30,000 步分配检查、8 步预热与 96 步有效计时、分层验证和检查点开销计时。测速权重和优化器状态全部丢弃。准入使用每步六卡最大耗时，训练加 10% 余量，验证按重复实测较慢斜率再加 20%，另计保存和启动。总预算超过 48 小时即拒绝启动。
- 正式训练从零初始化，30,000 步，全局批量 24，逐窗双视图。AdamW，前 3,000 步预热，峰值 0.0003，终值 0.00003。每 1,000 步保存恢复点，在 8k、16k、24k、30k 按 (根因 mAP + 逐点 AP)/2 选模。正式进程有 48 小时墙钟限制，资源争用下可能仅保留最近的恢复点。
- `probe/throughput.json` 记录逐卡计时和峰值，`validation-timing.json` 记录开销，`checkpoints/seed-17/admission.json` 和 `run.json`（同目录）记录实际准入结果、训练参数和 SHA。相同源码、分配策略、数据及已保存状态可用 `bash launch_trace/gw_node.sh resume` 恢复。恢复前应重新核对剩余时间预算。
- 可运行 `python -m pytest -q tests` 检查参考实现。导出异常检测权重使用 `python -m shifted_attention.evaluation export --checkpoint "$ARTIFACTS/checkpoints/seed-17/best.pt" --output trace-tsad.pt --tasks tsad`，联合推理改用 `--tasks both`。
