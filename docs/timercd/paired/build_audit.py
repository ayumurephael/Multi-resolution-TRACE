"""Render the paired protocol audit from the published per-file measurements."""

from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
d = pd.read_csv(root / "length.csv")
f = pd.read_csv(root / "four.csv")
h = pd.read_csv(root.parent / "per_file.csv")
e = pd.read_csv(root / "events.csv")
v = ["Affiliation-F", "F1_T", "Standard-F1"]
a = (
    d[d.tsb == 1]
    .merge(f[f.scenario == "full"], on="file")
    .merge(pd.read_csv(root / "ablate.csv"), on="file")
)
b = (
    d[d.mr_paper.notna()]
    .merge(f[f.scenario == "suffix"].drop(columns=["mr_" + k for k in v]), on="file")
    .merge(h[h.split == "U"][["file"] + v].rename(columns={k: "mr_" + k for k in v}), on="file")
    .merge(e, on="file")
)
assert len(a) == 350 and len(b) == 694 and len(e) == 694 and a.file.is_unique and b.file.is_unique
assert np.allclose(a.six_vus, a.mr_native, atol=1e-12, rtol=0)
assert np.allclose(a.mr_full, a.mr_published, atol=1e-12, rtol=0)
assert np.allclose(b.mr_paper, b.mr_check, atol=1e-12, rtol=0)
assert (a.pub_len == a.n_eval).all() and len(d) == 852 and (a.paper == 1).sum() == 198


def pair(x, k, agg=False):
    cols = [i + "_" + j for j in v + [k] for i in ["mr", "tr"]]
    assert x[cols].notna().all().all()
    return (x.groupby("src")[cols].mean().mean() if agg else x[cols].mean()).values.reshape(
        4, 2
    ) * 100


def table(head, rows):
    return (
        '<div class="wrap"><table><thead><tr>'
        + "".join("<th>" + i + "</th>" for i in head)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join("<td>" + str(c) + "</td>" for c in r) + "</tr>" for r in rows)
        + "</tbody></table></div>"
    )


def delta(v):
    return '<b class="' + ("pos" if v >= 0 else "neg") + '">' + f"{v:+.2f}</b>"


def bars(x, k):
    ds = x.groupby("src")[["mr_" + k, "tr_" + k]].mean().mul(100)
    ds["N"] = x.groupby("src").size()
    ds["gap"] = ds.iloc[:, 0] - ds.iloc[:, 1]
    ds["effect"] = ds.gap * (ds.N / len(x) if k == "full" else 1 / len(ds))
    assert abs(ds.effect.sum() - np.diff(pair(x, k, k == "paper")[-1])[0] * -1) < 1e-7
    rows = []
    for rec in ds.sort_values("effect", ascending=False).itertuples():
        w = 48 * abs(rec.effect) / ds.effect.abs().max()
        high = rec.effect >= 0
        bar = '<div class="bar"><i style="width:%.2f%%;%s:50%%;background:%s"></i></div>' % (
            w,
            "left" if high else "right",
            "#147869" if high else "#b7472a",
        )
        rows.append(
            [
                rec.Index,
                rec.N,
                f"{rec[1]:.2f}",
                f"{rec[2]:.2f}",
                delta(rec.gap),
                bar,
                delta(rec.effect),
            ]
        )
    return table(
        ["来源", "条数", "MR-TRACE ↑", "Time-RCD ↑", "差值", "贡献方向", "贡献 / 点"], rows
    )


metrics = []
for label, x, k, agg in [
    ("U 整段 · 350", a, "full", False),
    ("共有 · 198", a[a.paper == 1], "full", False),
    ("U 独有 · 152", a[a.paper == 0], "full", False),
    ("后缀 · 694 文件等权", b, "paper", False),
    ("后缀 · 11 来源等权", b, "paper", True),
]:
    mat = pair(x, k, agg)
    metrics.append([label] + [f"{i:.2f} / {j:.2f}　{delta(i - j)}" for i, j in mat])
q = a[(a.paper == 1) & (a.suffix_pos > 0)]
stages = []
for title, sel, key, agg in [
    ("整段推理，整段评分", q, "full", False),
    ("保留预测，仅截后缀评分", q, "crop", False),
    ("仅对后缀重新推理", q, "test", False),
    ("改用论文周期估计", q, "paper", False),
    ("改为 11 个来源等权", q, "paper", True),
    ("扩充至全部有效论文后缀", b, "paper", True),
]:
    z = sel[["mr_" + key, "tr_" + key]]
    i, j = (z.groupby(sel.src).mean() if agg else z).mean() * 100
    stages.append([title, len(sel), f"{i:.3f}", f"{j:.3f}", delta(i - j)])
duration = []
for label, sel in [("全部", a)] + list(
    a.groupby(
        pd.cut(
            a.all_run_median,
            [0, 1, 8, 32, 128, np.inf],
            labels=["1", "(1, 8]", "(8, 32]", "(32, 128]", "> 128"],
        ),
        observed=True,
    )
):
    i, j, k, l = sel[["one_vus", "six_vus", "mr_full", "tr_full"]].mean() * 100
    duration.append([label, len(sel), f"{i:.2f}", f"{j:.2f}", f"{k:.2f}", f"{l:.2f}", delta(k - l)])
s = b[b.med == 1]
diag = []
for k in ["local", "single", "expanded"]:
    i, j = s[["mr_" + k, "tr_" + k]].mean() * 100
    diag.append(
        [
            {
                "local": "中心优于 ±4 范围正常点的比例，平手各半",
                "single": "孤立异常点进入正常分数最高 1%",
                "expanded": "中心或 ±4 内正常点有一个进入最高 1%",
            }[k],
            f"{i:.2f}",
            f"{j:.2f}",
            delta(i - j),
        ]
    )
assert len(s) == 210 and (s.src == "YAHOO").sum() == 171
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>为什么单变量排名会反转？ · MR-TRACE</title>
<style>body{max-width:1120px;margin:36px auto 70px;padding:0 4%;font:16px/1.8 "Segoe UI","Microsoft YaHei",sans-serif;color:#1a2a39;background:#fdfdfb}h1,h2{font-family:"Source Han Serif SC","SimSun",serif;line-height:1.35}h1{font-size:clamp(28px,4vw,42px);margin:18px 0}h2{font-size:24px;margin:40px 0 10px;border-top:1px solid #bcc9c9;padding-top:24px}a{color:#125a79;text-underline-offset:4px}small,.note{color:#495d68;font-size:14px}.label{font-size:13px;letter-spacing:1px;font-weight:bold;color:#156e62}.hero{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));border-block:2px solid #203846;padding:18px 0;gap:12px}.hero strong{font:700 30px/1.6 Georgia;display:block}.pos{color:#09695a}.neg{color:#a83e23}table{width:100%;border-collapse:collapse;border-block:2px solid #243d46;font-variant-numeric:tabular-nums;font-size:14px}th,td{white-space:nowrap;text-align:right;padding:6px 10px}th:first-child,td:first-child{text-align:left}th{border-bottom:1px solid #243d46;background:#edf3f0}td{border-bottom:1px solid #dfe7e7}tr:hover{background:#f4f1e6}.wrap{overflow:auto;margin:18px 0}.bar{min-width:136px;position:relative;height:15px}.bar:before{content:"";position:absolute;left:50%;top:0;bottom:0;width:1px;background:#748486}.bar i{position:absolute;top:1px;bottom:1px}.grid{display:flex;gap:30px;flex-wrap:wrap}details{padding:12px 0}summary{cursor:pointer;color:#125a79}@media print{body{font-size:12px}.wrap{overflow:visible}th,td{font-size:10px;padding:3px}tr{break-inside:avoid}h2{break-after:avoid}}</style>
<p class="label">MR-TRACE(ZS)　/　19K　　<a href="../TimeRCD-Table1.html">返回 17 种方法总表</a></p>
<h1>为什么换到 TimeRCD 协议，单变量排名会反转？</h1>
<p>分开看三个问题。测试文件是否一样，模型看到了哪些点，最后按文件还是按来源平均。两个模型在共有文件上几乎打平，TSB-AD-U 相对论文清单独有的 152 条贡献了几乎全部优势。另一端，MR-TRACE 对孤立异常点的排序较弱，论文协议有更多这类序列。</p>
<div class="hero"><div>两套清单的交集 · 198 条<strong class="neg">−0.27</strong>对总分贡献 −0.15 点</div><div>仅 TSB-AD-U · 152 条<strong class="pos">+21.04</strong>对总分贡献 +9.14 点</div><div>统一整段推理 · 350 条<strong class="pos">+8.98</strong>58.05% 对 49.07%</div></div>
<p class="note">数字为 MR-TRACE 减 Time-RCD 的 VUS-PR 百分点。贡献按未舍入值相加。以下重测使用 TSB-AD 的 Time-RCD 适配器，和引用原文的结果分列。</p>
<h2>01　先把榜单值和可比值分开</h2>
<p>提交记录为 <b>58.0537% 对 52.2359%</b>。逐文件核对发现 Time-RCD 的 350 个 aligned_length 都等于测试后缀长度。MR-TRACE 的结果用整段，35 条序列的前缀含异常。两列可以说明提交成绩，直接相减无法隔离模型差异。表 1 的 11 来源单变量均值为 <b>48.68% 对 50.55%</b>，后一个数是论文原值。两列差距分别为 +5.82 和 −1.87 点。</p>
<p>统一输入区间与计分程序后，格内依次给出 MR-TRACE / Time-RCD 重测值（%）和差值。四列都按 TimeRCD 指标定义计算，仅整段 VUS-PR 使用 TSB 周期。F1-T 与榜单的 Event-based-F1 定义不同。</p>"""
page += table(["同一批数据", "Affiliation-F ↑", "F1-T ↑", "Standard-F1 ↑", "VUS-PR ↑"], metrics)
page += """<p>共有 198 条上，MR-TRACE 的三种 F 指标均落后。额外 152 条的 F1-T 领先 14.15 点，Standard-F1 领先 14.70 点。整段 350 条的 Affiliation-F 仍低约 0.05 点，所以 VUS-PR 的优势不能外推到所有指标。</p>
<h2>02　逐项切换评测条件</h2>
<p>交集中有一条 NEK 后缀没有正例。前五行固定其余 197 条，逐行只变一个因素。第二行只裁掉预测结果前缀，第三行先裁输入再重新推理，窗口上下文、全序列校准和参考块都会随之改变。</p>"""
page += table(["累计切换的条件", "条数", "MR-TRACE ↑", "Time-RCD ↑", "差值 / 点"], stages)
page += """<p>只改变计分区间，差距变化 0.12 点。重新推理后，差距扩大约 1.82 点。更换周期估计后有 14 条周期发生变化，差距又缩小约 1.15 点。改为来源等权在这 197 条上扩大劣势，但在全部 694 条上反而把 −7.45 缩小至 −2.87 点。每一步的数值依赖切换次序。</p>
<h2>03　冻结 19k 权重，分开测量三步读出</h2>
<p>对 U 的 350 条序列逐条复用同一批恢复前 logits。整段使用历史缓存，后缀单独执行网络。<a href="README.md">单文件核验</a>显示历史与实时计算存在细微数值差异。第一列只取外部 1×，第二列运行六倍率恢复和自身校准，第三列加上 8 点局部支持度。模型内部的三个分辨率始终保留。前两列的变化包含了恢复、校准和融合的共同影响。时间长度分组只用于事后诊断。</p>"""
page += table(
    ["事件时长中位数", "条数", "1× ↑", "六倍率 ↑", "加支持度 ↑", "Time-RCD ↑", "最终差值 / 点"],
    duration,
)
page += """<p>时长中位数大于 128 的 165 条上，六倍率相对 1× 提高 25.08 点。中位数为 1 的 46 条上，同一步骤损失 7.49 点，加入支持度又恢复 9.76 点。<b>即使单独使用 1×，这些文件仍落后 Time-RCD 27.44 点。</b> 在这组中，1× 的异常中心超过相邻正常点的比例仅 49.51%，最终分数为 51.20%，Time-RCD 为 86.60%。差距在外部融合之前已经存在，但仍需独立实验区分训练分布、编码器和点级解码器各自的影响。</p>
<h2>04　漏检，还是峰值偏移？</h2>
<p>论文清单包含 700 条单变量序列。6 条后缀没有正例（YAHOO 5 条、NEK 1 条），因此计入 694 条。有 210 条的事件时长中位数为 1，171 条来自 YAHOO。每个文件内取长度恰好为 1 的事件，先按事件平均再按文件平均。用正常点分布的中秩百分位 ≥99% 诊断高分，平手使实际误报率可能偏离 1%。扩大查看范围对两者均有利。</p>"""
page += table(["配对诊断", "MR-TRACE ↑", "Time-RCD ↑", "差值 / 点"], diag)
page += """<p>放宽 ±4 点只找回约 4.65 点，漏检不单是峰值偏移。该检查使用真值作离线诊断，不进入推理。事件时长与来源强相关，不能归因为时长一个因素。SED 三条都不在这个单点组，在原表上却单独拖低 11 来源均值 5.12 点。</p>
<p>进一步按有效文件统计，这 210 条的 VUS-PR 为 47.16% 对 84.59%，其余 484 条为 48.62% 对 43.07%。按论文的来源权重分摊，两组对总差值分别贡献 −3.46 和 +0.59 点。TSB-AD-U 独有的 152 条来自另外 12 个来源，其中 118 条事件时长中位数大于 128，交集则仅有 47 / 198 条。</p>
<h2>05　每个来源贡献了多少？</h2>
<p>整段按文件等权。每个来源贡献为来源均值差 × 条数 / 350。SMD、SVDB、SMAP、OPPORTUNITY 合计贡献约 8.40 点。YAHOO、UCR 和 TODS 合计抵消约 4.22 点。下表的 Time-RCD 均为重测。</p>"""
page += bars(a, "full") + "<h3>论文后缀 · 每个来源占 1/11</h3>" + bars(b, "paper")
page += """<p>原表中 SED、YAHOO 和 TODS 分别落后 56.32、30.44 和 18.76 点。单独这三项就贡献 −9.59 点，其余八项合计约 +7.72 点。SED 在榜单中仅占 2/350，论文协议中占 1/11，权重约为前者的 16 倍。</p>
<h2>复核范围与数据</h2>
<p>文件并集 852 条，按文件名匹配并核验输入摘要。Time-RCD 使用官方 TSB 适配器的单变量权重，窗口上限 15,000，批量 4。四项指标使用作者快速评分网格，VUS 使用 250 个阈值。核对 MR-TRACE 的 350 条整段和 694 条有效后缀，VUS-PR 与缓存的最大绝对偏差低于 10⁻¹²。Time-RCD 的 349 条含正例后缀沿用提交文件周期后，与提交值的平均绝对差为 0.08 个百分点，最大 7.15 点。论文重测 51.55% 和原表 50.55% 有差距，数据版本和实现差异的影响尚未完全分离。NAB、UCR、WSD、YAHOO 的平均长度与论文略有差异。</p>
<p class="grid"><a href="length.csv">并集与区间对照</a><a href="four.csv">三项 F 指标</a><a href="ablate.csv">冻结权重分步读出</a><a href="events.csv">单点定位</a><a href="build_audit.py">重建本页</a></p>
<p><a href="https://github.com/TheDatumOrg/TSB-AD/blob/4df77fb55fcf71c530e8a91a38840c72f322506d/benchmark_exp/leaderboard_results/Uni_Time_RCD.csv">Time-RCD 逐文件提交</a>　<a href="https://proceedings.mlr.press/v306/lan26b.html">论文与原表</a>　<a href="../TimeRCD-Table1.html">返回总表</a></p></html>"""
(root / "index.html").write_text(page, encoding="utf8")
