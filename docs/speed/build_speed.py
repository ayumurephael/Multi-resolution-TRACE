"""Join the TSB-AD leaderboard snapshot to measured latencies. No imputation."""

from pathlib import Path
import ast, csv, html, json, statistics, sys
from inventory import ALIASES

root = Path(__file__).resolve().parent


def read(f):
    with (root / f).open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def lines(f):
    return [json.loads(r) for r in (root / f).read_text().splitlines() if r]


def save(f, s):
    (root / f).write_text(s.rstrip() + "\n", encoding="utf8", newline="\n")


def name(m):
    return ALIASES.get(m, m)


def esc(x):
    return html.escape(str(x))


def fmt(x):
    return f"{x:.4f}" if x >= 0.01 else f"{x:.6f}"


def num(x):
    return f"{int(x):,}" if str(x).isdigit() else "观测 0"


inv = read("inventory.csv")
look = {(r["method"], r["task"]): r for r in inv if r["eligible"] == "1"}
assert len(look) == 96 and len(set(k[0] for k in look)) == 60
timing = {}


def add(m, t, n, c, hw, sec, mode, reps, extras):
    key = (name(m), t, int(n))
    assert key not in timing and float(sec) > 0
    timing[key] = dict(
        params=str(c), hardware=hw, latency=float(sec), mode=mode, repeats=int(reps), notes=extras
    )


for r in read("traditional/summary.csv"):
    assert r["status"] == "ok"
    separate = r["decision_s"] != "joint"
    hw = "H100" if "H100" in r["hardware"] else "CPU"
    mode = "整流程" if not separate else ("含适配" if "adaptation" in r["policy"] else "评分")
    add(
        r["method"],
        r["task"],
        r["n"],
        r["parameters"],
        hw,
        r["decision_s"] if separate else r["seconds"],
        mode,
        r["repeats"],
        r["state"],
    )
for r in read("neural/summary.csv"):
    mode = {
        "inference after setup": "评分",
        "full wrapper": "整流程",
        "warm Time-RCD, includes reference scoring": "含参考",
    }[r["mode"]]
    hw = "H100" if r["method"] != "TimeRCD_MAFT" else "H100 + CPU"
    add(
        r["method"],
        r["task"],
        r["n"],
        r["parameters"],
        hw,
        r["seconds"],
        mode,
        len(ast.literal_eval(r["times"])) - 1,
        r["mode"],
    )
bench = lines("timings.jsonl")
runs = lines("paired/speed4.jsonl")
mix = lines("paired/mixed.jsonl")
checks = lines("paired/cases4.jsonl")
assert (len(runs), len(mix), len(checks)) == (24, 16, 100)
assert all(r["bitwise"] for r in runs) and all(r["exact"] for r in mix + checks)
hot = []
for t in "UM":
    for n in [2048, 8192]:
        for m in ["Time-RCD", "SRSA"]:
            picked = [
                r
                for r in bench
                if r["task"] == t and r["n"] == n and r["rep"] > 0 and r["method"] == m
            ]
            assert len(picked) == 3
            add(
                m,
                t,
                n,
                picked[0]["parameters"],
                "H100",
                statistics.median(r["seconds"] for r in picked),
                "评分",
                3,
                "Loaded model",
            )
        sample = [r for r in runs if r["task"] == t and r["shape"][0] == n]
        assert [r["iteration"] for r in sample] == list(range(6))
        assert len(set(r["reference_sha"] for r in sample[:5])) == 1
        assert sample[5]["reference_sha"] != sample[4]["reference_sha"]
        before, after = [
            statistics.median(r[k] for r in sample[2:5]) for k in ("baseline", "optimized")
        ]
        hot.append(
            [t, n, before, after, before / after, sample[0]["optimized"], sample[1]["optimized"]]
        )
        add(
            "MR-TRACE(ZS)",
            t,
            n,
            sample[0]["parameters"],
            "H100",
            after,
            "评分",
            3,
            "Hopper optimized",
        )
    look["MR-TRACE(ZS)", t] = dict(
        csv_vus_pr=("0.5805372467" if t == "U" else "0.5984873732"),
        link="https://github.com/TheDatumOrg/TSB-AD/pull/108",
    )
rows = []
todo = []
for (m, t), r in look.items():
    if not all((m, t, n) in timing for n in (2048, 8192)):
        todo.append((m, t))
        continue
    p, q = [timing[m, t, n] for n in (2048, 8192)]
    assert p["hardware"] == q["hardware"] and p["mode"] == q["mode"], (m, p, q)
    rows.append(
        dict(
            method=m,
            task=t,
            device=p["hardware"],
            parameters=p["params"],
            parameters_8192=q["params"],
            s2048=p["latency"],
            s8192=q["latency"],
            reps2048=p["repeats"],
            reps8192=q["repeats"],
            mode=p["mode"],
            VUS_PR=float(r["csv_vus_pr"]),
            source=r["link"],
        )
    )
print("rows", len(rows), "missing", todo, "compared", len(timing))
if todo and "--draft" not in sys.argv:
    raise SystemExit(2)
rows.sort(key=lambda r: ("UM".index(r["task"]), r["method"] != "MR-TRACE(ZS)", -r["VUS_PR"]))
with (root / "measurements.csv").open("w", encoding="utf8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def method(r):
    return r["method"] + (" †" if r["method"] == "MR-TRACE(ZS)" else "")


def params(r):
    s = num(r["parameters"])
    return s + (
        " / " + num(r["parameters_8192"]) if r["parameters_8192"] != r["parameters"] else ""
    )


def view(r):
    return [
        method(r),
        f"{r['VUS_PR'] * 100:.4f}",
        r["device"],
        params(r),
        fmt(r["s2048"]),
        fmt(r["s8192"]),
        r["mode"],
        f"{r['reps2048']} / {r['reps8192']}",
    ]


def mdtable(head, body):
    return "\n".join(
        ["| " + " | ".join(head) + " |", "|:--|" + "--:|" * (len(head) - 1)]
        + ["| " + " | ".join(row) + " |" for row in body]
    )


def wrap(headers, data):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + x + "</th>" for x in headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + "".join("<td>" + x + "</td>" for x in row) + "</tr>" for row in data)
        + "</tbody></table></div>"
    )


cols = ["方法", "VUS-PR % ↑", "设备", "神经参数 ↓", "2,048 点耗时 (s) ↓", "8,192 点耗时 (s) ↓", "计时范围", "次数"]
hcols = ["形状", "原版 / 秒", "优化 / 秒", "稳态加速", "优化首轮 / 秒", "优化次轮 / 秒"]
hrows = [
    [f"{t} · {n:,}", fmt(b), fmt(o), f"{s:.2f}×", fmt(f), fmt(g)] for t, n, b, o, s, f, g in hot
]
mcols = ["文件序列", "文件数", "原版 / 秒", "优化 / 秒", "总耗时加速", "更快的文件"]
mrows = []
for t in ("U", "M", "总体"):
    z = [r for r in mix if t == "总体" or r["task"] == t]
    a, b = [sum(r[k] for r in z) for k in ("baseline", "optimized")]
    mrows.append(
        [
            t,
            str(len(z)),
            fmt(a),
            fmt(b),
            f"{a / b:.2f}×",
            str(sum(r["baseline"] > r["optimized"] for r in z)),
        ]
    )
description = """在同一台共享 NVIDIA H100 PCIe 80 GB 服务器上测试。60 个上榜方法共有 96 个有效组合，其中 60 个运行 GPU 路径，1 个混合使用 GPU 和 CPU，35 个按官方实现使用 CPU。用 003_NAB 的 1 个通道和 040_GHL 的 19 个通道，各取前 2,048 点和 8,192 点。需要训练前缀时使用 U 的 1,362 点和 M 的 2,048 点。表中 VUS-PR 来自完整评测文件，与两段测速输入无关。"""
instructions = """“评分”排除可分离的加载和拟合。“整流程”是官方入口整次调用，可能包含加载、训练或在线索引构建。“含适配”和“含参考”在决策时执行额外操作。次数为预热后的实测次数，顺序对应两个长度，3 次取中位数，1 次直接报告。前缀与测速输入可以重叠，不能用这些输入重估检测效果。CPU 表示该方法在 H100 服务器上实际走 Xeon Platinum 8558 路径。不同计时范围、设备和共享负载会影响横向比较。"""
pnote = """神经参数统计使用实际装载或调用的模型参数，不含训练优化器、索引、树节点和参考样本。非神经方法计 0，拟合状态另存。VERITY-AD 的“观测 0”仅指公开接口观测到 0 个神经网络参数。该闭源实现调用了 sklearn 线性模型，内部参数总量未公开。Time-RCD 列装载量，扣掉重建模块后检测路径为 U 35,742,594、M 35,742,722。MAFT 含适配器的共享参数。"""
note = """† MR-TRACE(ZS) 为 PR #108 的提交结果，未计入榜单方法数。其余方法的 VUS-PR 按上游清单对齐后，从各自 350 或 180 条原始结果求均值。保留原提交评分区间，不将效率测试当成同协议精度重测。已按要求排除 CHARM 两版和 Series2Graph。"""
cold = """同一进程交替执行优化前后两版。每个形状第 1、2 轮单列，包含首次触发的编译、执行图捕获或复用。第 3 至 5 轮取中位数，第 6 轮翻转输入检查复用。首轮冷启动由先执行的一方承担，不能据此公平计算加速比。计时从主机数组开始，到主机完整分数返回为止，含同步、六倍率处理和最终读出。"""
mixed = """另起进程对 16 条不同长度的完整文件各跑一次，按实际顺序累加，计入首次调用及形状变化。1,827 × 55 的 MSL 与 46,650 × 7 的 Exathlon 均纳入。它反映这组输入的实际吞吐，不能用固定形状的倍数推算完整榜单。"""
checks_note = """24 次固定形状整网、16 条不同长度整网、100 组随机窗口均与原实现逐点相同。全部 530 条还复用了原六路 logits 单独验证支持度读出，U/M 的 VUS-PR 仍为 58.0537% 和 59.8487%。原 CUDA 逐点核对与历史 C++ 缓存对照分开记录。"""
readme = [
    "# MR-TRACE(ZS) · H100 推理效率",
    "[交互表](index.html) · [实测 CSV](measurements.csv) · [上游清单](inventory.csv) · [论文协议](../timercd/README.md)",
    "## 端到端速度",
    cold,
    mdtable(hcols, hrows),
    mixed,
    mdtable(mcols, mrows),
    checks_note,
    """优化在冻结的 Hopper 检测器上保存 BF16 矩阵乘法操作数，保持残差和路由精度。按形状缓存 CUDA Graph，首次回放必须和即时执行逐点一致。重复使用时复制新输入，图缓存最多 12 项，按显存预留增量估计的目标预算为 3 GiB，并非进程总显存上限。分组独立的时间查询，保留原始键分块与归约顺序。Triton 支持度核合并通道与倍率的搬运，保持邻域隔离及 CUDA 距离的浮点求和顺序。扩大点解码分块曾在 2,041 × 7 的压力输入上改变一个 logit，最终保留原分块。""",
    "[加速前后对照与复现](paired/README.md) · [530 条读出核对](support/README.md) · [旧三模型基准及运行方式](historical.md)",
    "## 榜单方法实测",
    description,
    instructions,
    pnote,
    note,
    "[传统与混合方法](traditional/README.md) · [神经网络方法](neural/README.md) · [榜单](https://thedatumorg.github.io/TSB-AD/#leaderboard)",
]
page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MR-TRACE · H100 推理实测</title><style>
body{font:16px/1.76 "Segoe UI","Microsoft YaHei",sans-serif;background:#fdfdfb;color:#172d40;max-width:1160px;padding:0 4%;margin:34px auto}h1,h2,h3{font-family:Georgia,"SimSun",serif;line-height:1.3}h1{font-size:clamp(27px,4vw,44px);margin:.42em 0}h2{font-size:25px;border-top:1px solid #abc0c6;padding-top:24px;margin-top:34px}a{color:#125a79;text-underline-offset:3px}table{border-collapse:collapse;width:100%;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums;border-block:2px solid #243d46}thead{background:#eaf1f0}td,th{padding:6px 11px;text-align:right;border-bottom:1px solid #dae1e1}th:first-child,td:first-child{text-align:left}th{border-bottom:1px solid #243d46}tbody tr:hover{background:#faf0dd}.our{color:#0c665c;background:#e1f4ed;font-weight:bold}.scroll{overflow:auto}.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:#edf3f3;padding:14px;margin:10px 0}select,input{font:inherit;padding:6px;border:1px solid #90a8ad;border-radius:3px}input{flex:1;min-width:155px}.k{font-weight:700;color:#086558;letter-spacing:1.3px;font-size:13px}.note{font-size:14px;line-height:1.8;color:#485c67}summary{color:#125a79;cursor:pointer}details{margin:15px 0}.facts{display:flex;gap:16px;flex-wrap:wrap;border-top:2px solid #163442;padding-top:10px}.facts div{flex:1;min-width:175px}.facts b{display:block;font:700 31px/1.6 Georgia;color:#086558}@media print{.controls,summary{display:none}td,th{font-size:10px;padding:3px}.scroll{overflow:visible}}</style>
<div class="k">MR-TRACE(ZS)　/　19K　　SHARED H100 PCIe　　<a href="../timercd/TimeRCD-Table1.html">论文对照表</a></div>
<h1>推理耗时与模型参数</h1><div class="facts">"""
page += f"<div>稳态整网加速<b>{min(z[4] for z in hot):.2f}–{max(z[4] for z in hot):.2f}×</b></div><div>16 条变长序列合计<b>{mrows[-1][4]}</b></div><div>单变量检测参数<b>11,773,360</b></div><div>多变量检测参数<b>23,176,951</b></div></div>"
page += (
    "<p>"
    + description
    + "</p><h2>优化前后，同卡交替执行</h2>"
    + wrap(hcols, hrows)
    + '<p class="note">'
    + cold
    + "</p>"
    + wrap(mcols, mrows)
    + "<p>"
    + mixed
    + "</p><p>"
    + checks_note
    + "</p><h2>TSB-AD 榜单逐项核对</h2>"
)
page += (
    '<p class="note">'
    + instructions
    + '</p><p class="note">'
    + pnote
    + '</p><p class="note">'
    + note
    + "</p>"
)
page += '<p><a href="measurements.csv">下载全部实测</a>　<a href="paired/mixed.jsonl">完整文件计时</a>　<a href="support/README.md">逐点核对</a>　<a href="https://thedatumorg.github.io/TSB-AD/#leaderboard">官方榜单</a></p>'
page += """<div class="controls"><input id="q" type="search" placeholder="搜索方法名称"><select id="scope"><option value="">全部设备</option><option>H100</option><option>CPU</option></select><select id="kind"><option value="">全部计时范围</option><option>评分</option><option>整流程</option><option>含适配</option><option>含参考</option></select><select id="sort"><option value="1">按 VUS-PR 降序</option><option value="3">参数量从小到大</option><option value="4">2,048 点用时升序</option><option value="5">8,192 点用时升序</option></select></div>"""
for t in "UM":
    items = [r for r in rows if r["task"] == t]
    title = f"TSB-AD-{t} · {len(items) - 1} 种上榜方法与 MR-TRACE"
    table = []
    for r in items:
        row = view(r)
        row[0] = f"[{row[0]}]({r['source']})"
        table.append(row)
    readme.extend(["### " + title, mdtable(cols, table)])
    body = []
    for r in items:
        row = list(map(esc, view(r)))
        row[0] = f'<a href="{esc(r["source"])}">{row[0]}</a>'
        body.append(row)
    page += (
        "<h3>"
        + title
        + "</h3>"
        + wrap(cols, body)
        .replace("<tbody>", '<tbody class="rank">')
        .replace('<tbody class="rank"><tr>', '<tbody class="rank"><tr class="our">')
    )
page += """<script>const by=id=>document.getElementById(id);function update(){let k=Number(by("sort").value),q=by("q").value.trim().toLowerCase(),s=by("scope").value,m=by("kind").value;document.querySelectorAll(".rank").forEach(t=>{let v=r=>parseFloat(r.cells[k].textContent.replaceAll(",",""));Array.from(t.rows).sort((a,b)=>(v(a)-v(b))*(k===1?-1:1)).forEach(r=>{r.hidden=!(r.cells[0].textContent.toLowerCase().includes(q)&&r.cells[2].textContent.includes(s)&&r.cells[6].textContent.includes(m));t.appendChild(r)})})}document.querySelectorAll("input,select").forEach(el=>el.addEventListener('input',update));update()</script></html>"""
save("index.html", page)
save("README.md", "\n\n".join(readme))
print(mrows, hrows)
