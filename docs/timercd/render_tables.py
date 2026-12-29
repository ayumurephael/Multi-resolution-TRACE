"""Build paper-style ranking tables from verified scores.csv and prior comparison.csv."""

import argparse, csv, html, json
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path
from statistics import mean
from extract_tables import METRICS, ZERO, FULL, MR, DATASETS, Q, digest

H = html.escape
SPANS = {"U": range(11), "M": range(11, 16), "Total": range(16)}
OP = "Opus 4.8 Loop"
METHODS = [MR, OP, *FULL, *[m.replace("†", "") for m in ZERO[1:]]]
VIEWS = {
    "all": ("全部 17 种方法", METHODS),
    "base": ("图示基线与 MR-TRACE", [MR, OP, *FULL]),
    "zero": ("零样本对照", [MR, *[n.replace("†", "") for n in ZERO]]),
    "direct": ("三种方法对照", [MR, OP, "TimeRCD"]),
}
NAMES = {n: n for n in METHODS}
NAMES.update({"DADA": "DADA†", "MOMENT": "MOMENT†", "TimeRCD": "Time-RCD"})
READING = [
    "https://proceedings.mlr.press/v306/lan26b.html",
    "https://arxiv.org/pdf/2610.01223#page=6",
    "https://github.com/thu-sail-lab/Time-RCD/tree/768bb4e2b019280bd47eb116ef976ca1b8360b0f",
]
NOTES = [
    "四项指标越高越好，单位为 %。每个指标、每个来源独立排名，按表中两位小数比较。并列占用相同名次，下一名跳过相应席位。右侧合计覆盖全部 16 个来源。",
    "Time-RCD 及另外 14 个基线取自 TimeRCD 表 1。DADA† 和 MOMENT† 的星号成绩因预训练数据可能重叠，沿用原文标记，只展示、不排名。两篇论文中 IForest 的 64 项数值不同，本表采用 TimeRCD 版本。",
    "Opus 4.8 Loop 取自 Berghaus 表 2，经附表 7 交叉核对。该行合并两种独立的单变量和多变量检测器，均用无标签训练前缀拟合。此表并列报告不同适配条件，不代表所有方法都使用零样本推理。",
    "MR-TRACE(ZS) 使用冻结的 19k 权重，对测试后缀独立推理。700 条单变量和 68 条多变量序列均已推理，6 条无正例后缀仅保留预测。NEK 和 YAHOO 分别计入 8/9 和 254/259 条，每个来源内有效文件等权。",
    "Opus 4.8 Loop 的单变量 VUS-PR 在论文表 3 为 53.86%。本表用表 2 的 11 个两位小数求均值得到 53.85%，差值 0.01 个百分点与逐项舍入相容。",
    "四个单变量来源 NAB、UCR、WSD、YAHOO 的本地平均全长与 TimeRCD 附录略有差别，未确认数据版本完全一致。五个多变量来源平均全长与论文一致。",
]
STYLE = """
*{box-sizing:border-box}
:root{--ink:#111;--quiet:#354759;--line:#181818}
body{margin:0;background:#fff;color:var(--ink);font:15px/1.55 Georgia,"Times New Roman","Songti SC",SimSun,serif}
main{max-width:1910px;margin:auto;padding:2.1rem 2.8vw}
header{border-bottom:1px solid #8a939c;margin-bottom:1.1rem;padding-bottom:.75rem}
header p{font:600 .84rem/1.5 system-ui,sans-serif;letter-spacing:.09em;color:#395566;margin:0 0 .5rem}
h1{font-size:clamp(1.25rem,2vw,2rem);line-height:1.32;margin:0}
nav{display:flex;align-items:center;flex-wrap:wrap;gap:.35rem 1.25rem;margin-bottom:1rem}
button{background:#fff;border:0;border-bottom:2px solid transparent;padding:.45rem .16rem;cursor:pointer;color:#40515d;font:500 .9rem system-ui,sans-serif}
button[aria-pressed=true]{border-color:#172f49;color:#172f49;font-weight:700}
button:hover{background:#f5f7f9}
a{color:#154c75;text-decoration-thickness:1px;text-underline-offset:.17em}
table{border-collapse:collapse;width:100%;font-family:"Times New Roman","Songti SC",SimSun,serif;font-size:clamp(13px,1vw,17px);line-height:1.16;white-space:nowrap;box-sizing:border-box;font-variant-numeric:tabular-nums;border-block:1.7px solid var(--line)}
caption{text-align:left;font-size:.96em;line-height:1.5;padding:0 0 .68em 0;white-space:normal}
thead tr:first-child th[colspan]{border-bottom:.8px solid #666}
thead{border-bottom:1px solid var(--line)}
tbody+tbody{border-top:1px solid var(--line)}
th,td{text-align:center;padding:.17em .38em}
thead th{padding-top:.25em;padding-bottom:.25em}
tbody th{font-weight:normal}
.model,.met{text-align:left;border-right:1px solid #000;padding-inline:.58em}
.met{font-size:.99em}
.model.ours{font-weight:bold}
.left{border-left:1px solid #000}
.count{padding-inline:.53em;min-width:3.2em}
.group{font-size:1.06em}
.first{font-weight:bold;color:#ab1422}
.second{color:#143bab;text-decoration:underline;text-underline-offset:.15em}
.third{color:#086640;font-weight:600}
.excluded{color:#6c6c6c}
.excluded sup{font-size:.74em;line-height:0}
.scroll{overflow-x:auto;padding-bottom:.42rem}
tbody tr:hover :is(td,.model){background-color:#eef3f6}
legend{font-size:.91em}
h2{font-size:1.14em;margin:1.1rem 0 .5rem}
p{margin:.5rem 0}
section{max-width:1480px;color:var(--quiet)}
footer{font-size:.95em;margin-top:1rem}
summary{cursor:pointer;font-size:1.06em;font-weight:600;margin:.85rem 0 .5rem}
details summary span{font-weight:normal;color:var(--quiet)}
details table{font-size:14px}
details td,details th{padding:.28em .55em}
.sub{max-width:1170px}
.macro{max-width:1050px}
.macro table{font-size:15px}
.macro td,.macro th{padding:.32em .45em}
@media screen and (min-width:1080px){
 .scroll.main{max-height:80vh}
 .main table{border-collapse:separate;border-spacing:0}
 .main thead{position:sticky;top:0;z-index:2;background:white}
 .main thead tr:last-child th,.main thead th[rowspan]{border-bottom:1px solid #000}
 .main tbody+tbody tr:first-child>*{border-top:1px solid #000}
}
@page{size:A3 landscape;margin:7mm 8mm}
@media print{\n article[hidden]{display:none!important}
 *{print-color-adjust:exact}
 body{font-size:9pt;line-height:1.25}
 main{padding:0;max-width:none}
 header{margin-bottom:.4em;padding-bottom:.35em;border-bottom:none}
 header p,nav,details,.macro,.empty,.noprint{display:none}
 header h1{font-size:13pt}
 .scroll{overflow:visible;padding:0}
 table{font-size:8.6pt;line-height:1.02}
 th,td{padding:.03em .32em}
 thead th{padding:.15em .3em}
 caption{padding-bottom:.3em;line-height:1.25}
 section{max-width:none;font-size:8pt}
 section h2{font-size:9pt;margin:.55em 0 .18em}
 section p{margin:.12em 0}
 footer{font-size:8pt;margin-top:.35em}
}
"""


def load(root):
    audit = json.loads((root / "verified.json").read_bytes())
    assert audit["scores_sha256"] == digest(root / "scores.csv")
    with (root / "scores.csv").open(encoding="utf8") as fp:
        rows = list(csv.DictReader(fp))
    scores = {(r["metric"], r["method"]): [r[ds] for ds in DATASETS] for r in rows}
    assert len(scores) == len(rows) == 68
    assert sum(s.endswith("*") for vs in scores.values() for s in vs) == 40
    assert all(0 <= D(x.rstrip("*")) <= 100 for vs in scores.values() for x in vs)
    return scores


def ranks(vals, methods):
    rank = {}
    for k in METRICS:
        for m in methods:
            rank[k, m] = []
            for i, v in enumerate(vals[k, m]):
                others = [vals[k, p][i] for p in methods if not vals[k, p][i].endswith("*")]
                r = 0 if v.endswith("*") else 1 + sum(D(w) > D(v) for w in others)
                rank[k, m].append(r)
    return rank


def totals(rank, k, m, group):
    return [sum(rank[k, m][i] == r for i in SPANS[group]) for r in (1, 2, 3)]


def style(s, r, web):
    if not r:
        return (
            f'<span class="excluded">{s[:-1]}<sup>*</sup></span>'
            if web
            else s[:-1] + "<sup>*</sup>"
        )
    if r > 3:
        return s
    if web:
        return f'<span class="{["", "first", "second", "third"][r]}">{s}</span>'
    return ["", "**" + s + "**", "<ins>" + s + "</ins>", "_" + s + "_"][r]


def hrow(tag, values):
    return "<tr>" + "".join(f"<{tag}>{v}</{tag}>" for v in values) + "</tr>"


def html_table(view, vals):
    title, methods = VIEWS[view]
    rank = ranks(vals, methods)
    out = [
        f'<article id="view-{view}"' + (" hidden" if view != "all" else "") + ">",
        '<div class="main scroll" role="region" tabindex="0" aria-label="各数据集指标表">',
        "<table><caption><i>Table 1.</i> "
        + title
        + '　·　16 个数据来源，成绩以百分数表示。<span class="first">第一名</span>、<span class="second">第二名</span>、<span class="third">第三名</span>按当前表内方法计算。</caption>',
        '<thead><tr><th class="met" rowspan="2">Metric</th><th class="model" rowspan="2">Model</th>',
        '<th class="group" scope="colgroup" colspan="11">Univariate Datasets</th><th class="group left" scope="colgroup" colspan="5">Multivariate Datasets</th>',
        '<th class="left count" rowspan="2">Total<br>1st</th><th class="left count" rowspan="2">Total<br>2nd</th><th class="left count" rowspan="2">Total<br>3rd</th></tr>',
        "<tr>"
        + "".join(
            ('<th class="left">' if i == 11 else "<th>") + ds + "</th>"
            for i, ds in enumerate(DATASETS)
        )
        + "</tr></thead>",
    ]
    for k in METRICS:
        out.append("<tbody>")
        for j, m in enumerate(methods):
            name = NAMES[m]
            style_name = "model ours" if m == MR else "model"
            row = ["<tr>"]
            if j == 0:
                row.append(f'<th scope="rowgroup" class="met" rowspan="{len(methods)}">{k} ↑</th>')
            row.append(f'<th class="{style_name}" scope="row">{name}</th>')
            for i, v in enumerate(vals[k, m]):
                lead = ' class="left"' if i == 11 else ""
                row.append(
                    f'<td{lead} data-set="{DATASETS[i]}">{style(v, rank[k, m][i], True)}</td>'
                )
            row.extend(f'<td class="left count">{n}</td>' for n in totals(rank, k, m, "Total"))
            out.append("".join(row) + "</tr>")
        out.append("</tbody>")
    out.append("</table></div>")
    out.append(
        '<details class="sub"><summary>单变量与多变量分别统计 <span>各指标的前三名次数</span></summary><div class="scroll"><table><thead><tr><th class="met" rowspan="2">Metric</th><th class="model" rowspan="2">Model</th><th colspan="3">Univariate Datasets · 11</th><th class="left" colspan="3">Multivariate Datasets · 5</th></tr><tr><th>1st</th><th>2nd</th><th>3rd</th><th class="left">1st</th><th>2nd</th><th>3rd</th></tr></thead>'
    )
    for k in METRICS:
        out.append("<tbody>")
        for j, m in enumerate(methods):
            row = ["<tr>"]
            if not j:
                row.append(f'<th class="met" rowspan="{len(methods)}">{k} ↑</th>')
            row.append(f'<th class="model">{NAMES[m]}</th>')
            for s in ("U", "M"):
                nums = totals(rank, k, m, s)
                row.extend(
                    ('<td class="left">' if i == 0 and s == "M" else "<td>") + str(n) + "</td>"
                    for i, n in enumerate(nums)
                )
            out.append("".join(row) + "</tr>")
        out.append("</tbody>")
    out.append("</table></div></details></article>")
    return "\n".join(out)


def macro(root, vals):
    with (root / "comparison.csv").open(encoding="utf-8-sig") as fp:
        records = {r["dataset"]: r for r in csv.DictReader(fp)}
    for g in ("U", "M"):
        for m in (MR, OP, "TimeRCD"):
            row = ["单变量" if g == "U" else "多变量", NAMES[m]]
            for k in METRICS:
                vs = [D(vals[k, m][i]) for i in SPANS[g]]
                if m == MR:
                    vs = [
                        D(records[DATASETS[i]][k.replace("F1-T", "F1_T") + "_MR_percent"])
                        for i in SPANS[g]
                    ]
                    assert all(
                        v.quantize(Q, rounding=ROUND_HALF_UP) == D(vals[k, m][i])
                        for v, i in zip(vs, SPANS[g])
                    )
                row.append(str(mean(vs).quantize(Q, rounding=ROUND_HALF_UP)))
            yield row


def mkhtml(root, vals):
    out = [
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        "<title>TimeRCD 论文协议 · MR-TRACE(ZS) 评测</title><style>"
        + STYLE
        + "</style></head><body><main>",
        '<header><p>TimeRCD 论文协议　/　19K CHECKPOINT　<a href="paired/index.html">单变量排名反转分析 ↗</a>　<a href="../speed/index.html">推理耗时与参数量 ↗</a></p><h1>MR-TRACE(ZS) 在 16 个数据来源上的异常检测表现</h1></header>',
        '<nav aria-label="对比组">'
        + "".join(
            f'<button aria-controls="view-{q}" aria-pressed="{str(q == "all").lower()}" data-view="{q}">{title}</button>'
            for q, (title, _) in VIEWS.items()
        )
        + "</nav>",
    ]
    out.extend(html_table(v, vals) for v in VIEWS)
    out.append(
        '<div class="macro"><h2>三个主要方法的来源等权均值（%）</h2><div class="scroll"><table><thead>'
        + hrow("th", ["分组", "方法", *(k + " ↑" for k in METRICS)])
        + "</thead>"
    )
    for j, row in enumerate(macro(root, vals)):
        if j % 3 == 0:
            out.append("<tbody>")
        out.append(hrow("td", row))
        if j % 3 == 2:
            out.append("</tbody>")
    out.append(
        "</table></div><p>单变量和多变量分别对 11 和 5 个来源取平均。MR-TRACE(ZS) 使用未舍入分数，另外两种方法使用论文展示值。该均值不等于 TSB-AD 整文件榜单成绩。</p></div>"
    )
    out.append(
        "<section><h2>来源与计分说明</h2>"
        + "".join("<p>" + t + "</p>" for t in NOTES)
        + "</section>"
    )
    out.append(
        f'<footer><a href="{READING[0]}">TimeRCD 表 1</a>　·　<a href="{READING[1]}">Opus 4.8 Loop 表 2</a>　·　<a href="{READING[2]}">TimeRCD 评分程序</a><span class="noprint">　·　<a href="scores.csv">全部成绩</a>　·　<a href="rank_counts.csv">名次明细</a>　·　<a href="paper_disagreements.csv">IForest 原值差异</a>　·　<a href="per_file.csv">MR-TRACE 逐文件结果</a></span></footer>'
    )
    out.append("""</main><script>
function selectGroup(key){
  if(!document.getElementById('view-'+key))key='all';
  document.querySelectorAll('article').forEach(p=>p.hidden=p.id!=='view-'+key);
  document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===key?'true':'false'));
}
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{location.hash=b.dataset.view;selectGroup(b.dataset.view)});
window.addEventListener('hashchange',()=>selectGroup(location.hash.slice(1)));selectGroup(location.hash.slice(1));
</script></body></html>""")
    return "\n".join(out) + "\n"


def mkmd(root, vals):
    out = [
        "# MR-TRACE(ZS) · TimeRCD 论文协议",
        "",
        "[单页 PDF](TimeRCD-Table1.pdf) · [交互式 HTML（下载后打开）](TimeRCD-Table1.html) · [全部分数](scores.csv) · [U/M 与总排名](rank_counts.csv) · [逐文件指标](per_file.csv)",
        "",
        "表中包含 TimeRCD 表 1 的全部 15 种方法、Opus 4.8 Loop 和 MR-TRACE(ZS)。每组总计按 16 个来源计算。**粗体**、<ins>下划线</ins>、*斜体*依次表示第一、第二、第三名。",
        "",
    ]
    methods = METHODS
    rank = ranks(vals, methods)
    for k in METRICS:
        out.extend(
            [
                "## " + k + " ↑",
                "",
                "| Model | " + " | ".join(DATASETS) + " | Total 1st | Total 2nd | Total 3rd |",
                "|:--|" + "--:|" * 19,
            ]
        )
        for m in methods:
            vs = [style(v, rank[k, m][i], False) for i, v in enumerate(vals[k, m])]
            out.append(
                "| " + " | ".join([NAMES[m], *vs, *map(str, totals(rank, k, m, "Total"))]) + " |"
            )
        out.append("")
    out.extend(
        [
            "## 三个主要方法的来源等权均值（%）",
            "",
            "| 分组 | 方法 | " + " | ".join(k + " ↑" for k in METRICS) + " |",
            "|:--|:--|" + "--:|" * 4,
        ]
    )
    out.extend("| " + " | ".join(r) + " |" for r in macro(root, vals))
    out.extend(
        [
            "",
            "MR-TRACE(ZS) 使用未舍入数值。另两种方法对各来源的论文展示值取均值。",
            "",
            "## 计分说明",
            "",
        ]
    )
    out.extend("- " + s for s in NOTES)
    out.extend(
        [
            "",
            f"[TimeRCD 表 1]({READING[0]}) · [Opus 4.8 Loop 表 2]({READING[1]}) · [TimeRCD 评分程序]({READING[2]}) · [IForest 64 项原值差异](paper_disagreements.csv)",
            "",
        ]
    )
    return "\n".join(out)


def main(root):
    vals = load(root)
    with (root / "rank_counts.csv").open("w", encoding="utf8", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(
            [
                "view",
                "metric",
                "method",
                *[f"{g}_{r}" for g in SPANS for r in ["1st", "2nd", "3rd"]],
            ]
        )
        for view, (_, methods) in VIEWS.items():
            rank = ranks(vals, methods)
            for k in METRICS:
                for m in methods:
                    count = {g: totals(rank, k, m, g) for g in SPANS}
                    assert all(x + y == z for x, y, z in zip(*count.values()))
                    w.writerow([view, k, m, *sum(count.values(), [])])
    print(list(macro(root, vals)))
    for f, s in [
        ("TimeRCD-Table1.html", mkhtml(root, vals)),
        ("TimeRCD-Table1.md", mkmd(root, vals)),
    ]:
        (root / f).write_text(s, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    main(p.parse_args().root)
