# MR-TRACE(ZS) 与 TimeRCD 的零样本异常检测结果

TimeRCD 论文协议。同一指标下，单变量和多变量数据集分别统计第一、第二名次数。粗体表示第一名，下划线表示第二名。

## Univariate Datasets

| Metric | Model | IOPS | MGAB | NAB | NEK | Power | SED | Stock | TODS | UCR | WSD | YAHOO | Total (U) 1st | Total (U) 2nd |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Affiliation-F ↑ | TimeRCD [ICML 2026] | <ins>86.98</ins> | **74.54** | **93.81** | <ins>83.95</ins> | **85.02** | **88.99** | **41.31** | **84.86** | **84.34** | <ins>91.00</ins> | **95.94** | 8 | 3 |
| Affiliation-F ↑ | MR-TRACE(ZS) | **87.48** | <ins>70.67</ins> | <ins>93.59</ins> | **94.87** | <ins>74.22</ins> | <ins>65.16</ins> | <ins>36.48</ins> | <ins>63.61</ins> | <ins>82.85</ins> | **96.19** | <ins>81.87</ins> | 3 | 8 |
| F1-T ↑ | TimeRCD [ICML 2026] | <ins>45.39</ins> | **9.05** | <ins>50.49</ins> | <ins>76.91</ins> | **23.05** | **60.59** | **18.38** | **68.46** | **41.18** | <ins>44.13</ins> | **79.14** | 7 | 4 |
| F1-T ↑ | MR-TRACE(ZS) | **52.31** | <ins>1.46</ins> | **70.71** | **83.31** | <ins>20.65</ins> | <ins>14.08</ins> | <ins>17.23</ins> | <ins>36.02</ins> | <ins>34.26</ins> | **64.95** | <ins>35.21</ins> | 4 | 7 |
| Standard-F1 ↑ | TimeRCD [ICML 2026] | <ins>47.28</ins> | **8.63** | <ins>42.66</ins> | <ins>68.64</ins> | **23.12** | **60.85** | **19.56** | **70.02** | **33.47** | <ins>41.04</ins> | **89.05** | 7 | 4 |
| Standard-F1 ↑ | MR-TRACE(ZS) | **52.74** | <ins>1.36</ins> | **65.64** | **89.58** | <ins>20.67</ins> | <ins>12.46</ins> | <ins>18.59</ins> | <ins>42.53</ins> | <ins>26.82</ins> | **66.56** | <ins>34.21</ins> | 4 | 7 |
| VUS-PR ↑ | TimeRCD [ICML 2026] | <ins>42.98</ins> | **3.09** | <ins>44.65</ins> | <ins>71.13</ins> | <ins>14.63</ins> | **69.86** | <ins>72.73</ins> | **91.67** | **27.48** | <ins>29.95</ins> | **87.88** | 5 | 6 |
| VUS-PR ↑ | MR-TRACE(ZS) | **49.20** | <ins>0.64</ins> | **69.64** | **93.54** | **15.93** | <ins>13.54</ins> | **73.57** | <ins>72.91</ins> | <ins>23.96</ins> | **65.08** | <ins>57.44</ins> | 6 | 5 |

## Multivariate Datasets

| Metric | Model | MSL | PSM | SMAP | SMD | SWaT | Total (M) 1st | Total (M) 2nd |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Affiliation-F ↑ | TimeRCD [ICML 2026] | <ins>84.66</ins> | **82.31** | <ins>86.01</ins> | **91.75** | **69.43** | 3 | 2 |
| Affiliation-F ↑ | MR-TRACE(ZS) | **96.05** | <ins>63.60</ins> | **90.88** | <ins>84.90</ins> | <ins>69.06</ins> | 2 | 3 |
| F1-T ↑ | TimeRCD [ICML 2026] | <ins>43.67</ins> | <ins>43.86</ins> | <ins>35.82</ins> | **55.96** | <ins>35.47</ins> | 1 | 4 |
| F1-T ↑ | MR-TRACE(ZS) | **79.53** | **44.52** | **71.69** | <ins>49.93</ins> | **50.31** | 4 | 1 |
| Standard-F1 ↑ | TimeRCD [ICML 2026] | <ins>34.48</ins> | <ins>28.25</ins> | <ins>25.36</ins> | <ins>53.82</ins> | <ins>34.44</ins> | 0 | 5 |
| Standard-F1 ↑ | MR-TRACE(ZS) | **73.13** | **42.32** | **66.59** | **58.95** | **45.86** | 5 | 0 |
| VUS-PR ↑ | TimeRCD [ICML 2026] | <ins>23.41</ins> | <ins>21.69</ins> | <ins>19.68</ins> | **46.70** | <ins>18.47</ins> | 1 | 4 |
| VUS-PR ↑ | MR-TRACE(ZS) | **72.41** | **27.44** | **63.54** | <ins>40.46</ins> | **32.29** | 4 | 1 |

## 各来源等权均值（%）

| 分组 | 方法 | Affiliation-F ↑ | F1-T ↑ | Standard-F1 ↑ | VUS-PR ↑ |
|:--|:--|--:|--:|--:|--:|
| 单变量 | TimeRCD [ICML 2026] | **82.79** | **46.98** | **45.85** | **50.55** |
| 单变量 | MR-TRACE(ZS) | 77.00 | 39.11 | 39.20 | 48.68 |
| 多变量 | TimeRCD [ICML 2026] | **82.83** | 42.96 | 35.27 | 25.99 |
| 多变量 | MR-TRACE(ZS) | 80.90 | **59.20** | **57.37** | **47.23** |

同一 19k 权重和相同评测文件下，单变量 VUS-PR 从 41.24% 提高到 48.68%（+7.44 个百分点），多变量从 45.41% 提高到 47.23%（+1.82 个百分点）。

与论文值相比，MR-TRACE(ZS) 的 VUS-PR 在 6/11 个单变量来源与 4/5 个多变量来源上领先。单变量落差最大的是 SED（13.54% 对 69.86%），多变量仅 SMD 落后（40.46% 对 46.70%）。

## 计分说明

- 四项指标均以百分数表示，越高越好。按论文公布精度保留两位小数后比较。两者相同时均计第一，不计第二。缺失项用 — 表示，该数据集在对应指标中不计名次。
- TimeRCD 一行采用论文表 1 原值。MR-TRACE(ZS) 使用第 19,000 步冻结权重。先移除含缺失值的行，按文件名中的 <code>_tr_</code> 长度去除前缀，再对剩余序列推理和评分。每个数据集内的有效文件等权。
- 协议共登记 700 条单变量序列和 68 条多变量序列。NEK 的 277 号及 YAHOO 的 574、586、615、667、789 号在评分段内没有正例，计算均值时排除。这两个数据集的分母分别为 8 和 254，完整评测共计 694 条单变量序列和 68 条多变量序列。
- 本地发行版的文件数量符合论文表 8、9。NAB、UCR、WSD、YAHOO 的平均全长与论文略有差异，无法确认单变量文件版本完全一致。五个多变量来源的平均全长均与论文相符。
- 另列来源等权均值，每个数据集权重相同。TimeRCD 均值由论文展示的两位小数计算。两个均值均为补充统计，不能与 TSB-AD 整文件分数直接比较。

[TimeRCD 论文 · 表 1](https://proceedings.mlr.press/v306/lan26b.html) · [TimeRCD 评分代码 · 768bb4e](https://github.com/thu-sail-lab/Time-RCD/tree/768bb4e2b019280bd47eb116ef976ca1b8360b0f)

## Reproduction

[One-page PDF](TimeRCD-Table1.pdf) · [Per-dataset percentages](comparison.csv) · [Per-file metrics, 0–1](per_file.csv) · [HTML table for local viewing](TimeRCD-Table1.html) · [Runner](run_timercd.py)

From the repository root, use the published 19k checkpoint with a fresh output directory. Use `--smoke-test` for three files, including one all-negative suffix. The manifest is checked against the evaluated 768-file release.

```bash
python -m pip install -e '.[benchmarks]'
python -m shifted_attention.evaluation prepare --data benchmarks --assets tsad
python docs/timercd/run_timercd.py --data benchmarks --checkpoint models/MR-TRACE-19k.pt --output results/timercd-19k-v2 --device cuda
```

The reported run used six H100 GPUs for prediction and separate CPU workers for the TimeRCD fast metric grids. All 768 predictions passed hash and length checks. We also verified all four main metrics against the unmodified author functions on four complete suffixes. The single-process reproduction script uses the author functions directly. Hardware, batch geometry and numerical precision can affect the final decimals.
