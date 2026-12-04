<h1 align="center">
  <img src="docs/assets/hero-overview.svg" width="100%"
       alt="ClinVar HearingLoss ML v2 在 167 个连通分量基因群上开展耳聋变异致病性评估：未见基因留出 ROC-AUC 达 0.9971，合并内层 OOF Mondrian R90 校准提升错义召回率 +7.03 个百分点，并在 SHA-256 封存的 957 个 ClinVar 前瞻变异上达 0.9870 ROC-AUC。" />
</h1>

<p align="center">
  <a href="https://github.com/NingyuSUN/clinvar-hearingloss-ml/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/NingyuSUN/clinvar-hearingloss-ml/ci.yml?branch=main&amp;label=CI&amp;labelColor=03522D&amp;style=flat-square" alt="Repository checks" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/Python-3.12-197A56?labelColor=03522D&amp;style=flat-square" alt="Python 3.12" /></a>
  <a href="v2/docs/PROTOCOL.md"><img src="https://img.shields.io/badge/protocol-4--stage_seal-03522D?labelColor=03522D&amp;style=flat-square" alt="4-stage zero-leakage protocol" /></a>
  <a href="v2/receipts/prediction_seal.json"><img src="https://img.shields.io/badge/predictions-SHA--256-197A56?labelColor=03522D&amp;style=flat-square" alt="SHA-256 prediction seal" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-212427?labelColor=03522D&amp;style=flat-square" alt="MIT license" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong> · <a href="#核心结论">核心结论</a> · <a href="#30-秒快速验证">30 秒快速验证</a> · <a href="#v2-方法架构">方法架构</a> · <a href="v2/reports/RESULTS.zh-CN.md">完整中文报告</a> · <a href="docs/LIMITATIONS.md">局限性</a>
</p>

普通随机行拆分会让胚系致病性分类器直接记忆高频致病基因（在跨越 **167** 个连通分量基因群的 **7,125** 个 `GRCh38` 耳聋变异上，随机拆分 `ROC-AUC` 为 **0.996**，严格留出基因群后降至 **0.930**）。**ClinVar HearingLoss ML (`v2`)** 通过连通分量基因留出、合并内层 OOF Mondrian `R90` 概率校准、带显式缺失标记对照的基础模型正交解耦以及标签合并前的 SHA-256 预测封存，在未见基因群上达到 **0.9971** `ROC-AUC`（纯开源模型 **0.9960**），并在零 `VariationID` 与零坐标重叠的 **957 个 `ClinVar 2026-11` 新确证前瞻变异**上达到 **0.9870 ROC-AUC**。

## 核心结论

| 评估分支 | 核验结果 `[95% 基因群置信区间]` | 队列设计与对照说明 |
|---|---|---|
| **时间前瞻外部验证（Pillar 3）** | **0.9870** ROC-AUC `[0.9608, 0.9956]`，召回率 **98.11%** | 开源模型（`Full_Open_v2`）在 **957** 个快照后新确证变异上的零泄漏表现（`≥2★` 高置信子集 `n = 268`：**0.9954** `[0.9875, 1.0000]`） |
| **时间前瞻 + 基因留出严格路由** | **0.9816** ROC-AUC `[0.9557, 0.9918]`（编码区 **+0.0926** ΔAUC） | 已知面板基因新变异（`n = 920`）仅由训练与校准期完全排除该基因群的外层折评分；编码非截短子集 `0.9639` vs `0.8713` |
| **正交基础模型阶梯（Pillar 2）** | **0.9971** ROC-AUC `[0.9958, 0.9984]`（开源：**0.9960**） | 基因留出 `7,125` 变异（`167` 基因群）；纯 `AlphaGenome` 剪接轨道在 `2,725` 个非错义 SNV 上提升 **+0.0114**，`ESM-1v/2`（**+0.0107**）与 `AlphaMissense`（**+0.0103**）驱动 `1,328` 个错义变异 |
| **错义 `R90` 召回率修复（Pillar 1）** | **93.41%** 召回率（**+7.03 pp**，漏检 **126 → 61**，`AUC 0.9908`） | 相同 `Repro18 + ESM-1v` 特征；5 折合并内层 OOF Platt + 簇均衡 Mondrian `R90`（内层错义基因群中位数 `109` vs `2`；编码非截短召回率 **73.10% → 92.32%**） |
| **坐标锁定比较基因组学（`Repro18`）** | **0.9858** ROC-AUC `[0.9800, 0.9929]`（**+0.0290** ΔAUC） | 以官方 UCSC `phyloP100way` + `phastCons100way` 替代已下线的 Ensembl v116 保守性字段，100% 解锁新变异 CLI 推理 |
| **跨基因共享泄漏基线审计（`v1`）** | 随机拆分 **0.996** vs 基因群留出 **0.930** ROC-AUC | 在完全相同的 18 特征基线上量化基因记忆膨胀效应（编码非截短子集基因留出为 `0.815`） |

全部置信区间均采用 2,000 次整基因群配对聚类自助法（`seed = 0`）。二分类真值仅纳入已解决的 ClinVar `P/LP` 与 `B/LB` 判读（剔除 VUS 与冲突记录）；详见 [v2/reports/RESULTS.zh-CN.md](v2/reports/RESULTS.zh-CN.md) 与 [docs/LIMITATIONS.md](docs/LIMITATIONS.md)。

<details>
<summary>展开查看 Pillar 1–3 核心结果图表（时间前瞻分层验证、基础模型正交解耦阶梯与 R90 悖论修复）</summary>

![ClinVar 2026-11 时间前瞻验证按评审星级、分子后果与基因场景分层结果](v2/reports/figures/fig3_pillar3_prospective_validation.png)
![基础模型正交解耦阶梯](v2/reports/figures/fig2_pillar2_orthogonal_foundation_ladder.png)
![合并内层 OOF Mondrian R90 校准解决 ESM-1v 召回率下降悖论](v2/reports/figures/fig1_pillar1_r90_paradox_resolution.png)

</details>

## 30 秒快速验证

使用 `v2/predict_v2.py` 对仓库内置的 10 个已注释前瞻变异执行离线校准评分（启动时自动校验 `bundle_manifest_v2.json` 权重 SHA-256），并运行全套契约与公开制品核验：

```bash
pip install -r requirements.txt -r predict/requirements-inference.txt pytest requests pyyaml
python v2/predict_v2.py \
  --preannotated-matrix v2/data/processed/prospective_v2_modeling_matrix.csv.gz \
  --limit 10 --bundle v2/models/bundle_v2 --output demo_calibrated_out/
python -m pytest tests -q && python -m pytest v2/tests -q && python tools/validate_public_artifacts.py
```

预期终端输出（同时生成含基因留出路由、校准概率、Mondrian `R90` 阈值与输出文件 SHA-256 清单的 `demo_calibrated_out/{predictions_v2_summary.csv,predictions_v2.jsonl,run_manifest_v2.json}`）：

```text
{"status": "PREDICT_V2_OK", "rows": 10, "output": "demo_calibrated_out"}
160 passed, 7 skipped
6 passed
validate_public_artifacts: OK (summary keys=['pooled_headline', 'pooled_missense', 'review_status_sensitivity', 'split_gap'], 26 result CSVs, LF line endings, manifest hash well-formed, private-path hygiene clean)
```

<details>
<summary>全新 <code>GRCh38</code> 变异实时注释推理与冻结缓存 <code>v1</code> 回放命令</summary>

```bash
# 对全新 GRCh38 变异执行实时注释与校准评分（CSV 列：variant_id,assembly,chrom,pos,ref,alt）
python v2/predict_v2.py --input my_variants.csv --bundle v2/models/bundle_v2 --output live_calibrated_out/

# v1 五模型冻结缓存确定性回放与 ESM 错义 2x2 合成单测套件
make predict-demo
PYTHONPATH=src:experiments/esm_missense_2x2 python -m unittest discover -s experiments/esm_missense_2x2 -p 'test_*.py'
```

可选 `--alphamissense-tsv`、`--plm-scores` 与 `--api-key` 参数说明见 [v2/README.zh-CN.md](v2/README.zh-CN.md)；旧版缓存推理说明见 [docs/predict.md](docs/predict.md)。

</details>

## `v2` 方法架构

| 阶段 | 代码模块与核心制品 | 零泄漏与统计校准契约 |
|---|---|---|
| **1. 连通分量基因群留出** | [`src/`](src/)、[`docs/methods.md`](docs/methods.md) | 按 `GeneSymbol` 共现连通图将多基因重叠注释整体归入 **167** 个互斥基因群，杜绝跨外层折同基因座泄漏；`Repro18` 精确绑定 `GRCh38` UCSC `phyloP100way` + `phastCons100way`。 |
| **2. Pillar 1 · 内层 OOF Mondrian `R90`** | [`v2/docs/PROTOCOL.md`](v2/docs/PROTOCOL.md)、[`experiments/esm_missense_2x2/`](experiments/esm_missense_2x2/README.md) | 贪心单折内层切分使 `40/50` 个验证集仅含 `2` 个错义基因群（受 `GJB2` 极端 LLR 偏移主导）。在外层训练集内合并 5 折内层 OOF（中位数 `109` 个错义基因群）拟合后果分层 Platt 与 50/50 变异–基因簇 Mondrian 分位数，在不触碰任何测试基因的前提下修复错义召回率（**+7.03 pp**，`ECE = 0.0065`）。 |
| **3. Pillar 2 · 可用性受控模型阶梯** | [`v2/results/pillar2_ladder_metrics.csv`](v2/results/pillar2_ladder_metrics.csv)、[`docs/plm_results.md`](docs/plm_results.md) | 为每条基础模型轨道（`GPN-Star`、`ESM-1v/2`、纯 `AlphaGenome` `SPLICE_SITES`、`AlphaMissense`、复合 `AVI`）配对二值 `*_FlagOnly` 标记，并在 `4,050` 个 100% 全覆盖公共 SNV 上评估（显式拆分 `AG_Splice + AM` `0.9934` 优于预混合 `AVI` `0.9903`）。 |
| **4. Pillar 3 · 密码学时间封存与 CLI** | [`v2/receipts/prediction_seal.json`](v2/receipts/prediction_seal.json)、[`v2/predict_v2.py`](v2/predict_v2.py) | 严格剔除开发集全部 `8,056` 个 `VariationID` 与 `7,125` 个基因组坐标，修复 gnomAD v4 `"Variant not found"` 未观测罕见等位基因保留协议（`957/961` 完整保留），经 `protocol_freeze → prediction_seal → summary_v2` 哈希链封存预测后合并真值。 |

## 文档与数据制品导航

| 资源类别 | 入口链接 |
|---|---|
| `v2` 导览与确证结果报告 | [v2 中文导览](v2/README.zh-CN.md) · [中文完整报告](v2/reports/RESULTS.zh-CN.md) · [English Results](v2/reports/RESULTS.md) · [机器可读汇总 JSON](v2/results/summary_v2.json) |
| 模型卡片与预注册协议 | [校准版 `v2` 模型卡片](v2/MODEL_CARD.md) · [基线模型卡片](MODEL_CARD.md) · [预注册协议与公式](v2/docs/PROTOCOL.md) |
| 密码学回执与模型包清单 | [协议冻结回执](v2/receipts/protocol_freeze.json) · [预测封存回执](v2/receipts/prediction_seal.json) · [模型权重清单](v2/models/bundle_v2/bundle_manifest_v2.json) |
| 基线分析与专题子实验 | [队列与特征说明](docs/data.md) · [SHAP 归因分析](docs/shap.md) · [ESM 错义 2×2 实验包](experiments/esm_missense_2x2/README.md) |
| 方法学边界与引用信息 | [ACMG 证据重叠与适用边界 (`docs/LIMITATIONS.md`)](docs/LIMITATIONS.md) · [English README](README.md) · [CITATION.cff](CITATION.cff) |

**仅限非临床科研用途：** 本仓库为统计遗传学与机器学习方法学基准，并非临床诊断器械或独立 ACMG/AMP 判读服务；AlphaGenome 相关注释仅反映非临床科研条款下的分子效应预测。代码采用 [MIT 许可证](LICENSE)，上游公共数据库遵循各自原始许可条款（[v2/README.zh-CN.md](v2/README.zh-CN.md)）。作者：Ningyu Sun 与 [Max Cao](https://github.com/Max-Cao-0105)（[CITATION.cff](CITATION.cff)）。
