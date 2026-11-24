# 遗传性耳聋变异致病性分类：跨基因泛化、基础模型正交解耦与 ClinVar 时间前瞻验证

**语言 / Language**: [English](README.md) | **简体中文**

[![Repository checks](https://github.com/NingyuSUN/clinvar-hearingloss-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/NingyuSUN/clinvar-hearingloss-ml/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## 作者

Ningyu SUN 与 Max CAO

Max CAO: [@Max-Cao-0105](https://github.com/Max-Cao-0105)。

> **研究边界声明**：本仓库为统计遗传学与机器学习方法学基准研究，**并非**临床诊断器械、医疗决策支持系统或独立的 ACMG/AMP 判读服务。涉及 AlphaGenome 的注释仅代表预测的分子/功能效应，严格遵循非临床科研条款。

---

## 1. 研究概览与核心结论

**胚系致病性分类器在训练期完全留出的耳聋基因以及快照后新确证的前瞻变异上泛化表现如何？进化保守性、DNA 语言模型、剪接预测模型与蛋白质语言模型各自贡献了哪部分独立信号？**

本研究围绕 `GRCh38` 参考基因组上 ClinVar 评审星级 ≥1 星的遗传性耳聋变异展开：在包含 **167 个连通分量基因群、7,125 个变异**的冻结开发快照（含 `148` 个基因群的 `3,121` 个编码非截短变异、`135` 个基因群的 `1,328` 个单氨基酸错义变异）上完成严谨的基因群留出评估、正交消融与概率校准，并进一步在**零 `VariationID` 与零基因组坐标重叠的 `ClinVar 2026-11` 新确证前瞻队列（跨越 120 个基因群的 957 个变异，其中 ≥2 星高置信变异 268 个）**上完成锁定的外部验证。

| 评估维度 | 队列 / 对照设计 | 核心指标 `[95% 基因群置信区间]` |
|---|---|---|
| **跨基因泄漏差距** | 普通随机行拆分 vs. 基因群留出基线 (`N = 7,125`) | `0.996 [0.994, 0.998]` vs. `0.930 [0.892, 0.974]` |
| **可复现比较基因组学** | 坐标锁定的 UCSC `phyloP100way` + `phastCons100way` (`Repro18`) vs. 历史保守性列 | **`0.9858 [0.9800, 0.9929]`**（`ΔAUC = +0.0290 [+0.0114, +0.0427]`）；100% 解锁实时新变异 CLI 推理 |
| **正交基础模型阶梯** | `Repro18` + `GPN-Star` + `AlphaMissense` (`Full_Open_v2`) / + `ESM-1v/2` + `AlphaGenome` (`Full_AllTracks_v2`) | **`0.9960 [0.9941, 0.9977]`** (`ECE = 0.0086`) / **`0.9971 [0.9958, 0.9984]`** (`ECE = 0.0069`) |
| **概率校准与 `R90` 召回率修复** | 5 折内层交叉拟合合并 OOF Platt + Mondrian 共形 `R90`（内层错义基因群中位数 `109` vs. `2`） | 错义 `AUC = 0.9908`、`Recall = 93.41%`（**`+7.03 pp [+4.89, +9.58]`**，`FN: 126 → 61`，`ECE = 0.0065`）；编码非截短召回率 `73.10% → 92.32%`（**`+19.21 pp`**） |
| **`ClinVar 2026-11` 时间前瞻验证** | 零泄漏快照后外部验证（全集 `N = 957`；≥2 星 `N = 268`；编码非截短 `N = 208`） | 全集 **`AUC = 0.9870 [0.9608, 0.9956]`**（`Recall = 98.11%`）；≥2 星 **`0.9954 [0.9875, 1.0000]`**；基因留出路由下编码非截短较 18 特征基线 **`ΔAUC = +0.0926 [+0.0418, +0.1346]`** |

全部区间均基于 2,000 次整基因群配对聚类自助法（`seed = 0`）计算；预注册协议、盲法特征清单及封存预测文件均通过端到端 SHA-256 哈希链校验（`v2/receipts/protocol_freeze.json` → `v2/receipts/prediction_seal.json` → `v2/results/summary_v2.json`）。

---

## 2. 基因群留出泛化与可复现进化保守性

当同一基因的不同变异同时出现在训练集和测试集中（随机行拆分），18 特征 XGBoost 模型的 `ROC-AUC` 高达 `0.996 [0.994, 0.998]`；按 `GeneSymbol` 共现连通分量严格留出整组基因后（[方法学](docs/methods.md) · [统计修订](docs/statistical_revision.md)），初始基线 `AUC` 降至 `0.930 [0.892, 0.974]`（编码非截短子集 `0.815 [0.702, 0.920]`），直接量化了基因记忆效应。

进一步的数据溯源审计（[`v2/receipts/m0_provenance_audit.json`](v2/receipts/m0_provenance_audit.json)）解决了阻碍实时新变异推理的两项上游工程瓶颈：
1. **坐标精确锁定的 UCSC 100 脊椎动物保守性（`Repro18`）：** Ensembl REST v116（`/vep/human/region`）已下线历史 `Conservation=1` 插件输出字段。采用官方 `GRCh38` UCSC `phyloP100way` 与 `phastCons100way` 轨道替代后（全部 `7,125` 个变异覆盖率 100%），经校准的 18 特征基因留出 `ROC-AUC` 从 `0.9568 [0.9398, 0.9801]` 提升至 **`0.9858 [0.9800, 0.9929]`**（`ΔAUC = +0.0290 [+0.0114, +0.0427]`；单列 `phyloP100way` 对照同样达 `0.9861`），并在独立 CLI `v2/predict_v2.py` 中 100% 解锁全部开源模型。
2. **gnomAD v4 GraphQL 未观测等位基因协议修复：** 针对 gnomAD v4 中未观测到的罕见变异，官方 GraphQL 接口返回 `{"errors": [{"message": "Variant not found"}], "data": {"variant": null}}`。精确区分 `"Variant not found"` 与真实接口错误后，罕见致病前瞻变异得以完整保留为 `NOT_IN_GNOMAD_R4`（`961` 个前瞻候选变异最终完整保留 `957` 个，保留率 `99.58%`）。

---

## 3. 预训练基因组与蛋白质基础模型正交解耦阶梯

为消除混合后果队列中“特征非空标记本身区分变异类型”的混杂效应（[PLM 分析](docs/plm_results.md)），并为拆解复合 `AVI` 中混合的剪接调控与错义蛋白信号，所有基础模型特征均配对显式可用性标记对照（`*_FlagOnly`），同时在 100% 全覆盖的公共 SNV 队列（`4,050` 个 SNV = `2,725` 个非错义剪接/同义 SNV + `1,325` 个错义 SNV；总计 `1,328` 个已评分错义变异）上评估（[完整数据表](v2/reports/RESULTS.zh-CN.md)）：

![基础模型正交解耦阶梯](v2/reports/figures/fig2_pillar2_orthogonal_foundation_ladder.png)

| 分层校准模型组 | 主队列 (`N = 7,125`) | 公共 SNV (`N = 4,050`) | 非错义 SNV (`N = 2,725`) | 已评分错义 (`N = 1,328`) |
|---|---|---|---|---|
| `Original18_Calibrated`（历史保守性列） | `0.9568 [0.9398, 0.9801]` | `0.8802 [0.8324, 0.9437]` | `0.9555 [0.9341, 0.9769]` | `0.9742 [0.9597, 0.9852]` |
| `Repro18_Calibrated` (`phyloP100way` + `phastCons100way`) | `0.9858 [0.9800, 0.9929]` | `0.9678 [0.9541, 0.9827]` | `0.9782 [0.9664, 0.9891]` | `0.9781 [0.9686, 0.9859]` |
| `Repro18 + GPN-Star`（三演化支 DNA-LM） | `0.9957 [0.9938, 0.9975]` | `0.9928 [0.9890, 0.9958]` | `0.9925 [0.9874, 0.9971]` | `0.9878 [0.9814, 0.9931]` |
| `Repro18 + ESM-1v / ESM-2`（零样本蛋白模型） | `0.9937 [0.9906, 0.9966]` | `0.9885 [0.9816, 0.9939]` | `0.9870 [0.9779, 0.9942]` | `0.9888 [0.9825, 0.9936]` |
| `Repro18 + Pure AlphaGenome SPLICE_SITES` | `0.9881 [0.9827, 0.9943]` | `0.9730 [0.9606, 0.9866]` | **`0.9896 [0.9819, 0.9964]`** | `0.9778 [0.9676, 0.9860]` |
| `Repro18 + AlphaMissense` | `0.9935 [0.9903, 0.9964]` | `0.9880 [0.9809, 0.9935]` | `0.9867 [0.9775, 0.9940]` | **`0.9884 [0.9820, 0.9932]`** |
| `Repro18 + AG Splice + AlphaMissense`（显式解耦） | `0.9961 [0.9941, 0.9978]` | **`0.9934 [0.9893, 0.9967]`** | `0.9954 [0.9904, 0.9994]` | `0.9880 [0.9817, 0.9933]` |
| `Repro18 + Composite AVI`（预混合分数） | `0.9947 [0.9918, 0.9972]` | `0.9903 [0.9846, 0.9951]` | `0.9938 [0.9871, 0.9986]` | `0.9873 [0.9811, 0.9924]` |
| **`Full_Open_v2_Calibrated` (`Repro18 + GPN + AM`)** | **`0.9960 [0.9941, 0.9977]`** | **`0.9935 [0.9896, 0.9963]`** | `0.9929 [0.9878, 0.9974]` | `0.9900 [0.9846, 0.9944]` |
| **`Full_AllTracks_v2_Calibrated`** | **`0.9971 [0.9958, 0.9984]`** | **`0.9957 [0.9933, 0.9979]`** | **`0.9972 [0.9943, 0.9996]`** | **`0.9902 [0.9846, 0.9949]`** |

- **`GPN-Star` 提供跨类别全域增益：** 在全部四个评估子集中均显著超越可用性标记（主队列 `+0.0097 [+0.0040, +0.0144]`；公共 SNV `+0.0248 [+0.0119, +0.0359]`）。
- **剪接轨道与错义蛋白预测器的双向解离：** 在 `2,725` 个非错义剪接/同义 SNV 上，不含任何蛋白模型的纯 `AlphaGenome` `SPLICE_SITES` 轨道提升 `AUC` 达 **`+0.0114 [+0.0054, +0.0183]`**（错义 SNV 上为 `−0.0003`）；而在 `1,328` 个错义 SNV 上，`ESM-1v/2`（超越标记 `+0.0061`；较 `Repro18` `+0.0107`）与 `AlphaMissense`（超越标记 `+0.0036`；较 `Repro18` `+0.0103`）专门驱动编码替换判别（非错义 SNV 上超越标记分别为 `−0.0001` 与 `+0.0002`）。显式拆分输入 `AG_Splice + AM`（公共 SNV `0.9934`）显著优于单一预混合 `AVI`（`0.9903`，`ΔAUC = +0.0030 [+0.0003, +0.0059]`）。

---

## 4. 合并内层 OOF 分层 Mondrian 校准：解决 `R90` 敏感度下降问题

在错义四组对照实验（[`experiments/esm_missense_2x2/`](experiments/esm_missense_2x2/README.md)）中，向仅在错义样本上训练的模型加入 `ESM-1v` 使 `ROC-AUC` 显著上升 `+0.0096 [+0.0037, +0.0165]`（`0.9766 → 0.9862`），但在验证集选定的 `R90` 阈值下**外层测试召回率反而下跌 `4.00` 个百分点**（`0.9016 → 0.8616`，漏检致病变异 `FN: 91 → 128`）。拆分审计定位了确切成因：按行均衡的贪心内层划分将样本量最大的 1–2 个基因（如 `GJB2`）集中分入 `inner_fold == 0`，导致 **`40 / 50` 个内层验证子集仅含 `2` 个错义基因群**（中位数 `2`）；紧凑缝隙连接蛋白上的极端 PLM 对数似然比推高了未校准阈值，从而漏检大型多结构域蛋白（`MYO7A`、`CDH23`、`USH2A`）中的温和致病错义变异。

通过在外层训练集内部对全部 5 个内层折执行交叉拟合（`PooledInnerOOF`），结合后果分层 Platt 校准与 50/50 变异-基因簇均衡 Mondrian 共形 `R90` 分位数（[数学定义](v2/docs/PROTOCOL.md)），内层校准覆盖的错义基因群扩展至 **`96–116` 个（中位数 `109` 个）**且严格不触碰任何外层测试基因：

![解决 ESM-1v R90 敏感度下降](v2/reports/figures/fig1_pillar1_r90_paradox_resolution.png)

- **错义召回率直接修复：** 在完全相同的 `Repro18 + ESM-1v` 特征下，合并内层 OOF Mondrian 校准将外层召回率从 `86.38%` 提升至 **`93.41%`（`+7.03 pp [+4.89, +9.58]`，漏检致病变异从 `126` 例减半至 `61` 例，`Specificity = 97.27%`，`AUC = 0.9908`，`ECE = 0.0065`）**；全轨道 `Full_AllTracks_v2` 进一步达 `AUC = 0.9934`、`Recall = 93.62%`（`FN = 59`，`FP = 8`）。
- **混合编码非截短子集（`N = 3,121`）召回率恢复：** 后果分层校准使 `Full_Open_v2_Calibrated` 的外层召回率从单折未校准基线的 `73.10%` 提升至 **`92.32%`（`+19.21 pp [+13.19, +24.31]`）**，特异度保持 `98.87%`（`ECE: 0.1001 → 0.0101`）。

---

## 5. `ClinVar 2026-11` 时间前瞻外部验证（`N = 957`）

基于最新 NCBI ClinVar（`variant_summary.txt.gz`，MD5 `7f64e1f49cf025d0f02757a621971c40`），沿用冻结的 `GRCh38` 耳聋表型与聚合标签规则，并严格剔除 `data/modeling_matrix.csv.gz` 全部 `8,056` 个 `VariationID` 及全部 `7,125` 个开发集基因组坐标后，利用开发集封存模型与锁定阈值对 `957` 个新确证变异执行零泄漏前瞻评估：

![ClinVar 2026-11 前瞻验证](v2/reports/figures/fig3_pillar3_prospective_validation.png)

| `ClinVar 2026-11` 前瞻分层 | `N` (`P/LP` / `B/LB`) | `Full_Open_v2` `ROC-AUC [95% CI]` | `AUPRC` | `Brier` | `ECE` | `Recall (R90)` | `Specificity` |
|---|---:|---|---:|---:|---:|---:|---:|
| **全部前瞻变异（`≥1★`）** | `957` (`795 / 162`) | **`0.9870 [0.9608, 0.9956]`** | `0.9962` | `0.0283` | `0.0276` | **`0.9811`** (`780/795`) | `0.7469` |
| **高置信前瞻子集（`≥2★`）** | `268` (`243 / 25`) | **`0.9954 [0.9875, 1.0000]`** | `0.9995` | `0.0315` | `0.0488` | **`0.9588`** (`233/243`) | **`0.9200`** (`23/25`) |
| **已知面板基因新变异** | `920` (`758 / 162`) | **`0.9875 [0.9604, 0.9961]`** | `0.9961` | `0.0260` | `0.0244` | **`0.9855`** (`747/758`) | `0.7469` |
| **编码非截短前瞻子集** | `208` (`116 / 92`) | **`0.9792 [0.9431, 0.9941]`** | `0.9826` | `0.0519` | `0.0398` | **`0.9138`** (`106/116`) | **`0.9565`** (`88/92`) |
| **严格错义前瞻子集** | `120` (`109 / 11`) | **`0.9049 [0.7659, 0.9866]`** | `0.9886` | `0.0570` | `0.0426` | **`0.9450`** (`103/109`) | `0.6364` |
| **全新收录耳聋基因（`16` 个基因）** | `37` (`37 / 0`) | *单类留空* | *—* | `0.0846` | `0.1082` | **`0.8919`** (`33/37`; `Repro18`: `0.9459`) | *—* |

在**严格基因留出路由模式（`HeldOutGene_Routed`）**下——即每个位于已知基因中的新变异仅由训练与校准阶段完全排除该基因群的外层折评分——`Full_Open_v2` 全集 `AUC` 达 `0.9816 [0.9557, 0.9918]`，`≥2★` 达 `0.9914 [0.9779, 0.9994]`，并在前瞻编码非截短子集上以 **`0.9639` vs. `0.8713`（`ΔAUC = +0.0926 [+0.0418, +0.1346]`）** 显著超越 18 特征校准基线。

---

## 6. 推理命令行工具、复现步骤与方法学边界

### 经概率校准的实时/离线评分工具（`v2/predict_v2.py`）

`v2/predict_v2.py` 启动时自动校验 `v2/models/bundle_v2/bundle_manifest_v2.json` 中全部模型权重与注册表的 SHA-256 哈希，对已知面板基因自动路由至基因留出折，输出校准致病概率与后果分层 Mondrian `R90` 判定（提供 `--api-key $ALPHAGENOME_API_KEY` 时可同步启用 `Full_AllTracks_v2`）：

```bash
pip install -r requirements.txt pytest requests pyyaml

# 对已注释前瞻变异表执行离线校准评分
python v2/predict_v2.py \
  --preannotated-matrix v2/data/processed/prospective_v2_modeling_matrix.csv.gz \
  --limit 10 \
  --bundle v2/models/bundle_v2 \
  --output demo_calibrated_out/

# 对全新 GRCh38 变异执行实时注释与校准评分（CSV 列：variant_id,assembly,chrom,pos,ref,alt）
python v2/predict_v2.py \
  --input my_variants.csv \
  --bundle v2/models/bundle_v2 \
  --output live_calibrated_out/
```

### 冻结缓存确定性回放（`predict/predict_variants.py`）

```bash
make predict-demo
python predict/render_variant_report.py --predictions artifacts/predict_demo/predictions.jsonl --variant-id 48
```

### 自动化验证与测试套件

```bash
python -m pytest tests -q
python -m pytest v2/tests -q
PYTHONPATH=src:experiments/esm_missense_2x2 python -m unittest discover -s experiments/esm_missense_2x2 -p 'test_*.py' -v
python tools/validate_public_artifacts.py
```

### 适用范围与局限性

- **严禁临床诊断使用：** VUS 与解读冲突变异均已从二分类真值中剔除；模型概率与基础模型分数仅反映统计规律与预测分子效应。
- **ACMG 证据部分同源性：** 人群等位基因频率（`gnomAD` `BA1`/`BS1`/`PM2`）及进化保守性（`PP3`/`BP4`）本身参与上游 ClinVar 实验室判读，已解决变异上的高判别力部分源于证据结构重叠（详见 [`docs/limitations.md`](docs/limitations.md)）。
- **文档导航：** [完整中文结果报告 (`v2/reports/RESULTS.zh-CN.md`)](v2/reports/RESULTS.zh-CN.md) · [英文完整结果报告 (`v2/reports/RESULTS.md`)](v2/reports/RESULTS.md) · [预注册协议 (`v2/docs/PROTOCOL.md`)](v2/docs/PROTOCOL.md) · [基线方法 (`docs/methods.md`)](docs/methods.md) · [SHAP 归因 (`docs/shap.md`)](docs/shap.md) · [错义四组实验包 (`experiments/esm_missense_2x2/`)](experiments/esm_missense_2x2/README.md) · [项目状态 (`PROJECT_STATUS.md`)](PROJECT_STATUS.md) · [缓存基线模型卡片 (`MODEL_CARD.md`)](MODEL_CARD.md) · [校准模型卡片 (`v2/MODEL_CARD.md`)](v2/MODEL_CARD.md)。
