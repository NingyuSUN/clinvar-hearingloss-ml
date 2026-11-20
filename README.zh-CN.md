# ClinVar HearingLoss v2：经概率校准的基因群留出与前瞻性耳聋变异致病性评估框架

**语言 / Language**: [English](README.md) | **简体中文**

[![协议：零泄漏四阶段哈希封存](https://img.shields.io/badge/Protocol-HLV2--ZERO--LEAKAGE--2026--11--20-1b9e77)](docs/PROTOCOL.md)
[![许可证：MIT](https://img.shields.io/badge/License-MIT-blue.svg)](pyproject.toml)

> **仅供科研使用声明**：本项目属于统计遗传学与机器学习方法学基准研究，**严禁**作为临床诊断器械、患者诊疗决策支持或独立的 ACMG/AMP 临床判读依据。涉及 AlphaGenome 的特征仅反映预测的分子/功能效应，严格遵循非临床科研使用条款。

---

## 核心摘要：端到端攻克 v1 四大科学工程瓶颈

`clinvar-hearingloss-v2` 在严格零泄漏的**四次 Git 提交加密哈希链**（`protocol_freeze.json → prediction_seal.json → summary_v2.json`）下，全面解决了 ClinVar HearingLoss v1（`GRCh38` 上跨越 `167` 个连通分量基因群的 `7,125` 个变异）遗留的四大核心障碍：

| v1 未解瓶颈 | v2 统计遗传与工程解决方案 | 验证性核心指标 `[95% 基因群置信区间]` |
|---|---|---|
| **1. `ESM-1v` `R90` 敏感度悖论**（外层召回率暴跌 `−4.00 pp`；`40/50` 个内层划分仅含 `2` 个错义基因群） | **5 折内层交叉拟合 + 后果分层 Platt 校准 + 聚类均衡 Mondrian 共形 `R90` 阈值**（覆盖 `96–116` 个、中位数 `109` 个内层错义基因群） | 错义 `ROC-AUC = 0.9908`（全轨道 `0.9934`），`ECE = 0.0065`，**`R90` 召回率恢复至 `0.9341`（`ΔRecall = +0.0703 [+0.0489, +0.0958]`**，漏检致病变异从 `126` 减半至 `61`） |
| **2. 黑盒 `ensembl_conservation`**（Ensembl v116 REST 已下线该字段，阻塞 `predict_novel.py` 中 4/5 模型） | **100% 可复现 UCSC `GRCh38` `phyloP100way` + `phastCons100way` (`Repro18`)** 及 gnomAD v4 `"Variant not found"` GraphQL 解析修复 | 主队列 `ROC-AUC` 从 `0.9568` 跃升至 **`0.9858`**（**`ΔAUC = +0.0290 [+0.0114, +0.0427]`**），在 `predict_v2.py` 中 100% 解锁全部开源模型实时预测 |
| **3. 基础模型信号混杂**（`AlphaGenome` 与 `AlphaMissense` 混入单一复合 `AVI` 分数） | **正交基础模型阶梯 + 显式可用性标记对照**，解耦 `GPN-Star`、`ESM-1v/2`、纯 `AlphaGenome` `SPLICE_SITES`、`AlphaMissense` 与 `AVI` | 双向解离：纯 `AG SpliceSites` 在 `2,725` 个非错义 SNV 上提升 **`+0.0114 [+0.0054, +0.0183]`**（错义上 `−0.0003`）；`AlphaMissense`（`+0.0103`）与 `ESM`（`+0.0107`）主导错义增益；`GPN-Star` 主队列超越可用性标记提升 **`+0.0097`** |
| **4. 缺乏概率校准与独立时间前瞻验证** | **零泄漏 `ClinVar 2026-11` 时间前瞻外部验证集（跨越 `120` 个基因群的 `957` 个新确证变异；与 v1 零 ID / 坐标重叠）** | `Full_Open_v2` 取得 **`ROC-AUC = 0.9870 [0.9608, 0.9956]`**，`AUPRC = 0.9962`，`Brier = 0.0283`，召回率 `0.9811`（`≥2★` 子集 `AUC = 0.9954`；编码非截短层 `AUC = 0.9792`，召回率 `0.9138`） |

---

## 核心结果可视化

### 1. 支柱一：彻底解决 `ESM-1v` `R90` 敏感度悖论与概率校准
![图 1：支柱一 R90 敏感度悖论解决](reports/figures/fig1_pillar1_r90_paradox_resolution.png)

### 2. 支柱二：可复现保守性与基因组/蛋白基础模型正交解耦
![图 2：支柱二基础模型阶梯](reports/figures/fig2_pillar2_orthogonal_foundation_ladder.png)

### 3. 支柱三：`ClinVar 2026-11` (`N = 957`) 零泄漏时间前瞻验证
![图 3：支柱三前瞻验证](reports/figures/fig3_pillar3_prospective_validation.png)

---

## 快速复现与独立 CLI 推理 (`predict_v2.py`)

```bash
# 1. 激活可复现 Python 3.12 虚拟环境（严格限制 8 线程并发）
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
source .venv/bin/activate

# 2. 离线评估已注释变异表（自动校验 models/bundle_v2 的 SHA-256 哈希完整性）
python predict_v2.py \
  --preannotated-matrix data/processed/prospective_v2_modeling_matrix.csv.gz \
  --limit 10 \
  --bundle models/bundle_v2 \
  --output demo_predictions_v2/

# 3. 实时注释并评分全新 GRCh38 变异（自动调用 Ensembl VEP + gnomAD v4/v2.1.1 + UCSC + GPN-Star）
#    若提供可选 --api-key $ALPHAGENOME_API_KEY，还将同步启用 Full_AllTracks_v2
python predict_v2.py \
  --input my_novel_variants.csv \
  --bundle models/bundle_v2 \
  --output live_predictions_v2/

# 4. 运行完整零泄漏与产物一致性自动化测试套件
pytest -q
```

---

## 仓库目录与文档导航

* [`configs/protocol_v2.yaml`](configs/protocol_v2.yaml) 与 [`docs/PROTOCOL.md`](docs/PROTOCOL.md) — 预注册三支柱实验协议、分层 Mondrian 共形校准数学定义与零泄漏机制。
* [`reports/RESULTS.zh-CN.md`](reports/RESULTS.zh-CN.md) 与 [`reports/RESULTS.md`](reports/RESULTS.md) — 支柱一至支柱三完整数据表、2,000 次基因群配对自助法置信区间及前瞻混淆矩阵。
* [`MODEL_CARD.md`](MODEL_CARD.md) — 模型规格、适用范围与临床安全边界说明。
* [`receipts/`](receipts/) — 四阶段加密溯源凭据（`m0_provenance_audit.json`、`protocol_freeze.json`、`annotation_manifest_v2.json`、`prediction_seal.json`）。
* [`results/`](results/) — 锁定汇总结果 `summary_v2.json` 及全部 CSV 指标/对比表。
* [`tests/test_clinvar_v2.py`](tests/test_clinvar_v2.py) — 验证零 ID/坐标重叠、零外层基因泄漏、哈希封存链、`predict_v2.py` 双路径推理以及 JSON 与双语文档数值完全一致的测试集。

---

## 外部基因组数据库与使用条款声明

本流程严格遵循相关公共基因组学数据库的服务条款与速率限制规范（详见 `.licenses/`）：
* **NCBI ClinVar** (`variant_summary.txt.gz`)：https://www.ncbi.nlm.nih.gov/clinvar/
* **UCSC Genome Browser** (`GRCh38` `phyloP100way` 与 `phastCons100way`)：https://genome.ucsc.edu/conditions.html 与 https://genome.ucsc.edu/goldenPath/help/api.html
* **Ensembl REST API** (`GRCh38` VEP v116)：https://useast.ensembl.org/index.html 与 https://github.com/Ensembl/ensembl-rest/wiki
* **gnomAD** (`v4.1` 等位基因频率与 `v2.1.1` 基因约束)：https://gnomad.broadinstitute.org/policies 与 https://gnomad.broadinstitute.org/data#api
* **GPN-Star** (`songlab/gpn-star-scores`) 与 **AlphaMissense** (`AlphaMissense_hg38.tsv.gz`, CC-BY-4.0)。
