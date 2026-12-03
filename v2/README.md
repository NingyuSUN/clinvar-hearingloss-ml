# ClinVar HearingLoss v2: Calibrated Gene-Held-Out & Prospective Variant Pathogenicity Framework

**Language / 语言**: **English** | [简体中文](README.zh-CN.md)

[![Protocol: Zero-Leakage 4-Stage Seal](https://img.shields.io/badge/Protocol-HLV2--ZERO--LEAKAGE--2026--11--20-1b9e77)](docs/PROTOCOL.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](pyproject.toml)

> **Research Use Only**: This repository is a statistical genetics and machine-learning benchmarking study. It is **not** a clinical diagnostic device, medical decision-support system, or standalone ACMG/AMP classification service. AlphaGenome-derived annotations reflect predicted molecular/functional effects only under research-only terms.

---

## Executive Summary: Four v1 Bottlenecks Resolved End-to-End

`clinvar-hearingloss-v2` upgrades ClinVar HearingLoss v1 (`7,125` `GRCh38` variants across `167` connected-component gene groups) under a cryptographically sealed **4-commit zero-leakage chain** (`protocol_freeze.json → prediction_seal.json → summary_v2.json`):

| Open Barrier in v1 | v2 Scientific & Engineering Resolution | Confirmatory Result `[95% Gene-Group CI]` |
|---|---|---|
| **1. `ESM-1v` `R90` Sensitivity Paradox** (`−4.00 pp` recall collapse; `40/50` inner splits had only `2` missense gene groups) | **5-Inner-Fold Cross-Fitted Consequence-Stratified Platt + Cluster-Balanced Mondrian Conformal `R90`** (`96–116`, median `109` inner missense gene groups) | Missense `ROC-AUC = 0.9908` (`Full_AllTracks`: `0.9934`), `ECE = 0.0065`, **`R90` Recall = `0.9341` (`ΔRecall = +0.0703 [+0.0489, +0.0958]`**, cutting missed P/LP from `126 → 61`) |
| **2. Opaque `ensembl_conservation`** (retired in Ensembl v116 REST, blocking 4/5 models in `predict_novel.py`) | **100% Reproducible UCSC `GRCh38` `phyloP100way` + `phastCons100way` (`Repro18`)** + gnomAD v4 `"Variant not found"` GraphQL contract fix | Headline `ROC-AUC` rises `0.9568 → 0.9858` (**`ΔAUC = +0.0290 [+0.0114, +0.0427]`**), unblocking **100%** of open-access models in `predict_v2.py` |
| **3. Entangled Foundation Models** (`AlphaGenome` mixed with `AlphaMissense` inside composite `AVI`) | **Orthogonal Ladder + Availability Controls** separating `GPN-Star`, `ESM-1v/2`, pure `AlphaGenome` `SPLICE_SITES`, `AlphaMissense`, and `AVI` | Double dissociation: pure `AG SpliceSites` adds **`+0.0114 [+0.0054, +0.0183]`** on `2,725` non-missense SNVs (`−0.0003` on missense); `AlphaMissense` (`+0.0103`) & `ESM` (`+0.0107`) drive missense; `GPN-Star` adds **`+0.0097`** headline `AUC` |
| **4. No Calibration or Prospective External Validation** | **Zero-Leakage Prospective `ClinVar 2026-11` Holdout (`N = 957` across `120` gene groups; `0` ID/coordinate overlap with v1)** | `Full_Open_v2` achieves **`ROC-AUC = 0.9870 [0.9608, 0.9956]`**, `AUPRC = 0.9962`, `Brier = 0.0283`, `Recall = 0.9811` (`≥2★` `AUC = 0.9954`; Coding Non-Truncating `AUC = 0.9792`, `Recall = 0.9138`) |

---

## Headline Visual Highlights

### 1. Resolving the `ESM-1v` `R90` Sensitivity Paradox (Pillar 1)
![Pillar 1 R90 Paradox Resolution](reports/figures/fig1_pillar1_r90_paradox_resolution.png)

### 2. Reproducible Conservation & Orthogonal Foundation Disentanglement (Pillar 2)
![Pillar 2 Foundation Model Ladder](reports/figures/fig2_pillar2_orthogonal_foundation_ladder.png)

### 3. Zero-Leakage Prospective Temporal Validation on `ClinVar 2026-11` (`N = 957`, Pillar 3)
![Pillar 3 Prospective Validation](reports/figures/fig3_pillar3_prospective_validation.png)

---

## Quick Start & Standalone Live Inference (`predict_v2.py`)

```bash
# 1. Activate reproducible Python 3.12 virtual environment (capped at 8 CPU threads)
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
source .venv/bin/activate

# 2. Score pre-annotated prospective variants offline (verifies SHA-256 model bundle integrity)
python predict_v2.py \
  --preannotated-matrix data/processed/prospective_v2_modeling_matrix.csv.gz \
  --limit 10 \
  --bundle models/bundle_v2 \
  --output demo_predictions_v2/

# 3. Score genuinely novel GRCh38 variants live (Ensembl VEP + gnomAD v4/v2.1.1 + UCSC + GPN-Star)
#    Pass --alphamissense-tsv AlphaMissense_hg38.tsv.gz to also score Full_Open_v2 on coding SNVs,
#    and --plm-scores plm_scores.csv --api-key $ALPHAGENOME_API_KEY to score Full_AllTracks_v2
python predict_v2.py \
  --input my_novel_variants.csv \
  --bundle models/bundle_v2 \
  --output live_predictions_v2/

# 4. Run full zero-leakage & artifact contract test suite
pytest -q
```

---

## Repository Architecture & Documentation Map

* [`configs/protocol_v2.yaml`](configs/protocol_v2.yaml) & [`docs/PROTOCOL.md`](docs/PROTOCOL.md) — Pre-registered 3-pillar statistical design, mathematical calibration formulas, and zero-leakage contract.
* [`reports/RESULTS.md`](reports/RESULTS.md) & [`reports/RESULTS.zh-CN.md`](reports/RESULTS.zh-CN.md) — Complete Pillar 1–3 tables, 2,000-draw paired gene-group bootstrap CIs, and prospective confusion matrices.
* [`MODEL_CARD.md`](MODEL_CARD.md) — Intended scope, bundled model specifications, and clinical/regulatory safety boundaries.
* [`receipts/`](receipts/) — Cryptographic provenance chain (`m0_provenance_audit.json`, `protocol_freeze.json`, `annotation_manifest_v2.json`, `prediction_seal.json`) plus [`public_sanitization_addendum.json`](receipts/public_sanitization_addendum.json) archiving original pre-sanitization hashes after replacing unused `v1_reference_inputs.repo_path` with `".."`.
* [`results/`](results/) — Machine-readable summary (`summary_v2.json`) and full tabular metrics/contrasts CSVs.
* [`tests/test_clinvar_v2.py`](tests/test_clinvar_v2.py) — Automated tests verifying zero `VariationID`/coordinate overlap, zero outer-fold gene leakage, SHA-256 seal integrity, `predict_v2.py` live/offline scoring, and exact JSON-to-Markdown numerical consistency.

---

## External Data Sources & Terms Notifications

This workflow queries and integrates public genomics resources in compliance with their terms of use (recorded in `.licenses/`):
* **NCBI ClinVar** (`variant_summary.txt.gz`, public domain): https://www.ncbi.nlm.nih.gov/clinvar/
* **UCSC Genome Browser** (`GRCh38` `phyloP100way` & `phastCons100way`): https://genome.ucsc.edu/conditions.html and https://genome.ucsc.edu/goldenPath/help/api.html
* **Ensembl REST API** (`GRCh38` VEP v116): https://useast.ensembl.org/index.html and https://github.com/Ensembl/ensembl-rest/wiki
* **gnomAD** (`v4.1` allele frequencies & `v2.1.1` gene constraint): https://gnomad.broadinstitute.org/policies and https://gnomad.broadinstitute.org/data#api
* **GPN-Star** (`songlab/gpn-star-scores`) & **AlphaMissense** (`AlphaMissense_hg38.tsv.gz`, CC-BY-4.0).
