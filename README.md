# Hearing-loss variant classification: gene-held-out generalization, foundation-model disentanglement, and prospective ClinVar validation

**Language / 语言**: **English** | [简体中文](README.zh-CN.md)

[![Repository checks](https://github.com/NingyuSUN/clinvar-hearingloss-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/NingyuSUN/clinvar-hearingloss-ml/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Authors

Ningyu SUN and Max CAO

Max CAO: [@Max-Cao-0105](https://github.com/Max-Cao-0105).

> **Research scope:** This repository is a statistical genetics and machine-learning benchmarking study, not a clinical diagnostic tool or standalone ACMG/AMP classification service. AlphaGenome-derived annotations represent predicted molecular/functional effects only under research-only terms.

---

## 1. Overview and headline findings

**How accurately does a germline variant classifier generalize to unseen hearing-loss genes and newly resolved prospective submissions—and how do sequence conservation, DNA language models, splicing predictors, and protein models partition that signal?**

This study evaluates germline pathogenicity classification (`Pathogenic / Likely pathogenic` vs. `Benign / Likely benign`, ClinVar review status ≥1 star on `GRCh38`) across a frozen development snapshot of **7,125 ClinVar hearing-loss variants in 167 connected-component gene groups** (`3,121` coding non-truncating variants in `148` groups; `1,328` single-residue missense variants in `135` groups) and validates locked, calibrated models prospectively on **957 newly resolved post-snapshot `ClinVar 2026-11` variants across 120 gene groups** (`268` at ≥2 stars; zero `VariationID` or genomic coordinate overlap with the development matrix).

| Benchmark dimension | Cohort / contrast | Result `[95% gene-group CI]` |
|---|---|---|
| **Cross-gene leakage gap** | Random row split vs. grouped gene-held-out baseline (`N = 7,125`) | `0.996 [0.994, 0.998]` vs. `0.930 [0.892, 0.974]` |
| **Reproducible comparative genomics** | Coordinate-pinned UCSC `phyloP100way` + `phastCons100way` (`Repro18`) vs. legacy conservation | **`0.9858 [0.9800, 0.9929]`** (`ΔAUC = +0.0290 [+0.0114, +0.0427]`); unblocks 100% live CLI inference |
| **Orthogonal foundation ladder** | `Repro18` + `GPN-Star` + `AlphaMissense` (`Full_Open_v2`) / + `ESM-1v/2` + `AlphaGenome` (`Full_AllTracks_v2`) | **`0.9960 [0.9941, 0.9977]`** (`ECE = 0.0086`) / **`0.9971 [0.9958, 0.9984]`** (`ECE = 0.0069`) |
| **Calibration & `R90` recall rescue** | 5-inner-fold pooled OOF Platt + Mondrian `R90` (`median = 109` inner missense gene groups vs. `2`) | Missense `AUC = 0.9908`, `Recall = 93.41%` (**`+7.03 pp [+4.89, +9.58]`**, `FN: 126 → 61`, `ECE = 0.0065`); coding non-truncating recall `73.10% → 92.32%` (**`+19.21 pp`**) |
| **Prospective `ClinVar 2026-11` holdout** | Zero-leakage post-snapshot validation (`N = 957`; ≥2-star `N = 268`; coding non-truncating `N = 208`) | Overall **`AUC = 0.9870 [0.9608, 0.9956]`** (`Recall = 98.11%`); ≥2-star **`0.9954 [0.9875, 1.0000]`**; held-out-gene coding non-truncating **`ΔAUC = +0.0926 [+0.0418, +0.1346]`** over 18-feature baseline |

All uncertainty intervals use 2,000 paired whole-gene-group cluster bootstrap draws (`seed = 0`). Pre-registration hashes, label-blind feature manifests, and sealed out-of-fold/prospective predictions are verified end to end (`v2/receipts/protocol_freeze.json` → `v2/receipts/prediction_seal.json` → `v2/results/summary_v2.json`).

```mermaid
flowchart LR
    A["GRCh38 ClinVar gates +<br/>reproducible 18-feature base"] --> B["Outer 5-fold × 10-seed split<br/>by connected gene group"]
    B --> C["5-way inner cross-fit XGBoost +<br/>pooled inner-OOF Platt & Mondrian R90"]
    C --> D["Orthogonal foundation ladder<br/>(GPN-Star, ESM-1v/2, AG Splice, AM)"]
    C --> E["Sealed models & thresholds<br/>(v2/models/bundle_v2)"]
    E --> F["Zero-leakage prospective validation<br/>ClinVar 2026-11 (N = 957)"]
    E --> G["Standalone calibrated CLI<br/>(v2/predict_v2.py)"]
```

---

## 2. Gene-group generalization and reproducible comparative genomics

When variants from the same gene appear on both sides of an ordinary random split, an 18-feature XGBoost classifier reaches `ROC-AUC = 0.996 [0.994, 0.998]`. Partitioning strictly by connected components of `GeneSymbol` co-occurrence (`167` gene groups across `7,125` variants; [methods](docs/methods.md) · [statistical revision](docs/statistical_revision.md)) drops the initial 18-feature baseline to `0.930 [0.892, 0.974]` overall and `0.815 [0.702, 0.920]` on the `3,121`-variant coding non-truncating subset—making gene-level memorization explicit.

Provenance auditing ([`v2/receipts/m0_provenance_audit.json`](v2/receipts/m0_provenance_audit.json)) resolved two upstream live-inference bottlenecks:
1. **Coordinate-pinned comparative genomics (`Repro18`):** Ensembl REST v116 (`/vep/human/region`) no longer populates the legacy `Conservation=1` plugin field that four of the five original cached configurations depended upon. Replacing that opaque column with deterministic GRCh38 UCSC 100-vertebrate `phyloP100way` and `phastCons100way` scores (`[pos - 1, pos - 1 + max(1, len(ref)))`, 100% coverage across all `7,125` variants; training-fold `Spearman ρ = 0.474` and `0.502` with legacy conservation) lifts calibrated gene-held-out `ROC-AUC` from `0.9568 [0.9398, 0.9801]` to **`0.9858 [0.9800, 0.9929]`** (`ΔAUC = +0.0290 [+0.0114, +0.0427]`; strict 1-column `phyloP100way` swap `0.9861`, `ΔAUC = +0.0292`) and unblocks 100% of open-access live variant scoring.
2. **gnomAD v4 GraphQL absence contract:** `gnomad.broadinstitute.org/api` returns `{"errors": [{"message": "Variant not found"}], "data": {"variant": null}}` for variants genuinely absent from gnomAD v4 (`NOT_IN_GNOMAD_R4`). Distinguishing `"Variant not found"` from transport/schema errors preserves rare unobserved pathogenic variants cleanly during live and prospective annotation (`99.58%` retention across `961` prospective ClinVar candidates).

---

## 3. Orthogonal pretrained genomic and protein foundation model ladder

Earlier foundation-model analyses ([PLM results](docs/plm_results.md)) established two methodological hazards: (i) on mixed consequence cohorts, score *availability* alone acts as a consequence-class proxy, and (ii) composite scores such as AlphaGenome `AVI` blend splicing/regulatory tracks with `AlphaMissense`, confounding non-coding regulatory signal with coding substitution pathogenicity.

Pairing every foundation track with an explicit binary availability control (`*_FlagOnly`) and evaluating on complete-coverage SNV cohorts (`4,050` common SNVs = `2,725` non-missense splice/synonymous SNVs + `1,325` missense SNVs; `1,328` total scored missense variants) cleanly disentangles each modality ([full tables](v2/reports/RESULTS.md)):

![Orthogonal Foundation Model Ladder](v2/reports/figures/fig2_pillar2_orthogonal_foundation_ladder.png)

| Calibrated model arm | Headline (`N = 7,125`) | Common SNVs (`N = 4,050`) | Non-missense SNVs (`N = 2,725`) | Scored missense (`N = 1,328`) |
|---|---|---|---|---|
| `Original18_Calibrated` (legacy conservation) | `0.9568 [0.9398, 0.9801]` | `0.8802 [0.8324, 0.9437]` | `0.9555 [0.9341, 0.9769]` | `0.9742 [0.9597, 0.9852]` |
| `Repro18_Calibrated` (`phyloP100way` + `phastCons100way`) | `0.9858 [0.9800, 0.9929]` | `0.9678 [0.9541, 0.9827]` | `0.9782 [0.9664, 0.9891]` | `0.9781 [0.9686, 0.9859]` |
| `Repro18 + GPN-Star` (3-clade DNA-LM) | `0.9957 [0.9938, 0.9975]` | `0.9928 [0.9890, 0.9958]` | `0.9925 [0.9874, 0.9971]` | `0.9878 [0.9814, 0.9931]` |
| `Repro18 + ESM-1v / ESM-2` (zero-shot PLM) | `0.9937 [0.9906, 0.9966]` | `0.9885 [0.9816, 0.9939]` | `0.9870 [0.9779, 0.9942]` | `0.9888 [0.9825, 0.9936]` |
| `Repro18 + Pure AlphaGenome SPLICE_SITES` | `0.9881 [0.9827, 0.9943]` | `0.9730 [0.9606, 0.9866]` | **`0.9896 [0.9819, 0.9964]`** | `0.9778 [0.9676, 0.9860]` |
| `Repro18 + AlphaMissense` | `0.9935 [0.9903, 0.9964]` | `0.9880 [0.9809, 0.9935]` | `0.9867 [0.9775, 0.9940]` | **`0.9884 [0.9820, 0.9932]`** |
| `Repro18 + AG Splice + AlphaMissense` (decomposed) | `0.9961 [0.9941, 0.9978]` | **`0.9934 [0.9893, 0.9967]`** | `0.9954 [0.9904, 0.9994]` | `0.9880 [0.9817, 0.9933]` |
| `Repro18 + Composite AVI` | `0.9947 [0.9918, 0.9972]` | `0.9903 [0.9846, 0.9951]` | `0.9938 [0.9871, 0.9986]` | `0.9873 [0.9811, 0.9924]` |
| **`Full_Open_v2_Calibrated` (`Repro18 + GPN + AM`)** | **`0.9960 [0.9941, 0.9977]`** | **`0.9935 [0.9896, 0.9963]`** | `0.9929 [0.9878, 0.9974]` | `0.9900 [0.9846, 0.9944]` |
| **`Full_AllTracks_v2_Calibrated`** | **`0.9971 [0.9958, 0.9984]`** | **`0.9957 [0.9933, 0.9979]`** | **`0.9972 [0.9943, 0.9996]`** | **`0.9902 [0.9846, 0.9949]`** |

- **Universal DNA-LM gain:** `GPN-Star` improves `ROC-AUC` beyond its availability indicator across every view (`+0.0097 [+0.0040, +0.0144]` headline; `+0.0248 [+0.0119, +0.0359]` common SNVs; `+0.0142` non-missense SNVs; `+0.0095` missense).
- **Double dissociation between splicing and coding predictors:** On `2,725` non-missense splice/synonymous SNVs, pure non-AlphaMissense `AlphaGenome` `SPLICE_SITES` adds **`+0.0114 [+0.0054, +0.0183]`** beyond availability (capturing cryptic splice-site disruption missed by binary VEP flags), while `AlphaMissense` (`+0.0002`) and `ESM-1v/2` (`−0.0001`) add nothing beyond availability. Conversely, on `1,328` missense SNVs, pure `SPLICE_SITES` has zero effect (`−0.0003`), while `ESM-1v/2` (`+0.0061 [+0.0017, +0.0115]` beyond availability; `+0.0107` over `Repro18`) and `AlphaMissense` (`+0.0036 [+0.0010, +0.0071]` beyond availability; `+0.0103` over `Repro18`) drive discrimination.
- **Decomposed tracks outperform composite `AVI`:** Feeding `ag_splice_sites` and `am_pathogenicity` separately outperforms pre-blended `AVI` (`+0.0030 [+0.0003, +0.0059]` on `4,050` SNVs; `+0.0014 [+0.0002, +0.0028]` on headline), allowing consequence-conditional weighting.

---

## 4. Pooled inner-OOF stratified Mondrian calibration (resolving the `R90` sensitivity drop)

In the four-arm missense study ([`experiments/esm_missense_2x2/`](experiments/esm_missense_2x2/README.md)), adding zero-shot `ESM-1v` to missense-only training increased `ROC-AUC` by `+0.0096 [+0.0037, +0.0165]` (`0.9766 → 0.9862`) yet **reduced outer-test recall by `4.00` percentage points** (`0.9016 → 0.8616`, `FN: 91 → 128`). Split auditing revealed the exact mechanism: greedy row-balanced inner partitioning placed the 1–2 largest training genes (such as `GJB2`) into `inner_fold == 0`, leaving **`40 / 50` inner validation splits with only `2` missense gene groups** (`median = 2`). Because zero-shot PLMs produce extreme log-likelihood shifts on compact connexin domains, the uncalibrated `R90` threshold shifted upward and over-penalized hypomorphic missense variants in large multi-domain proteins (`MYO7A`, `CDH23`, `USH2A`).

Cross-fitting across all 5 inner folds (`PooledInnerOOF`) expands inner calibration diversity to **`96–116` (`median = 109`) missense gene groups** without touching any outer-test gene group, combining consequence-stratified Platt logistic calibration with a 50/50 variant-and-gene-cluster Mondrian conformal `R90` quantile ([protocol math](v2/docs/PROTOCOL.md)):

![Resolving the ESM-1v R90 Sensitivity Drop](v2/reports/figures/fig1_pillar1_r90_paradox_resolution.png)

| Missense calibration & threshold design (`N = 1,328`, `925 P/LP`, `403 B/LB`) | `ROC-AUC` | `Brier` | `ECE` | `Recall` | `Specificity` | `TP / FN / FP / TN` |
|---|---:|---:|---:|---:|---:|---:|
| `Original18` — single inner split, uncalibrated | `0.9766` | `0.0399` | `0.0154` | `0.9016` | `0.9504` | `834 / 91 / 20 / 383` |
| `Original18 + ESM-1v` — single inner split, uncalibrated | `0.9862` | `0.0324` | `0.0132` | `0.8616` | `0.9801` | `797 / 128 / 8 / 395` |
| `Repro18` — single inner split, uncalibrated | `0.9840` | `0.0341` | `0.0127` | `0.9092` | `0.9702` | `841 / 84 / 12 / 391` |
| `Repro18 + ESM-1v` — single inner split, uncalibrated | `0.9899` | `0.0285` | `0.0092` | `0.8638` | `0.9851` | `799 / 126 / 6 / 397` |
| **`Repro18 + ESM-1v` — pooled inner-OOF Platt + Mondrian `R90`** | **`0.9908`** | **`0.0271`** | **`0.0065`** | **`0.9341`** | **`0.9727`** | **`864 / 61 / 11 / 392`** |
| **`Full_AllTracks_v2` — pooled inner-OOF Platt + Mondrian `R90`** | **`0.9934`** | **`0.0256`** | **`0.0088`** | **`0.9362`** | **`0.9801`** | **`866 / 59 / 8 / 395`** |

- **Direct recall rescue on identical features:** `Repro18 + ESM-1v` under pooled inner-OOF Mondrian calibration improves recall by **`+7.03 pp [+4.89, +9.58]`** over single-split uncalibrated thresholding (`FN` cut more than in half from `126` to `61`), while outperforming uncalibrated `Repro18` simultaneously on `ROC-AUC` (`+0.0067 [+0.0022, +0.0121]`), `Brier` (`−0.0070 [−0.0120, −0.0032]`), false negatives (`84 → 61`), and false positives (`12 → 11`).
- **Consequence-stratified calibration on mixed coding variants (`N = 3,121`):** On the mixed coding non-truncating cohort, `Full_Open_v2_Calibrated` lifts outer-test recall from `73.10%` to **`92.32%` (`+19.21 pp [+13.19, +24.31]`)** at `98.87%` specificity (`ECE`: `0.1001 → 0.0101`).

---

## 5. Prospective `ClinVar 2026-11` temporal validation (`N = 957`)

To test generalization on genuinely post-snapshot classifications, live NCBI ClinVar (`variant_summary.txt.gz`, MD5 `7f64e1f49cf025d0f02757a621971c40`) was filtered under the exact frozen `GRCh38` hearing-loss phenotype and aggregate label rules, excluding all `8,056` `VariationID`s in `data/modeling_matrix.csv.gz` and all `7,125` development coordinates. Predictions from development-trained models and locked Mondrian `R90` thresholds were cryptographically sealed ([`v2/receipts/prediction_seal.json`](v2/receipts/prediction_seal.json)) prior to joining prospective ground-truth labels:

![Prospective ClinVar 2026-11 Validation](v2/reports/figures/fig3_pillar3_prospective_validation.png)

| Prospective `ClinVar 2026-11` stratum | `N` (`P/LP` / `B/LB`) | `Full_Open_v2` `ROC-AUC [95% CI]` | `AUPRC` | `Brier` | `ECE` | `Recall (R90)` | `Specificity` |
|---|---:|---|---:|---:|---:|---:|---:|
| **All prospective (`≥1★`)** | `957` (`795 / 162`) | **`0.9870 [0.9608, 0.9956]`** | `0.9962` | `0.0283` | `0.0276` | **`0.9811`** (`780/795`) | `0.7469` |
| **High-confidence (`≥2★`)** | `268` (`243 / 25`) | **`0.9954 [0.9875, 1.0000]`** | `0.9995` | `0.0315` | `0.0488` | **`0.9588`** (`233/243`) | **`0.9200`** (`23/25`) |
| **New variants in known panel genes** | `920` (`758 / 162`) | **`0.9875 [0.9604, 0.9961]`** | `0.9961` | `0.0260` | `0.0244` | **`0.9855`** (`747/758`) | `0.7469` |
| **Coding non-truncating** | `208` (`116 / 92`) | **`0.9792 [0.9431, 0.9941]`** | `0.9826` | `0.0519` | `0.0398` | **`0.9138`** (`106/116`) | **`0.9565`** (`88/92`) |
| **Strict missense** | `120` (`109 / 11`) | **`0.9049 [0.7659, 0.9866]`** | `0.9886` | `0.0570` | `0.0426` | **`0.9450`** (`103/109`) | `0.6364` |
| **Newly curated unseen genes (`16` genes)** | `37` (`37 / 0`) | *withheld (1-class)* | *—* | `0.0846` | `0.1082` | **`0.8919`** (`33/37`; `Repro18`: `0.9459`) | *—* |

Under **strict held-out-gene routing (`HeldOutGene_Routed`)**—where every prospective variant in a known panel gene is scored solely by the outer fold that excluded its gene group from training and calibration—`Full_Open_v2` maintains `ROC-AUC = 0.9816 [0.9557, 0.9918]` overall, `0.9914 [0.9779, 0.9994]` on `≥2★` variants, and **`0.9639 [0.9111, 0.9889]` vs. `0.8713`** for calibrated `Repro18` on prospective coding non-truncating variants (**`ΔAUC = +0.0926 [+0.0418, +0.1346]`**, `ΔBrier = −0.0796`).

---

## 6. Variant scoring CLIs, reproduction, and limitations

### Calibrated live & offline variant scorer (`v2/predict_v2.py`)

`v2/predict_v2.py` verifies `v2/models/bundle_v2/bundle_manifest_v2.json` SHA-256 digests on load, routes known panel genes strictly to their held-out fold (`known_gene_held_out`), and outputs calibrated pathogenicity probabilities plus consequence-stratified Mondrian `R90` decisions across `Repro18`, `Repro18_GPN`, and `Full_Open_v2` (and `Full_AllTracks_v2` when `--api-key $ALPHAGENOME_API_KEY` is supplied):

```bash
pip install -r requirements.txt pytest requests pyyaml

# Offline scoring on pre-annotated prospective ClinVar records
python v2/predict_v2.py \
  --preannotated-matrix v2/data/processed/prospective_v2_modeling_matrix.csv.gz \
  --limit 10 \
  --bundle v2/models/bundle_v2 \
  --output demo_calibrated_out/

# Live annotation & calibrated scoring for novel GRCh38 variants (CSV: variant_id,assembly,chrom,pos,ref,alt)
python v2/predict_v2.py \
  --input my_variants.csv \
  --bundle v2/models/bundle_v2 \
  --output live_calibrated_out/
```

### Frozen-cache deterministic replay (`predict/predict_variants.py`)

To replay the original five uncalibrated cached configurations on the ~4,050-variant frozen cache ([prediction contract](docs/predict.md)):

```bash
make predict-demo
python predict/render_variant_report.py --predictions artifacts/predict_demo/predictions.jsonl --variant-id 48
```

### Verification and test suites

```bash
python -m pytest tests -q
python -m pytest v2/tests -q
PYTHONPATH=src:experiments/esm_missense_2x2 python -m unittest discover -s experiments/esm_missense_2x2 -p 'test_*.py' -v
python tools/validate_public_artifacts.py
```

### Scope and methodological boundaries

- **Not for clinical use:** VUS and conflicting assertions are excluded from binary labels; high classifier or foundation-model scores reflect statistical and predicted molecular patterns, never standalone clinical pathogenicity.
- **ACMG evidentiary circularity:** Population allele frequency (`gnomAD` `BA1`/`BS1`/`PM2`) and computational conservation (`PP3`/`BP4`) contribute upstream to ClinVar laboratory assertions; performance on resolved ClinVar records partially reflects shared evidence structure ([limitations](docs/limitations.md)).
- **Documentation index:** [Full confirmatory tables (`v2/reports/RESULTS.md`)](v2/reports/RESULTS.md) · [Protocol & calibration equations (`v2/docs/PROTOCOL.md`)](v2/docs/PROTOCOL.md) · [Baseline methods (`docs/methods.md`)](docs/methods.md) · [SHAP attribution (`docs/shap.md`)](docs/shap.md) · [Four-arm missense package (`experiments/esm_missense_2x2/`)](experiments/esm_missense_2x2/README.md) · [Project status (`PROJECT_STATUS.md`)](PROJECT_STATUS.md) · [Frozen-cache model card (`MODEL_CARD.md`)](MODEL_CARD.md) · [Calibrated model card (`v2/MODEL_CARD.md`)](v2/MODEL_CARD.md).
