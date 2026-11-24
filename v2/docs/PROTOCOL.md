# Pre-Specified Scientific & Statistical Protocol (`HLV2-ZERO-LEAKAGE-2026-11-20`)

This document records the locked statistical genetics and machine-learning design frozen in **Commit 1** (`configs/protocol_v2.yaml`, cryptographically sealed via `receipts/protocol_freeze.json`) prior to fitting any model or inspecting any out-of-fold or prospective test predictions.

---

## 1. Scientific Objectives & Open Barriers from ClinVar HearingLoss v1

ClinVar HearingLoss v1 (`7,125` GRCh38 variants across `167` connected-component gene groups) established strong baseline discrimination under gene-held-out evaluation (`ROC-AUC = 0.930`, coding non-truncating `0.815`, scored missense `0.9766 → 0.9862` with `ESM-1v`). However, four unresolved scientific and engineering bottlenecks prevented live deployment and prospective clinical-grade benchmarking:

1. **Barrier 1 — The `ESM-1v` `R90` Sensitivity Paradox (`−4.0 pp` recall collapse)**:
   In v1's four-arm missense study (`1,328` variants across `135` gene groups), adding zero-shot `ESM-1v` masked marginals significantly improved `ROC-AUC` (`+0.0096 [+0.0037, +0.0165]`) yet missed **`37` additional pathogenic variants** (`FN: 91 → 128`, recall `0.9016 → 0.8616`). Pre-fit split auditing revealed that v1's greedy LPT partition assigned the 1–2 largest training genes (`GJB2`, etc.) to `inner_fold == 0`, leaving **`40 / 50` inner validation subsets with only `2` missense gene groups** (`170` records). Because zero-shot PLMs assign extreme log-likelihood shifts on compact gap-junction proteins like `GJB2`, the uncalibrated `R90` threshold inflated upward and failed to generalize to multi-domain hearing-loss proteins (`MYO7A`, `CDH23`, `USH2A`).
2. **Barrier 2 — Unresolved `ensembl_conservation` Provenance**:
   Four of the five bundled inference models in v1 depended on a historical `ensembl_conservation` column. M0 auditing confirmed that Ensembl REST v116 (`/vep/human/region`) no longer populates legacy `Conservation=1` or `AlphaMissense=1` plugin fields in `transcript_consequences`, permanently blocking live novel-variant scoring in `predict_novel.py`.
3. **Barrier 3 — Entangled Genomic Foundation Models**:
   `AlphaGenome` entered v1 exclusively through a composite `AVI` score that blends AlphaGenome regulatory/splicing tracks with `AlphaMissense` and sequence conservation, confounding non-coding/splicing regulatory signal with missense protein pathogenicity.
4. **Barrier 4 — Absence of Probability Calibration & Prospective External Validation**:
   All v1 analyses reused the frozen `7,125`-variant snapshot with uncalibrated XGBoost raw scores and zero evaluation on newly resolved post-snapshot ClinVar submissions.

---

## 2. Zero-Leakage 4-Commit Execution Chain

To eliminate post-hoc tuning, threshold peeking, and data leakage, `clinvar-hearingloss-v2` enforces a strict four-stage cryptographic Git chain:

```mermaid
flowchart LR
    C1["Commit 1: Protocol Freeze<br/>configs/protocol_v2.yaml<br/>prospective_clinvar_candidates.csv<br/>receipts/protocol_freeze.json"] --> C2["Commit 2: Fit & Prediction Seal<br/>Label-blind v2 annotations<br/>OOF + Prospective predictions<br/>receipts/prediction_seal.json"]
    C2 --> C3["Commit 3: Locked Evaluation<br/>Verify SHA-256 seals first<br/>2,000 gene-group bootstraps<br/>results/summary_v2.json + figures"]
    C3 --> C4["Commit 4: Reports & Contract Tests<br/>Bilingual EN/ZH reports<br/>MODEL_CARD.md<br/>pytest 100% green"]
```

* **Zero `VariationID` & Coordinate Overlap**: Every prospective variant in `data/processed/prospective_clinvar_candidates.csv` is verified absent from **all `8,056` rows** of v1's `modeling_matrix.csv.gz` and disjoint in exact GRCh38 `(chrom, pos, ref, alt)` coordinates from all `7,125` v1 variants.
* **Label-Blind Prospective Inference**: Prospective clinical labels (`y`, `ClinicalSignificance`, `ReviewStatus`) are stripped prior to Stage 2 prediction generation and never accessed until Stage 3 verifies `receipts/prediction_seal.json`.

---

## 3. Mathematical Formulation of Pillar 1: Pooled Inner-OOF Stratified Mondrian Calibration

Let $\mathcal{D}_{\text{train}}^{(s, f)}$ denote the outer-training dataset for seed $s \in \{101, \dots, 110\}$ and outer fold $f \in \{0, 1, 2, 3, 4\}$, partitioned by connected-component gene groups $\mathcal{G}_{\text{train}}^{(s, f)}$ ($\mathcal{G}_{\text{train}}^{(s, f)} \cap \mathcal{G}_{\text{test}}^{(s, f)} = \emptyset$).

1. **5-Way Inner Cross-Fitting**:
   Partition $\mathcal{G}_{\text{train}}^{(s, f)}$ into $K_{\text{in}} = 5$ balanced gene-group inner folds $\{0, 1, 2, 3, 4\}$ (`seed * 97 + f`). For each $k \in \{0, \dots, 4\}$, fit XGBoost booster $M_k$ (`eta = 0.03`, `max_depth = 5`, `subsample = 0.9`, `colsample_bytree = 0.9`, `lambda = 1.0`, `700` rounds) on inner folds $\neq k$ using inner-train-only median imputation, selecting iteration $t_k^* = \arg\min_{t \ge 10} \mathcal{L}_{\text{logloss}}(\text{inner fold } k)$.
2. **Full-Diversity Pooled Inner-OOF Raw Scores**:
   Every outer-training variant $i \in \mathcal{D}_{\text{train}}^{(s, f)}$ receives a strictly out-of-fold raw score $\tilde{s}_i = M_{k(g(i))}(x_i)$ spanning **all `~108` outer-training missense gene groups** (or `~133` full-cohort outer-training gene groups), eliminating v1's 2-gene bottleneck.
3. **Consequence-Stratified Monotonic Calibration**:
   Fit Platt logistic calibration on clipped inner-OOF logits $z_i = \log(\tilde{s}_i / (1 - \tilde{s}_i))$:
   $$
   \hat{p}_i = \sigma\!\left(\hat{a}_{c(i)} z_i + \hat{b}_{c(i)}\right), \quad \hat{a}_c > 0
   $$
   stratified by consequence class $c(i) \in \{\text{truncating}, \text{canonical\_splice}, \text{coding\_nontruncating}, \text{noncoding\_or\_other}\}$ whenever inner-OOF stratum support satisfies $n_{+,c} \ge 15$ and $n_{-,c} \ge 15$ (falling back to the pooled inner-OOF calibrator otherwise). Isotonic regression is pre-specified as a secondary non-parametric comparator on missense.
4. **Cluster-Balanced Mondrian Conformal `R90` Threshold**:
   To prevent mega-genes (`GJB2`, `USH2A`) from dominating positive quantiles even after pooling, let $\mathcal{I}_{+,c}$ denote positive inner-OOF variants in consequence stratum $c$ across $G_{+,c}$ distinct positive gene groups. Define the 50/50 variant-and-gene-cluster mixture weight:
   $$
   w_i = \frac{1}{2 n_{+,c}} + \frac{1}{2 G_{+,c} \, n_{+, g(i)}}, \quad i \in \mathcal{I}_{+,c}
   $$
   and select $\tau_c^{(s,f)} = \min\!\left(\tau_{\text{conf}, c}, \tau_{\text{cluster}, c}\right)$, where $\tau_{\text{conf}, c}$ is the finite-sample conformal order statistic at index $\lfloor \alpha (n_{+,c} + 1) \rfloor - 1$ ($\alpha = 0.10$) and $\tau_{\text{cluster}, c}$ is the $\alpha \frac{G_{+,c}}{G_{+,c}+1}$ quantile under mixture weights $w_i$. At outer-test time, ensemble raw scores $\bar{s}(x) = \frac{1}{5}\sum_{k=0}^4 M_k(x)$ are calibrated via $(\hat{a}_c, \hat{b}_c)$ and compared against $\tau_c^{(s,f)}$.

---

## 4. Pillar 2: Reproducible Conservation & Orthogonal Foundation Model Ladder

* **Reproducible UCSC Conservation (`Repro18`)**:
  Replaces opaque `ensembl_conservation` with deterministic GRCh38 100-vertebrate `ucsc_phylop100way` (`hg38.phyloP100way.bw`) and `ucsc_phastcons100way` (`hg38.phastCons100way.bw`) evaluated over the 0-based half-open reference span $[\text{pos}-1, \text{pos}-1+\max(1, |\text{ref}|))$ (exact base score for SNVs; maximum disrupted site constraint across deleted/indel reference bases). Both `Repro18_phyloP1` (strict 18-column 1-for-1 swap) and `Repro18` (2-track `phyloP100way` + `phastCons100way`) are evaluated head-to-head against legacy `Original18`.
* **Orthogonal Foundation Ladder & Explicit Availability Controls**:
  Following v1's `PLM-ESM-2026-10` availability-control discipline, every foundation track with $<100\%$ full-cohort coverage is paired with an explicit binary indicator (`*_FlagOnly`) AND evaluated on zero-confounding complete subsets (`common_snv_4050`, `common_nonmissense_snv_2722`, and `scored_missense_1328`):
  1. **DNA-LM (`GPN-Star`)**: `gpn_v100`, `gpn_m447`, `gpn_p243` (`songlab/gpn-star-scores`, 100% SNV coverage: `5,784 / 7,125`).
  2. **Protein-LM (`ESM-1v` + `ESM-2 650M`)**: 5-member `esm1v_llr` ensemble mean + `esm2_llr` (`1,328` single-AA missense substitutions).
  3. **Pure AlphaGenome Splicing (`ag_splice_sites`) vs Standalone `AlphaMissense` (`am_pathogenicity`) vs Entangled `Composite AVI` (`ag_avi`)**:
     Isolates pure non-AlphaMissense AlphaGenome `SPLICE_SITES` target-gene donor/acceptor disruption from DeepMind `AlphaMissense_hg38.tsv.gz` protein pathogenicity across `common_nonmissense_snv_2722` (synonymous + canonical splice + splice region SNVs) and `scored_missense_1328`.

---

## 5. Pillar 3: Zero-Leakage Prospective Temporal Validation (`ClinVar 2026-11`)

* **Cohort Gate**: Live NCBI ClinVar `variant_summary.txt.gz` filtered to `Assembly == GRCh38`, `MedGen C0018784` or `"hearing loss"` in `PhenotypeList`, unambiguous `Pathogenic/Likely pathogenic` (`1`) vs `Benign/Likely benign` (`0`), `review_star >= 1`, single-gene `GeneSymbol`, valid VCF alleles, strictly absent from all `8,056` v1 `VariationID`s and all `7,125` v1 coordinates, and passing the open-access feature-completeness gate (`Ensembl VEP` + `gnomAD v4.1 AF` + `gnomAD v2.1.1 constraint` + `UCSC phyloP100way/phastCons100way`).
* **Dual Evaluation Modes**:
  1. `PanelDeployed_v1_CrossFit`: Full v1-cohort 5-fold cross-fitted ensemble + Stratified Platt Mondrian calibrator (real-world temporal panel deployment).
  2. `HeldOutGene_Routed`: Routes any prospective variant in a known v1 gene group exclusively to the seed-101 outer fold that excluded that gene group from training, imputation, calibration, and threshold selection.
* **Single-Class Stratum Integrity Rule**:
  If any prospective stratum contains only a single ground-truth label class (specifically `Stratum_P_UnseenGene`, where newly curated hearing-loss genes in ClinVar carry exclusively `P/LP` disease submissions and `0` `B/LB` records), `ROC-AUC`, `AUPRC`, and `Specificity` are mathematically undefined and explicitly withheld (`null`), while `Sensitivity (Recall at locked R90)`, `TP/FN`, `Brier score`, and `Mean Calibrated Pathogenicity Probability` are reported with 2,000-draw gene-group cluster bootstrap 95% intervals.
