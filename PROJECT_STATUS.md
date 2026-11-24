# Project Status

**Status: completed research benchmark.** All pre-specified protocols—the baseline gene-held-out benchmark (`P4-LABEL-SPLIT-THRESHOLD-2026-09-10`), the zero-shot PLM extension (`PLM-ESM-2026-10`), the missense training-scope follow-up (`ESM-MISSENSE-2X2-20261021`), and the full reproducible-conservation, orthogonal foundation ladder, pooled inner-OOF Mondrian calibration, and prospective `ClinVar 2026-11` validation (`HLV2-ZERO-LEAKAGE-2026-11-20` under [`v2/`](v2/reports/RESULTS.md))—have been executed, audited, and sealed with SHA-256 manifests.

## Completion checklist

- [x] Label rule, cohort gate, gene-group split, feature list and operating
      point frozen before training (`docs/methods.md`, `v2/configs/protocol_v2.yaml`, `v2/docs/PROTOCOL.md`).
- [x] Headline gene-held-out evaluation run (10 seeds × 5 folds), reported
      against the random-split baseline to make the leakage gap explicit (`results/statistics_20260921/summary.json`).
- [x] Feature ablation (paired per-fold) and TreeSHAP attribution, cross-checked
      against each other (`docs/shap.md`).
- [x] Sensitivity analyses: all-tier and ≥2-star review-status cohorts
      (`results/review_status_sensitivity.csv`).
- [x] Repository hardening: MIT license, CI (tests + public-artifact
      validation on every push), line-ending normalization, model cards (`MODEL_CARD.md`, `v2/MODEL_CARD.md`).
- [x] Downloadable five-model frozen-cache prediction CLI (`predict/`) with a plain-language
      report generator, covering the ~4,050-variant frozen cache (`docs/predict.md`), preserved alongside the unblocked calibrated live/offline scorer (`v2/predict_v2.py`).
- [x] Live annotation and failure-contract regression tests (`predict/live_sources.py`, `v2/src/hlv2/live_annotate.py`, `tests/test_live_sources_unit.py`, `v2/tests/test_clinvar_v2.py`), including the gnomAD v4 GraphQL `"Variant not found"` absence-parsing fix (`99.58%` prospective retention).
- [x] Probability calibration and independent prospective external-label validation:
      5-inner-fold cross-fitted consequence-stratified Platt calibration + cluster-balanced Mondrian conformal `R90` thresholding (`v2/src/hlv2/calibration.py`), validated zero-leakage on `N = 957` newly resolved post-snapshot `ClinVar 2026-11` variants across `120` gene groups (`v2/receipts/prediction_seal.json`, `v2/results/summary_v2.json`).
- [x] Conservation provenance audit and reproducible replacement: verified that Ensembl REST v116 retired the legacy `Conservation=1` output field (`v2/receipts/m0_provenance_audit.json`), replaced it with coordinate-pinned GRCh38 UCSC `phyloP100way` + `phastCons100way` (`Repro18`, `AUC = 0.9858 [0.9800, 0.9929]`, `+0.0290` over legacy conservation), and unblocked 100% of open-access models in `v2/predict_v2.py`.
- [x] Target-gene-aware VEP transcript selection (`target_gene → MANE Select → canonical → protein_coding → any`) implemented in `v2/src/hlv2/live_annotate.py`.
- [x] Dedicated pure non-AlphaMissense AlphaGenome splicing ablation (`Repro18_AG_SplicePure` using `SPLICE_SITES` alone vs. standalone `AlphaMissense` vs. composite `AVI`, paired with explicit availability indicators; `v2/results/pillar2_ladder_metrics.csv`).
- [x] Scored-missense-only training and matched evaluation (`experiments/esm_missense_2x2/README.md`), followed by complete resolution of the `-4.00 pp` `R90` sensitivity drop via pooled inner-OOF calibration across `96–116` (`median = 109`) inner missense gene groups (`Recall = 93.41%`, `+7.03 pp [+4.89, +9.58]`, `FN: 126 → 61`, `v2/results/pillar1_calibration_metrics.csv`).
- [x] Exact allele-shape (`Stop - Start` and HGVS `c./g./m./n.` indel flags, 100% parity across `7,106` overlapping ClinVar records) and conservation-track quantization audits (`v2/receipts/m0_provenance_audit.json`).
- [x] Prespecified protein language model extension (`PLM-ESM-2026-10`, [protocol](docs/plm_protocol.md), [results](docs/plm_results.md)).

## Experiment index

### 1. Reproducible conservation, foundation disentanglement, calibration, and prospective validation (`HLV2-ZERO-LEAKAGE-2026-11-20`)

- **Protocol and cryptographic seals:** [`v2/configs/protocol_v2.yaml`](v2/configs/protocol_v2.yaml) · [`v2/docs/PROTOCOL.md`](v2/docs/PROTOCOL.md) · [`v2/receipts/protocol_freeze.json`](v2/receipts/protocol_freeze.json) · [`v2/receipts/prediction_seal.json`](v2/receipts/prediction_seal.json) · [`v2/results/summary_v2.json`](v2/results/summary_v2.json).
- **Verified findings:**
  - **Calibration & `R90` sensitivity resolution (`N = 1,328` missense; `N = 3,121` coding non-truncating):** Pooled inner-OOF Platt + Mondrian `R90` raises missense `AUC` to `0.9908` (`Full_AllTracks_v2`: `0.9934`), lowers `ECE` to `0.0065`, rescues missense recall from `86.38%` to `93.41%` (`+7.03 pp`), and lifts mixed coding non-truncating recall from `73.10%` to `92.32%` (`+19.21 pp`).
  - **Orthogonal foundation double dissociation (`N = 4,050` SNVs):** Pure `AlphaGenome` `SPLICE_SITES` adds `+0.0114 [+0.0054, +0.0183]` exclusively on `2,725` non-missense splice/synonymous SNVs (`-0.0003` on missense), whereas `ESM-1v/2` (`+0.0061` beyond availability) and `AlphaMissense` (`+0.0036` beyond availability) drive `1,328` missense SNVs; `GPN-Star` adds `+0.0248` across `4,050` SNVs (`+0.0097` headline).
  - **Prospective `ClinVar 2026-11` holdout (`N = 957`, `120` gene groups, zero overlap):** `Full_Open_v2_Calibrated` achieves `ROC-AUC = 0.9870 [0.9608, 0.9956]` (`Recall = 98.11%`), `0.9954 [0.9875, 1.0000]` on `≥2★` (`N = 268`), and `+0.0926 [+0.0418, +0.1346]` `AUC` gain over calibrated `Repro18` on coding non-truncating variants under strict held-out-gene routing.

### 2. Missense training-scope four-arm benchmark (`ESM-MISSENSE-2X2-20261021`)

- **Inputs and code:** `3,121` mixed coding non-truncating records; evaluation on `1,328` scored missense records (`925` P/LP, `403` B/LB; `135` gene groups). Protocol, pinned input hashes, and independent replay audits are preserved byte-for-byte in [`experiments/esm_missense_2x2/`](experiments/esm_missense_2x2/README.md).
- **Verified result:** Missense-only `Original18 + ESM-1v` vs. `Original18` reached `AUC = 0.986222` vs. `0.976574`, `FN = 128` vs. `91`, and `FP = 8` vs. `20`, motivating the inner-split gene-diversity audit (`40/50` single inner splits had `2` gene groups) and the pooled inner-OOF Mondrian calibration design above.

### 3. Conditional gene-group statistical revision (`2026-09-21`)

- [x] Conditional 2,000-draw whole-gene-group cluster intervals and descriptive paired comparisons across 5 baseline cohorts ([statistical revision](docs/statistical_revision.md) · [`results/statistics_20260921/summary.json`](results/statistics_20260921/summary.json)).
- [x] Expanded live-source, bundle-tamper, zero-overlap, and JSON-to-Markdown numerical consistency tests (`tests/` and `v2/tests/test_clinvar_v2.py`).

## Decision

Released as a completed public statistical-genetics and machine-learning research benchmark. Not intended or authorized for clinical diagnostic decision support.
