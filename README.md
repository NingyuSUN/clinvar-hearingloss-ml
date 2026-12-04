<h1 align="center">
  <img src="docs/assets/hero-overview.svg" width="100%"
       alt="ClinVar HearingLoss ML v2 predicts hearing-loss variant pathogenicity across 167 connected-component gene groups, reaching 0.9971 gene-held-out ROC-AUC, +7.03 pp missense R90 recall gain via inner-OOF Mondrian calibration, and 0.9870 ROC-AUC on 957 SHA-256-sealed prospective ClinVar variants." />
</h1>

<p align="center">
  <a href="https://github.com/NingyuSUN/clinvar-hearingloss-ml/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/NingyuSUN/clinvar-hearingloss-ml/ci.yml?branch=main&amp;label=CI&amp;labelColor=03522D&amp;style=flat-square" alt="Repository checks" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/Python-3.12-197A56?labelColor=03522D&amp;style=flat-square" alt="Python 3.12" /></a>
  <a href="v2/docs/PROTOCOL.md"><img src="https://img.shields.io/badge/protocol-4--stage_seal-03522D?labelColor=03522D&amp;style=flat-square" alt="4-stage zero-leakage protocol" /></a>
  <a href="v2/receipts/prediction_seal.json"><img src="https://img.shields.io/badge/predictions-SHA--256-197A56?labelColor=03522D&amp;style=flat-square" alt="SHA-256 prediction seal" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-212427?labelColor=03522D&amp;style=flat-square" alt="MIT license" /></a>
</p>

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a> · <a href="#headline-findings">Findings</a> · <a href="#30-second-quickstart">Quickstart</a> · <a href="#how-v2-works">How v2 Works</a> · <a href="v2/reports/RESULTS.md">Full v2 Report</a> · <a href="docs/LIMITATIONS.md">Limitations</a>
</p>

Random row splits let germline pathogenicity classifiers memorize recurrent disease genes (**0.996** random vs **0.930** gene-held-out ROC-AUC across **7,125** `GRCh38` variants in **167** connected-component gene groups). **ClinVar HearingLoss ML (`v2`)** enforces connected-component gene splits, inner-OOF Mondrian `R90` calibration, availability-controlled foundation model disentanglement, and pre-label SHA-256 sealing—reaching **0.9971** gene-held-out ROC-AUC (**0.9960** open-model) and **0.9870 ROC-AUC on 957 post-snapshot `ClinVar 2026-11` variants** with zero development ID or coordinate overlap.

## Headline Findings

| Benchmark arm | Verified result `[95% gene-group CI]` | Cohort &amp; comparator design |
|---|---|---|
| **Prospective holdout (Pillar 3)** | **0.9870** ROC-AUC `[0.9608, 0.9956]`, **98.11%** recall | Open model (`Full_Open_v2`) on **957** newly resolved post-snapshot variants (`≥2★` `n = 268`: **0.9954** `[0.9875, 1.0000]`) |
| **Prospective + gene-held-out routing** | **0.9816** ROC-AUC `[0.9557, 0.9918]` (**+0.0926** coding ΔAUC) | Known panel genes (`n = 920`) routed strictly to outer folds excluding their gene group; coding non-truncating `0.9639` vs `0.8713` |
| **Orthogonal foundation ladder (Pillar 2)** | **0.9971** ROC-AUC `[0.9958, 0.9984]` (`Open`: **0.9960**) | Gene-held-out `7,125` variants (`167` groups); pure `AlphaGenome` splice adds **+0.0114** on `2,725` non-missense SNVs while `ESM-1v/2` (**+0.0107**) &amp; `AlphaMissense` (**+0.0103**) drive `1,328` missense SNVs |
| **Missense `R90` calibration (Pillar 1)** | **93.41%** recall (**+7.03 pp**, **126 → 61** FNs, `AUC 0.9908`) | Identical `Repro18 + ESM-1v` features; 5-inner-fold pooled OOF Platt + cluster-balanced Mondrian `R90` (`109` vs `2` median inner missense gene groups; coding non-truncating **73.10% → 92.32%**) |
| **Reproducible conservation (`Repro18`)** | **0.9858** ROC-AUC `[0.9800, 0.9929]` (**+0.0290** ΔAUC) | Coordinate-pinned UCSC `phyloP100way` + `phastCons100way` replacing retired Ensembl v116 conservation, unblocking 100% live CLI scoring |
| **Gene-sharing leakage audit (`v1`)** | **0.996** random vs **0.930** gene-held-out ROC-AUC | Quantifies gene-memorization inflation on the original 18-feature baseline across `7,125` variants (`0.815` on coding non-truncating) |

All intervals use 2,000-draw paired gene-group cluster bootstrap (`seed = 0`). Resolved ClinVar `P/LP` vs `B/LB` labels exclude VUS and conflicting assertions; see [v2/reports/RESULTS.md](v2/reports/RESULTS.md) and [docs/LIMITATIONS.md](docs/LIMITATIONS.md).

<details>
<summary>View Pillar 1–3 figures (prospective validation, orthogonal foundation ladder &amp; R90 paradox resolution)</summary>

![Prospective ClinVar validation stratified by review stars, consequence and gene context](v2/reports/figures/fig3_pillar3_prospective_validation.png)
![Orthogonal foundation model disentanglement ladder](v2/reports/figures/fig2_pillar2_orthogonal_foundation_ladder.png)
![Pooled inner-OOF Mondrian R90 calibration resolving the ESM-1v recall paradox](v2/reports/figures/fig1_pillar1_r90_paradox_resolution.png)

</details>

## 30-Second Quickstart

Score 10 bundled prospective variants offline with `v2/predict_v2.py` (verifies `bundle_manifest_v2.json` SHA-256 model weights on load) and run the deterministic contract suites:

```bash
pip install -r requirements.txt -r predict/requirements-inference.txt pytest requests pyyaml
python v2/predict_v2.py \
  --preannotated-matrix v2/data/processed/prospective_v2_modeling_matrix.csv.gz \
  --limit 10 --bundle v2/models/bundle_v2 --output demo_calibrated_out/
python -m pytest tests -q && python -m pytest v2/tests -q && python tools/validate_public_artifacts.py
```

Expected output (plus `demo_calibrated_out/{predictions_v2_summary.csv,predictions_v2.jsonl,run_manifest_v2.json}` with per-variant gene-held-out routing, calibrated probabilities, Mondrian `R90` thresholds, and output SHA-256 digests):

```text
{"status": "PREDICT_V2_OK", "rows": 10, "output": "demo_calibrated_out"}
160 passed, 7 skipped
6 passed
validate_public_artifacts: OK (summary keys=['pooled_headline', 'pooled_missense', 'review_status_sensitivity', 'split_gap'], 26 result CSVs, LF line endings, manifest hash well-formed, private-path hygiene clean)
```

<details>
<summary>Live novel <code>GRCh38</code> variant CLI scoring &amp; frozen-cache v1 replay</summary>

```bash
# Live annotation + calibrated scoring on novel GRCh38 variants (CSV: variant_id,assembly,chrom,pos,ref,alt)
python v2/predict_v2.py --input my_variants.csv --bundle v2/models/bundle_v2 --output live_calibrated_out/

# Deterministic v1 five-configuration frozen-cache replay & ESM 2x2 synthetic suite
make predict-demo
PYTHONPATH=src:experiments/esm_missense_2x2 python -m unittest discover -s experiments/esm_missense_2x2 -p 'test_*.py'
```

See [v2/README.md](v2/README.md) for optional `--alphamissense-tsv`, `--plm-scores`, and `--api-key` flags, and [docs/predict.md](docs/predict.md) for legacy frozen-cache usage.

</details>

## How `v2` Works

| Stage | Module &amp; Artifacts | Leak-Free &amp; Calibration Contract |
|---|---|---|
| **1. Connected-Component Gene Split** | [`src/`](src/), [`docs/methods.md`](docs/methods.md) | Multi-gene overlapping records travel together across **167** connected-component `GeneSymbol` groups, preventing shared-locus leakage across outer folds; `Repro18` pins exact `GRCh38` UCSC `phyloP100way` + `phastCons100way`. |
| **2. Pillar 1 · Inner-OOF Mondrian `R90`** | [`v2/docs/PROTOCOL.md`](v2/docs/PROTOCOL.md), [`experiments/esm_missense_2x2/`](experiments/esm_missense_2x2/README.md) | Greedy single-fold inner splits left `40/50` inner validation sets with only `2` missense gene groups (`GJB2` extreme LLR skew). Pooling 5 inner OOF folds (`109` median groups) with consequence-stratified Platt scaling + 50/50 variant–cluster Mondrian quantiles restores missense recall (**+7.03 pp**, `ECE = 0.0065`) without touching outer test genes. |
| **3. Pillar 2 · Availability-Controlled Ladder** | [`v2/results/pillar2_ladder_metrics.csv`](v2/results/pillar2_ladder_metrics.csv), [`docs/plm_results.md`](docs/plm_results.md) | Pairs each foundation track (`GPN-Star`, `ESM-1v/2`, pure `AlphaGenome` `SPLICE_SITES`, `AlphaMissense`, composite `AVI`) with binary `*_FlagOnly` indicators and evaluates on the `4,050`-SNV common-coverage cohort (`0.9934` split `AG_Splice + AM` vs `0.9903` composite `AVI`). |
| **4. Pillar 3 · Cryptographic Temporal Seal** | [`v2/receipts/prediction_seal.json`](v2/receipts/prediction_seal.json), [`v2/predict_v2.py`](v2/predict_v2.py) | Filters `ClinVar 2026-11` against all `8,056` development `VariationID`s and `7,125` coordinates, preserves unseen rare alleles via gnomAD v4 `"Variant not found"` handling (`957/961` retained), seals predictions (`protocol_freeze → prediction_seal → summary_v2`), and verifies `bundle_manifest_v2.json` SHA-256 hashes on CLI load. |

## Documentation &amp; Artifacts

| Resource | Entry point |
|---|---|
| `v2` overview &amp; confirmatory reports | [v2 guide](v2/README.md) · [English results](v2/reports/RESULTS.md) · [中文结果报告](v2/reports/RESULTS.zh-CN.md) · [Summary JSON](v2/results/summary_v2.json) |
| Model cards &amp; protocol | [Calibrated `v2` model card](v2/MODEL_CARD.md) · [Baseline model card](MODEL_CARD.md) · [Pre-registered `v2` protocol](v2/docs/PROTOCOL.md) |
| Cryptographic receipts &amp; bundles | [Protocol freeze](v2/receipts/protocol_freeze.json) · [Prediction seal](v2/receipts/prediction_seal.json) · [Bundle manifest](v2/models/bundle_v2/bundle_manifest_v2.json) |
| Baseline analyses &amp; sub-experiments | [Cohort &amp; annotations](docs/data.md) · [SHAP attribution](docs/shap.md) · [ESM missense 2×2 package](experiments/esm_missense_2x2/README.md) |
| Methodological caveats &amp; citation | [ACMG evidentiary overlap &amp; scope (`docs/LIMITATIONS.md`)](docs/LIMITATIONS.md) · [简体中文 README](README.zh-CN.md) · [CITATION.cff](CITATION.cff) |

**Research Use Only:** Statistical genetics and ML benchmark—not a clinical diagnostic device or standalone ACMG/AMP classification service; AlphaGenome annotations reflect research-only molecular predictions. Code is released under the [MIT License](LICENSE); upstream databases retain their terms ([v2/README.md](v2/README.md)). Authored by Ningyu Sun and [Max Cao](https://github.com/Max-Cao-0105) ([CITATION.cff](CITATION.cff)).
