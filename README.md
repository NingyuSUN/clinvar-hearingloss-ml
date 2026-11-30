<h1 align="center">
  <img src="docs/assets/hero-overview.svg" width="100%"
       alt="ClinVar HearingLoss ML predicts hearing-loss variant pathogenicity with 0.9971 ROC-AUC on unseen genes. The open model reaches 0.9870 ROC-AUC on 957 prospective variants." />
</h1>

<p align="center">
  <a href="https://github.com/NingyuSUN/clinvar-hearingloss-ml/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/NingyuSUN/clinvar-hearingloss-ml/ci.yml?branch=main&amp;label=CI&amp;labelColor=03522D&amp;style=flat-square" alt="Repository checks" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/Python-3.12-197A56?labelColor=03522D&amp;style=flat-square" alt="Python 3.12" /></a>
  <a href="v2/receipts/prediction_seal.json"><img src="https://img.shields.io/badge/predictions-SHA--256-03522D?labelColor=03522D&amp;style=flat-square" alt="SHA-256 prediction seal" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-197A56?labelColor=03522D&amp;style=flat-square" alt="MIT license" /></a>
</p>

<p align="center"><strong>English</strong> | <a href="README.zh-CN.md">简体中文</a></p>

A classifier trained on hearing-loss variants can score well when the same genes appear in training and test data,
so this benchmark holds out whole gene groups and seals predictions before joining newly resolved ClinVar labels.
The open model reached **0.9870 ROC-AUC on 957 post-snapshot variants**, with a separate evaluation for variants whose genes were also held out.

## Key Findings

| Evaluation | Reported result | What was measured |
|---|---|---|
| Split sensitivity | **0.996** random vs **0.930** gene-held-out ROC-AUC | Same original baseline on 7,125 variants in 167 gene groups |
| Reproducible conservation | **0.9858** ROC-AUC [0.9800, 0.9929] | Calibrated baseline using coordinate-pinned phyloP and phastCons |
| All foundation tracks | **0.9971** ROC-AUC [0.9958, 0.9984] | Gene-held-out development predictions with genomic, protein and splicing scores |
| Missense calibration | **93.41%** recall, **126 → 61** false negatives | Same Repro18 + ESM-1v features, with thresholds fitted across the inner folds |
| Temporal holdout | **0.9870** ROC-AUC [0.9608, 0.9956] | Open model on 957 newly resolved variants, with zero development ID or coordinate overlap |
| Temporal and gene holdout | **0.9816** ROC-AUC [0.9557, 0.9918] | Known panel genes routed to models that excluded their gene group |

Intervals resample whole gene groups. The prospective cohort includes 920 new variants in known panel genes.
The benchmark measures agreement with resolved ClinVar assertions and is intended for research use.
[Full results](v2/reports/RESULTS.md) · [Label selection and evidentiary overlap](docs/LIMITATIONS.md)

<details>
<summary>View the prospective validation figure by review status, variant class and gene context</summary>

![Prospective ClinVar results stratified by review status, consequence and gene context](v2/reports/figures/fig3_pillar3_prospective_validation.png)

</details>

## 30-Second Reproduction Quickstart

From the repository root in a Python 3.12 environment, score ten bundled, pre-annotated variants.
The scorer verifies the model bundle on load and reads the feature matrix locally.

```bash
pip install -r requirements.txt pytest requests pyyaml
python v2/predict_v2.py \
  --preannotated-matrix v2/data/processed/prospective_v2_modeling_matrix.csv.gz \
  --limit 10 \
  --bundle v2/models/bundle_v2 \
  --output demo_calibrated_out/
```

Open `demo_calibrated_out/predictions_v2_summary.csv` to inspect each variant’s routing,
calibrated probability and threshold decision. The adjacent run manifest records the output hashes.

## Evaluation Design

- **Define the unit of generalization.** Connected components of co-occurring gene symbols
  travel together through the outer split, including records annotated to multiple genes.
  [Grouped validation methods](docs/methods.md)
- **Test what each score contributes.** Compare the numeric score with a binary flag for score
  availability, then repeat on variants scored by every track. This separates splicing signal
  on non-missense variants from protein-model signal on missense variants. [Foundation model comparisons](v2/reports/RESULTS.md)
- **Choose thresholds inside training.** Pool inner-fold predictions to fit consequence-specific
  Platt calibration and Mondrian recall thresholds before evaluating the outer genes.
  [Calibration protocol](v2/docs/PROTOCOL.md)
- **Lock the time split.** Filter the later ClinVar release against development identifiers and
  coordinates, seal predictions, then join the outcomes. [Prediction seal](v2/receipts/prediction_seal.json)

## Reproduce the Checks

Run the repository checks from the same environment.

```bash
python -m pytest tests -q
python -m pytest v2/tests -q
python tools/validate_public_artifacts.py
```

The calibrated scorer and the original frozen-cache CLI use different feature bundles.
For the original five configurations, use the [frozen-cache replay guide](docs/predict.md).

## Documentation & Artifacts

| Resource | Entry point |
|---|---|
| Model cards | [Calibrated v2 models](v2/MODEL_CARD.md) · [Original baseline](MODEL_CARD.md) |
| Full results report | [Confirmatory results](v2/reports/RESULTS.md) · [Machine-readable summary](v2/results/summary_v2.json) |
| Data and interpretation | [Cohort and annotations](docs/data.md) · [Baseline SHAP analysis](docs/shap.md) |
| Reproduction | [Protocol and equations](v2/docs/PROTOCOL.md) · [Bundle manifest](v2/models/bundle_v2/bundle_manifest_v2.json) |
| Limitations | [ClinVar labels, availability controls and prospective scope](docs/LIMITATIONS.md) |
| Chinese README | [简体中文](README.zh-CN.md) |
| Citation | [Ningyu Sun and Max Cao · CITATION.cff](CITATION.cff) |
