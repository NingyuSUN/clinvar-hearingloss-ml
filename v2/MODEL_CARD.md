# Model Card: ClinVar HearingLoss v2 (`HLV2-ZERO-LEAKAGE-2026-11-20`)

## Model Summary

**ClinVar HearingLoss v2** (`models/bundle_v2/` and `predict_v2.py`) is a calibrated, gene-group-isolated machine-learning framework for predicting germline variant pathogenicity (`Pathogenic / Likely pathogenic` vs. `Benign / Likely benign`) across hereditary hearing-loss genes on `GRCh38`.

Version 2 resolves all four scientific and software engineering bottlenecks identified in ClinVar HearingLoss v1:
1. **Resolves the `ESM-1v` `R90` Sensitivity Paradox**: Replaces v1's single inner-split uncalibrated threshold (`40 / 50` splits had only `2` missense gene groups) with **5-Inner-Fold Cross-Fitted Consequence-Stratified Platt Calibration + Cluster-Balanced Mondrian Conformal `R90` Thresholding** across `96–116` (median `109`) inner missense gene groups, raising scored-missense `ROC-AUC` to **`0.9908`** (`Full_AllTracks_v2`: **`0.9934`**) while rescuing outer-test `R90` sensitivity from `0.8638` (`126` FN) to **`0.9341` (`61` FN, `ΔRecall = +7.03 pp`)**.
2. **Unblocks Live Novel-Variant Inference (`Repro18`)**: Replaces v1's retired, non-reproducible `ensembl_conservation` column with deterministic **UCSC `GRCh38` 100-vertebrate `phyloP100way` + `phastCons100way`**, improving headline gene-held-out `ROC-AUC` from `0.9568` (`Original18_Calibrated`) to **`0.9858`** (`Repro18_Calibrated`, `ΔAUC = +0.0290 [+0.0114, +0.0427]`) and unblocking `100%` of open-access models in `predict_v2.py`.
3. **Disentangles Genomic & Protein Foundation Models**: Separates pure non-AlphaMissense **AlphaGenome `SPLICE_SITES`** (`+0.0114` AUC on `2,725` non-missense splice/synonymous SNVs; `-0.0003` on missense) from standalone **AlphaMissense** (`+0.0103` AUC on `1,328` missense; `+0.0002` beyond availability on non-missense), **GPN-Star** DNA-LM (`+0.0097` headline AUC beyond availability), and **ESM-1v / ESM-2 650M** PLMs.
4. **Prospective Temporal External Validation (`ClinVar 2026-11`, `N = 957`)**: Validated zero-leakage on `957` newly resolved post-snapshot ClinVar variants (`795` P/LP, `162` B/LB across `120` gene groups; `0` `VariationID` or coordinate overlap with v1), achieving **`ROC-AUC = 0.9870 [0.9608, 0.9956]`**, `AUPRC = 0.9962`, `Brier = 0.0283`, `ECE = 0.0276`, and `Sensitivity = 0.9811` (`0.9954` AUC on `≥2`-star variants; `0.9792` AUC and `0.9138` sensitivity on coding non-truncating variants).

---

## Bundled Configurations (`models/bundle_v2/`)

| Model ID | Feature Inputs | Live Open-Access | Intended Role |
|---|---|---:|---|
| `Repro18` | 17 interpretable consequence/AF/constraint/domain features + UCSC `phyloP100way` & `phastCons100way` (19 cols) | Yes (100%) | Interpretable calibrated baseline |
| `Repro18_GPN` | `Repro18` + 3 `GPN-Star` LLR checkpoints (`v100`, `m447`, `p243`) + `gpn_scored` | Yes (100%) | Open DNA-LM augmented classifier |
| `Full_Open_v2` | `Repro18` + `GPN-Star` + `AlphaMissense` (`am_pathogenicity`, `am_scored`) | Yes (`--alphamissense-tsv` for coding SNVs) | **Primary deployable research model** |
| `Full_AllTracks_v2` | `Full_Open_v2` + `ESM-1v`/`ESM-2` + AlphaGenome `SPLICE_SITES` & `AVI` | Optional (`--alphamissense-tsv`, `--plm-scores`, `--api-key`) | Maximum-signal research benchmark |

---

## Intended Use & Clinical Safety Boundaries

* **Research & Statistical Benchmarking Only**: Strictly a research methods and variant-prioritization study. **MUST NOT** be used for clinical diagnosis, patient management, genetic counseling, or standalone ACMG/AMP classification.
* **AlphaGenome Non-Clinical Terms**: Any scores derived from AlphaGenome (`ag_splice_sites`, `ag_avi`, or `--api-key` live queries) represent predicted molecular/functional effects only and are subject to AlphaGenome's research-only terms of service.
* **VUS & Circularity Caveats**: Variants of Uncertain Significance (VUS) and conflicting interpretations are excluded from ground-truth labels (`canon_label`). Because clinical laboratories apply `gnomAD` population frequency (`BA1`/`BS1`/`PM2`) and `in silico` conservation (`PP3`/`BP4`) during ACMG curation, classifier performance on resolved ClinVar assertions reflects partial evidentiary overlap rather than purely independent functional ground truth.
* **Unseen-Gene Routing**: `predict_v2.py` routes variants in v1's `167` known hearing-loss gene groups strictly to their held-out outer fold (`known_gene_held_out`) so predictions never grade training genes; variants in newly discovered genes use the 5-fold panel ensemble (`novel_gene_context`).
