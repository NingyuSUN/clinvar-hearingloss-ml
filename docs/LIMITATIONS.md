# Limitations

## What a ClinVar label measures

The target is a resolved pathogenic/likely pathogenic or benign/likely benign ClinVar assertion on the hearing-loss panel. Uncertain and conflicting assertions are excluded. The phenotype filter uses MedGen identifiers and phenotype strings. A variant in a retained gene can have multiple disease associations, and individual assertions were not manually adjudicated for hearing loss. The single-gene coding gate also excluded 21 multi-gene overlaps. [Cohort construction](data.md) · [Baseline model card](../MODEL_CARD.md)

Clinical laboratories use population allele frequencies and computational predictions when assigning ACMG/AMP evidence codes such as BA1, BS1, PM2, PP3 and BP4. The model sees some of the same evidence. Agreement with a ClinVar assertion can therefore reflect the labeling process. These scores are for research use. Clinical diagnosis, genetic counseling and standalone ACMG/AMP classification are outside the evaluated use. [Calibrated model card](../v2/MODEL_CARD.md)

## Baseline results depend on consequence and gene composition

In the original cohort, truncating and canonical-splice variants were overwhelmingly pathogenic, while most non-coding variants were benign. A baseline using only four consequence flags reached ROC-AUC 0.85. The coding non-truncating cohort includes synonymous and other coding variants as well as missense variants. The original gene-held-out baseline scored 0.815 [0.702, 0.920] on this mixed cohort. These subset definitions matter when comparing published model arms. [Baseline results](results.md) · [Gene-group methods](methods.md)

Gene-constraint features are constant within a gene. The two constraint measures are correlated, so individual SHAP values have limited directional interpretation. The feature ablation and joint attribution describe predictive association. Causal interpretation and gene-specific clinical risk require other evidence. [SHAP attribution](shap.md)

## Foundation scores and availability controls

A score can be available for only one consequence class. A binary indicator of availability can then predict the label even when the numeric score adds little. The benchmark fits flag-only controls and reports comparisons on common-coverage SNVs. AlphaGenome’s composite AVI includes AlphaMissense, so the study also evaluates splicing and missense tracks separately. AlphaGenome annotations estimate molecular effects under research-only terms. [Foundation comparisons](../v2/reports/RESULTS.md)

The original baseline relied on a cached conservation field whose release and coordinate mapping could not be reconstructed. The v2 baseline uses coordinate-pinned UCSC phyloP and phastCons. This change supports live inference for the open v2 models. Scores from the original and replacement feature contracts need their corresponding model bundles. [Original live scorer](predict_novel.md) · [v2 provenance audit](../v2/receipts/m0_provenance_audit.json)

## Thresholds, missed variants and uncertainty

The original global R90 threshold missed about 47% of pathogenic coding non-truncating variants. In the missense experiment, 40 of 50 single inner splits had only two missense gene groups. Adding ESM-1v improved ranking but reduced recall at the selected threshold. Pooling inner-fold predictions broadened calibration to a median of 109 missense gene groups and reduced false negatives from 126 to 61 for Repro18 + ESM-1v. Achieved recall still depends on the variant class and evaluation cohort. [Original experiment](../experiments/esm_missense_2x2/README.md) · [Calibration protocol](../v2/docs/PROTOCOL.md)

The reported intervals resample whole gene groups with saved predictions held fixed. Refitting, model selection and dependence among cross-validation predictions contribute additional uncertainty. [Statistical revision](statistical_revision.md)

## Prospective scope

The temporal holdout uses a later release from the same ClinVar curation system. Of 957 variants, 920 were new variants in known panel genes. The main open-model ROC-AUC was 0.9870 [0.9608, 0.9956]. Strict held-out-gene routing gave 0.9816 [0.9557, 0.9918]. On the 120 strict missense variants, ROC-AUC was 0.9049 [0.7659, 0.9866]. All 37 variants in newly curated genes were pathogenic or likely pathogenic, so ROC-AUC and specificity are undefined for that stratum. [Prospective results and denominators](../v2/reports/RESULTS.md)
