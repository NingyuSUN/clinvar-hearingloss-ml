# ClinVar HearingLoss v2 — Comprehensive Confirmatory Results (`HLV2-ZERO-LEAKAGE-2026-11-20`)

All metrics and 95% confidence intervals below were produced by `scripts/evaluate_locked.py` (`results/summary_v2.json`, SHA-256 verified against `receipts/protocol_freeze.json`, `receipts/annotation_manifest_v2.json`, and `receipts/prediction_seal.json`) using **2,000 whole-gene-group paired cluster bootstrap draws (`seed = 0`)** without a single post-hoc modification to features, models, or thresholds.

---

## 1. Cohort Denominators & M0 Provenance Audit Findings

| Cohort / Stratum | Variants (`N`) | Pathogenic (`P/LP`) | Benign (`B/LB`) | Gene Groups | Role |
|---|---:|---:|---:|---:|---|
| **v1 Headline (`≥1★`)** | `7,125` | `3,576` | `3,549` | `167` | Primary grouped-CV development & Pillar 2 benchmark |
| **v1 Coding Non-Truncating** | `3,121` | `989` | `2,132` | `148` | Mixed missense / synonymous / indel diagnostic subset |
| **v1 Common SNVs (`in_common_4050`)** | `4,050` | `1,478` | `2,572` | `154` | Zero-availability-confounding foundation-model SNV cohort |
| **v1 Non-Missense Common SNVs** | `2,725` | `554` | `2,171` | `141` | Synonymous + canonical splice + splice-region SNVs |
| **v1 Scored Missense (`plm_scored=1`)** | `1,328` | `925` | `403` | `135` | Primary Pillar 1 `ESM-1v` `R90` paradox benchmark |
| **Prospective `ClinVar 2026-11` (`≥1★`)** | **`957`** | `795` | `162` | `120` | Strictly disjoint temporal external validation (`0` ID/coord overlap) |
| └─ `HighConf_Ge2Star` (`≥2★`) | `268` | `243` | `25` | `72` | Multi-submitter / expert-panel prospective sensitivity cohort |
| └─ `Stratum_P_UnseenGene` | `37` | `37` | `0` | `16` | Newly curated hearing-loss genes absent from all `167` v1 groups |
| └─ `Stratum_P_NewVariantInKnownGene` | `920` | `758` | `162` | `104` | Post-snapshot newly resolved variants in known panel genes |
| └─ `Stratum_P_CodingNonTruncating` | `208` | `116` | `92` | `54` | Prospective coding non-truncating diagnostic bottleneck |
| └─ `Stratum_P_Missense` | `120` | `109` | `11` | `47` | Prospective strict missense substitutions |

### Key M0 Engineering & Provenance Discoveries
1. **Why v1's `ensembl_conservation` Broke Live Inference**: Direct REST auditing confirmed that Ensembl v116 (`rest.ensembl.org/vep/human/region`) retired legacy `Conservation=1` and `AlphaMissense=1` output keys in `transcript_consequences`. Replacing `ensembl_conservation` with official **UCSC `GRCh38` `phyloP100way` (`hg38.phyloP100way.bw`) + `phastCons100way` (`hg38.phastCons100way.bw`)** achieved **100.0% coverage (`7,125 / 7,125`)**, training-fold correlation `Spearman ρ = 0.4736` (`phyloP100way`) and `0.5021` (`phastCons100way`) on `seed=101, outer_fold != 0` (`5,778` variants, `outer_test_touched = false`), and audited the exact 8-bit `.wib` wiggle quantization offset (`≤ 0.075` on `phyloP100way`, `0.0` on `phastCons100way`) between UCSC's REST endpoint and float32 bigWig files.
2. **Critical gnomAD v4 GraphQL `"Variant not found"` Contract Fix**: Live querying revealed that `gnomad.broadinstitute.org/api` returns `{"errors": [{"message": "Variant not found"}], "data": {"variant": null}}` for truly unobserved variants (`NOT_IN_GNOMAD_R4`). Naive GraphQL error rejection (as in v1's `live_sources.py`) misclassified `626` rare unobserved prospective variants as `UNRESOLVED`; properly parsing `"Variant not found"` lifted prospective retention from `331 / 961` (`34.4%`) to **`957 / 961` (`99.58%`)**.

---

## 2. Pillar 1 — Resolving the `ESM-1v` `R90` Recall Paradox via Pooled Inner-OOF Stratified Calibration

![Figure 1: Pillar 1 Resolution of the R90 Recall Paradox](figures/fig1_pillar1_r90_paradox_resolution.png)

### 2.1 Root Cause Confirmed & Eliminated (`1,328` Scored Missense Variants, `135` Gene Groups)
* In v1's single inner-split design (`inner_fold == 0`), **`40 / 50` outer splits contained only `2` missense gene groups** in inner validation (`median = 2` groups). Adding `ESM-1v` inflated the 2-gene inner `R90` threshold and caused a `−4.00 pp` outer-test recall drop (`Original18`: `0.9016 → 0.8616`, `FN: 91 → 128`; `Repro18`: `0.9092 → 0.8638`, `FN: 84 → 126`).
* Cross-fitting across all 5 inner folds (`PooledInnerOOF`) expanded inner calibration diversity to **`96–116` missense gene groups (`median = 109` groups)** without touching a single outer-test gene group.

| Scored Missense Arm (`N = 1,328`, `925 P/LP`, `403 B/LB`) | `ROC-AUC` | `AUPRC` | `Brier` | `ECE` | `Recall (R90)` | `Specificity` | `TP / FN / FP / TN` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Original18_LegacySingleSplit_Uncal` (v1 Arm C) | `0.9766` | `0.9854` | `0.0399` | `0.0154` | `0.9016` | `0.9504` | `834 / 91 / 20 / 383` |
| `Original18_ESM1v_LegacySingleSplit_Uncal` (v1 Arm D) | `0.9862` | `0.9930` | `0.0324` | `0.0132` | `0.8616` | `0.9801` | `797 / 128 / 8 / 395` |
| `Repro18_LegacySingleSplit_Uncal` | `0.9840` | `0.9892` | `0.0341` | `0.0127` | `0.9092` | `0.9702` | `841 / 84 / 12 / 391` |
| `Repro18_ESM1v_LegacySingleSplit_Uncal` | `0.9899` | `0.9949` | `0.0285` | `0.0092` | `0.8638` | `0.9851` | `799 / 126 / 6 / 397` |
| `Repro18_PooledInnerOOF_Platt_Mondrian` | `0.9862` | `0.9896` | `0.0315` | `0.0086` | `0.9286` | `0.9628` | `859 / 66 / 15 / 388` |
| **`Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian`** | **`0.9908`** | **`0.9956`** | **`0.0271`** | **`0.0065`** | **`0.9341`** | **`0.9727`** | **`864 / 61 / 11 / 392`** |
| `Repro18_ESM1v_PooledInnerOOF_Isotonic_Mondrian` | `0.9900` | `0.9950` | `0.0276` | `0.0102` | `0.9524` | `0.9653` | `881 / 44 / 14 / 389` |
| **`Full_AllTracks_v2_PooledInnerOOF_Platt_Mondrian`** | **`0.9934`** | **`0.9972`** | **`0.0256`** | **`0.0088`** | **`0.9362`** | **`0.9801`** | **`866 / 59 / 8 / 395`** |

### 2.2 Paired 2,000-Draw Gene-Group Bootstrap Contrasts (Pillar 1)
* **Direct Calibration Rescue (`Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian − Repro18_ESM1v_LegacySingleSplit_Uncal`)**:
  * `ΔRecall = +0.0703 [+0.0489, +0.0958]` (**`65` fewer missed pathogenic variants**: `FN 126 → 61`!)
  * `ΔECE = −0.0027` (`0.0092 → 0.0065`), `ΔBrier = −0.0014` (`0.0285 → 0.0271`).
* **Simultaneous Superiority over Uncalibrated Baseline (`Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian − Repro18_LegacySingleSplit_Uncal`)**:
  * `ΔAUC = +0.0067 [+0.0022, +0.0121]`
  * `ΔBrier = −0.0070 [−0.0120, −0.0032]`
  * `ΔRecall = +0.0249 [+0.0041, +0.0429]` (`FN: 84 → 61` **and** `FP: 12 → 11` — strictly fewer false negatives AND fewer false positives!).
* **Coding Non-Truncating Mixed Subset (`N = 3,121`, `148` Gene Groups)**:
  * `Full_Open_v2_Calibrated` vs `Repro18_LegacySingleSplit_Uncal`: `ROC-AUC` rises `0.9563 → 0.9928` (`Δ = +0.0364 [+0.0175, +0.0552]`), `Brier` drops `0.0985 → 0.0246` (`Δ = −0.0739 [−0.1122, −0.0361]`), `ECE` drops `0.1001 → 0.0101` (`Δ = −0.0900 [−0.1453, −0.0194]`), and `Recall` jumps `0.7310 → 0.9232` (`Δ = +0.1921 [+0.1319, +0.2431]`) at `Specificity = 0.9887`!

---

## 3. Pillar 2 — Reproducible Conservation Parity & Orthogonal Pretrained Model Ladder

![Figure 2: Pillar 2 Orthogonal Foundation Model Ladder](figures/fig2_pillar2_orthogonal_foundation_ladder.png)

### 3.1 Headline (`N = 7,125`) & Subcohort `ROC-AUC [95% Gene-Group CI]`

| Calibrated Model Arm | Headline (`N = 7,125`) | Common SNVs (`N = 4,050`) | Non-Missense SNVs (`N = 2,725`) | Scored Missense (`N = 1,328`) |
|---|---|---|---|---|
| `Original18_Calibrated` (Legacy opaque cons.) | `0.9568 [0.9398, 0.9801]` | `0.8802 [0.8324, 0.9437]` | `0.9555 [0.9341, 0.9769]` | `0.9742 [0.9597, 0.9852]` |
| `Repro18_phyloP1_Calibrated` (1-col UCSC swap) | `0.9861 [0.9803, 0.9929]` | `0.9684 [0.9553, 0.9830]` | `0.9786 [0.9672, 0.9894]` | `0.9790 [0.9703, 0.9863]` |
| **`Repro18_Calibrated` (`phyloP` + `phastCons`)** | **`0.9858 [0.9800, 0.9929]`** | **`0.9678 [0.9541, 0.9827]`** | **`0.9782 [0.9664, 0.9891]`** | **`0.9781 [0.9686, 0.9859]`** |
| `Repro18_GPN_FlagOnly_Calibrated` | `0.9860 [0.9802, 0.9929]` | `0.9680 [0.9544, 0.9828]` | `0.9782 [0.9663, 0.9893]` | `0.9783 [0.9690, 0.9859]` |
| **`Repro18_GPN_Calibrated` (`+ GPN-Star` 3-clade)** | **`0.9957 [0.9938, 0.9975]`** | **`0.9928 [0.9890, 0.9958]`** | **`0.9925 [0.9874, 0.9971]`** | **`0.9878 [0.9814, 0.9931]`** |
| `Repro18_PLM_FlagOnly_Calibrated` | `0.9932 [0.9897, 0.9962]` | `0.9875 [0.9806, 0.9932]` | `0.9871 [0.9782, 0.9942]` | `0.9827 [0.9731, 0.9902]` |
| **`Repro18_PLM_Calibrated` (`+ ESM-1v + ESM-2`)** | **`0.9937 [0.9906, 0.9966]`** | **`0.9885 [0.9816, 0.9939]`** | `0.9870 [0.9779, 0.9942]` | **`0.9888 [0.9825, 0.9936]`** |
| `Repro18_AG_FlagOnly_Calibrated` | `0.9861 [0.9804, 0.9928]` | `0.9678 [0.9549, 0.9828]` | `0.9782 [0.9667, 0.9892]` | `0.9781 [0.9688, 0.9859]` |
| **`Repro18_AG_SplicePure_Calibrated` (Pure AG)** | **`0.9881 [0.9827, 0.9943]`** | **`0.9730 [0.9606, 0.9866]`** | **`0.9896 [0.9819, 0.9964]`** | `0.9778 [0.9676, 0.9860]` |
| `Repro18_AM_FlagOnly_Calibrated` | `0.9930 [0.9895, 0.9960]` | `0.9871 [0.9798, 0.9930]` | `0.9865 [0.9773, 0.9940]` | `0.9848 [0.9770, 0.9911]` |
| **`Repro18_AlphaMissense_Calibrated`** | **`0.9935 [0.9903, 0.9964]`** | **`0.9880 [0.9809, 0.9935]`** | `0.9867 [0.9775, 0.9940]` | **`0.9884 [0.9820, 0.9932]`** |
| **`Repro18_AG_Splice_plus_AM_Calibrated`** | **`0.9961 [0.9941, 0.9978]`** | **`0.9934 [0.9893, 0.9967]`** | **`0.9954 [0.9904, 0.9994]`** | **`0.9880 [0.9817, 0.9933]`** |
| `Repro18_AG_CompositeAVI_Calibrated` | `0.9947 [0.9918, 0.9972]` | `0.9903 [0.9846, 0.9951]` | `0.9938 [0.9871, 0.9986]` | `0.9873 [0.9811, 0.9924]` |
| **`Full_Open_v2_Calibrated` (Deployable Open)** | **`0.9960 [0.9941, 0.9977]`** | **`0.9935 [0.9896, 0.9963]`** | **`0.9929 [0.9878, 0.9974]`** | **`0.9900 [0.9846, 0.9944]`** |
| **`Full_AllTracks_v2_Calibrated`** | **`0.9971 [0.9958, 0.9984]`** | **`0.9957 [0.9933, 0.9979]`** | **`0.9972 [0.9943, 0.9996]`** | **`0.9902 [0.9846, 0.9949]`** |

### 3.2 Orthogonal Scientific Findings (Pillar 2)
1. **Reproducible Conservation Significantly Surpasses Legacy `Original18`**: Both `Repro18` (`ΔAUC = +0.0290 [+0.0114, +0.0427]`) and strict 18-column `Repro18_phyloP1` (`ΔAUC = +0.0292 [+0.0115, +0.0429]`) substantially outperform `Original18`, proving that deep 100-vertebrate alignment constraint provides cleaner cross-gene generalization than the retired Ensembl plugin while unlocking live CLI inference.
2. **`GPN-Star` DNA-LM Adds Universal Signal Beyond Availability**: `Repro18_GPN − Repro18_GPN_FlagOnly` yields `ΔAUC = +0.0097 [+0.0040, +0.0144]` on Headline (`7,125`), `+0.0248 [+0.0119, +0.0359]` on Common SNVs (`4,050`), `+0.0142 [+0.0065, +0.0231]` on Non-Missense SNVs (`2,725`), and `+0.0095 [+0.0044, +0.0159]` on Scored Missense (`1,328`).
3. **Clean Double Dissociation Between Pure `AlphaGenome` Splicing and `AlphaMissense` / `ESM`**:
   * On **`2,725` Non-Missense Splice/Synonymous SNVs**, pure `AlphaGenome` `SPLICE_SITES` (`ag_splice_sites`) boosts `AUC` by **`+0.0114 [+0.0054, +0.0183]`** beyond availability (`0.9782 → 0.9896`), whereas `AlphaMissense` (`+0.0002 [−0.0003, +0.0009]`) and `ESM-1v/2` (`−0.0001 [−0.0009, +0.0006]`) add zero signal beyond their availability flags.
   * On **`1,328` Scored Missense SNVs**, pure `AlphaGenome` `SPLICE_SITES` adds zero signal (`ΔAUC = −0.0003 [−0.0021, +0.0012]`), whereas **`ESM-1v/2`** (`+0.0061 [+0.0017, +0.0115]` beyond availability; `+0.0107` over `Repro18`) and **`AlphaMissense`** (`+0.0036 [+0.0010, +0.0071]` beyond availability; `+0.0103` over `Repro18`) drive the missense gain.
   * Passing decomposed `ag_splice_sites + am_pathogenicity` (`0.9934` on Common SNVs) significantly outperforms pre-blended `Composite AVI` (`0.9903`, `ΔAUC = +0.0030 [+0.0003, +0.0059]`).

---

## 4. Pillar 3 — Zero-Leakage Prospective Temporal Validation (`ClinVar 2026-11`, `N = 957`)

![Figure 3: Pillar 3 Prospective Temporal Validation](figures/fig3_pillar3_prospective_validation.png)

### 4.1 Primary Panel-Deployed Prospective Performance (`PanelDeployed_v1_CrossFit`)

| Prospective Stratum | Model | `N` (`P/LP` / `B/LB`) | `ROC-AUC [95% CI]` | `AUPRC` | `Brier` | `ECE` | `Recall (R90)` | `Specificity` | `TP / FN / FP / TN` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`All_Prospective_Ge1Star`** | **`Full_Open_v2_Calibrated`** | **`957`** (`795 / 162`) | **`0.9870 [0.9608, 0.9956]`** | `0.9962` | `0.0283` | `0.0276` | **`0.9811`** | `0.7469` | `780 / 15 / 41 / 121` |
| `All_Prospective_Ge1Star` | `Repro18_GPN_Calibrated` | `957` (`795 / 162`) | `0.9872 [0.9644, 0.9953]` | `0.9968` | `0.0295` | `0.0285` | `0.9786` | `0.7222` | `778 / 17 / 45 / 117` |
| `All_Prospective_Ge1Star` | `Repro18_Calibrated` | `957` (`795 / 162`) | `0.9840 [0.9597, 0.9932]` | `0.9961` | `0.0427` | `0.0634` | `0.9774` | `0.6235` | `777 / 18 / 61 / 101` |
| `All_Prospective_Ge1Star` | `Repro18_Uncalibrated_GlobalR90` | `957` (`795 / 162`) | `0.9844 [0.9600, 0.9933]` | `0.9962` | `0.0315` | `0.0232` | `0.9245` | `0.9815` | `735 / 60 / 3 / 159` |
| **`HighConf_Ge2Star`** | **`Full_Open_v2_Calibrated`** | **`268`** (`243 / 25`) | **`0.9954 [0.9875, 1.0000]`** | `0.9995` | `0.0315` | `0.0488` | **`0.9588`** | **`0.9200`** | `233 / 10 / 2 / 23` |
| **`Stratum_P_UnseenGene`** | **`Full_Open_v2_Calibrated`** | **`37`** (`37 / 0`) | *withheld (1-class)* | *—* | `0.0846` | `0.1082` | **`0.8919`** | *—* | `33 / 4 / 0 / 0` |
| `Stratum_P_UnseenGene` | `Repro18_Calibrated` | `37` (`37 / 0`) | *withheld (1-class)* | *—* | `0.0873` | `0.1326` | **`0.9459`** | *—* | `35 / 2 / 0 / 0` |
| **`Stratum_P_NewVariantInKnownGene`** | **`Full_Open_v2_Calibrated`** | **`920`** (`758 / 162`) | **`0.9875 [0.9604, 0.9961]`** | `0.9961` | `0.0260` | `0.0244` | **`0.9855`** | `0.7469` | `747 / 11 / 41 / 121` |
| **`Stratum_P_CodingNonTruncating`** | **`Full_Open_v2_Calibrated`** | **`208`** (`116 / 92`) | **`0.9792 [0.9431, 0.9941]`** | `0.9826` | `0.0519` | `0.0398` | **`0.9138`** | **`0.9565`** | `106 / 10 / 4 / 88` |
| `Stratum_P_CodingNonTruncating` | `Repro18_Calibrated` | `208` (`116 / 92`) | `0.9539 [0.9120, 0.9775]` | `0.9687` | `0.0996` | `0.1046` | `0.8879` | `0.9239` | `103 / 13 / 7 / 85` |
| `Stratum_P_CodingNonTruncating` | `Repro18_Uncalibrated_GlobalR90` | `208` (`116 / 92`) | `0.9539 [0.9120, 0.9775]` | `0.9687` | `0.0821` | `0.0403` | `0.7414` | `0.9783` | `86 / 30 / 2 / 90` |
| **`Stratum_P_Missense`** | **`Full_Open_v2_Calibrated`** | **`120`** (`109 / 11`) | **`0.9049 [0.7659, 0.9866]`** | `0.9886` | **`0.0570`** | **`0.0426`** | **`0.9450`** | `0.6364` | `103 / 6 / 4 / 7` |
| `Stratum_P_Missense` | `Repro18_Calibrated` | `120` (`109 / 11`) | `0.8832 [0.7659, 0.9583]` | `0.9870` | `0.1378` | `0.1887` | `0.9174` | `0.5455` | `100 / 9 / 5 / 6` |
| `Stratum_P_Missense` | `Repro18_Uncalibrated_GlobalR90` | `120` (`109 / 11`) | `0.8832 [0.7659, 0.9583]` | `0.9870` | `0.0808` | `0.0855` | `0.7615` | `0.8182` | `83 / 26 / 2 / 9` |

### 4.2 Strict Held-Out Gene Routing (`HeldOutGene_Routed`)
Even when every prospective variant in a known panel gene is restricted exclusively to the outer fold that **never saw its gene group** during training or calibration:
* **`All_Prospective_Ge1Star` (`N = 957`)**: `Full_Open_v2_Calibrated` achieves **`ROC-AUC = 0.9816 [0.9557, 0.9918]`** vs `Repro18_Calibrated` `0.9657` (`ΔAUC = +0.0159`).
* **`HighConf_Ge2Star` (`N = 268`)**: `Full_Open_v2_Calibrated` reaches **`ROC-AUC = 0.9914 [0.9779, 0.9994]`** (`Recall = 0.9588`, `Specificity = 0.9200`).
* **`Stratum_P_CodingNonTruncating` (`N = 208`)**: `Full_Open_v2_Calibrated` jumps from `0.8713` (`Repro18_Calibrated`) to **`0.9639 [0.9111, 0.9889]`** (**`ΔAUC = +0.0926 [+0.0418, +0.1346]`**, **`ΔBrier = −0.0796 [−0.1061, −0.0527]`**), demonstrating that pretrained genomic and protein foundation scores (`GPN-Star` + `AlphaMissense`) provide their largest prospective generalization advantage precisely when predicting coding non-truncating variants in held-out genes!
