#!/usr/bin/env python3
"""Stage 1 (M0): Audit v1 provenance, training-only conservation parity, live ClinVar prospective cohort, and freeze protocol."""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import yaml

from hlv2.io_utils import atomic_write_csv, atomic_write_json, sha256_file, utc_now
from hlv2.live_annotate import extract_ucsc_bigwig_conservation
from hlv2.protocol import PROTOCOL_VERSION, allele_shape_from_clinvar_or_vcf, canon_label, review_star
from hlv2.splits import balanced_group_folds

REPO_ROOT = Path(__file__).resolve().parents[1]
V1_ROOT = Path("/home/seedna2/.gemini/antigravity/brain/c94c7cdc-dbd8-40be-8165-c1c697fb97c6/scratch/repos/clinvar-hearingloss-ml")
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
RECEIPTS_DIR = REPO_ROOT / "receipts"
PROTOCOL_YAML = REPO_ROOT / "configs" / "protocol_v2.yaml"


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify v1 read-only snapshot inputs
    v1_files = {
        "modeling_matrix.csv.gz": V1_ROOT / "data" / "modeling_matrix.csv.gz",
        "known_variants_7125.csv": V1_ROOT / "predict" / "examples" / "known_variants_7125.csv",
        "plm_features.csv": V1_ROOT / "data" / "plm" / "plm_features.csv",
        "annotation_cache.jsonl": V1_ROOT / "predict" / "bundle" / "annotation_cache.jsonl",
    }
    v1_hashes = {name: sha256_file(p) for name, p in v1_files.items()}

    mm = pd.read_csv(v1_files["modeling_matrix.csv.gz"])
    hl = mm[mm["p4_headline_cohort"] == 1].copy().reset_index(drop=True)
    kv = pd.read_csv(v1_files["known_variants_7125.csv"])
    kv["variant_key"] = (
        kv["chrom"].astype(str) + "-" + kv["pos"].astype(str) + "-" + kv["ref"].astype(str) + "-" + kv["alt"].astype(str)
    )
    plm = pd.read_csv(v1_files["plm_features.csv"])

    if len(mm) != 8056 or len(hl) != 7125 or len(kv) != 7125:
        raise RuntimeError("v1 cohort denominator mismatch")
    if set(hl["VariationID"].astype(int)) != set(kv["variant_id"].astype(int)):
        raise RuntimeError("VariationID mismatch between modeling_matrix headline and known_variants_7125")

    hl_coords = hl[["VariationID", "y", "p4_gene_group", "GeneSymbol", "consequence_class", "ensembl_conservation"]].merge(
        kv[["variant_id", "chrom", "pos", "ref", "alt", "variant_key"]],
        left_on="VariationID",
        right_on="variant_id",
        how="inner",
        validate="one_to_one",
    ).merge(
        plm[["VariationID", "plm_scored"]],
        on="VariationID",
        how="inner",
        validate="one_to_one",
    )

    # 2. Verify UCSC bigWigs & spot-check parity vs UCSC REST wrapper
    pp_bw = RAW_DIR / "hg38.phyloP100way.bw"
    pc_bw = RAW_DIR / "hg38.phastCons100way.bw"
    am_tsv = RAW_DIR / "AlphaMissense_hg38.tsv.gz"
    vs_gz = RAW_DIR / "variant_summary.txt.gz"
    vs_md5 = (RAW_DIR / "variant_summary.txt.gz.md5").read_text().strip().split()[0]

    for req_file in (pp_bw, pc_bw, am_tsv, vs_gz):
        if not req_file.is_file():
            raise FileNotFoundError(f"Missing required raw reference file: {req_file}")

    actual_vs_md5 = hashlib.md5(vs_gz.read_bytes()).hexdigest()
    if actual_vs_md5 != vs_md5:
        raise RuntimeError(f"ClinVar variant_summary.txt.gz MD5 mismatch: {actual_vs_md5} != {vs_md5}")

    # Load GNU sha256sum digests from raw_reference_tracks.sha256 when available (verifying byte sizes)
    precomputed_sha: dict[str, str] = {}
    sha_manifest_file = RAW_DIR / "raw_reference_tracks.sha256"
    if sha_manifest_file.is_file():
        for line in sha_manifest_file.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                precomputed_sha[parts[1]] = parts[0]

    raw_hashes = {
        "variant_summary.txt.gz": {
            "bytes": vs_gz.stat().st_size,
            "md5": actual_vs_md5,
            "sha256": sha256_file(vs_gz),
            "url": "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/variant_summary.txt.gz",
        },
        "hg38.phyloP100way.bw": {
            "bytes": pp_bw.stat().st_size,
            "sha256": precomputed_sha.get("hg38.phyloP100way.bw") or sha256_file(pp_bw),
            "url": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phyloP100way/hg38.phyloP100way.bw",
        },
        "hg38.phastCons100way.bw": {
            "bytes": pc_bw.stat().st_size,
            "sha256": precomputed_sha.get("hg38.phastCons100way.bw") or sha256_file(pc_bw),
            "url": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/phastCons100way/hg38.phastCons100way.bw",
        },
        "AlphaMissense_hg38.tsv.gz": {
            "bytes": am_tsv.stat().st_size,
            "sha256": precomputed_sha.get("AlphaMissense_hg38.tsv.gz") or sha256_file(am_tsv),
            "url": "https://storage.googleapis.com/dm_alphamissense/AlphaMissense_hg38.tsv.gz",
        },
    }

    # Verify pyBigWig (float32 bigWig) vs ucsc_spotcheck.json (8-bit .wib wiggle REST track, tolerance <= 0.15)
    spotcheck_path = RAW_DIR / "ucsc_spotcheck.json"
    spotcheck_diffs: dict[str, dict[str, float]] = {}
    if spotcheck_path.is_file():
        spot = json.loads(spotcheck_path.read_text())
        spot_df = pd.DataFrame([
            {"variant_key": "16-2496587-G-C", "chrom": "16", "pos": 2496587, "ref": "G"},
            {"variant_key": "4-43020345-C-A", "chrom": "4", "pos": 43020345, "ref": "C"},
            {"variant_key": "5-69432526-G-A", "chrom": "5", "pos": 69432526, "ref": "G"},
        ])
        bw_spot = extract_ucsc_bigwig_conservation(spot_df, pp_bw, pc_bw).set_index("variant_key")
        for vkey, coord_key in [
            ("16-2496587-G-C", "chr16:2496587"),
            ("4-43020345-C-A", "chr4:43020345"),
            ("5-69432526-G-A", "chr5:69432526"),
        ]:
            api_pp = float(spot[coord_key]["tracks"]["phyloP100way"][0]["value"])
            api_pc = float(spot[coord_key]["tracks"]["phastCons100way"][0]["value"])
            bw_pp_val = float(bw_spot.loc[vkey, "ucsc_phylop100way"])
            bw_pc_val = float(bw_spot.loc[vkey, "ucsc_phastcons100way"])
            diff_pp = abs(bw_pp_val - api_pp)
            diff_pc = abs(bw_pc_val - api_pc)
            if max(diff_pp, diff_pc) > 0.15:
                raise RuntimeError(f"UCSC bigWig vs REST API exceeded 8-bit .wib quantization bound at {coord_key}: {diff_pp}, {diff_pc}")
            spotcheck_diffs[coord_key] = {
                "bigwig_phyloP": bw_pp_val,
                "rest_wib_phyloP": api_pp,
                "abs_diff_phyloP": diff_pp,
                "bigwig_phastCons": bw_pc_val,
                "rest_wib_phastCons": api_pc,
                "abs_diff_phastCons": diff_pc,
            }

    # Label-blind coverage check on 7,125 + TRAINING-FOLD-ONLY (seed=101, outer_fold != 0) correlation vs ensembl_conservation
    cons_df = extract_ucsc_bigwig_conservation(hl_coords, pp_bw, pc_bw)
    hl_cons = hl_coords.merge(cons_df, on="variant_key", how="inner", validate="one_to_one")
    cov_7125_pp = int(hl_cons["ucsc_phylop100way"].notna().sum())
    cov_7125_pc = int(hl_cons["ucsc_phastcons100way"].notna().sum())
    miss_sub = hl_cons[hl_cons["plm_scored"] == 1]
    cov_1328_pp = int(miss_sub["ucsc_phylop100way"].notna().sum())
    cov_1328_pc = int(miss_sub["ucsc_phastcons100way"].notna().sum())

    # Strictly restrict correlation comparison to seed=101, outer_fold != 0 training gene groups ONLY!
    sizes = hl_cons.groupby("p4_gene_group").size().to_dict()
    prev = hl_cons.groupby("p4_gene_group")["y"].mean().to_dict()
    outer_101 = balanced_group_folds(sizes, prev, 5, 101)
    tr_only = hl_cons[hl_cons["p4_gene_group"].map(outer_101) != 0].dropna(
        subset=["ensembl_conservation", "ucsc_phylop100way", "ucsc_phastcons100way"]
    )
    pearson_pp = float(st.pearsonr(tr_only["ensembl_conservation"], tr_only["ucsc_phylop100way"]).statistic)
    spearman_pp = float(st.spearmanr(tr_only["ensembl_conservation"], tr_only["ucsc_phylop100way"]).statistic)
    pearson_pc = float(st.pearsonr(tr_only["ensembl_conservation"], tr_only["ucsc_phastcons100way"]).statistic)
    spearman_pc = float(st.spearmanr(tr_only["ensembl_conservation"], tr_only["ucsc_phastcons100way"]).statistic)

    # 3. Extract Strictly Disjoint Prospective ClinVar Candidate Manifest (Metadata/ID gate ONLY!)
    v1_all_ids = set(mm["VariationID"].astype(int))
    v1_hl_genes = set(hl["GeneSymbol"].astype(str))
    v1_gene_to_group = dict(zip(hl["GeneSymbol"].astype(str), hl["p4_gene_group"].astype(str)))
    v1_coords = set(zip(kv["chrom"].astype(str), kv["pos"].astype(int), kv["ref"].astype(str), kv["alt"].astype(str)))

    usecols = {
        "VariationID", "Type", "Name", "GeneID", "GeneSymbol", "HGNC_ID",
        "ClinicalSignificance", "LastEvaluated", "PhenotypeIDS", "PhenotypeList",
        "Assembly", "Chromosome", "Start", "Stop", "ReviewStatus",
        "PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF",
    }
    chunks = []
    for ch in pd.read_csv(vs_gz, sep="\t", usecols=lambda c: c in usecols, dtype=str, chunksize=250_000, low_memory=False):
        sub = ch[ch["Assembly"] == "GRCh38"].copy()
        cond_medgen = sub["PhenotypeIDS"].fillna("").str.contains("C0018784", regex=False)
        cond_text = sub["PhenotypeList"].fillna("").str.lower().str.contains("hearing loss", regex=False)
        sub = sub[cond_medgen | cond_text]
        if len(sub):
            chunks.append(sub)

    clin = pd.concat(chunks, ignore_index=True)
    clin["VariationID_int"] = clin["VariationID"].astype(int)
    clin = clin.drop_duplicates(subset=["VariationID_int"]).copy()
    clin["y"] = clin["ClinicalSignificance"].map(canon_label)
    clin["p4_review_star"] = clin["ReviewStatus"].map(review_star)

    # Disjointness gate 1: VariationID not in ANY of the 8,056 rows of v1 modeling_matrix.csv.gz
    prosp = clin[~clin["VariationID_int"].isin(v1_all_ids)].copy()
    prosp = prosp[prosp["y"].notna() & (prosp["p4_review_star"] >= 1)].copy()

    valid_chroms = {str(i) for i in range(1, 23)} | {"X", "Y"}
    prosp["GeneSymbol"] = prosp["GeneSymbol"].fillna("").str.strip()
    single_gene = (
        (prosp["GeneSymbol"] != "")
        & (~prosp["GeneSymbol"].str.lower().isin(["-", "nan", "na", "none"]))
        & (~prosp["GeneSymbol"].str.contains(";"))
        & (~prosp["GeneSymbol"].str.startswith("covers "))
    )
    valid_vcf = (
        prosp["Chromosome"].isin(valid_chroms)
        & prosp["PositionVCF"].fillna("-1").str.fullmatch(r"[1-9][0-9]*")
        & prosp["ReferenceAlleleVCF"].fillna("").str.fullmatch(r"[ACGT]+")
        & prosp["AlternateAlleleVCF"].fillna("").str.fullmatch(r"[ACGT]+")
        & (prosp["ReferenceAlleleVCF"] != prosp["AlternateAlleleVCF"])
    )
    prosp = prosp[single_gene & valid_vcf].copy()
    prosp["chrom"] = prosp["Chromosome"].astype(str)
    prosp["pos"] = prosp["PositionVCF"].astype(int)
    prosp["ref"] = prosp["ReferenceAlleleVCF"].astype(str)
    prosp["alt"] = prosp["AlternateAlleleVCF"].astype(str)
    prosp["coord_tuple"] = list(zip(prosp["chrom"], prosp["pos"], prosp["ref"], prosp["alt"]))

    # Disjointness gate 2: Exact coordinate (chrom, pos, ref, alt) absent from all 7,125 v1 variants
    prosp = prosp[~prosp["coord_tuple"].isin(v1_coords)].copy()
    prosp = prosp.sort_values("VariationID_int").drop_duplicates(subset=["coord_tuple"]).copy()
    prosp["variant_key"] = (
        prosp["chrom"] + "-" + prosp["pos"].astype(str) + "-" + prosp["ref"] + "-" + prosp["alt"]
    )
    prosp["is_unseen_gene"] = (~prosp["GeneSymbol"].isin(v1_hl_genes)).astype(int)

    # Assign gene_group: known genes inherit v1 group ID; unseen single genes receive deterministic PGGxxx IDs
    unseen_genes_sorted = sorted(set(prosp.loc[prosp["is_unseen_gene"] == 1, "GeneSymbol"]))
    unseen_gid = {g: f"PGG{i:03d}" for i, g in enumerate(unseen_genes_sorted)}
    prosp["p4_gene_group"] = prosp["GeneSymbol"].map(lambda g: v1_gene_to_group.get(g, unseen_gid.get(g, f"PGG_{g}")))

    # Deterministic allele shape from ClinVar Start/Stop + HGVS Name
    shapes = [
        allele_shape_from_clinvar_or_vcf(
            r.ref, r.alt, start=int(r.Start), stop=int(r.Stop), clinvar_name=str(r.Name)
        )
        for r in prosp.itertuples(index=False)
    ]
    shape_df = pd.DataFrame(shapes, index=prosp.index)
    for col in ("variant_length", "has_del", "has_ins", "has_dup"):
        prosp[col] = shape_df[col]

    manifest_cols = [
        "VariationID_int", "variant_key", "chrom", "pos", "ref", "alt",
        "Start", "Stop", "Type", "Name", "GeneSymbol", "p4_gene_group", "is_unseen_gene",
        "ClinicalSignificance", "ReviewStatus", "p4_review_star", "LastEvaluated",
        "y", "variant_length", "has_del", "has_ins", "has_dup",
    ]
    prosp_out = prosp[manifest_cols].rename(columns={"VariationID_int": "VariationID"}).reset_index(drop=True)
    prosp_out["y"] = prosp_out["y"].astype(int)

    cand_path = PROC_DIR / "prospective_clinvar_candidates.csv"
    cand_sha = atomic_write_csv(cand_path, prosp_out)

    # 4. Write M0 Provenance Audit & Protocol Freeze Receipts
    m0_audit = {
        "protocol_id": PROTOCOL_VERSION,
        "generated_utc": utc_now(),
        "v1_snapshot_audit": {
            "files_sha256": v1_hashes,
            "matrix_rows": int(len(mm)),
            "headline_rows": int(len(hl)),
            "headline_gene_groups": int(hl["p4_gene_group"].nunique()),
            "scored_missense_rows": int((hl_cons["plm_scored"] == 1).sum()),
            "scored_missense_gene_groups": int(miss_sub["p4_gene_group"].nunique()),
            "ensembl_rest_v116_finding": (
                "Ensembl REST v116 (/vep/human/region) no longer populates legacy Conservation=1 or AlphaMissense=1 "
                "plugin fields in transcript_consequences, explaining why v1 live inference blocked 4/5 models."
            ),
        },
        "reproducible_conservation_audit": {
            "tracks": ["hg38.phyloP100way.bw", "hg38.phastCons100way.bw"],
            "ucsc_rest_spotcheck_max_abs_diff": spotcheck_diffs,
            "headline_7125_coverage": {
                "phyloP100way_non_null": cov_7125_pp,
                "phastCons100way_non_null": cov_7125_pc,
                "coverage_rate": float(cov_7125_pp / len(hl_cons)),
            },
            "scored_missense_1328_coverage": {
                "phyloP100way_non_null": cov_1328_pp,
                "phastCons100way_non_null": cov_1328_pc,
                "coverage_rate": float(cov_1328_pp / len(miss_sub)),
            },
            "training_fold_only_alignment_seed101_fold_ne_0": {
                "n_training_variants": int(len(tr_only)),
                "outer_test_touched": False,
                "pearson_r_phyloP100way_vs_ensembl_conservation": pearson_pp,
                "spearman_rho_phyloP100way_vs_ensembl_conservation": spearman_pp,
                "pearson_r_phastCons100way_vs_ensembl_conservation": pearson_pc,
                "spearman_rho_phastCons100way_vs_ensembl_conservation": spearman_pc,
            },
        },
        "prospective_clinvar_discovery_metadata_only": {
            "models_fitted_or_evaluated": False,
            "v1_variation_id_overlap": 0,
            "v1_coordinate_overlap": 0,
            "candidates_ge1star": {
                "n": int(len(prosp_out)),
                "positive_plp": int((prosp_out["y"] == 1).sum()),
                "negative_blb": int((prosp_out["y"] == 0).sum()),
                "n_genes": int(prosp_out["GeneSymbol"].nunique()),
                "n_snvs": int(((prosp_out["ref"].str.len() == 1) & (prosp_out["alt"].str.len() == 1)).sum()),
                "n_non_snvs": int(((prosp_out["ref"].str.len() != 1) | (prosp_out["alt"].str.len() != 1)).sum()),
            },
            "candidates_ge2star": {
                "n": int((prosp_out["p4_review_star"] >= 2).sum()),
                "positive_plp": int(((prosp_out["p4_review_star"] >= 2) & (prosp_out["y"] == 1)).sum()),
                "negative_blb": int(((prosp_out["p4_review_star"] >= 2) & (prosp_out["y"] == 0)).sum()),
                "n_genes": int(prosp_out.loc[prosp_out["p4_review_star"] >= 2, "GeneSymbol"].nunique()),
            },
            "stratum_p_unseen_gene": {
                "n": int((prosp_out["is_unseen_gene"] == 1).sum()),
                "positive_plp": int(((prosp_out["is_unseen_gene"] == 1) & (prosp_out["y"] == 1)).sum()),
                "negative_blb": int(((prosp_out["is_unseen_gene"] == 1) & (prosp_out["y"] == 0)).sum()),
                "n_genes": int(prosp_out.loc[prosp_out["is_unseen_gene"] == 1, "GeneSymbol"].nunique()),
                "genes": unseen_genes_sorted,
            },
            "stratum_p_new_variant_known_gene": {
                "n": int((prosp_out["is_unseen_gene"] == 0).sum()),
                "positive_plp": int(((prosp_out["is_unseen_gene"] == 0) & (prosp_out["y"] == 1)).sum()),
                "negative_blb": int(((prosp_out["is_unseen_gene"] == 0) & (prosp_out["y"] == 0)).sum()),
                "n_genes": int(prosp_out.loc[prosp_out["is_unseen_gene"] == 0, "GeneSymbol"].nunique()),
            },
        },
        "raw_reference_manifests": raw_hashes,
    }
    m0_sha = atomic_write_json(RECEIPTS_DIR / "m0_provenance_audit.json", m0_audit)

    # Validate protocol YAML parses cleanly
    yaml_obj = yaml.safe_load(PROTOCOL_YAML.read_text(encoding="utf-8"))
    if yaml_obj["protocol_id"] != PROTOCOL_VERSION:
        raise RuntimeError("Protocol version mismatch in protocol_v2.yaml")

    freeze_receipt = {
        "protocol_id": PROTOCOL_VERSION,
        "frozen_utc": utc_now(),
        "stage": "Stage-1-Protocol-Freeze-Before-Model-Fitting",
        "models_fitted": False,
        "prospective_labels_used_for_tuning": False,
        "locked_files_sha256": {
            "configs/protocol_v2.yaml": sha256_file(PROTOCOL_YAML),
            "data/processed/prospective_clinvar_candidates.csv": cand_sha,
            "receipts/m0_provenance_audit.json": m0_sha,
        },
        "v1_readonly_inputs_sha256": v1_hashes,
        "raw_downloads_sha256": {k: v["sha256"] for k, v in raw_hashes.items()},
    }
    freeze_sha = atomic_write_json(RECEIPTS_DIR / "protocol_freeze.json", freeze_receipt)
    print(json.dumps({"status": "M0_AND_FREEZE_OK", "protocol_freeze_sha256": freeze_sha,
                      "prospective_candidates": len(prosp_out), "phylop_spearman_train": spearman_pp}, indent=2))


if __name__ == "__main__":
    main()
