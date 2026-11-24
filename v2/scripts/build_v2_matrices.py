#!/usr/bin/env python3
"""Stage 2A: Label-blind feature annotation for v1 (UCSC + AlphaMissense + cached GPN/AG) and Prospective ClinVar Holdout."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from hlv2.io_utils import atomic_write_csv, atomic_write_json, read_json, sha256_file, utc_now
from hlv2.live_annotate import (
    batch_fetch_gnomad_af,
    batch_fetch_gpn_star,
    batch_fetch_vep,
    extract_alphamissense_scores,
    extract_ucsc_bigwig_conservation,
    fetch_gnomad_constraints_by_gene,
)
from hlv2.protocol import PROTOCOL_VERSION, consequence_class_from_flags

REPO_ROOT = Path(__file__).resolve().parents[1]
V1_ROOT = Path("/home/seedna2/.gemini/antigravity/brain/c94c7cdc-dbd8-40be-8165-c1c697fb97c6/scratch/repos/clinvar-hearingloss-ml")
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
RECEIPTS_DIR = REPO_ROOT / "receipts"


def verify_protocol_freeze() -> dict:
    freeze_path = RECEIPTS_DIR / "protocol_freeze.json"
    freeze = read_json(freeze_path)
    if freeze.get("protocol_id") != PROTOCOL_VERSION:
        raise RuntimeError("Protocol ID mismatch in protocol_freeze.json")
    for rel_path, expected_sha in freeze["locked_files_sha256"].items():
        actual_sha = sha256_file(REPO_ROOT / rel_path)
        if actual_sha != expected_sha:
            raise RuntimeError(f"Frozen protocol artifact tampered: {rel_path}")
    return freeze


def build_v1_matrix(pp_bw: Path, pc_bw: Path, am_tsv: Path) -> tuple[pd.DataFrame, dict]:
    mm = pd.read_csv(V1_ROOT / "data" / "modeling_matrix.csv.gz")
    hl = mm[mm["p4_headline_cohort"] == 1].copy().reset_index(drop=True)
    kv = pd.read_csv(V1_ROOT / "predict" / "examples" / "known_variants_7125.csv")
    kv["variant_key"] = (
        kv["chrom"].astype(str) + "-" + kv["pos"].astype(str) + "-" + kv["ref"].astype(str) + "-" + kv["alt"].astype(str)
    )
    plm = pd.read_csv(V1_ROOT / "data" / "plm" / "plm_features.csv")[["VariationID", "esm1v_llr", "esm2_llr", "plm_scored"]]

    cache_records = []
    for line in (V1_ROOT / "predict" / "bundle" / "annotation_cache.jsonl").read_text().splitlines():
        r = json.loads(line)
        feats = r["features"]
        gpn_vals = [feats[c]["value"] if feats[c]["status"] == "observed" else np.nan for c in ("gpn_v100", "gpn_m447", "gpn_p243")]
        ag_avi = feats["avi"]["value"] if feats["avi"]["status"] == "observed" else np.nan
        ag_sp = feats["splice_sites"]["value"] if feats["splice_sites"]["status"] == "observed" else np.nan
        cache_records.append({
            "variant_key": r["variant_key"],
            "variant_type_cache": r["variant_type"],
            "in_common_4050": int(bool(r["in_common_4050"])),
            "transcript_id": str(r.get("transcript_ids") or ""),
            "gpn_v100": gpn_vals[0],
            "gpn_m447": gpn_vals[1],
            "gpn_p243": gpn_vals[2],
            "gpn_scored": int(all(pd.notna(v) for v in gpn_vals)),
            "ag_avi": ag_avi,
            "ag_splice_sites": ag_sp,
            "ag_scored": int(pd.notna(ag_avi) and pd.notna(ag_sp)),
        })
    cache_df = pd.DataFrame(cache_records)

    df = (
        hl.merge(kv[["variant_id", "chrom", "pos", "ref", "alt", "variant_key"]], left_on="VariationID", right_on="variant_id", validate="one_to_one")
        .drop(columns=["variant_id"])
        .merge(plm, on="VariationID", validate="one_to_one")
        .merge(cache_df, on="variant_key", validate="one_to_one")
    )

    # Label-blind UCSC conservation + AlphaMissense extraction
    coord_only = df[["variant_key", "chrom", "pos", "ref", "alt", "transcript_id"]].copy()
    print("[v1] Extracting UCSC phyloP100way & phastCons100way...", flush=True)
    ucsc_df = extract_ucsc_bigwig_conservation(coord_only, pp_bw, pc_bw)
    print("[v1] Extracting official AlphaMissense_hg38 scores...", flush=True)
    am_df = extract_alphamissense_scores(coord_only, am_tsv)

    df = df.merge(ucsc_df, on="variant_key", validate="one_to_one").merge(am_df, on="variant_key", validate="one_to_one")
    stats = {
        "n_rows": int(len(df)),
        "ucsc_phylop_present": int(df["ucsc_phylop100way"].notna().sum()),
        "ucsc_phastcons_present": int(df["ucsc_phastcons100way"].notna().sum()),
        "gpn_scored": int(df["gpn_scored"].sum()),
        "plm_scored": int(df["plm_scored"].sum()),
        "ag_scored": int(df["ag_scored"].sum()),
        "am_scored_total": int(df["am_scored"].sum()),
        "am_scored_in_missense_1328": int(df.loc[df["plm_scored"] == 1, "am_scored"].sum()),
    }
    return df, stats


def build_prospective_matrix(pp_bw: Path, pc_bw: Path, am_tsv: Path, v1_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    cand = pd.read_csv(PROC_DIR / "prospective_clinvar_candidates.csv")
    # Pass ONLY label-blind coordinate & gene identity columns to external annotators!
    blind = cand[["variant_key", "chrom", "pos", "ref", "alt", "GeneSymbol"]].copy()

    # 1. Ensembl VEP batch annotation
    vep_cache_path = PROC_DIR / "prospective_vep_cache.csv"
    if vep_cache_path.is_file():
        vep_df = pd.read_csv(vep_cache_path)
    else:
        print(f"[Prospective] Querying Ensembl VEP REST batch for {len(blind)} variants...", flush=True)
        vep_map = batch_fetch_vep(blind, batch_size=20, qps_delay=0.15)
        vep_rows = [{"variant_key": k, **v} for k, v in vep_map.items()]
        vep_df = pd.DataFrame(vep_rows)
        atomic_write_csv(vep_cache_path, vep_df)

    # 2. gnomAD v4.1 AF batch annotation
    af_cache_path = PROC_DIR / "prospective_gnomad_af_cache.csv"
    if af_cache_path.is_file():
        af_df = pd.read_csv(af_cache_path)
    else:
        print(f"[Prospective] Querying gnomAD v4.1 AF for {len(blind)} variants...", flush=True)
        af_map = batch_fetch_gnomad_af(blind, batch_size=30, delay_seconds=6.2)
        af_rows = [{"variant_key": k, **v} for k, v in af_map.items()]
        af_df = pd.DataFrame(af_rows)
        atomic_write_csv(af_cache_path, af_df)

    # 3. gnomAD v2.1.1 gene constraint (known v1 genes + live lookup for unseen genes, plus parity spot-check)
    cons_gene_cache = PROC_DIR / "prospective_gene_constraint_cache.csv"
    v1_gene_constraint = (
        v1_df.groupby("GeneSymbol")[["p3_gene_constraint_oe_lof_upper", "p3_gene_constraint_oe_mis_upper"]]
        .first()
        .apply(lambda r: (float(r.iloc[0]), float(r.iloc[1])), axis=1)
        .to_dict()
    )
    if cons_gene_cache.is_file():
        gc_df = pd.read_csv(cons_gene_cache)
    else:
        all_prosp_genes = sorted(set(blind["GeneSymbol"].astype(str)))
        print(f"[Prospective] Resolving gnomAD v2.1.1 constraint for {len(all_prosp_genes)} genes...", flush=True)
        gc_map = fetch_gnomad_constraints_by_gene(all_prosp_genes, v1_gene_Lookup=v1_gene_constraint, delay_seconds=1.0)
        gc_df = pd.DataFrame([{"GeneSymbol": g, **vals} for g, vals in gc_map.items()])
        atomic_write_csv(cons_gene_cache, gc_df)

    # 4. UCSC conservation
    print("[Prospective] Extracting UCSC phyloP100way & phastCons100way...", flush=True)
    ucsc_df = extract_ucsc_bigwig_conservation(blind, pp_bw, pc_bw)

    # 5. GPN-Star 3-checkpoint scores
    gpn_cache_path = PROC_DIR / "prospective_gpn_star_cache.csv"
    if gpn_cache_path.is_file():
        gpn_df = pd.read_csv(gpn_cache_path)
    else:
        print("[Prospective] Scanning HuggingFace songlab/gpn-star-scores by chromosome...", flush=True)
        gpn_df = batch_fetch_gpn_star(blind)
        atomic_write_csv(gpn_cache_path, gpn_df)

    # 6. Merge VEP transcript_id first so AlphaMissense matches canonical/MANE isoform
    merged = (
        cand.merge(vep_df, on="variant_key", how="left", validate="one_to_one")
        .merge(af_df, on="variant_key", how="left", validate="one_to_one")
        .merge(gc_df, on="GeneSymbol", how="left", validate="many_to_one")
        .merge(ucsc_df, on="variant_key", how="left", validate="one_to_one")
        .merge(gpn_df, on="variant_key", how="left", validate="one_to_one")
    )
    print("[Prospective] Extracting official AlphaMissense_hg38 scores...", flush=True)
    am_df = extract_alphamissense_scores(
        merged[["variant_key", "chrom", "pos", "ref", "alt", "transcript_id"]], am_tsv
    )
    merged = merged.merge(am_df, on="variant_key", how="left", validate="one_to_one")

    # Apply pre-specified feature-completeness gate from configs/protocol_v2.yaml
    g_vep = merged["p1_status"] == "ok_single"
    g_con = merged["p3_gene_constraint_oe_lof_upper"].notna()
    g_af = merged["p2_af_status"].isin(["LIVE_PASS", "NOT_IN_GNOMAD_R4", "LIVE_FILTERED"])
    g_ucsc = merged["ucsc_phylop100way"].notna() & merged["ucsc_phastcons100way"].notna()
    merged["prospective_feature_complete"] = (g_vep & g_con & g_af & g_ucsc).astype(int)

    valid = merged[merged["prospective_feature_complete"] == 1].copy().reset_index(drop=True)
    valid["consequence_class"] = valid.apply(consequence_class_from_flags, axis=1)
    valid["is_strict_missense"] = (valid["variant_type"] == "missense").astype(int)

    # Pre-specified prospective stratum boolean columns
    valid["All_Prospective_Ge1Star"] = 1
    valid["HighConf_Ge2Star"] = (valid["p4_review_star"] >= 2).astype(int)
    valid["Stratum_P_UnseenGene"] = valid["is_unseen_gene"].astype(int)
    valid["Stratum_P_NewVariantInKnownGene"] = (valid["is_unseen_gene"] == 0).astype(int)
    valid["Stratum_P_CodingNonTruncating"] = (valid["consequence_class"] == "coding_nontruncating").astype(int)
    valid["Stratum_P_Missense"] = valid["is_strict_missense"].astype(int)

    waterfall = {
        "candidates_initial": int(len(cand)),
        "pass_vep_ok_single": int(g_vep.sum()),
        "pass_gnomad_constraint": int((g_vep & g_con).sum()),
        "pass_gnomad_af": int((g_vep & g_con & g_af).sum()),
        "pass_ucsc_conservation_final": int(len(valid)),
        "final_strata_counts": {
            s: {
                "n": int((valid[s] == 1).sum()),
                "positive_plp": int(((valid[s] == 1) & (valid["y"] == 1)).sum()),
                "negative_blb": int(((valid[s] == 1) & (valid["y"] == 0)).sum()),
                "n_gene_groups": int(valid.loc[valid[s] == 1, "p4_gene_group"].nunique()),
            }
            for s in [
                "All_Prospective_Ge1Star",
                "HighConf_Ge2Star",
                "Stratum_P_UnseenGene",
                "Stratum_P_NewVariantInKnownGene",
                "Stratum_P_CodingNonTruncating",
                "Stratum_P_Missense",
            ]
        },
        "foundation_coverage_in_final": {
            "gpn_scored": int(valid["gpn_scored"].sum()),
            "am_scored": int(valid["am_scored"].sum()),
            "am_scored_in_missense": int(valid.loc[valid["Stratum_P_Missense"] == 1, "am_scored"].sum()),
        },
    }
    return valid, waterfall


def main() -> None:
    t0 = time.monotonic()
    verify_protocol_freeze()
    pp_bw = RAW_DIR / "hg38.phyloP100way.bw"
    pc_bw = RAW_DIR / "hg38.phastCons100way.bw"
    am_tsv = RAW_DIR / "AlphaMissense_hg38.tsv.gz"

    v1_df, v1_stats = build_v1_matrix(pp_bw, pc_bw, am_tsv)
    v1_out = PROC_DIR / "v1_v2_modeling_matrix.csv.gz"
    v1_df.to_csv(v1_out, index=False, compression="gzip", lineterminator="\n", float_format="%.17g")

    prosp_df, prosp_stats = build_prospective_matrix(pp_bw, pc_bw, am_tsv, v1_df)
    prosp_out = PROC_DIR / "prospective_v2_modeling_matrix.csv.gz"
    prosp_df.to_csv(prosp_out, index=False, compression="gzip", lineterminator="\n", float_format="%.17g")

    # Strict zero-overlap check between v1 (all 8,056) and final prospective matrix
    mm_all = pd.read_csv(V1_ROOT / "data" / "modeling_matrix.csv.gz")
    if set(prosp_df["VariationID"].astype(int)) & set(mm_all["VariationID"].astype(int)):
        raise RuntimeError("VariationID overlap detected between v1 and prospective matrix!")
    if set(prosp_df["variant_key"].astype(str)) & set(v1_df["variant_key"].astype(str)):
        raise RuntimeError("Coordinate overlap detected between v1 and prospective matrix!")

    manifest = {
        "protocol_id": PROTOCOL_VERSION,
        "generated_utc": utc_now(),
        "elapsed_seconds": float(time.monotonic() - t0),
        "protocol_freeze_sha256": sha256_file(RECEIPTS_DIR / "protocol_freeze.json"),
        "outputs_sha256": {
            "data/processed/v1_v2_modeling_matrix.csv.gz": sha256_file(v1_out),
            "data/processed/prospective_v2_modeling_matrix.csv.gz": sha256_file(prosp_out),
        },
        "v1_matrix_summary": v1_stats,
        "prospective_matrix_waterfall": prosp_stats,
    }
    atomic_write_json(RECEIPTS_DIR / "annotation_manifest_v2.json", manifest)
    print(json.dumps({"status": "STAGE_2A_ANNOTATIONS_OK", "v1_stats": v1_stats, "prospective": prosp_stats}, indent=2))


if __name__ == "__main__":
    main()
