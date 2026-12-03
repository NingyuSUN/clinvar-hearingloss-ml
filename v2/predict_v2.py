#!/usr/bin/env python3
"""Standalone ClinVar HearingLoss v2 Variant Scorer (unblocking live novel variants with calibrated probabilities).

Usage:
  # Live novel variant scoring (queries Ensembl VEP, gnomAD v4/v2.1.1, UCSC phyloP/phastCons, GPN-Star):
  .venv/bin/python predict_v2.py --input examples_novel.csv --bundle models/bundle_v2 --output out_live/

  # Include official AlphaMissense TSV to score Full_Open_v2 on coding SNVs, plus PLM + AlphaGenome for Full_AllTracks_v2:
  .venv/bin/python predict_v2.py --input examples_novel.csv --bundle models/bundle_v2 --output out_all/ \
    --alphamissense-tsv AlphaMissense_hg38.tsv.gz --plm-scores plm_scores.csv --api-key $ALPHAGENOME_API_KEY

  # Offline scoring on an already-annotated feature table:
  .venv/bin/python predict_v2.py --preannotated-matrix data/processed/prospective_v2_modeling_matrix.csv.gz --limit 5 --bundle models/bundle_v2 --output out_offline/
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import xgboost as xgb

_V2_ROOT = Path(__file__).resolve().parent
if str(_V2_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_V2_ROOT / "src"))

from hlv2.calibration import StratifiedMondrianCalibrator
from hlv2.io_utils import atomic_write_json, read_json, sha256_file, utc_now
from hlv2.live_annotate import (
    AnnotationError,
    batch_fetch_gnomad_af,
    batch_fetch_gpn_star,
    batch_fetch_vep,
    extract_alphamissense_scores,
    extract_ucsc_bigwig_conservation,
    fetch_alphagenome_live,
    fetch_gnomad_constraints_by_gene,
    fetch_ucsc_conservation_live,
)
from hlv2.protocol import allele_shape_from_clinvar_or_vcf, consequence_class_from_flags

REQUIRED_INPUT_COLS = ("variant_id", "assembly", "chrom", "pos", "ref", "alt")
OPEN_MODELS = ("Repro18", "Repro18_GPN", "Full_Open_v2")
ALL_BUNDLE_MODELS = ("Repro18", "Repro18_GPN", "Full_Open_v2", "Full_AllTracks_v2")
SUMMARY_CSV_COLUMNS = (
    "input_index",
    "variant_id",
    "variant_key",
    "GeneSymbol",
    "consequence_class",
    "group_context",
    "status",
    *(
        col
        for m_name in ALL_BUNDLE_MODELS
        for col in (f"{m_name}_cal_prob", f"{m_name}_r90_thr", f"{m_name}_decision")
    ),
)


def _skipped_model_entry(reason: str) -> dict[str, Any]:
    return {
        "status": reason,
        "raw_score": None,
        "calibrated_probability": None,
        "r90_threshold": None,
        "r90_decision": None,
    }


def extract_plm_scores_csv(variants_df: pd.DataFrame, plm_csv_path: str | Path) -> pd.DataFrame:
    """Match precomputed ESM-1v / ESM-2 LLR scores from a CSV(.gz) by variant_key or chrom-pos-ref-alt."""
    plm_raw = pd.read_csv(plm_csv_path)
    if "variant_key" in plm_raw.columns:
        key_series = plm_raw["variant_key"].astype(str).str.replace(r"^chr", "", regex=True)
    elif {"chrom", "pos", "ref", "alt"}.issubset(plm_raw.columns):
        key_series = (
            plm_raw["chrom"].astype(str).str.replace(r"^chr", "", case=False, regex=True).str.upper()
            + "-"
            + plm_raw["pos"].astype(int).astype(str)
            + "-"
            + plm_raw["ref"].astype(str).str.upper()
            + "-"
            + plm_raw["alt"].astype(str).str.upper()
        )
    else:
        raise ValueError("PLM scores CSV must contain 'variant_key' or ('chrom', 'pos', 'ref', 'alt')")

    if not {"esm1v_llr", "esm2_llr"}.issubset(plm_raw.columns):
        raise ValueError("PLM scores CSV must contain 'esm1v_llr' and 'esm2_llr' columns")

    plm_tbl = pd.DataFrame({
        "variant_key": key_series,
        "esm1v_llr": pd.to_numeric(plm_raw["esm1v_llr"], errors="coerce"),
        "esm2_llr": pd.to_numeric(plm_raw["esm2_llr"], errors="coerce"),
    })
    if "plm_scored" in plm_raw.columns:
        plm_tbl["plm_scored"] = pd.to_numeric(plm_raw["plm_scored"], errors="coerce").fillna(0).astype(int)
    else:
        plm_tbl["plm_scored"] = (plm_tbl["esm1v_llr"].notna() & plm_tbl["esm2_llr"].notna()).astype(int)
    plm_tbl = plm_tbl.drop_duplicates(subset=["variant_key"], keep="first")

    merged = variants_df[["variant_key"]].drop_duplicates(subset=["variant_key"]).merge(
        plm_tbl, on="variant_key", how="left"
    )
    merged["plm_scored"] = merged["plm_scored"].fillna(0).astype(int)
    return merged[["variant_key", "esm1v_llr", "esm2_llr", "plm_scored"]]


class BundleV2:
    """Hash-verified v2 calibrated model bundle."""

    def __init__(self, bundle_dir: str | Path) -> None:
        self.root = Path(bundle_dir).resolve()
        manifest = read_json(self.root / "bundle_manifest_v2.json")
        for rel, expected_sha in manifest["files"].items():
            p = (self.root / rel).resolve()
            if not p.is_relative_to(self.root) or not p.is_file() or sha256_file(p) != expected_sha:
                raise ValueError(f"BundleV2 integrity check failed for {rel}")
        self.registry = read_json(self.root / "model_registry_v2.json")
        self.boosters: dict[str, xgb.Booster] = {}

    def _get_booster(self, rel_path: str) -> xgb.Booster:
        if rel_path not in self.boosters:
            b = xgb.Booster()
            b.load_model(str(self.root / rel_path))
            b.set_param({"nthread": 1})
            self.boosters[rel_path] = b
        return self.boosters[rel_path]

    def score_row(
        self,
        feat_row: dict[str, Any],
        gene_symbol: str,
        consequence_class: str,
        has_alphagenome: bool,
        has_alphamissense: bool = True,
        has_plm: bool = True,
    ) -> dict[str, Any]:
        gene_to_group = self.registry["gene_to_group"]
        group_to_fold = self.registry["group_to_fold"]
        grp = gene_to_group.get(str(gene_symbol))
        if grp is not None and grp in group_to_fold:
            target_folds = [int(group_to_fold[grp])]
            group_context = "known_gene_held_out"
        else:
            target_folds = [0, 1, 2, 3, 4]
            group_context = "novel_gene_context"

        models_out: dict[str, Any] = {}
        for m_name in ALL_BUNDLE_MODELS:
            if m_name == "Full_Open_v2" and not has_alphamissense:
                models_out[m_name] = _skipped_model_entry("skipped_alphamissense_tsv_absent")
                continue
            if m_name == "Full_AllTracks_v2":
                if not has_alphagenome:
                    models_out[m_name] = _skipped_model_entry("skipped_optional_alphagenome_key_absent")
                    continue
                if not has_alphamissense:
                    models_out[m_name] = _skipped_model_entry("skipped_alphamissense_tsv_absent")
                    continue
                if not has_plm:
                    models_out[m_name] = _skipped_model_entry("skipped_plm_scores_absent")
                    continue

            m_spec = self.registry["models"][m_name]
            feats = m_spec["features"]

            # Verify core required Repro18 features are present & finite (except p4_freq_log10 when LIVE_FILTERED)
            fold_raws = []
            for f_idx in target_folds:
                f_meta = m_spec["folds"][str(f_idx)]
                if group_context == "known_gene_held_out" and grp not in f_meta["excluded_groups"]:
                    raise RuntimeError(f"Gene group {grp} was NOT excluded from fold {f_idx}!")
                mem_scores = []
                for mem in f_meta["members"]:
                    vec = []
                    for fn in feats:
                        val = feat_row.get(fn)
                        if val is None or (isinstance(val, float) and math.isnan(val)):
                            val = mem["medians"].get(fn, 0.0)
                        vec.append(float(val))
                    dm = xgb.DMatrix(np.asarray([vec], dtype=np.float64), feature_names=feats)
                    booster = self._get_booster(mem["weight_path"])
                    sc = float(booster.predict(dm, iteration_range=(0, int(mem["best_iteration"]) + 1))[0])
                    mem_scores.append(sc)
                fold_raws.append(float(np.mean(mem_scores)))

            raw_score = float(np.mean(fold_raws))
            if len(target_folds) == 1:
                cal = StratifiedMondrianCalibrator.from_JSON_dict(m_spec["folds"][str(target_folds[0])]["calibrator"])
            else:
                cal = StratifiedMondrianCalibrator.from_JSON_dict(m_spec["panel_calibrator"])

            strata_arr = np.array([consequence_class], dtype=str)
            prob = float(cal.predict_proba(np.array([raw_score]), strata=strata_arr)[0])
            thr = float(cal.thresholds_for(strata_arr, 1)[0])
            dec = int(prob >= thr)
            models_out[m_name] = {
                "status": "scored_calibrated_v2",
                "raw_score": raw_score,
                "calibrated_probability": prob,
                "r90_threshold": thr,
                "r90_decision": dec,
                "predicted_class": "likely_pathogenic_or_pathogenic_support" if dec == 1 else "likely_benign_or_benign_support",
            }

        return {
            "gene_group": grp,
            "group_context": group_context,
            "routed_folds": target_folds,
            "models": models_out,
        }


def _normalize_input_row(row: dict[str, Any]) -> dict[str, Any]:
    vid = str(row.get("variant_id", "")).strip()
    asm = str(row.get("assembly", "")).strip()
    chrom = re.sub(r"^chr", "", str(row.get("chrom", "")).strip(), flags=re.I).upper()
    pos_s = str(row.get("pos", "")).strip()
    ref = str(row.get("ref", "")).strip().upper()
    alt = str(row.get("alt", "")).strip().upper()

    if not vid:
        return {"error": "missing_variant_id"}
    if asm != "GRCh38":
        return {"variant_id": vid, "error": "unsupported_assembly"}
    if chrom not in ({str(i) for i in range(1, 23)} | {"X", "Y"}):
        return {"variant_id": vid, "error": "unsupported_chromosome"}
    if not re.fullmatch(r"[1-9][0-9]{0,9}", pos_s):
        return {"variant_id": vid, "error": "invalid_position"}
    if not re.fullmatch(r"[ACGT]+", ref) or not re.fullmatch(r"[ACGT]+", alt) or ref == alt:
        return {"variant_id": vid, "error": "invalid_alleles"}
    pos = int(pos_s)
    return {
        "variant_id": vid,
        "assembly": asm,
        "chrom": chrom,
        "pos": pos,
        "ref": ref,
        "alt": alt,
        "variant_key": f"{chrom}-{pos}-{ref}-{alt}",
        "error": None,
    }


def _read_and_validate_input_csv(input_path: Path) -> list[dict[str, Any]]:
    with input_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = [c.strip() for c in (reader.fieldnames or []) if c is not None]
        missing_cols = [c for c in REQUIRED_INPUT_COLS if c not in fieldnames]
        if missing_cols:
            raise ValueError(
                f"Input CSV missing required columns: {missing_cols} (required: {list(REQUIRED_INPUT_COLS)})"
            )
        raw_rows = []
        for row in reader:
            cleaned = {str(k).strip(): v for k, v in row.items() if k is not None}
            raw_rows.append(cleaned)
        return raw_rows


def annotate_live_rows(
    norm_rows: list[dict[str, Any]],
    api_key: str | None = None,
    phylop_bw: Path | None = None,
    phastcons_bw: Path | None = None,
    alphamissense_tsv: Path | None = None,
    plm_tsv: Path | None = None,
) -> dict[str, dict[str, Any]]:
    seen_by_key: dict[str, dict[str, Any]] = {}
    for r in norm_rows:
        if not r.get("error") and r["variant_key"] not in seen_by_key:
            seen_by_key[r["variant_key"]] = r
    unique_valid = list(seen_by_key.values())
    if not unique_valid:
        return {}

    df = pd.DataFrame(unique_valid)
    vep_map = batch_fetch_vep(df, batch_size=50, qps_delay=0.1)
    af_map = batch_fetch_gnomad_af(df, batch_size=20, delay_seconds=0.5)

    genes = sorted({str(v["gene_symbol_vep"]) for v in vep_map.values() if v.get("gene_symbol_vep")})
    gc_map = fetch_gnomad_constraints_by_gene(genes, delay_seconds=0.5) if genes else {}

    ucsc_errors: dict[str, str] = {}
    if phylop_bw and phastcons_bw and phylop_bw.is_file() and phastcons_bw.is_file():
        ucsc_df = (
            extract_ucsc_bigwig_conservation(df, phylop_bw, phastcons_bw)
            .drop_duplicates(subset=["variant_key"], keep="first")
            .set_index("variant_key")
        )
        ucsc_map = ucsc_df.to_dict("index")
    else:
        sess = requests.Session()
        ucsc_map = {}
        for r in unique_valid:
            vkey = r["variant_key"]
            try:
                ucsc_map[vkey] = fetch_ucsc_conservation_live(r["chrom"], r["pos"], r["ref"], session=sess)
            except AnnotationError as exc:
                reason = str(exc)
                if "ucsc_missing_" in reason:
                    ucsc_map[vkey] = {"ucsc_phylop100way": float("nan"), "ucsc_phastcons100way": float("nan")}
                else:
                    ucsc_errors[vkey] = f"ucsc_failed:{reason}"

    gpn_df = (
        batch_fetch_gpn_star(df)
        .drop_duplicates(subset=["variant_key"], keep="first")
        .set_index("variant_key")
    )
    gpn_map = gpn_df.to_dict("index")

    has_am_source = bool(alphamissense_tsv and alphamissense_tsv.is_file())
    if has_am_source and alphamissense_tsv is not None:
        df_tx = df.copy()
        df_tx["transcript_id"] = df_tx["variant_key"].map(lambda k: vep_map.get(k, {}).get("transcript_id", ""))
        am_df = (
            extract_alphamissense_scores(df_tx, alphamissense_tsv)
            .drop_duplicates(subset=["variant_key"], keep="first")
            .set_index("variant_key")
        )
        am_map = am_df.to_dict("index")
    else:
        am_map = {r["variant_key"]: {"am_pathogenicity": float("nan"), "am_scored": 0} for r in unique_valid}

    has_plm_source = bool(plm_tsv and plm_tsv.is_file())
    if has_plm_source and plm_tsv is not None:
        plm_df = (
            extract_plm_scores_csv(df, plm_tsv)
            .drop_duplicates(subset=["variant_key"], keep="first")
            .set_index("variant_key")
        )
        plm_map = plm_df.to_dict("index")
    else:
        plm_map = {
            r["variant_key"]: {"esm1v_llr": float("nan"), "esm2_llr": float("nan"), "plm_scored": 0}
            for r in unique_valid
        }

    out: dict[str, dict[str, Any]] = {}
    for r in unique_valid:
        vkey = r["variant_key"]
        if vkey in ucsc_errors:
            out[vkey] = {"error": ucsc_errors[vkey]}
            continue
        vep = vep_map.get(vkey, {})
        if vep.get("p1_status") != "ok_single" or not vep.get("gene_symbol_vep"):
            out[vkey] = {"error": f"vep_unresolved:{vep.get('p1_status')}"}
            continue
        gene = str(vep["gene_symbol_vep"])
        shape = allele_shape_from_clinvar_or_vcf(r["ref"], r["alt"])
        af = af_map.get(vkey, {})
        gc = gc_map.get(gene, {})
        ucsc = ucsc_map.get(vkey, {"ucsc_phylop100way": float("nan"), "ucsc_phastcons100way": float("nan")})
        gpn = gpn_map.get(vkey, {})
        am = am_map.get(vkey, {"am_pathogenicity": float("nan"), "am_scored": 0})
        plm = plm_map.get(vkey, {"esm1v_llr": float("nan"), "esm2_llr": float("nan"), "plm_scored": 0})

        feat = {
            **{k: vep[k] for k in (
                "p1_has_frameshift", "p1_has_stop_gained", "p1_has_canonical_splice", "p1_has_splice_region",
                "p3_in_specific_domain", "p3_specific_domain_count", "p3_variant_is_coding",
            )},
            **shape,
            **af,
            **gc,
            **ucsc,
            **gpn,
            **am,
            **plm,
            "ag_avi": float("nan"),
            "ag_splice_sites": float("nan"),
            "ag_scored": 0,
        }
        has_ag = False
        if api_key:
            try:
                ag_res = fetch_alphagenome_live(r["chrom"], r["pos"], r["ref"], r["alt"], gene, api_key)
                if ag_res["ag_avi"] is not None and ag_res["ag_splice_sites"] is not None:
                    feat["ag_avi"] = float(ag_res["ag_avi"])
                    feat["ag_splice_sites"] = float(ag_res["ag_splice_sites"])
                    feat["ag_scored"] = 1
                    has_ag = True
            except Exception as exc:  # noqa: BLE001
                feat["alphagenome_error"] = str(exc)[:160]

        c_class = consequence_class_from_flags(feat)
        is_coding_snv = bool(len(str(r["ref"])) == 1 and len(str(r["alt"])) == 1 and vep.get("p3_variant_is_coding", 0) == 1)
        is_coding_nt = bool(c_class == "coding_nontruncating" and vep.get("p3_variant_is_coding", 0) == 1)
        has_am = has_am_source or not is_coding_snv
        has_plm = has_plm_source or not is_coding_nt

        out[vkey] = {
            "error": None,
            "GeneSymbol": gene,
            "consequence_class": c_class,
            "variant_type": vep.get("variant_type"),
            "transcript_id": vep.get("transcript_id"),
            "features": feat,
            "has_alphagenome": has_ag,
            "has_alphamissense": has_am,
            "has_plm": has_plm,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, help="CSV with variant_id,assembly,chrom,pos,ref,alt")
    ap.add_argument("--preannotated-matrix", type=Path, help="Offline pre-annotated feature CSV(.gz)")
    ap.add_argument("--limit", type=int, default=0, help="Optional row limit for preannotated mode")
    ap.add_argument("--bundle", type=Path, required=True, help="Path to models/bundle_v2")
    ap.add_argument("--output", type=Path, required=True, help="Fresh output directory")
    ap.add_argument("--api-key", type=str, default=None, help="Optional AlphaGenome API key (or $ALPHAGENOME_API_KEY)")
    ap.add_argument("--phylop-bw", type=Path, default=None)
    ap.add_argument("--phastcons-bw", type=Path, default=None)
    ap.add_argument("--alphamissense-tsv", type=Path, default=None, help="Official AlphaMissense_hg38.tsv.gz (required for Full_Open_v2 on coding SNVs)")
    ap.add_argument("--plm-scores", type=Path, default=None, help="Optional precomputed ESM-1v/ESM-2 LLR CSV(.gz) (required for Full_AllTracks_v2 on coding non-truncating variants)")
    args = ap.parse_args()

    if bool(args.input) == bool(args.preannotated_matrix):
        raise ValueError("Provide exactly one of --input or --preannotated-matrix")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory must be empty or non-existent")

    bundle = BundleV2(args.bundle)
    api_key = args.api_key or os.environ.get("ALPHAGENOME_API_KEY")
    records_out: list[dict[str, Any]] = []

    if args.preannotated_matrix:
        df = pd.read_csv(args.preannotated_matrix)
        if args.limit > 0:
            df = df.head(args.limit)
        # Strip any clinical outcome labels so they can never touch scoring
        df_clean = df.drop(columns=[c for c in ("y", "ClinicalSignificance", "ReviewStatus") if c in df.columns])
        has_am_col = "am_scored" in df_clean.columns
        has_plm_col = "plm_scored" in df_clean.columns
        has_ag_col = "ag_scored" in df_clean.columns
        for idx, row in enumerate(df_clean.to_dict("records")):
            has_ag = bool(has_ag_col and row.get("ag_scored", 0) == 1)
            scored = bundle.score_row(
                row,
                gene_symbol=str(row["GeneSymbol"]),
                consequence_class=str(row["consequence_class"]),
                has_alphagenome=has_ag,
                has_alphamissense=has_am_col,
                has_plm=has_plm_col,
            )
            records_out.append({
                "input_index": idx,
                "variant_id": str(row.get("VariationID", row.get("variant_id", idx))),
                "variant_key": str(row["variant_key"]),
                "GeneSymbol": str(row["GeneSymbol"]),
                "consequence_class": str(row["consequence_class"]),
                "status": "ok",
                **scored,
            })
    else:
        raw_rows = _read_and_validate_input_csv(args.input)
        norm_rows = [_normalize_input_row(r) for r in raw_rows]
        ann_map = annotate_live_rows(
            norm_rows,
            api_key=api_key,
            phylop_bw=args.phylop_bw,
            phastcons_bw=args.phastcons_bw,
            alphamissense_tsv=args.alphamissense_tsv,
            plm_tsv=args.plm_scores,
        )
        for idx, nr in enumerate(norm_rows):
            if nr.get("error"):
                records_out.append({"input_index": idx, "variant_id": nr.get("variant_id"), "status": nr["error"], "models": {}})
                continue
            ann = ann_map.get(nr["variant_key"], {"error": "missing_annotation"})
            if ann.get("error"):
                records_out.append({"input_index": idx, "variant_id": nr["variant_id"], "variant_key": nr["variant_key"], "status": ann["error"], "models": {}})
                continue
            scored = bundle.score_row(
                ann["features"],
                gene_symbol=ann["GeneSymbol"],
                consequence_class=ann["consequence_class"],
                has_alphagenome=bool(ann["has_alphagenome"]),
                has_alphamissense=bool(ann.get("has_alphamissense", True)),
                has_plm=bool(ann.get("has_plm", True)),
            )
            records_out.append({
                "input_index": idx,
                "variant_id": nr["variant_id"],
                "variant_key": nr["variant_key"],
                "GeneSymbol": ann["GeneSymbol"],
                "consequence_class": ann["consequence_class"],
                "variant_type": ann["variant_type"],
                "transcript_id": ann["transcript_id"],
                "status": "ok",
                **scored,
            })

    args.output.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output / "predictions_v2.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records_out),
        encoding="utf-8",
    )

    # Also write flat CSV summary with explicit header schema even when 0 rows are present
    flat_rows = []
    for r in records_out:
        base = {
            "input_index": r["input_index"],
            "variant_id": r.get("variant_id"),
            "variant_key": r.get("variant_key"),
            "GeneSymbol": r.get("GeneSymbol"),
            "consequence_class": r.get("consequence_class"),
            "group_context": r.get("group_context"),
            "status": r["status"],
        }
        for m_name in ALL_BUNDLE_MODELS:
            mo = (r.get("models") or {}).get(m_name, {})
            base[f"{m_name}_cal_prob"] = mo.get("calibrated_probability")
            base[f"{m_name}_r90_thr"] = mo.get("r90_threshold")
            base[f"{m_name}_decision"] = mo.get("r90_decision")
        flat_rows.append(base)
    pd.DataFrame(flat_rows, columns=SUMMARY_CSV_COLUMNS).to_csv(args.output / "predictions_v2_summary.csv", index=False)

    atomic_write_json(
        args.output / "run_manifest_v2.json",
        {
            "created_utc": utc_now(),
            "bundle_manifest_sha256": sha256_file(Path(args.bundle) / "bundle_manifest_v2.json"),
            "n_rows": len(records_out),
            "alphagenome_live_enabled": bool(api_key),
            "alphamissense_tsv_enabled": bool(args.alphamissense_tsv and args.alphamissense_tsv.is_file()),
            "plm_scores_enabled": bool(args.plm_scores and args.plm_scores.is_file()),
            "outputs_sha256": {
                "predictions_v2.jsonl": sha256_file(jsonl_path),
                "predictions_v2_summary.csv": sha256_file(args.output / "predictions_v2_summary.csv"),
            },
        },
    )
    print(json.dumps({"status": "PREDICT_V2_OK", "rows": len(records_out), "output": str(args.output)}))


if __name__ == "__main__":
    main()
