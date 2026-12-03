"""Reproducible batch & live single-variant feature annotators (VEP, gnomAD, UCSC, GPN-Star, AlphaMissense, optional AlphaGenome)."""
from __future__ import annotations

import gzip
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .protocol import CURATED_DOMAIN_DBS, NOT_OBSERVED_FLOOR_AF

ENSEMBL_REST = "https://rest.ensembl.org"
GNOMAD_API = "https://gnomad.broadinstitute.org/api"
UCSC_API = "https://api.genome.ucsc.edu/getData/track"
GPN_STAR_ROOT = "hf://datasets/songlab/gpn-star-scores/data"
USER_AGENT = "clinvar-hearingloss-v2/2.0 (reproducible-genomics)"


class AnnotationError(RuntimeError):
    """Structured live annotation failure."""


def _http_json(
    session: requests.Session,
    method: str,
    url: str,
    *,
    source: str,
    max_retries: int = 4,
    backoff: float = 1.5,
    timeout: float = 30.0,
    **kwargs: Any,
) -> Any:
    headers = dict(kwargs.pop("headers", {}) or {})
    headers.setdefault("User-Agent", USER_AGENT)
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = session.request(method, url, headers=headers, timeout=timeout, **kwargs)
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = float(resp.headers.get("Retry-After", backoff * (2 ** attempt)))
                time.sleep(min(retry_after, 20.0))
                continue
            if resp.status_code != 200:
                raise AnnotationError(f"{source}_http_{resp.status_code}")
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            time.sleep(backoff * (2 ** attempt))
    raise AnnotationError(f"{source}_request_failed:{last_exc}")


# ---------------------------------------------------------------------------
# 1. UCSC GRCh38 Conservation (phyloP100way + phastCons100way)
# ---------------------------------------------------------------------------
def extract_ucsc_bigwig_conservation(
    variants_df: pd.DataFrame,
    phylop_bw_path: str | Path,
    phastcons_bw_path: str | Path,
) -> pd.DataFrame:
    """Deterministic GRCh38 conservation over reference span [pos-1, pos-1+len(ref)).

    For SNVs (len(ref)==1), queries exact 1-bp coordinate [pos-1, pos).
    For multi-base deletions/indels, takes max conservation over the reference span
    (capturing the most evolutionarily constrained disrupted base).
    """
    import pyBigWig

    bw_pp = pyBigWig.open(str(phylop_bw_path))
    bw_pc = pyBigWig.open(str(phastcons_bw_path))
    pp_chroms = bw_pp.chroms()
    pc_chroms = bw_pc.chroms()

    phylop_vals = np.full(len(variants_df), np.nan, dtype=np.float64)
    phast_vals = np.full(len(variants_df), np.nan, dtype=np.float64)

    for i, row in enumerate(variants_df.itertuples(index=False)):
        chrom_raw = str(row.chrom).replace("chr", "")
        ucsc_chr = "chrM" if chrom_raw in ("MT", "M") else f"chr{chrom_raw}"
        pos = int(row.pos)
        span = max(1, len(str(row.ref)))
        start = pos - 1
        end = start + span
        if ucsc_chr in pp_chroms and 0 <= start < pp_chroms[ucsc_chr]:
            end_clamped = min(end, pp_chroms[ucsc_chr])
            arr = np.asarray(bw_pp.values(ucsc_chr, start, end_clamped), dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            if len(finite):
                phylop_vals[i] = float(np.max(finite))
        if ucsc_chr in pc_chroms and 0 <= start < pc_chroms[ucsc_chr]:
            end_clamped = min(end, pc_chroms[ucsc_chr])
            arr = np.asarray(bw_pc.values(ucsc_chr, start, end_clamped), dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            if len(finite):
                phast_vals[i] = float(np.max(finite))

    bw_pp.close()
    bw_pc.close()
    out = variants_df[["variant_key"]].copy()
    out["ucsc_phylop100way"] = phylop_vals
    out["ucsc_phastcons100way"] = phast_vals
    return out


def fetch_ucsc_conservation_live(
    chrom: str,
    pos: int,
    ref: str,
    session: requests.Session | None = None,
    timeout: float = 20.0,
) -> dict[str, float]:
    """Live UCSC REST API lookup for phyloP100way & phastCons100way (used by predict_v2.py when no local .bw is passed)."""
    sess = session or requests.Session()
    chrom_clean = str(chrom).replace("chr", "")
    ucsc_chr = "chrM" if chrom_clean in ("MT", "M") else f"chr{chrom_clean}"
    start = int(pos) - 1
    end = start + max(1, len(str(ref)))
    scores: dict[str, float] = {}
    for col, track in [("ucsc_phylop100way", "phyloP100way"), ("ucsc_phastcons100way", "phastCons100way")]:
        payload = _http_json(
            sess,
            "GET",
            UCSC_API,
            source="ucsc",
            timeout=timeout,
            params={"genome": "hg38", "track": track, "chrom": ucsc_chr, "start": start, "end": end},
        )
        if not isinstance(payload, dict) or not isinstance(payload.get(track), list):
            raise AnnotationError(f"ucsc_invalid_{track}")
        rows = payload[track]
        vals = [float(r["value"]) for r in rows if isinstance(r, dict) and "value" in r and math.isfinite(float(r["value"]))]
        scores[col] = float(max(vals)) if vals else float("nan")
    return scores


# ---------------------------------------------------------------------------
# 2. Ensembl VEP REST (Single & Batch POST /vep/human/region)
# ---------------------------------------------------------------------------
def vcf_to_ensembl_region_input(chrom: str, pos: int, ref: str, alt: str, vid: str = ".") -> str:
    """Format VCF record into Ensembl VEP POST region line ``CHR POS ID REF ALT . . .``."""
    return f"{chrom} {int(pos)} {vid} {ref} {alt} . . ."


def parse_vep_record(record: dict[str, Any], target_gene: str | None = None) -> dict[str, Any]:
    """Select best transcript (target_gene -> MANE Select -> canonical -> protein_coding -> any) and extract v1/v2 flags."""
    transcripts = record.get("transcript_consequences") or []
    if not transcripts:
        return {"p1_status": "no_transcript_consequences"}

    def _rank(tc: dict[str, Any]) -> tuple[int, int, int, int]:
        gene_match = 0 if (target_gene and tc.get("gene_symbol") == target_gene) else 1
        mane = 0 if tc.get("mane_select") else 1
        canon = 0 if tc.get("canonical") else 1
        coding = 0 if tc.get("biotype") == "protein_coding" else 1
        return (gene_match, mane, canon, coding)

    chosen = min(transcripts, key=_rank)
    terms = set(chosen.get("consequence_terms") or [])
    domains = chosen.get("domains") or []
    curated = [d for d in domains if isinstance(d, dict) and d.get("db") in CURATED_DOMAIN_DBS]
    is_coding = (chosen.get("biotype") == "protein_coding") and bool(chosen.get("protein_start"))

    # Guard from docs/data.md: 3'-UTR position is not a stop gain
    is_utr3 = "3_prime_UTR_variant" in terms

    has_fs = 1.0 if "frameshift_variant" in terms else 0.0
    has_sg = 1.0 if ("stop_gained" in terms and not is_utr3) else 0.0
    has_cs = 1.0 if (terms & {"splice_donor_variant", "splice_acceptor_variant"}) else 0.0
    has_sr = 1.0 if "splice_region_variant" in terms else 0.0

    # Fine-grained subtype for missense/routing stratification
    if has_fs == 1.0 or has_sg == 1.0:
        vtype = "truncating"
    elif has_cs == 1.0:
        vtype = "canonical_splice"
    elif "missense_variant" in terms:
        vtype = "missense"
    elif terms & {"splice_region_variant", "splice_donor_5th_base_variant", "splice_donor_region_variant", "splice_polypyrimidine_tract_variant"}:
        vtype = "splice_region"
    elif terms & {"synonymous_variant", "stop_retained_variant"}:
        vtype = "synonymous"
    elif is_coding:
        vtype = "other_coding"
    else:
        vtype = "noncoding_or_other"

    return {
        "p1_status": "ok_single",
        "gene_symbol_vep": chosen.get("gene_symbol"),
        "transcript_id": chosen.get("transcript_id"),
        "transcript_policy": "mane_select" if chosen.get("mane_select") else ("canonical" if chosen.get("canonical") else "other"),
        "variant_type": vtype,
        "consequence_terms": "&".join(sorted(terms)),
        "amino_acids": chosen.get("amino_acids"),
        "protein_start": chosen.get("protein_start"),
        "protein_end": chosen.get("protein_end"),
        "p1_has_frameshift": has_fs,
        "p1_has_stop_gained": has_sg,
        "p1_has_canonical_splice": has_cs,
        "p1_has_splice_region": has_sr,
        "p3_in_specific_domain": 1.0 if curated else 0.0,
        "p3_specific_domain_count": float(len(curated)),
        "p3_variant_is_coding": 1.0 if is_coding else 0.0,
    }


def batch_fetch_vep(
    variants_df: pd.DataFrame,
    batch_size: int = 20,
    qps_delay: float = 0.15,
) -> dict[str, dict[str, Any]]:
    """Batch query Ensembl VEP POST /vep/human/region in fast 20-variant chunks with single-variant fallback."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    rows = list(variants_df.itertuples(index=False))
    chunks = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    results: dict[str, dict[str, Any]] = {}

    def _run_chunk(chunk: list[Any]) -> dict[str, dict[str, Any]]:
        sess = requests.Session()
        local_out: dict[str, dict[str, Any]] = {}
        id_to_row = {str(r.variant_key): r for r in chunk}
        vcf_lines = [
            vcf_to_ensembl_region_input(str(r.chrom), int(r.pos), str(r.ref), str(r.alt), vid=str(r.variant_key))
            for r in chunk
        ]
        try:
            payload = _http_json(
                sess,
                "POST",
                f"{ENSEMBL_REST}/vep/human/region",
                source="vep_batch",
                max_retries=3,
                timeout=35.0,
                params={"domains": 1, "canonical": 1, "mane": 1},
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                json={"variants": vcf_lines},
            )
            if isinstance(payload, list):
                for rec in payload:
                    inp = str(rec.get("input", ""))
                    parts = inp.split()
                    vkey = parts[2] if len(parts) >= 3 else str(rec.get("id", ""))
                    if vkey in id_to_row:
                        target_gene = getattr(id_to_row[vkey], "GeneSymbol", None)
                        local_out[vkey] = parse_vep_record(rec, target_gene=target_gene)
        except AnnotationError:
            # Bisect / single-variant fallback so one complex indel never stalls a 20-row batch
            for r in chunk:
                vkey = str(r.variant_key)
                line1 = vcf_to_ensembl_region_input(str(r.chrom), int(r.pos), str(r.ref), str(r.alt), vid=vkey)
                try:
                    p1 = _http_json(
                        sess,
                        "POST",
                        f"{ENSEMBL_REST}/vep/human/region",
                        source="vep_single",
                        max_retries=2,
                        timeout=25.0,
                        params={"domains": 1, "canonical": 1, "mane": 1},
                        headers={"Content-Type": "application/json", "Accept": "application/json"},
                        json={"variants": [line1]},
                    )
                    if isinstance(p1, list) and p1:
                        local_out[vkey] = parse_vep_record(p1[0], target_gene=getattr(r, "GeneSymbol", None))
                except AnnotationError:
                    local_out[vkey] = {"p1_status": "vep_timeout_or_error"}
                time.sleep(0.1)

        for vkey in id_to_row:
            if vkey not in local_out:
                local_out[vkey] = {"p1_status": "vep_no_result"}
        time.sleep(qps_delay)
        return local_out

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_chunk, ch) for ch in chunks]
        done_cnt = 0
        for fut in as_completed(futs):
            results.update(fut.result())
            done_cnt += 1
            if done_cnt % 10 == 0 or done_cnt == len(chunks):
                print(f"  [VEP] {done_cnt}/{len(chunks)} chunks complete ({len(results)}/{len(rows)} variants)", flush=True)

    return results


# ---------------------------------------------------------------------------
# 3. gnomAD v4.1 Allele Frequency & gnomAD v2.1.1 Gene Constraint
# ---------------------------------------------------------------------------
def _parse_gnomad_variant_node(node: dict[str, Any] | None) -> dict[str, Any]:
    if node is None:
        return {
            "p2_af_status": "NOT_IN_GNOMAD_R4",
            "p4_freq_log10": float(math.log10(NOT_OBSERVED_FLOOR_AF + 1e-8)),
            "p2_af_known_missing": 0.0,
            "p2_not_observed_in_gnomad_r4": 1.0,
            "p2_low_an_flag": 0.0,
        }
    candidates: list[tuple[float, int]] = []
    for sub_key in ("genome", "exome"):
        part = node.get(sub_key)
        if not isinstance(part, dict):
            continue
        filters = part.get("filters")
        if not isinstance(filters, list) or len(filters) > 0:
            continue
        af, an = part.get("af"), part.get("an")
        if isinstance(af, (int, float)) and math.isfinite(float(af)) and isinstance(an, int) and an > 0:
            candidates.append((float(af), int(an)))
    if not candidates:
        return {
            "p2_af_status": "LIVE_FILTERED",
            "p4_freq_log10": float("nan"),
            "p2_af_known_missing": 1.0,
            "p2_not_observed_in_gnomad_r4": 0.0,
            "p2_low_an_flag": 0.0,
        }
    best_af, best_an = max(candidates, key=lambda kv: kv[0])
    return {
        "p2_af_status": "LIVE_PASS",
        "p4_freq_log10": float(math.log10(best_af + 1e-8)),
        "p2_af_known_missing": 0.0,
        "p2_not_observed_in_gnomad_r4": 0.0,
        "p2_low_an_flag": 1.0 if best_an < 2000 else 0.0,
    }


def _is_only_variant_not_found_errors(errors: Any) -> bool:
    """gnomAD GraphQL returns {'errors': [{'message': 'Variant not found', ...}], 'data': {'v0': None}}
    for variants genuinely absent from gnomAD v4 (NOT_IN_GNOMAD_R4). Distinguish this from real API errors."""
    if not isinstance(errors, list):
        return False
    return all(
        isinstance(e, dict) and "variant not found" in str(e.get("message", "")).lower()
        for e in errors
    )


def batch_fetch_gnomad_af(
    variants_df: pd.DataFrame,
    batch_size: int = 30,
    delay_seconds: float = 6.2,
) -> dict[str, dict[str, Any]]:
    """Batch query gnomAD v4 GraphQL using aliased variant fields (respecting 10 queries/min rate limit)."""
    sess = requests.Session()
    out: dict[str, dict[str, Any]] = {}
    rows = list(variants_df.itertuples(index=False))
    total_chunks = (len(rows) + batch_size - 1) // batch_size

    for chunk_idx, start in enumerate(range(0, len(rows), batch_size), start=1):
        chunk = rows[start : start + batch_size]
        fields = []
        alias_map: dict[str, str] = {}
        for idx, r in enumerate(chunk):
            alias = f"v{idx}"
            vid = f"{r.chrom}-{r.pos}-{r.ref}-{r.alt}"
            alias_map[alias] = str(r.variant_key)
            fields.append(f'{alias}: variant(variantId: "{vid}", dataset: gnomad_r4) {{ genome {{ af filters an }} exome {{ af filters an }} }}')
        query = "query {\n  " + "\n  ".join(fields) + "\n}"
        try:
            payload = _http_json(
                sess, "POST", GNOMAD_API, source="gnomad_af", max_retries=5, backoff=6.5, timeout=45.0, json={"query": query}
            )
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), dict):
                raise AnnotationError("gnomad_batch_missing_data")
            if "errors" in payload and not _is_only_variant_not_found_errors(payload["errors"]):
                raise AnnotationError("gnomad_batch_graphql_error")
            data = payload["data"]
            for alias, vkey in alias_map.items():
                out[vkey] = _parse_gnomad_variant_node(data.get(alias))
        except AnnotationError:
            for r in chunk:
                vkey = str(r.variant_key)
                vid = f"{r.chrom}-{r.pos}-{r.ref}-{r.alt}"
                q1 = 'query($v: String!) { variant(variantId: $v, dataset: gnomad_r4) { genome { af filters an } exome { af filters an } } }'
                try:
                    p1 = _http_json(sess, "POST", GNOMAD_API, source="gnomad_af_single", max_retries=4, backoff=6.5, timeout=30.0,
                                    json={"query": q1, "variables": {"v": vid}})
                    if (
                        not isinstance(p1, dict)
                        or not isinstance(p1.get("data"), dict)
                        or ("errors" in p1 and not _is_only_variant_not_found_errors(p1["errors"]))
                    ):
                        out[vkey] = {"p2_af_status": "UNRESOLVED", "p4_freq_log10": float("nan"),
                                     "p2_af_known_missing": 1.0, "p2_not_observed_in_gnomad_r4": 0.0, "p2_low_an_flag": 0.0}
                    else:
                        out[vkey] = _parse_gnomad_variant_node(p1["data"].get("variant"))
                except AnnotationError:
                    out[vkey] = {"p2_af_status": "UNRESOLVED", "p4_freq_log10": float("nan"),
                                 "p2_af_known_missing": 1.0, "p2_not_observed_in_gnomad_r4": 0.0, "p2_low_an_flag": 0.0}
                time.sleep(6.2)
        if chunk_idx % 8 == 0 or chunk_idx == total_chunks:
            print(f"  [gnomAD v4] {chunk_idx}/{total_chunks} batches complete ({len(out)}/{len(rows)} variants)", flush=True)
        if chunk_idx < total_chunks:
            time.sleep(delay_seconds)
    return out


def fetch_gnomad_constraints_by_gene(
    genes: list[str],
    v1_gene_Lookup: dict[str, tuple[float, float]] | None = None,
    delay_seconds: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Fetch gnomAD v2.1.1 gene constraint (oe_lof_upper, oe_mis_upper) per unique gene."""
    sess = requests.Session()
    v1_lookup = v1_gene_Lookup or {}
    out: dict[str, dict[str, float]] = {}

    to_query = []
    for g in sorted(set(genes)):
        if g in v1_lookup:
            lof, mis = v1_lookup[g]
            out[g] = {
                "p3_gene_constraint_oe_lof_upper": float(lof),
                "p3_gene_constraint_oe_mis_upper": float(mis),
            }
        else:
            to_query.append(g)

    q = """
    query GeneConstraint($gene: String!) {
      gene(gene_symbol: $gene, reference_genome: GRCh37) {
        gnomad_constraint { oe_lof_upper oe_mis_upper }
      }
    }
    """
    for g in to_query:
        try:
            payload = _http_json(
                sess, "POST", GNOMAD_API, source="gnomad_constraint", timeout=30.0,
                json={"query": q, "variables": {"gene": g}},
            )
            gene_node = (payload.get("data") or {}).get("gene") if isinstance(payload, dict) else None
            c_node = gene_node.get("gnomad_constraint") if isinstance(gene_node, dict) else None
            lof = c_node.get("oe_lof_upper") if isinstance(c_node, dict) else None
            mis = c_node.get("oe_mis_upper") if isinstance(c_node, dict) else None
            out[g] = {
                "p3_gene_constraint_oe_lof_upper": float(lof) if (lof is not None and math.isfinite(float(lof))) else float("nan"),
                "p3_gene_constraint_oe_mis_upper": float(mis) if (mis is not None and math.isfinite(float(mis))) else float("nan"),
            }
        except AnnotationError:
            out[g] = {
                "p3_gene_constraint_oe_lof_upper": float("nan"),
                "p3_gene_constraint_oe_mis_upper": float("nan"),
            }
        time.sleep(delay_seconds)
    return out


# ---------------------------------------------------------------------------
# 4. GPN-Star 3-Checkpoint LLR Lookup (Chromosome-Grouped Parquet Scan)
# ---------------------------------------------------------------------------
def batch_fetch_gpn_star(variants_df: pd.DataFrame) -> pd.DataFrame:
    """Chromosome-grouped lookup against songlab/gpn-star-scores on Hugging Face."""
    import polars as pl

    checkpoints = {
        "gpn_v100": "gpn-star-hg38-v100-200m",
        "gpn_m447": "gpn-star-hg38-m447-200m",
        "gpn_p243": "gpn-star-hg38-p243-200m",
    }
    out = variants_df[["variant_key", "chrom", "pos", "ref", "alt"]].copy()
    for col in checkpoints:
        out[col] = np.nan

    snv_mask = (out["ref"].astype(str).str.len() == 1) & (out["alt"].astype(str).str.len() == 1)
    snvs = out[snv_mask].copy()
    if len(snvs) == 0:
        out["gpn_scored"] = 0
        return out[["variant_key", "gpn_v100", "gpn_m447", "gpn_p243", "gpn_scored"]]

    for chrom, grp in snvs.groupby("chrom"):
        chrom_str = str(chrom).replace("chr", "")
        if chrom_str in ("MT", "M"):
            continue
        positions = sorted({int(p) for p in grp["pos"].tolist()})
        for col, ds in checkpoints.items():
            uri = f"{GPN_STAR_ROOT}/{ds}/llr/llr_chr{chrom_str}.parquet"
            try:
                hits = (
                    pl.scan_parquet(uri)
                    .filter(pl.col("pos").is_in(positions))
                    .select(["pos", "ref", "alt", "llr_calibrated"])
                    .collect()
                )
                if not hits.is_empty():
                    lookup = {
                        (int(r[0]), str(r[1]), str(r[2])): float(r[3])
                        for r in hits.iter_rows()
                        if r[3] is not None and math.isfinite(float(r[3]))
                    }
                    for idx in grp.index:
                        key = (int(out.at[idx, "pos"]), str(out.at[idx, "ref"]), str(out.at[idx, "alt"]))
                        if key in lookup:
                            out.at[idx, col] = lookup[key]
            except Exception:
                continue

    complete = out[["gpn_v100", "gpn_m447", "gpn_p243"]].notna().all(axis=1)
    for col in checkpoints:
        out.loc[~complete, col] = np.nan
    out["gpn_scored"] = complete.astype(int)
    return out[["variant_key", "gpn_v100", "gpn_m447", "gpn_p243", "gpn_scored"]]


# ---------------------------------------------------------------------------
# 5. Official AlphaMissense_hg38.tsv.gz Lookup
# ---------------------------------------------------------------------------
def extract_alphamissense_scores(
    variants_df: pd.DataFrame,
    am_tsv_gz_path: str | Path,
) -> pd.DataFrame:
    """Stream official AlphaMissense_hg38.tsv.gz once and match SNV coordinates + canonical/MANE transcript."""
    out = variants_df[["variant_key", "chrom", "pos", "ref", "alt"]].copy()
    has_tx = "transcript_id" in variants_df.columns
    tx_map: dict[tuple[str, int, str, str], str] = {}
    target_coords: set[tuple[str, int, str, str]] = set()

    for i, r in enumerate(variants_df.itertuples(index=False)):
        ref_s, alt_s = str(r.ref), str(r.alt)
        if len(ref_s) == 1 and len(alt_s) == 1:
            c = f"chr{str(r.chrom).replace('chr', '')}"
            coord = (c, int(r.pos), ref_s, alt_s)
            target_coords.add(coord)
            if has_tx and getattr(r, "transcript_id", None):
                tx_map[coord] = str(r.transcript_id).split(".")[0]

    # Store list of (transcript_stable_id, am_pathogenicity) per matched coordinate
    matches: dict[tuple[str, int, str, str], list[tuple[str, float]]] = {}
    if target_coords:
        target_pos_by_chr: dict[str, set[int]] = {}
        for c, p, _, _ in target_coords:
            target_pos_by_chr.setdefault(c, set()).add(p)

        with gzip.open(am_tsv_gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or line.startswith("CHROM"):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 9:
                    continue
                chrom_c = parts[0]
                pos_set = target_pos_by_chr.get(chrom_c)
                if pos_set is None:
                    continue
                pos_i = int(parts[1])
                if pos_i not in pos_set:
                    continue
                coord = (chrom_c, pos_i, parts[2], parts[3])
                if coord in target_coords:
                    tx_id = parts[6].split(".")[0]
                    score = float(parts[8])
                    matches.setdefault(coord, []).append((tx_id, score))

    scores = np.full(len(out), np.nan, dtype=np.float64)
    for i, r in enumerate(out.itertuples(index=False)):
        c = f"chr{str(r.chrom).replace('chr', '')}"
        coord = (c, int(r.pos), str(r.ref), str(r.alt))
        cand = matches.get(coord)
        if not cand:
            continue
        preferred_tx = tx_map.get(coord)
        chosen_score = None
        if preferred_tx:
            for tx_id, sc in cand:
                if tx_id == preferred_tx:
                    chosen_score = sc
                    break
        if chosen_score is None:
            # Mean over overlapping transcripts at exact genomic substitution if MANE isoform differs
            chosen_score = float(np.mean([sc for _, sc in cand]))
        scores[i] = float(chosen_score)

    res = pd.DataFrame({
        "variant_key": out["variant_key"],
        "am_pathogenicity": scores,
        "am_scored": np.isfinite(scores).astype(int),
    })
    return res


# ---------------------------------------------------------------------------
# 6. Optional Live AlphaGenome Atlas API Lookup (for predict_v2.py --api-key)
# ---------------------------------------------------------------------------
def fetch_alphagenome_live(
    chrom: str,
    pos: int,
    ref: str,
    alt: str,
    gene_symbol: str,
    api_key: str,
    timeout: float = 30.0,
) -> dict[str, float | None]:
    """Query AlphaGenome Atlas API when caller provides ALPHAGENOME_API_KEY."""
    from alphagenome.atlas import atlas
    from alphagenome.data import genome

    client = atlas.create(api_key, timeout=timeout)
    c_str = f"chr{str(chrom).replace('chr', '')}"
    variant = genome.Variant(chromosome=c_str, position=int(pos), reference_bases=str(ref), alternate_bases=str(alt))
    result = client.query_variant(variant, requested_scorers=["AVI_SCORE", "SPLICE_SITES"])

    avi_val: float | None = None
    splice_val: float | None = None
    for name, array in result.items():
        values = array.X
        obs_rows = array.obs.reset_index().to_dict("records")
        track_rows = array.var.reset_index().to_dict("records")
        if name == "AVI_SCORE" and values.shape == (1, 1):
            v = float(values[0, 0])
            if math.isfinite(v):
                avi_val = v
        elif name == "SPLICE_SITES":
            matching = []
            for i, obs_row in enumerate(obs_rows):
                if gene_symbol and obs_row.get("gene_name") != gene_symbol:
                    continue
                for j in range(len(track_rows)):
                    v = float(values[i, j])
                    if math.isfinite(v):
                        matching.append(v)
            if matching:
                splice_val = float(max(matching))
    return {"ag_avi": avi_val, "ag_splice_sites": splice_val}
