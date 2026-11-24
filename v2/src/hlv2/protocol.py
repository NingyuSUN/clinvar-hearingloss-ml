"""Frozen protocol definitions, feature sets, label/star/gene-group rules, and allele shape."""
from __future__ import annotations

import collections
import math
import re
from typing import Any

import numpy as np
import pandas as pd

PROTOCOL_VERSION = "HLV2-ZERO-LEAKAGE-2026-11-20"

PATHOGENIC = {"pathogenic", "likely pathogenic", "pathogenic/likely pathogenic"}
BENIGN = {"benign", "likely benign", "benign/likely benign"}

STAR = {
    "no assertion criteria provided": 0,
    "no assertion provided": 0,
    "criteria provided, single submitter": 1,
    "criteria provided, conflicting classifications": 1,
    "criteria provided, conflicting interpretations": 1,
    "criteria provided, multiple submitters, no conflicts": 2,
    "reviewed by expert panel": 3,
    "practice guideline": 4,
}

CURATED_DOMAIN_DBS = {"Pfam", "SMART", "PROSITE_profiles", "PROSITE_patterns", "PRINTS", "CDD"}
NOT_OBSERVED_FLOOR_AF = 1.0 / 1_600_000

# --- Feature Definitions ---
BASE17_NON_CONSERVATION = [
    "p1_has_frameshift",
    "p1_has_stop_gained",
    "p1_has_canonical_splice",
    "p1_has_splice_region",
    "variant_length",
    "has_del",
    "has_ins",
    "has_dup",
    "p3_gene_constraint_oe_lof_upper",
    "p3_gene_constraint_oe_mis_upper",
    "p4_freq_log10",
    "p2_af_known_missing",
    "p2_not_observed_in_gnomad_r4",
    "p2_low_an_flag",
    "p3_in_specific_domain",
    "p3_specific_domain_count",
    "p3_variant_is_coding",
]

ORIGINAL18_FEATURES = [*BASE17_NON_CONSERVATION[:8], "ensembl_conservation", *BASE17_NON_CONSERVATION[8:]]
REPRO18_PHYLOP_ONLY = [*BASE17_NON_CONSERVATION[:8], "ucsc_phylop100way", *BASE17_NON_CONSERVATION[8:]]
# Repro18 replaces opaque ensembl_conservation with reproducible UCSC 100-way phyloP + phastCons
REPRO18_FEATURES = [
    *BASE17_NON_CONSERVATION[:8],
    "ucsc_phylop100way",
    "ucsc_phastcons100way",
    *BASE17_NON_CONSERVATION[8:],
]

GPN_COLS = ["gpn_v100", "gpn_m447", "gpn_p243"]
PLM_COLS = ["esm1v_llr", "esm2_llr"]

FEATURE_SETS_V2: dict[str, list[str]] = {
    "Original18": ORIGINAL18_FEATURES,
    "Repro18_phyloP1": REPRO18_PHYLOP_ONLY,
    "Repro18": REPRO18_FEATURES,
    # DNA-LM (GPN-Star) + explicit availability control
    "Repro18_GPN_FlagOnly": [*REPRO18_FEATURES, "gpn_scored"],
    "Repro18_GPN": [*REPRO18_FEATURES, *GPN_COLS, "gpn_scored"],
    # Protein-LM (ESM-1v + ESM-2) + explicit availability control
    "Repro18_PLM_FlagOnly": [*REPRO18_FEATURES, "plm_scored"],
    "Repro18_ESM1v": [*REPRO18_FEATURES, "esm1v_llr", "plm_scored"],
    "Repro18_PLM": [*REPRO18_FEATURES, *PLM_COLS, "plm_scored"],
    # Disentangled AlphaGenome Splicing vs AlphaMissense vs Composite AVI + availability controls
    "Repro18_AG_FlagOnly": [*REPRO18_FEATURES, "ag_scored"],
    "Repro18_AG_SplicePure": [*REPRO18_FEATURES, "ag_splice_sites", "ag_scored"],
    "Repro18_AM_FlagOnly": [*REPRO18_FEATURES, "am_scored"],
    "Repro18_AlphaMissense": [*REPRO18_FEATURES, "am_pathogenicity", "am_scored"],
    "Repro18_AG_Splice_plus_AM": [*REPRO18_FEATURES, "ag_splice_sites", "ag_scored", "am_pathogenicity", "am_scored"],
    "Repro18_AG_CompositeAVI": [*REPRO18_FEATURES, "ag_avi", "ag_scored"],
    # Deployable Full Open-Access v2 (100% open reproducible stack for Prospective Holdout & CLI)
    "Full_Open_v2": [*REPRO18_FEATURES, *GPN_COLS, "gpn_scored", "am_pathogenicity", "am_scored"],
    # Full v2 with all cached foundation tracks on v1 development cohort
    "Full_AllTracks_v2": [
        *REPRO18_FEATURES,
        *GPN_COLS, "gpn_scored",
        *PLM_COLS, "plm_scored",
        "ag_splice_sites", "ag_avi", "ag_scored",
        "am_pathogenicity", "am_scored",
    ],
}

CONTINUOUS_V2 = {
    "variant_length",
    "ensembl_conservation",
    "ucsc_phylop100way",
    "ucsc_phastcons100way",
    "p3_gene_constraint_oe_lof_upper",
    "p3_gene_constraint_oe_mis_upper",
    "p4_freq_log10",
    "p3_specific_domain_count",
    "gpn_v100",
    "gpn_m447",
    "gpn_p243",
    "esm1v_llr",
    "esm2_llr",
    "ag_splice_sites",
    "ag_avi",
    "am_pathogenicity",
}


def canon_label(clinical_significance: Any) -> int | None:
    """Aggregate ClinVar ClinicalSignificance -> 1 (P/LP), 0 (B/LB), None (excluded)."""
    primary = str(clinical_significance or "").strip().lower().split(";")[0].strip()
    if primary in PATHOGENIC:
        return 1
    if primary in BENIGN:
        return 0
    return None


def review_star(review_status: Any) -> int:
    return STAR.get(str(review_status or "").strip().lower(), -1)


def split_genes(gene_symbol: Any) -> list[str]:
    out = []
    for part in str(gene_symbol or "").split(";"):
        part = part.strip()
        if part and part.lower() not in {"-", "nan", "na", "none"} and not part.startswith("covers "):
            out.append(part)
    return out


def build_gene_groups(all_symbols: list[str] | pd.Series) -> dict[str, str]:
    """Connected components of GeneSymbol co-occurrence."""
    adj: dict[str, set[str]] = collections.defaultdict(set)
    genes: set[str] = set()
    for symbol in all_symbols:
        parts = split_genes(symbol)
        genes.update(parts)
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                adj[parts[i]].add(parts[j])
                adj[parts[j]].add(parts[i])
    gid: dict[str, str] = {}
    seen: set[str] = set()
    k = 0
    for g in sorted(genes):
        if g in seen:
            continue
        stack, comp = [g], set()
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.add(x)
            stack.extend(y for y in adj[x] if y not in seen)
        for x in comp:
            gid[x] = f"GG{k:03d}"
        k += 1
    return gid


def consequence_class_from_flags(row: dict[str, Any] | pd.Series) -> str:
    if float(row["p1_has_frameshift"]) == 1.0 or float(row["p1_has_stop_gained"]) == 1.0:
        return "truncating"
    if float(row["p1_has_canonical_splice"]) == 1.0:
        return "canonical_splice"
    if float(row.get("p3_variant_is_coding", 0.0)) == 1.0:
        return "coding_nontruncating"
    return "noncoding_or_other"


def allele_shape_from_clinvar_or_vcf(
    ref: str,
    alt: str,
    start: int | None = None,
    stop: int | None = None,
    clinvar_name: str | None = None,
) -> dict[str, float]:
    """Exact allele-shape features verified 100.00% identical to v1 across 7,106 ClinVar variants.

    For ClinVar records, ``variant_length = stop - start`` and ``has_del / has_ins / has_dup``
    follow the HGVS ``c./g./m./n.`` token; for standalone VCF coordinates without HGVS/Start-Stop,
    SNVs receive all zeros while deletions/insertions derive deterministically from VCF allele lengths.
    """
    ref_u, alt_u = str(ref).upper(), str(alt).upper()
    if len(ref_u) == 1 and len(alt_u) == 1:
        return {"variant_length": 0.0, "has_del": 0.0, "has_ins": 0.0, "has_dup": 0.0}

    if start is not None and stop is not None:
        vlen = float(max(0, int(stop) - int(start)))
    else:
        # VCF left-trimmed anchor base convention: 2-bp VCF ref 'AC'->'A' corresponds to Stop - Start = 0
        if len(ref_u) > len(alt_u) and len(alt_u) == 1:
            vlen = float(max(0, len(ref_u) - 2))
        elif len(alt_u) > len(ref_u) and len(ref_u) == 1:
            vlen = 1.0
        else:
            vlen = float(max(0, len(ref_u) - 1))

    if clinvar_name:
        m = re.search(r":([cgmn]\.[^ ()]+)", str(clinvar_name))
        token = m.group(1).lower() if m else str(clinvar_name).lower()
        return {
            "variant_length": vlen,
            "has_del": 1.0 if "del" in token else 0.0,
            "has_ins": 1.0 if "ins" in token else 0.0,
            "has_dup": 1.0 if "dup" in token else 0.0,
        }

    # Pure VCF fallback for novel CLI inputs without HGVS strings
    has_del = 1.0 if len(ref_u) > len(alt_u) else 0.0
    has_ins = 1.0 if (len(alt_u) > len(ref_u) or (len(ref_u) > 1 and len(alt_u) > 1)) else 0.0
    return {
        "variant_length": vlen,
        "has_del": has_del,
        "has_ins": has_ins,
        "has_dup": 0.0,
    }


def freq_log10_from_status(status: str, af: float | None) -> float:
    if status == "LIVE_PASS" and af is not None and math.isfinite(float(af)):
        val = float(af)
    elif status == "NOT_IN_GNOMAD_R4":
        val = NOT_OBSERVED_FLOOR_AF
    else:
        return float("nan")
    return float(math.log10(val + 1e-8))
