"""End-to-end zero-leakage, seal-integrity, CLI inference, and numerical consistency tests for ClinVar HearingLoss v2."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hlv2.calibration import StratifiedMondrianCalibrator, mondrian_conformal_r90_threshold  # noqa: E402
from hlv2.io_utils import read_json, sha256_file  # noqa: E402
from hlv2.live_annotate import _is_only_variant_not_found_errors, _parse_gnomad_variant_node  # noqa: E402
from hlv2.models import fit_pooled_inner_oof_calibrated  # noqa: E402
from hlv2.protocol import CONTINUOUS_V2, PROTOCOL_VERSION, allele_shape_from_clinvar_or_vcf  # noqa: E402
from hlv2.splits import build_outer_and_inner_folds  # noqa: E402
import predict_v2  # noqa: E402

# Resolve parent repository root cleanly in any fresh git checkout (with env override if standalone)
V1_ROOT = REPO_ROOT.parent if (REPO_ROOT.parent / "data" / "modeling_matrix.csv.gz").is_file() else REPO_ROOT


def test_gnomad_graphql_variant_not_found_vs_real_error() -> None:
    """Verify gnomAD v4 GraphQL 'Variant not found' errors map cleanly to NOT_IN_GNOMAD_R4, while syntax/rate errors fail."""
    assert _is_only_variant_not_found_errors([{"message": "Variant not found", "path": ["v0"]}]) is True
    assert _is_only_variant_not_found_errors([
        {"message": "Variant not found"},
        {"message": "Syntax Error: Unexpected Name"},
    ]) is False
    parsed_absent = _parse_gnomad_variant_node(None)
    assert parsed_absent["p2_af_status"] == "NOT_IN_GNOMAD_R4"
    assert parsed_absent["p2_not_observed_in_gnomad_r4"] == 1.0


def test_zero_overlap_v1_vs_prospective() -> None:
    """Verify strict zero VariationID and zero genomic coordinate overlap between v1 and Prospective Holdout."""
    v1_mm = pd.read_csv(V1_ROOT / "data" / "modeling_matrix.csv.gz")
    v1_kv = pd.read_csv(V1_ROOT / "predict" / "examples" / "known_variants_7125.csv")
    cand = pd.read_csv(REPO_ROOT / "data" / "processed" / "prospective_clinvar_candidates.csv")
    prosp = pd.read_csv(REPO_ROOT / "data" / "processed" / "prospective_v2_modeling_matrix.csv.gz")

    v1_ids = set(v1_mm["VariationID"].astype(int))
    v1_coords = set(
        zip(v1_kv["chrom"].astype(str), v1_kv["pos"].astype(int), v1_kv["ref"].astype(str), v1_kv["alt"].astype(str))
    )

    for name, df in [("candidates", cand), ("final_prospective", prosp)]:
        p_ids = set(df["VariationID"].astype(int))
        p_coords = set(zip(df["chrom"].astype(str), df["pos"].astype(int), df["ref"].astype(str), df["alt"].astype(str)))
        assert len(v1_ids & p_ids) == 0, f"VariationID overlap found in {name}"
        assert len(v1_coords & p_coords) == 0, f"Coordinate overlap found in {name}"

    # Verify UnseenGene stratum has zero gene symbol overlap with v1 167 headline genes
    v1_hl_genes = set(v1_mm.loc[v1_mm["p4_headline_cohort"] == 1, "GeneSymbol"].astype(str))
    unseen_genes = set(prosp.loc[prosp["Stratum_P_UnseenGene"] == 1, "GeneSymbol"].astype(str))
    assert len(v1_hl_genes & unseen_genes) == 0


def test_zero_outer_fold_leakage_and_label_blind_test_inference() -> None:
    """Verify outer test gene groups never enter inner-OOF calibration and test_df requires no 'y' column."""
    rng = np.random.default_rng(42)
    rows = []
    for g_idx in range(25):
        n_g = int(rng.integers(6, 18))
        base_signal = rng.normal(0.0, 1.0)
        for i in range(n_g):
            x1 = rng.normal(base_signal, 1.0)
            x2 = float(rng.integers(0, 2))
            y = int((x1 + 0.8 * x2 + rng.normal(0, 0.7)) > 0.0)
            rows.append({
                "VariationID": len(rows) + 1,
                "p4_gene_group": f"GG{g_idx:03d}",
                "consequence_class": "coding_nontruncating" if i % 2 == 0 else "truncating",
                "ucsc_phylop100way": x1,
                "p1_has_frameshift": x2,
                "y": y,
            })
    df = pd.DataFrame(rows)
    outer_map, inner_map = build_outer_and_inner_folds(df, seeds=(101,), k_outer=5, k_inner=5)
    outer = outer_map[101]
    for f_idx in range(5):
        te_groups = {g for g, fold in outer.items() if fold == f_idx}
        in_map = inner_map[(101, f_idx)]
        assert len(te_groups & set(in_map.keys())) == 0

    # Fit on fold 0 with 'y' completely stripped from test_df
    tr_df = df[df["p4_gene_group"].map(outer) != 0].copy()
    te_df_no_y = df[df["p4_gene_group"].map(outer) == 0].drop(columns=["y"]).copy()
    res = fit_pooled_inner_oof_calibrated(
        tr_df,
        inner_fold_map=inner_map[(101, 0)],
        test_df=te_df_no_y,
        features=["ucsc_phylop100way", "p1_has_frameshift"],
        continuous_cols=CONTINUOUS_V2,
        seed=101,
        nthread=2,
        calibration_method="platt",
        stratify_consequence=True,
    )
    assert len(res["cal_test_probs"]) == len(te_df_no_y)
    assert np.all((res["cal_test_probs"] > 0.0) & (res["cal_test_probs"] < 1.0))
    assert np.isin(res["test_decisions"], [0, 1]).all()


def test_cryptographic_sha256_seal_chain() -> None:
    """Verify unbroken SHA-256 provenance across Stage 1 freeze -> Stage 2 seal -> Stage 3 summary."""
    freeze_p = REPO_ROOT / "receipts" / "protocol_freeze.json"
    ann_p = REPO_ROOT / "receipts" / "annotation_manifest_v2.json"
    seal_p = REPO_ROOT / "receipts" / "prediction_seal.json"
    summ_p = REPO_ROOT / "results" / "summary_v2.json"

    freeze = read_json(freeze_p)
    ann = read_json(ann_p)
    seal = read_json(seal_p)
    summ = read_json(summ_p)

    assert freeze["protocol_id"] == PROTOCOL_VERSION
    assert freeze["models_fitted"] is False
    assert seal["prospective_labels_seen_during_fit"] is False

    for rel, expected in freeze["locked_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected

    assert ann["protocol_freeze_sha256"] == sha256_file(freeze_p)
    for rel, expected in ann["outputs_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected

    assert seal["upstream_sha256"]["receipts/protocol_freeze.json"] == sha256_file(freeze_p)
    assert seal["upstream_sha256"]["receipts/annotation_manifest_v2.json"] == sha256_file(ann_p)
    for rel, expected in seal["sealed_files_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected

    assert summ["verified_seals_sha256"]["protocol_freeze_sha256"] == sha256_file(freeze_p)
    assert summ["verified_seals_sha256"]["prediction_seal_sha256"] == sha256_file(seal_p)

    addendum = read_json(REPO_ROOT / "receipts" / "public_sanitization_addendum.json")
    assert addendum["scientific_bytes_changed"] is False
    for rel, expected in addendum["refreshed_post_sanitization_sha256"].items():
        assert sha256_file(REPO_ROOT / rel) == expected
        assert addendum["original_pre_sanitization_sha256"][rel] != expected


def test_predict_v2_offline_and_mocked_live_both_key_paths(tmp_path: Path) -> None:
    """Verify predict_v2.py CLI offline scoring, tamper rejection, and live mocked scoring with/without API key."""
    bundle_dir = REPO_ROOT / "models" / "bundle_v2"
    out_off = tmp_path / "offline_out"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "predict_v2.py"),
        "--preannotated-matrix",
        str(REPO_ROOT / "data" / "processed" / "prospective_v2_modeling_matrix.csv.gz"),
        "--limit",
        "6",
        "--bundle",
        str(bundle_dir),
        "--output",
        str(out_off),
    ]
    subprocess.run(cmd, check=True)
    recs = [json.loads(line) for line in (out_off / "predictions_v2.jsonl").read_text().splitlines()]
    assert len(recs) == 6
    for r in recs:
        assert r["status"] == "ok"
        for m_name in ("Repro18", "Repro18_GPN", "Full_Open_v2"):
            mo = r["models"][m_name]
            assert mo["status"] == "scored_calibrated_v2"
            assert 0.0 < mo["calibrated_probability"] < 1.0
            assert mo["r90_decision"] in (0, 1)

    # Test mocked live annotation WITHOUT and WITH ALPHAGENOME_API_KEY
    sample_csv = tmp_path / "novel_input.csv"
    sample_csv.write_text(
        "variant_id,assembly,chrom,pos,ref,alt\n"
        "NOVEL_KNOWN_GENE,GRCh38,16,2496588,G,A\n"
        "NOVEL_UNSEEN_GENE,GRCh38,2,1000000,C,T\n",
        encoding="utf-8",
    )

    fake_vep = {
        "16-2496588-G-A": {
            "p1_status": "ok_single", "gene_symbol_vep": "TBC1D24", "transcript_id": "ENST00000646147",
            "variant_type": "missense", "p1_has_frameshift": 0.0, "p1_has_stop_gained": 0.0,
            "p1_has_canonical_splice": 0.0, "p1_has_splice_region": 0.0,
            "p3_in_specific_domain": 1.0, "p3_specific_domain_count": 1.0, "p3_variant_is_coding": 1.0,
        },
        "2-1000000-C-T": {
            "p1_status": "ok_single", "gene_symbol_vep": "SOX10", "transcript_id": "ENST00000396884",
            "variant_type": "missense", "p1_has_frameshift": 0.0, "p1_has_stop_gained": 0.0,
            "p1_has_canonical_splice": 0.0, "p1_has_splice_region": 0.0,
            "p3_in_specific_domain": 0.0, "p3_specific_domain_count": 0.0, "p3_variant_is_coding": 1.0,
        },
    }
    fake_af = {
        "16-2496588-G-A": {"p2_af_status": "NOT_IN_GNOMAD_R4", "p4_freq_log10": -6.2, "p2_af_known_missing": 0.0, "p2_not_observed_in_gnomad_r4": 1.0, "p2_low_an_flag": 0.0},
        "2-1000000-C-T": {"p2_af_status": "LIVE_PASS", "p4_freq_log10": -3.1, "p2_af_known_missing": 0.0, "p2_not_observed_in_gnomad_r4": 0.0, "p2_low_an_flag": 0.0},
    }
    fake_gc = {
        "TBC1D24": {"p3_gene_constraint_oe_lof_upper": 1.12, "p3_gene_constraint_oe_mis_upper": 0.97},
        "SOX10": {"p3_gene_constraint_oe_lof_upper": 0.19, "p3_gene_constraint_oe_mis_upper": 0.42},
    }
    fake_gpn = pd.DataFrame([
        {"variant_key": "16-2496588-G-A", "gpn_v100": -7.5, "gpn_m447": -6.2, "gpn_p243": -5.1, "gpn_scored": 1},
        {"variant_key": "2-1000000-C-T", "gpn_v100": -1.2, "gpn_m447": -0.9, "gpn_p243": -0.8, "gpn_scored": 1},
    ])

    import gzip

    am_tsv = tmp_path / "mock_am.tsv.gz"
    with gzip.open(am_tsv, "wt", encoding="utf-8") as gz:
        gz.write("#CHROM\tPOS\tREF\tALT\tgenome\tuniprot_id\ttranscript_id\tprotein_variant\tam_pathogenicity\tam_class\n")
        gz.write("chr16\t2496588\tG\tA\thg38\tQ9ULP9\tENST00000646147.1\tR100Q\t0.912\tlikely_pathogenic\n")
        gz.write("chr2\t1000000\tC\tT\thg38\tP56693\tENST00000396884.1\tA50V\t0.145\tlikely_benign\n")

    plm_csv = tmp_path / "mock_plm.csv"
    plm_csv.write_text(
        "variant_key,esm1v_llr,esm2_llr,plm_scored\n"
        "16-2496588-G-A,-9.4,-8.7,1\n"
        "2-1000000-C-T,-1.1,-0.9,1\n",
        encoding="utf-8",
    )

    with (
        patch.object(predict_v2, "batch_fetch_vep", return_value=fake_vep),
        patch.object(predict_v2, "batch_fetch_gnomad_af", return_value=fake_af),
        patch.object(predict_v2, "fetch_gnomad_constraints_by_gene", return_value=fake_gc),
        patch.object(predict_v2, "fetch_ucsc_conservation_live", return_value={"ucsc_phylop100way": 6.4, "ucsc_phastcons100way": 0.99}),
        patch.object(predict_v2, "batch_fetch_gpn_star", return_value=fake_gpn),
        patch.object(predict_v2, "fetch_alphagenome_live", return_value={"ag_avi": 1.45, "ag_splice_sites": 0.12}),
    ):
        # 1. Key-absent & external-TSV-absent path: coding SNVs skip Full_Open_v2 instead of faking am_scored=0
        norm = [predict_v2._normalize_input_row(r) for r in pd.read_csv(sample_csv).to_dict("records")]
        ann_no_key = predict_v2.annotate_live_rows(norm, api_key=None)
        b = predict_v2.BundleV2(bundle_dir)
        s_known = b.score_row(
            ann_no_key["16-2496588-G-A"]["features"],
            "TBC1D24",
            "coding_nontruncating",
            has_alphagenome=False,
            has_alphamissense=ann_no_key["16-2496588-G-A"]["has_alphamissense"],
            has_plm=ann_no_key["16-2496588-G-A"]["has_plm"],
        )
        assert s_known["group_context"] == "known_gene_held_out"
        assert len(s_known["routed_folds"]) == 1
        assert s_known["models"]["Repro18"]["status"] == "scored_calibrated_v2"
        assert s_known["models"]["Repro18_GPN"]["status"] == "scored_calibrated_v2"
        assert s_known["models"]["Full_Open_v2"]["status"] == "skipped_alphamissense_tsv_absent"
        assert s_known["models"]["Full_AllTracks_v2"]["status"] == "skipped_optional_alphagenome_key_absent"

        s_unseen = b.score_row(
            ann_no_key["2-1000000-C-T"]["features"],
            "SOX10",
            "coding_nontruncating",
            has_alphagenome=False,
            has_alphamissense=ann_no_key["2-1000000-C-T"]["has_alphamissense"],
            has_plm=ann_no_key["2-1000000-C-T"]["has_plm"],
        )
        assert s_unseen["group_context"] == "novel_gene_context"
        assert s_unseen["routed_folds"] == [0, 1, 2, 3, 4]

        # 2. Key-present + AM TSV without PLM: Full_Open_v2 scores, Full_AllTracks_v2 skips PLM cleanly
        ann_am_only = predict_v2.annotate_live_rows(norm, api_key="mock-ag-key", alphamissense_tsv=am_tsv)
        s_am_only = b.score_row(
            ann_am_only["16-2496588-G-A"]["features"],
            "TBC1D24",
            "coding_nontruncating",
            has_alphagenome=True,
            has_alphamissense=ann_am_only["16-2496588-G-A"]["has_alphamissense"],
            has_plm=ann_am_only["16-2496588-G-A"]["has_plm"],
        )
        assert s_am_only["models"]["Full_Open_v2"]["status"] == "scored_calibrated_v2"
        assert s_am_only["models"]["Full_AllTracks_v2"]["status"] == "skipped_plm_scores_absent"

        # 3. Key-present + AM TSV + PLM scores: Full_AllTracks_v2 scores cleanly
        ann_with_all = predict_v2.annotate_live_rows(
            norm, api_key="mock-ag-key", alphamissense_tsv=am_tsv, plm_tsv=plm_csv
        )
        s_with_ag = b.score_row(
            ann_with_all["16-2496588-G-A"]["features"],
            "TBC1D24",
            "coding_nontruncating",
            has_alphagenome=True,
            has_alphamissense=ann_with_all["16-2496588-G-A"]["has_alphamissense"],
            has_plm=ann_with_all["16-2496588-G-A"]["has_plm"],
        )
        assert s_with_ag["models"]["Full_AllTracks_v2"]["status"] == "scored_calibrated_v2"
        assert 0.0 < s_with_ag["models"]["Full_AllTracks_v2"]["calibrated_probability"] < 1.0

    # 4. Duplicate variant_key, empty UCSC gap, wrong headers, and 0-row CSV contracts
    bad_header_csv = tmp_path / "bad_header.csv"
    bad_header_csv.write_text("VariationID,assembly,chrom,pos,ref,alt\n1,GRCh38,16,2496588,G,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        predict_v2._read_and_validate_input_csv(bad_header_csv)

    empty_csv = tmp_path / "empty_rows.csv"
    empty_csv.write_text("variant_id,assembly,chrom,pos,ref,alt\n", encoding="utf-8")
    empty_out = tmp_path / "empty_out"
    subprocess.run(
        [sys.executable, str(REPO_ROOT / "predict_v2.py"), "--input", str(empty_csv), "--bundle", str(bundle_dir), "--output", str(empty_out)],
        check=True,
    )
    empty_header = (empty_out / "predictions_v2_summary.csv").read_text(encoding="utf-8").splitlines()
    assert len(empty_header) == 1
    assert empty_header[0].split(",") == list(predict_v2.SUMMARY_CSV_COLUMNS)

    dup_rows = [
        predict_v2._normalize_input_row({"variant_id": "DUP_A", "assembly": "GRCh38", "chrom": "chr16", "pos": "2496588", "ref": "G", "alt": "A"}),
        predict_v2._normalize_input_row({"variant_id": "DUP_B", "assembly": "GRCh38", "chrom": "16", "pos": "2496588", "ref": "G", "alt": "A"}),
        predict_v2._normalize_input_row({"variant_id": "UCSC_FAIL", "assembly": "GRCh38", "chrom": "2", "pos": "1000000", "ref": "C", "alt": "T"}),
    ]

    def _mock_ucsc(chrom: str, pos: int, ref: str, session=None):
        if str(chrom) == "16":
            raise predict_v2.AnnotationError("ucsc_missing_phyloP100way")
        raise predict_v2.AnnotationError("ucsc_http_503")

    with (
        patch.object(predict_v2, "batch_fetch_vep", return_value=fake_vep),
        patch.object(predict_v2, "batch_fetch_gnomad_af", return_value=fake_af),
        patch.object(predict_v2, "fetch_gnomad_constraints_by_gene", return_value=fake_gc),
        patch.object(predict_v2, "fetch_ucsc_conservation_live", side_effect=_mock_ucsc),
        patch.object(predict_v2, "batch_fetch_gpn_star", return_value=fake_gpn),
    ):
        ann_dup = predict_v2.annotate_live_rows(dup_rows, api_key=None)
        assert ann_dup["16-2496588-G-A"]["error"] is None
        assert np.isnan(ann_dup["16-2496588-G-A"]["features"]["ucsc_phylop100way"])
        assert ann_dup["2-1000000-C-T"]["error"] == "ucsc_failed:ucsc_http_503"

    # 3. Bundle tamper check
    bad_bundle = tmp_path / "bad_bundle"
    shutil.copytree(bundle_dir, bad_bundle)
    reg_file = bad_bundle / "model_registry_v2.json"
    reg_file.write_text(reg_file.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="BundleV2 integrity check failed"):
        predict_v2.BundleV2(bad_bundle)


def test_numerical_consistency_json_csv_and_docs() -> None:
    """Verify exact numerical consistency across summary_v2.json, CSV tables, and bilingual Markdown reports."""
    summ = read_json(REPO_ROOT / "results" / "summary_v2.json")
    p1_csv = pd.read_csv(REPO_ROOT / "results" / "pillar1_calibration_metrics.csv")
    p2_csv = pd.read_csv(REPO_ROOT / "results" / "pillar2_ladder_metrics.csv")
    p3_csv = pd.read_csv(REPO_ROOT / "results" / "pillar3_prospective_metrics.csv")

    # Cross-check JSON vs CSV point estimates
    ms_repro_esm_cal = summ["pillar_1_missense_summary"]["summary"]["Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian"]
    row_p1 = p1_csv[
        (p1_csv["view"] == "scored_missense_1328")
        & (p1_csv["arm"] == "Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian")
    ].iloc[0]
    assert np.isclose(ms_repro_esm_cal["auc"], row_p1["auc"], atol=1e-12)
    assert np.isclose(ms_repro_esm_cal["recall"], row_p1["recall"], atol=1e-12)

    hl_repro18 = summ["pillar_2_views"]["headline_7125"]["summary"]["Repro18_Calibrated"]
    row_p2 = p2_csv[(p2_csv["view"] == "headline_7125") & (p2_csv["arm"] == "Repro18_Calibrated")].iloc[0]
    assert np.isclose(hl_repro18["auc"], row_p2["auc"], atol=1e-12)

    prosp_full = summ["pillar_3_prospective"]["PanelDeployed_v1_CrossFit"]["All_Prospective_Ge1Star"]["summary"]["Full_Open_v2_Calibrated"]
    row_p3 = p3_csv[
        (p3_csv["routing_mode"] == "PanelDeployed_v1_CrossFit")
        & (p3_csv["view"] == "All_Prospective_Ge1Star")
        & (p3_csv["arm"] == "Full_Open_v2_Calibrated")
    ].iloc[0]
    assert np.isclose(prosp_full["auc"], row_p3["auc"], atol=1e-12)

    # Check required bilingual documentation files exist and quote exact rounded headline numbers
    expected_tokens = [
        f"{ms_repro_esm_cal['auc']:.4f}",
        f"{hl_repro18['auc']:.4f}",
        f"{prosp_full['auc']:.4f}",
        str(int(prosp_full["n"])),
    ]
    for doc_rel in ("README.md", "README.zh-CN.md", "reports/RESULTS.md", "reports/RESULTS.zh-CN.md", "MODEL_CARD.md", "docs/PROTOCOL.md"):
        doc_path = REPO_ROOT / doc_rel
        assert doc_path.is_file(), f"Missing required documentation file: {doc_rel}"
        txt = doc_path.read_text(encoding="utf-8")
        if doc_rel != "docs/PROTOCOL.md":
            for tok in expected_tokens:
                assert tok in txt, f"Expected verified metric/count {tok!r} missing from {doc_rel}"
