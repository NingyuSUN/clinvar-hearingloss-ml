#!/usr/bin/env python3
"""Stage 2B: Fit all Pillar 1 & Pillar 2 grouped-CV models, export bundle_v2, and seal OOF + Prospective predictions.

ZERO-LEAKAGE CONTRACT:
  - Verifies receipts/protocol_freeze.json and receipts/annotation_manifest_v2.json before fitting.
  - Prospective ClinVar Holdout labels (`y`) are NEVER read or passed during fitting, calibration, or threshold selection.
  - Saves sealed OOF and Prospective prediction tables + SHA-256 digests in receipts/prediction_seal.json
    WITHOUT computing any test/prospective performance summaries (which happen strictly in Stage 3).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from hlv2.calibration import StratifiedMondrianCalibrator
from hlv2.io_utils import atomic_write_csv, atomic_write_json, read_json, sha256_file, utc_now
from hlv2.models import (
    NUM_BOOST_ROUND,
    fit_legacy_single_inner,
    fit_pooled_inner_oof_calibrated,
    impute_train_only,
    select_posthoc_iteration,
    xgb_params,
)
from hlv2.protocol import CONTINUOUS_V2, FEATURE_SETS_V2, PROTOCOL_VERSION
from hlv2.splits import K_INNER, K_OUTER, SEEDS, balanced_group_folds, build_outer_and_inner_folds

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
RECEIPTS_DIR = REPO_ROOT / "receipts"
PRED_DIR = REPO_ROOT / "data" / "predictions"
BUNDLE_DIR = REPO_ROOT / "models" / "bundle_v2"
NTHREAD = 8


def verify_upstream_seals() -> tuple[dict, dict]:
    freeze = read_json(RECEIPTS_DIR / "protocol_freeze.json")
    if freeze["protocol_id"] != PROTOCOL_VERSION:
        raise RuntimeError("Protocol freeze ID mismatch")
    for rel, sha_exp in freeze["locked_files_sha256"].items():
        if sha256_file(REPO_ROOT / rel) != sha_exp:
            raise RuntimeError(f"Protocol freeze hash mismatch: {rel}")

    ann = read_json(RECEIPTS_DIR / "annotation_manifest_v2.json")
    if ann["protocol_freeze_sha256"] != sha256_file(RECEIPTS_DIR / "protocol_freeze.json"):
        raise RuntimeError("Annotation manifest does not bind to current protocol_freeze.json")
    for rel, sha_exp in ann["outputs_sha256"].items():
        if sha256_file(REPO_ROOT / rel) != sha_exp:
            raise RuntimeError(f"Annotated matrix hash mismatch: {rel}")
    return freeze, ann


def run_missense_pillar1_arms(v1_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Pillar 1 on the exact v1 coding_nontruncating -> scored_missense split (1,328 rows, 135 groups)."""
    cnt = v1_df[v1_df["consequence_class"] == "coding_nontruncating"].copy().reset_index(drop=True)
    if len(cnt) != 3121 or int((cnt["plm_scored"] == 1).sum()) != 1328:
        raise RuntimeError("Unexpected coding_nontruncating / scored_missense counts")

    outer_map, inner_map = build_outer_and_inner_folds(cnt, group_col="p4_gene_group", label_col="y")

    # Define Pillar 1 missense arms (plus Original18 controls to verify exact v1 paradox reproduction)
    arm_specs = {
        "Original18_LegacySingleSplit_Uncal": ("legacy", FEATURE_SETS_V2["Original18"], "none"),
        "Original18_ESM1v_LegacySingleSplit_Uncal": ("legacy", [*FEATURE_SETS_V2["Original18"], "esm1v_llr"], "none"),
        "Repro18_LegacySingleSplit_Uncal": ("legacy", FEATURE_SETS_V2["Repro18"], "none"),
        "Repro18_ESM1v_LegacySingleSplit_Uncal": ("legacy", FEATURE_SETS_V2["Repro18_ESM1v"], "none"),
        "Repro18_PooledInnerOOF_Platt_Mondrian": ("pooled_oof", FEATURE_SETS_V2["Repro18"], "platt"),
        "Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian": ("pooled_oof", FEATURE_SETS_V2["Repro18_ESM1v"], "platt"),
        "Repro18_ESM1v_PooledInnerOOF_Isotonic_Mondrian": ("pooled_oof", FEATURE_SETS_V2["Repro18_ESM1v"], "isotonic"),
        "Full_AllTracks_v2_PooledInnerOOF_Platt_Mondrian": ("pooled_oof", FEATURE_SETS_V2["Full_AllTracks_v2"], "platt"),
    }

    oof_chunks: list[pd.DataFrame] = []
    fold_Diagnostics: list[dict[str, Any]] = []

    for seed in SEEDS:
        outer = outer_map[seed]
        for out_fold in range(K_OUTER):
            inner = inner_map[(seed, out_fold)]
            te_all = cnt[cnt["p4_gene_group"].map(outer) == out_fold]
            tr_all = cnt[cnt["p4_gene_group"].map(outer) != out_fold]

            # Restrict to scored missense only (matching Arms C & D in v1 esm_missense_2x2)
            te_ms = te_all[te_all["plm_scored"] == 1].copy()
            tr_ms = tr_all[tr_all["plm_scored"] == 1].copy()
            iv_ms = tr_ms[tr_ms["p4_gene_group"].map(inner) == 0].copy()
            it_ms = tr_ms[tr_ms["p4_gene_group"].map(inner) != 0].copy()

            # Strict group isolation check
            if set(tr_ms["p4_gene_group"]) & set(te_ms["p4_gene_group"]):
                raise RuntimeError("Outer gene group overlap in missense split!")

            for arm_name, (mode, feats, cal_method) in arm_specs.items():
                if mode == "legacy":
                    res = fit_legacy_single_inner(
                        it_ms, iv_ms, te_ms, feats, CONTINUOUS_V2, seed=seed, nthread=NTHREAD
                    )
                    n_val_groups = int(iv_ms["p4_gene_group"].nunique())
                    n_val_rows = int(len(iv_ms))
                    thr_val = float(res["threshold"])
                else:
                    res = fit_pooled_inner_oof_calibrated(
                        tr_ms,
                        inner_fold_map=inner,
                        test_df=te_ms,
                        features=feats,
                        continuous_cols=CONTINUOUS_V2,
                        seed=seed,
                        nthread=NTHREAD,
                        calibration_method=cal_method,
                        stratify_consequence=False,
                        target_recall=0.90,
                        group_equal_weight=0.50,
                    )
                    n_val_groups = int(res["n_cal_groups"])
                    n_val_rows = int(res["n_cal_variants"])
                    thr_val = float(res["calibrator"].global_threshold_)

                oof_chunks.append(pd.DataFrame({
                    "VariationID": te_ms["VariationID"].to_numpy(),
                    "variant_key": te_ms["variant_key"].to_numpy(),
                    "gene_group": te_ms["p4_gene_group"].astype(str).to_numpy(),
                    "consequence_class": te_ms["consequence_class"].astype(str).to_numpy(),
                    "seed": seed,
                    "outer_fold": out_fold,
                    "arm": arm_name,
                    "raw_score": res["raw_test_scores"],
                    "cal_prob": res["cal_test_probs"],
                    "threshold": res["test_thresholds"],
                    "decision": res["test_decisions"],
                }))
                fold_Diagnostics.append({
                    "cohort": "scored_missense_1328",
                    "seed": seed,
                    "outer_fold": out_fold,
                    "arm": arm_name,
                    "mode": mode,
                    "n_val_gene_groups": n_val_groups,
                    "n_val_variants": n_val_rows,
                    "selected_threshold": thr_val,
                })
        print(f"[Pillar 1 Missense] Completed seed {seed}/110", flush=True)

    return pd.concat(oof_chunks, ignore_index=True), pd.DataFrame(fold_Diagnostics)


def run_headline_pillar1_and_pillar2(
    v1_df: pd.DataFrame,
    prosp_features_blind: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run all 15 Pillar 2 ladder arms + LegacySingleSplit baselines on Headline 7,125 (167 groups).

    Simultaneously exports seed=101 calibrated fold models into ``models/bundle_v2/`` and generates
    label-blind prospective predictions for both ``HeldOutGene_Routed`` and ``FullPanel_Ensemble``!
    """
    outer_map, inner_map = build_outer_and_inner_folds(v1_df, group_col="p4_gene_group", label_col="y")

    ladder_arms = [
        "Original18",
        "Repro18_phyloP1",
        "Repro18",
        "Repro18_GPN_FlagOnly",
        "Repro18_GPN",
        "Repro18_PLM_FlagOnly",
        "Repro18_PLM",
        "Repro18_AG_FlagOnly",
        "Repro18_AG_SplicePure",
        "Repro18_AM_FlagOnly",
        "Repro18_AlphaMissense",
        "Repro18_AG_Splice_plus_AM",
        "Repro18_AG_CompositeAVI",
        "Full_Open_v2",
        "Full_AllTracks_v2",
    ]
    legacy_headline_arms = [
        ("Repro18_LegacySingleSplit_Uncal", FEATURE_SETS_V2["Repro18"]),
        ("Full_Open_v2_LegacySingleSplit_Uncal", FEATURE_SETS_V2["Full_Open_v2"]),
        ("Full_AllTracks_v2_LegacySingleSplit_Uncal", FEATURE_SETS_V2["Full_AllTracks_v2"]),
    ]

    # Models exported to standalone CLI bundle_v2 and evaluated prospectively (100% open-access features!)
    prospective_model_names = ["Repro18", "Repro18_GPN", "Full_Open_v2"]
    # Also save Full_AllTracks_v2 in bundle_v2 for optional --api-key live inference!
    bundle_model_names = ["Repro18", "Repro18_GPN", "Full_Open_v2", "Full_AllTracks_v2"]

    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    weights_dir = BUNDLE_DIR / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    v1_gene_to_group = dict(zip(v1_df["GeneSymbol"].astype(str), v1_df["p4_gene_group"].astype(str)))
    seed101_outer = outer_map[101]

    bundle_registry: dict[str, Any] = {
        "bundle_version": "2.0.0",
        "protocol_id": PROTOCOL_VERSION,
        "profile_seed": 101,
        "gene_to_group": v1_gene_to_group,
        "group_to_fold": seed101_outer,
        "continuous_features": sorted(CONTINUOUS_V2),
        "models": {m: {"features": FEATURE_SETS_V2[m], "folds": {}} for m in bundle_model_names},
    }

    # Storage for seed=101 prospective per-fold predictions
    prosp_fold_raw: dict[str, dict[int, np.ndarray]] = {m: {} for m in prospective_model_names}
    prosp_fold_cal: dict[str, dict[int, np.ndarray]] = {m: {} for m in prospective_model_names}
    prosp_fold_thr: dict[str, dict[int, np.ndarray]] = {m: {} for m in prospective_model_names}

    oof_chunks: list[pd.DataFrame] = []
    fold_diag: list[dict[str, Any]] = []

    for seed in SEEDS:
        t_seed = time.monotonic()
        outer = outer_map[seed]
        for out_fold in range(K_OUTER):
            inner = inner_map[(seed, out_fold)]
            te_df = v1_df[v1_df["p4_gene_group"].map(outer) == out_fold].copy()
            tr_df = v1_df[v1_df["p4_gene_group"].map(outer) != out_fold].copy()

            if set(tr_df["p4_gene_group"]) & set(te_df["p4_gene_group"]):
                raise RuntimeError("Outer gene group overlap in headline split!")

            # 1. Legacy single-inner-split uncalibrated baselines on headline 7,125
            iv_df = tr_df[tr_df["p4_gene_group"].map(inner) == 0].copy()
            it_df = tr_df[tr_df["p4_gene_group"].map(inner) != 0].copy()
            for leg_name, feats in legacy_headline_arms:
                res_leg = fit_legacy_single_inner(
                    it_df, iv_df, te_df, feats, CONTINUOUS_V2, seed=seed, nthread=NTHREAD
                )
                oof_chunks.append(pd.DataFrame({
                    "VariationID": te_df["VariationID"].to_numpy(),
                    "variant_key": te_df["variant_key"].to_numpy(),
                    "gene_group": te_df["p4_gene_group"].astype(str).to_numpy(),
                    "consequence_class": te_df["consequence_class"].astype(str).to_numpy(),
                    "in_common_4050": te_df["in_common_4050"].to_numpy(),
                    "plm_scored": te_df["plm_scored"].to_numpy(),
                    "seed": seed,
                    "outer_fold": out_fold,
                    "arm": leg_name,
                    "raw_score": res_leg["raw_test_scores"],
                    "cal_prob": res_leg["cal_test_probs"],
                    "threshold": res_leg["test_thresholds"],
                    "decision": res_leg["test_decisions"],
                }))
                fold_diag.append({
                    "cohort": "headline_7125",
                    "seed": seed,
                    "outer_fold": out_fold,
                    "arm": leg_name,
                    "mode": "legacy",
                    "n_val_gene_groups": int(iv_df["p4_gene_group"].nunique()),
                    "n_val_variants": int(len(iv_df)),
                    "selected_threshold": float(res_leg["threshold"]),
                })

            # 2. All 15 Pillar 2 Ladder Arms with 5-Inner-Fold Cross-Fitted Stratified Platt Mondrian Calibration
            for arm_base in ladder_arms:
                feats = FEATURE_SETS_V2[arm_base]
                arm_label = f"{arm_base}_Calibrated"
                res = fit_pooled_inner_oof_calibrated(
                    tr_df,
                    inner_fold_map=inner,
                    test_df=te_df,
                    features=feats,
                    continuous_cols=CONTINUOUS_V2,
                    seed=seed,
                    nthread=NTHREAD,
                    calibration_method="platt",
                    stratify_consequence=True,
                    target_recall=0.90,
                    group_equal_weight=0.50,
                )
                oof_chunks.append(pd.DataFrame({
                    "VariationID": te_df["VariationID"].to_numpy(),
                    "variant_key": te_df["variant_key"].to_numpy(),
                    "gene_group": te_df["p4_gene_group"].astype(str).to_numpy(),
                    "consequence_class": te_df["consequence_class"].astype(str).to_numpy(),
                    "in_common_4050": te_df["in_common_4050"].to_numpy(),
                    "plm_scored": te_df["plm_scored"].to_numpy(),
                    "seed": seed,
                    "outer_fold": out_fold,
                    "arm": arm_label,
                    "raw_score": res["raw_test_scores"],
                    "cal_prob": res["cal_test_probs"],
                    "threshold": res["test_thresholds"],
                    "decision": res["test_decisions"],
                }))
                fold_diag.append({
                    "cohort": "headline_7125",
                    "seed": seed,
                    "outer_fold": out_fold,
                    "arm": arm_label,
                    "mode": "pooled_oof_strat_platt",
                    "n_val_gene_groups": int(res["n_cal_groups"]),
                    "n_val_variants": int(res["n_cal_variants"]),
                    "selected_threshold": float(res["calibrator"].global_threshold_),
                })

                # Export seed=101 boosters + calibrators for bundle_v2 & score label-blind prospective holdout!
                if seed == 101 and arm_base in bundle_model_names:
                    excluded_groups = sorted(set(te_df["p4_gene_group"].astype(str)))
                    members_meta = []
                    prosp_member_preds = []
                    for k_idx, (booster, best_it, meds) in enumerate(
                        zip(res["boosters"], res["best_iterations"], res["member_medians"])
                    ):
                        w_rel = f"weights/{arm_base}_s101_f{out_fold}_m{k_idx}.ubj"
                        w_abs = BUNDLE_DIR / w_rel
                        booster.save_model(str(w_abs))
                        members_meta.append({
                            "member_index": k_idx,
                            "best_iteration": int(best_it),
                            "medians": meds,
                            "weight_path": w_rel,
                            "weight_sha256": sha256_file(w_abs),
                        })
                        if arm_base in prospective_model_names:
                            x_p = prosp_features_blind.loc[:, feats].apply(pd.to_numeric, errors="coerce").astype("float64")
                            for c in feats:
                                x_p[c] = x_p[c].fillna(meds.get(c, 0.0))
                            dp = xgb.DMatrix(x_p.to_numpy(dtype=np.float64), feature_names=feats)
                            prosp_member_preds.append(
                                np.asarray(booster.predict(dp, iteration_range=(0, best_it + 1)), dtype=np.float64)
                            )

                    bundle_registry["models"][arm_base]["folds"][str(out_fold)] = {
                        "excluded_groups": excluded_groups,
                        "calibrator": res["calibrator"].to_JSON_dict(),
                        "members": members_meta,
                    }

                    if arm_base in prospective_model_names:
                        raw_p = np.mean(np.vstack(prosp_member_preds), axis=0)
                        strata_p = prosp_features_blind["consequence_class"].astype(str).to_numpy()
                        cal_p = res["calibrator"].predict_proba(raw_p, strata=strata_p)
                        thr_p = res["calibrator"].thresholds_for(strata_p, len(prosp_features_blind))
                        prosp_fold_raw[arm_base][out_fold] = raw_p
                        prosp_fold_cal[arm_base][out_fold] = cal_p
                        prosp_fold_thr[arm_base][out_fold] = thr_p

        print(f"[Pillar 2 Headline] Completed seed {seed}/110 in {time.monotonic() - t_seed:.1f}s", flush=True)

    # Fit Full-v1-Cohort 5-fold cross-fitted calibrated models (seed=101) for Panel-Deployed Prospective Mode
    # (Each outer fold of seed=101 IS already a 5-way cross-fit over all 167 v1 gene groups!)
    # Let's calibrate a Panel-Wide StratifiedMondrianCalibrator on the seed=101 5-fold OOF raw scores of v1!
    oof_all = pd.concat(oof_chunks, ignore_index=True)
    prosp_rows: list[pd.DataFrame] = []

    p_groups = prosp_features_blind["p4_gene_group"].astype(str).to_numpy()
    p_strata = prosp_features_blind["consequence_class"].astype(str).to_numpy()

    for m_name in prospective_model_names:
        arm_label = f"{m_name}_Calibrated"
        s101_oof = oof_all[(oof_all["seed"] == 101) & (oof_all["arm"] == arm_label)].sort_values("VariationID")
        v1_sorted = v1_df.sort_values("VariationID")
        if not np.array_equal(s101_oof["VariationID"].to_numpy(), v1_sorted["VariationID"].to_numpy()):
            raise RuntimeError("Seed 101 OOF VariationID alignment mismatch")

        panel_cal = StratifiedMondrianCalibrator(
            method="platt", stratify=True, target_recall=0.90, group_equal_weight=0.50
        )
        panel_cal.fit(
            s101_oof["raw_score"].to_numpy(),
            v1_sorted["y"].astype(int).to_numpy(),
            strata=v1_sorted["consequence_class"].astype(str).to_numpy(),
            groups=v1_sorted["p4_gene_group"].astype(str).to_numpy(),
        )
        bundle_registry["models"][m_name]["panel_calibrator"] = panel_cal.to_JSON_dict()

        # Mode 1: Panel-Deployed (averages all 5 fold ensembles -> panel_calibrator)
        raw_panel = np.mean(np.vstack([prosp_fold_raw[m_name][f] for f in range(K_OUTER)]), axis=0)
        cal_panel = panel_cal.predict_proba(raw_panel, strata=p_strata)
        thr_panel = panel_cal.thresholds_for(p_strata, len(prosp_features_blind))
        dec_panel = (cal_panel >= thr_panel).astype(int)

        prosp_rows.append(pd.DataFrame({
            "VariationID": prosp_features_blind["VariationID"].to_numpy(),
            "variant_key": prosp_features_blind["variant_key"].to_numpy(),
            "gene_group": p_groups,
            "consequence_class": p_strata,
            "routing_mode": "PanelDeployed_v1_CrossFit",
            "arm": arm_label,
            "raw_score": raw_panel,
            "cal_prob": cal_panel,
            "threshold": thr_panel,
            "decision": dec_panel,
        }))

        # Also record uncalibrated raw score + legacy uncalibrated threshold on Repro18 to test calibration gain prospectively!
        if m_name == "Repro18":
            leg_oof = oof_all[(oof_all["seed"] == 101) & (oof_all["arm"] == "Repro18_LegacySingleSplit_Uncal")]
            mean_leg_thr = float(leg_oof["threshold"].mean())
            prosp_rows.append(pd.DataFrame({
                "VariationID": prosp_features_blind["VariationID"].to_numpy(),
                "variant_key": prosp_features_blind["variant_key"].to_numpy(),
                "gene_group": p_groups,
                "consequence_class": p_strata,
                "routing_mode": "PanelDeployed_v1_CrossFit",
                "arm": "Repro18_Uncalibrated_GlobalR90",
                "raw_score": raw_panel,
                "cal_prob": raw_panel,
                "threshold": np.full(len(raw_panel), mean_leg_thr, dtype=np.float64),
                "decision": (raw_panel >= mean_leg_thr).astype(int),
            }))

        # Mode 2: Strict Gene-Held-Out Routed (known v1 gene groups -> ONLY the fold that held out that gene group;
        # unseen prospective genes -> ensemble mean)
        routed_raw = np.zeros(len(prosp_features_blind), dtype=np.float64)
        routed_cal = np.zeros(len(prosp_features_blind), dtype=np.float64)
        routed_thr = np.zeros(len(prosp_features_blind), dtype=np.float64)
        for idx_p, grp in enumerate(p_groups):
            if grp in seed101_outer:
                f_idx = seed101_outer[grp]
                routed_raw[idx_p] = prosp_fold_raw[m_name][f_idx][idx_p]
                routed_cal[idx_p] = prosp_fold_cal[m_name][f_idx][idx_p]
                routed_thr[idx_p] = prosp_fold_thr[m_name][f_idx][idx_p]
            else:
                routed_raw[idx_p] = raw_panel[idx_p]
                routed_cal[idx_p] = cal_panel[idx_p]
                routed_thr[idx_p] = thr_panel[idx_p]

        prosp_rows.append(pd.DataFrame({
            "VariationID": prosp_features_blind["VariationID"].to_numpy(),
            "variant_key": prosp_features_blind["variant_key"].to_numpy(),
            "gene_group": p_groups,
            "consequence_class": p_strata,
            "routing_mode": "HeldOutGene_Routed",
            "arm": arm_label,
            "raw_score": routed_raw,
            "cal_prob": routed_cal,
            "threshold": routed_thr,
            "decision": (routed_cal >= routed_thr).astype(int),
        }))

    # Also fit Full_AllTracks_v2 panel_calibrator for bundle_v2
    s101_full = oof_all[(oof_all["seed"] == 101) & (oof_all["arm"] == "Full_AllTracks_v2_Calibrated")].sort_values("VariationID")
    v1_sorted = v1_df.sort_values("VariationID")
    full_panel_cal = StratifiedMondrianCalibrator(method="platt", stratify=True, target_recall=0.90, group_equal_weight=0.50)
    full_panel_cal.fit(
        s101_full["raw_score"].to_numpy(),
        v1_sorted["y"].astype(int).to_numpy(),
        strata=v1_sorted["consequence_class"].astype(str).to_numpy(),
        groups=v1_sorted["p4_gene_group"].astype(str).to_numpy(),
    )
    bundle_registry["models"]["Full_AllTracks_v2"]["panel_calibrator"] = full_panel_cal.to_JSON_dict()

    # Write bundle_v2 registry and hash-verified manifest
    reg_path = BUNDLE_DIR / "model_registry_v2.json"
    atomic_write_json(reg_path, bundle_registry)
    bundle_files = {}
    for p in sorted(BUNDLE_DIR.rglob("*")):
        if p.is_file() and p.name != "bundle_manifest_v2.json":
            bundle_files[str(p.relative_to(BUNDLE_DIR))] = sha256_file(p)
    atomic_write_json(
        BUNDLE_DIR / "bundle_manifest_v2.json",
        {"bundle_version": "2.0.0", "protocol_id": PROTOCOL_VERSION, "created_utc": utc_now(), "files": bundle_files},
    )

    return oof_all, pd.DataFrame(fold_diag), pd.concat(prosp_rows, ignore_index=True), bundle_registry


def main() -> None:
    t0 = time.monotonic()
    verify_upstream_seals()
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    v1_df = pd.read_csv(PROC_DIR / "v1_v2_modeling_matrix.csv.gz")
    prosp_full = pd.read_csv(PROC_DIR / "prospective_v2_modeling_matrix.csv.gz")

    # CRITICAL ZERO-LEAKAGE GUARD: strip outcome labels & clinical assertions before passing prospective rows!
    forbidden_cols = {"y", "ClinicalSignificance", "ReviewStatus", "p4_review_star"}
    prosp_blind = prosp_full.drop(columns=[c for c in forbidden_cols if c in prosp_full.columns]).copy()
    if any(c in prosp_blind.columns for c in forbidden_cols):
        raise RuntimeError("Outcome label leaked into prospective feature frame!")

    print("=== Running Pillar 1 Scored Missense (1,328 variants, 135 gene groups) ===", flush=True)
    ms_oof, ms_diag = run_missense_pillar1_arms(v1_df)

    print("=== Running Pillar 1 & Pillar 2 Headline (7,125 variants, 167 gene groups) + Prospective Scoring ===", flush=True)
    hl_oof, hl_diag, prosp_preds, _ = run_headline_pillar1_and_pillar2(v1_df, prosp_blind)

    ms_oof_path = PRED_DIR / "pillar1_missense_oof.csv.gz"
    hl_oof_path = PRED_DIR / "pillar2_headline_oof.csv.gz"
    prosp_pred_path = PRED_DIR / "pillar3_prospective_predictions.csv.gz"
    diag_path = PRED_DIR / "fold_calibration_diagnostics.csv.gz"

    ms_oof.to_csv(ms_oof_path, index=False, compression="gzip", lineterminator="\n", float_format="%.17g")
    hl_oof.to_csv(hl_oof_path, index=False, compression="gzip", lineterminator="\n", float_format="%.17g")
    prosp_preds.to_csv(prosp_pred_path, index=False, compression="gzip", lineterminator="\n", float_format="%.17g")
    pd.concat([ms_diag, hl_diag], ignore_index=True).to_csv(
        diag_path, index=False, compression="gzip", lineterminator="\n", float_format="%.17g"
    )

    seal = {
        "protocol_id": PROTOCOL_VERSION,
        "sealed_utc": utc_now(),
        "stage": "Stage-2-Predictions-Sealed-Before-Test-Evaluation",
        "elapsed_seconds": float(time.monotonic() - t0),
        "prospective_labels_seen_during_fit": False,
        "test_metrics_computed": False,
        "upstream_sha256": {
            "receipts/protocol_freeze.json": sha256_file(RECEIPTS_DIR / "protocol_freeze.json"),
            "receipts/annotation_manifest_v2.json": sha256_file(RECEIPTS_DIR / "annotation_manifest_v2.json"),
        },
        "sealed_files_sha256": {
            "data/predictions/pillar1_missense_oof.csv.gz": sha256_file(ms_oof_path),
            "data/predictions/pillar2_headline_oof.csv.gz": sha256_file(hl_oof_path),
            "data/predictions/pillar3_prospective_predictions.csv.gz": sha256_file(prosp_pred_path),
            "data/predictions/fold_calibration_diagnostics.csv.gz": sha256_file(diag_path),
            "models/bundle_v2/bundle_manifest_v2.json": sha256_file(BUNDLE_DIR / "bundle_manifest_v2.json"),
            "models/bundle_v2/model_registry_v2.json": sha256_file(BUNDLE_DIR / "model_registry_v2.json"),
        },
        "row_counts": {
            "pillar1_missense_oof_rows": int(len(ms_oof)),
            "pillar2_headline_oof_rows": int(len(hl_oof)),
            "pillar3_prospective_prediction_rows": int(len(prosp_preds)),
        },
    }
    seal_sha = atomic_write_json(RECEIPTS_DIR / "prediction_seal.json", seal)
    print(json.dumps({"status": "STAGE_2B_PREDICTIONS_SEALED", "prediction_seal_sha256": seal_sha,
                      "elapsed_seconds": seal["elapsed_seconds"], "row_counts": seal["row_counts"]}, indent=2))


if __name__ == "__main__":
    main()
