#!/usr/bin/env python3
"""Stage 3: Locked evaluation, 2,000-draw paired gene-group bootstraps, and publication SVG/PNG figures.

STRICT AUDIT GATE:
  Verifies SHA-256 digests of protocol_freeze.json, annotation_manifest_v2.json, and prediction_seal.json
  before computing any metric. Never fits or tunes any model or threshold.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from hlv2.io_utils import atomic_write_csv, atomic_write_json, read_json, sha256_file, utc_now
from hlv2.metrics import paired_group_bootstrap, point_metrics, reliability_curve_bins
from hlv2.protocol import PROTOCOL_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
PRED_DIR = REPO_ROOT / "data" / "predictions"
RECEIPTS_DIR = REPO_ROOT / "receipts"
RESULTS_DIR = REPO_ROOT / "results"
FIG_DIR = REPO_ROOT / "reports" / "figures"


def verify_all_seals() -> dict[str, str]:
    freeze_p = RECEIPTS_DIR / "protocol_freeze.json"
    ann_p = RECEIPTS_DIR / "annotation_manifest_v2.json"
    seal_p = RECEIPTS_DIR / "prediction_seal.json"

    freeze = read_json(freeze_p)
    ann = read_json(ann_p)
    seal = read_json(seal_p)

    if not (freeze["protocol_id"] == ann["protocol_id"] == seal["protocol_id"] == PROTOCOL_VERSION):
        raise RuntimeError("Protocol ID mismatch across receipts")
    for rel, exp in freeze["locked_files_sha256"].items():
        if sha256_file(REPO_ROOT / rel) != exp:
            raise RuntimeError(f"Tampered frozen protocol file: {rel}")
    if seal["upstream_sha256"]["receipts/protocol_freeze.json"] != sha256_file(freeze_p):
        raise RuntimeError("prediction_seal does not match protocol_freeze")
    if seal["upstream_sha256"]["receipts/annotation_manifest_v2.json"] != sha256_file(ann_p):
        raise RuntimeError("prediction_seal does not match annotation_manifest_v2")
    for rel, exp in seal["sealed_files_sha256"].items():
        if sha256_file(REPO_ROOT / rel) != exp:
            raise RuntimeError(f"Tampered sealed prediction artifact: {rel}")

    return {
        "protocol_freeze_sha256": sha256_file(freeze_p),
        "annotation_manifest_sha256": sha256_file(ann_p),
        "prediction_seal_sha256": sha256_file(seal_p),
    }


def aggregate_repeated_oof(oof_df: pd.DataFrame, truth_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Aggregate 10-seed OOF predictions: mean cal_prob per VariationID and >=5/10 fold threshold vote."""
    meta = truth_df[["VariationID", "y", "p4_gene_group", "consequence_class", "in_common_4050", "plm_scored"]].sort_values("VariationID").reset_index(drop=True)
    arms_prob: dict[str, np.ndarray] = {}
    arms_dec: dict[str, np.ndarray] = {}

    for arm, grp in oof_df.groupby("arm"):
        agg = (
            grp.groupby("VariationID", as_index=False)
            .agg(
                mean_prob=("cal_prob", "mean"),
                pos_votes=("decision", "sum"),
                n_seeds=("seed", "nunique"),
            )
            .sort_values("VariationID")
            .reset_index(drop=True)
        )
        if not np.array_equal(agg["VariationID"].to_numpy(), meta["VariationID"].to_numpy()):
            raise RuntimeError(f"OOF VariationID mismatch in arm {arm}")
        if not (agg["n_seeds"] == 10).all():
            raise RuntimeError(f"Incomplete 10-seed coverage in arm {arm}")
        arms_prob[str(arm)] = agg["mean_prob"].to_numpy(dtype=np.float64)
        arms_dec[str(arm)] = (agg["pos_votes"].to_numpy() >= 5).astype(int)

    return meta, arms_prob, arms_dec


def subset_boot(
    meta: pd.DataFrame,
    mask: np.ndarray,
    arms_prob: dict[str, np.ndarray],
    arms_dec: dict[str, np.ndarray],
    selected_arms: list[str],
    contrasts: list[tuple[str, str, str]],
) -> dict[str, Any]:
    idx = np.flatnonzero(mask)
    y_sub = meta["y"].to_numpy(dtype=int)[idx]
    g_sub = meta["p4_gene_group"].astype(str).to_numpy()[idx]
    p_sub = {a: arms_prob[a][idx] for a in selected_arms}
    d_sub = {a: arms_dec[a][idx] for a in selected_arms}
    return paired_group_bootstrap(y_sub, g_sub, p_sub, d_sub, contrasts=contrasts, n_boot=2000, seed=0)


def flatten_arm_table(view_name: str, boot_res: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for arm, summ in boot_res["summary"].items():
        ivs = boot_res["arm_intervals"].get(arm, {})
        row = {
            "view": view_name,
            "arm": arm,
            "n": summ["n"],
            "positive": summ["positive"],
            "negative": summ["negative"],
            "n_gene_groups": boot_res["bootstrap_meta"]["n_groups"],
            "TP": summ["TP"],
            "FN": summ["FN"],
            "FP": summ["FP"],
            "TN": summ["TN"],
        }
        for m in ("auc", "auprc", "brier", "ece", "recall", "specificity", "precision", "mean_prob"):
            row[m] = summ[m]
            iv = ivs.get(m, {})
            row[f"{m}_ci95_low"] = iv.get("ci95_low")
            row[f"{m}_ci95_high"] = iv.get("ci95_high")
        rows.append(row)
    return rows


def render_figures(
    ms_meta: pd.DataFrame,
    ms_prob: dict[str, np.ndarray],
    ms_dec: dict[str, np.ndarray],
    ms_boot: dict[str, Any],
    diag_df: pd.DataFrame,
    p2_results: dict[str, dict[str, Any]],
    prosp_df: pd.DataFrame,
    prosp_preds: pd.DataFrame,
    p3_panel_rows: list[dict[str, Any]],
) -> list[str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 180,
    })
    saved: list[str] = []

    # ------------------------------------------------------------------
    # Figure 1: Pillar 1 — Resolution of the ESM-1v R90 Recall Paradox
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Inner validation gene-group diversity
    ax = axes[0]
    ms_diag = diag_df[diag_df["cohort"] == "scored_missense_1328"]
    leg_g = ms_diag[ms_diag["arm"] == "Repro18_ESM1v_LegacySingleSplit_Uncal"]["n_val_gene_groups"].to_numpy()
    oof_g = ms_diag[ms_diag["arm"] == "Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian"]["n_val_gene_groups"].to_numpy()
    ax.hist(leg_g, bins=np.arange(0, 125, 4), alpha=0.80, color="#d95f02", label=f"v1 Single Inner Split (median={int(np.median(leg_g))} groups)")
    ax.hist(oof_g, bins=np.arange(0, 125, 4), alpha=0.80, color="#1b9e77", label=f"v2 Pooled Inner-OOF (median={int(np.median(oof_g))} groups)")
    ax.set_xlabel("Inner Validation / Calibration Gene Groups (out of 135)")
    ax.set_ylabel("Number of Outer Splits (50 total)")
    ax.set_title("A. Inner Calibration Gene Diversity")
    ax.legend(loc="upper center", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Missense AUC vs R90 Recall trade-off showing elimination of -4.0 pp collapse
    ax = axes[1]
    plot_arms = [
        ("Original18_LegacySingleSplit_Uncal", "v1 Original18 (Uncal)", "#7570b3", "o"),
        ("Original18_ESM1v_LegacySingleSplit_Uncal", "v1 Original18+ESM1v (Uncal)", "#e7298a", "v"),
        ("Repro18_LegacySingleSplit_Uncal", "Repro18 (Single-Split Uncal)", "#666666", "s"),
        ("Repro18_ESM1v_LegacySingleSplit_Uncal", "Repro18+ESM1v (Single-Split Uncal)", "#d95f02", "v"),
        ("Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian", "v2 Repro18+ESM1v (Pooled-OOF Platt)", "#1b9e77", "D"),
        ("Full_AllTracks_v2_PooledInnerOOF_Platt_Mondrian", "v2 Full_AllTracks (Pooled-OOF Platt)", "#2b5c8f", "*"),
    ]
    for arm_key, label, color, marker in plot_arms:
        s = ms_boot["summary"][arm_key]
        iv = ms_boot["arm_intervals"][arm_key]
        x, y = s["auc"], s["recall"]
        xerr = [[x - iv["auc"]["ci95_low"]], [iv["auc"]["ci95_high"] - x]]
        yerr = [[y - iv["recall"]["ci95_low"]], [iv["recall"]["ci95_high"] - y]]
        msize = 10 if marker == "*" else 7
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=marker, color=color, markersize=msize, capsize=3, label=f"{label}\n(AUC={x:.4f}, Rec={y:.3f})")
    ax.axhline(0.90, linestyle="--", color="#333333", linewidth=1.0, alpha=0.7, label="Target R90 (0.90)")
    ax.set_xlabel("Gene-Held-Out ROC-AUC (1,328 Scored Missense)")
    ax.set_ylabel("Outer-Test Sensitivity (Recall at Selected R90)")
    ax.set_title("B. Solving the ESM-1v R90 Recall Paradox")
    ax.legend(loc="lower left", fontsize=7.3, frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Reliability Curves on Scored Missense
    ax = axes[2]
    y_ms = ms_meta["y"].to_numpy(dtype=int)
    for arm_key, label, color, ls in [
        ("Repro18_ESM1v_LegacySingleSplit_Uncal", "Single-Split Uncal", "#d95f02", "--"),
        ("Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian", "v2 Pooled-OOF Platt", "#1b9e77", "-"),
        ("Repro18_ESM1v_PooledInnerOOF_Isotonic_Mondrian", "v2 Pooled-OOF Isotonic", "#2b5c8f", "-."),
    ]:
        bins = reliability_curve_bins(y_ms, ms_prob[arm_key], n_bins=8)
        xs = [b["mean_pred"] for b in bins if b["count"] >= 5]
        ys = [b["empirical_pos_rate"] for b in bins if b["count"] >= 5]
        s = ms_boot["summary"][arm_key]
        ax.plot(xs, ys, marker="o", linestyle=ls, color=color, linewidth=1.8,
                label=f"{label} (Brier={s['brier']:.4f}, ECE={s['ece']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle=":", color="black", alpha=0.6, label="Perfect Calibration")
    ax.set_xlabel("Mean Predicted Pathogenicity Probability")
    ax.set_ylabel("Empirical Pathogenic Fraction")
    ax.set_title("C. Missense Probability Calibration")
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("svg", "png"):
        p = FIG_DIR / f"fig1_pillar1_r90_paradox_resolution.{ext}"
        fig.savefig(p, bbox_inches="tight")
        saved.append(str(p.relative_to(REPO_ROOT)))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Pillar 2 — Conservation Parity & Foundation Disentanglement
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # Panel A: Headline 7,125 Ladder
    ax = axes[0]
    hl_res = p2_results["headline_7125"]
    ladder_order = [
        ("Original18_Calibrated", "Original18 (Legacy Cons.)"),
        ("Repro18_phyloP1_Calibrated", "Repro18 (UCSC phyloP only)"),
        ("Repro18_Calibrated", "Repro18 (UCSC phyloP+phastCons)"),
        ("Repro18_GPN_Calibrated", "Repro18 + GPN-Star (DNA-LM)"),
        ("Repro18_PLM_Calibrated", "Repro18 + ESM-1v/2 (PLM)"),
        ("Repro18_AG_SplicePure_Calibrated", "Repro18 + Pure AG SpliceSites"),
        ("Repro18_AlphaMissense_Calibrated", "Repro18 + AlphaMissense"),
        ("Repro18_AG_CompositeAVI_Calibrated", "Repro18 + Composite AVI"),
        ("Full_Open_v2_Calibrated", "Full_Open_v2 (Deployable Open)"),
        ("Full_AllTracks_v2_Calibrated", "Full_AllTracks_v2 (All Cached)"),
    ]
    y_pos = np.arange(len(ladder_order))
    ests = [hl_res["summary"][k]["auc"] for k, _ in ladder_order]
    lows = [hl_res["arm_intervals"][k]["auc"]["ci95_low"] for k, _ in ladder_order]
    highs = [hl_res["arm_intervals"][k]["auc"]["ci95_high"] for k, _ in ladder_order]
    errs = [[e - lo for e, lo in zip(ests, lows)], [hi - e for e, hi in zip(ests, highs)]]
    colors = ["#888888", "#66a61e", "#1b9e77", "#7570b3", "#e7298a", "#d95f02", "#e6ab02", "#a6761d", "#2b5c8f", "#08306b"]
    ax.errorbar(ests, y_pos, xerr=errs, fmt="o", color="#222222", ecolor="#555555", capsize=3)
    for idx_y, (est, col) in enumerate(zip(ests, colors)):
        ax.scatter([est], [idx_y], color=col, s=65, zorder=4)
        ax.text(est + 0.0015, idx_y + 0.18, f"{est:.4f}", fontsize=8.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in ladder_order], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlabel("Gene-Held-Out ROC-AUC [95% Gene-Group CI]")
    ax.set_title("A. Headline Cohort (N = 7,125; 167 Gene Groups)")
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Disentangling Pure AlphaGenome Splicing vs AlphaMissense across Non-Missense SNVs (2,722) vs Missense (1,328)
    ax = axes[1]
    dis_models = [
        ("Repro18_Calibrated", "Repro18 Base"),
        ("Repro18_AG_SplicePure_Calibrated", "+ Pure AG SpliceSites"),
        ("Repro18_AlphaMissense_Calibrated", "+ AlphaMissense"),
        ("Repro18_AG_Splice_plus_AM_Calibrated", "+ AG Splice + AM"),
        ("Repro18_AG_CompositeAVI_Calibrated", "+ Composite AVI"),
    ]
    x_idx = np.arange(len(dis_models))
    width = 0.36
    nm_res = p2_results["common_nonmissense_snv_2722"]
    ms2_res = p2_results["scored_missense_1328"]
    nm_aucs = [nm_res["summary"][k]["auc"] for k, _ in dis_models]
    ms_aucs = [ms2_res["summary"][k]["auc"] for k, _ in dis_models]

    b1 = ax.bar(x_idx - width / 2, nm_aucs, width, color="#d95f02", alpha=0.88, label="Non-Missense Splice/Syn. SNVs (N=2,725)")
    b2 = ax.bar(x_idx + width / 2, ms_aucs, width, color="#2b5c8f", alpha=0.88, label="Scored Missense SNVs (N=1,328)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0008, f"{h:.4f}", ha="center", va="bottom", fontsize=7.3)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([lbl for _, lbl in dis_models], rotation=18, ha="right", fontsize=8.8)
    ax.set_ylim(0.965, 1.002)
    ax.set_ylabel("Gene-Held-Out ROC-AUC (Zero Availability Confounding)")
    ax.set_title("B. Disentangling Pure AlphaGenome Splicing vs AlphaMissense")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    for ext in ("svg", "png"):
        p = FIG_DIR / f"fig2_pillar2_orthogonal_foundation_ladder.{ext}"
        fig.savefig(p, bbox_inches="tight")
        saved.append(str(p.relative_to(REPO_ROOT)))
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Pillar 3 — Prospective Temporal Validation on ClinVar 2026-11
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    p_panel = prosp_preds[prosp_preds["routing_mode"] == "PanelDeployed_v1_CrossFit"].copy()
    truth_map = prosp_df.set_index("VariationID")["y"].to_dict()
    p_panel["y"] = p_panel["VariationID"].map(truth_map).astype(int)

    # Panel A: Prospective ROC Curves
    ax = axes[0]
    for arm_key, label, col, ls in [
        ("Repro18_Calibrated", "Repro18 Calibrated", "#1b9e77", "--"),
        ("Repro18_GPN_Calibrated", "Repro18 + GPN-Star Calibrated", "#7570b3", "-."),
        ("Full_Open_v2_Calibrated", "Full_Open_v2 Calibrated", "#08306b", "-"),
    ]:
        sub = p_panel[p_panel["arm"] == arm_key]
        fpr_arr, tpr_arr, _ = roc_curve(sub["y"], sub["cal_prob"])
        pm = point_metrics(sub["y"].to_numpy(), sub["cal_prob"].to_numpy(), sub["decision"].to_numpy())
        ax.plot(fpr_arr, tpr_arr, color=col, linestyle=ls, linewidth=2.0, label=f"{label}\n(AUC={pm['auc']:.4f}, AUPRC={pm['auprc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle=":", color="#666666")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(f"A. Prospective Holdout ROC (N = {len(prosp_df)})")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Prospective Calibration Reliability Curve (Uncalibrated vs Calibrated)
    ax = axes[1]
    for arm_key, label, col, ls in [
        ("Repro18_Uncalibrated_GlobalR90", "Repro18 Uncalibrated", "#d95f02", "--"),
        ("Repro18_Calibrated", "Repro18 Stratified Platt", "#1b9e77", "-."),
        ("Full_Open_v2_Calibrated", "Full_Open_v2 Stratified Platt", "#08306b", "-"),
    ]:
        sub = p_panel[p_panel["arm"] == arm_key]
        bins = reliability_curve_bins(sub["y"].to_numpy(), sub["cal_prob"].to_numpy(), n_bins=8)
        xs = [b["mean_pred"] for b in bins if b["count"] >= 4]
        ys = [b["empirical_pos_rate"] for b in bins if b["count"] >= 4]
        pm = point_metrics(sub["y"].to_numpy(), sub["cal_prob"].to_numpy(), sub["decision"].to_numpy())
        ax.plot(xs, ys, marker="o", color=col, linestyle=ls, linewidth=1.8,
                label=f"{label}\n(Brier={pm['brier']:.4f}, ECE={pm['ece']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle=":", color="black", alpha=0.6, label="Ideal Calibration")
    ax.set_xlabel("Predicted Pathogenicity Probability")
    ax.set_ylabel("Observed Pathogenic Fraction (Prospective)")
    ax.set_title("B. Prospective Probability Calibration")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Prospective Sensitivity & AUC across Strata for Full_Open_v2_Calibrated
    ax = axes[2]
    full_rows = [r for r in p3_panel_rows if r["arm"] == "Full_Open_v2_Calibrated"]
    s_labels = [r["view"].replace("Stratum_P_", "").replace("_", " ") for r in full_rows]
    recalls = [r["recall"] if r["recall"] is not None else 0.0 for r in full_rows]
    aucs = [r["auc"] if r["auc"] is not None else np.nan for r in full_rows]
    y_p = np.arange(len(full_rows))
    ax.barh(y_p - 0.17, recalls, height=0.32, color="#1b9e77", alpha=0.88, label="Sensitivity at Locked R90")
    auc_plot = [a if np.isfinite(a) else 0.0 for a in aucs]
    ax.barh(y_p + 0.17, auc_plot, height=0.32, color="#2b5c8f", alpha=0.88, label="ROC-AUC (if 2-class)")
    for idx_s, (rec, au, r_obj) in enumerate(zip(recalls, aucs, full_rows)):
        ax.text(rec + 0.012, idx_s - 0.17, f"{rec:.3f} (N={r_obj['n']})", va="center", fontsize=7.8)
        if np.isfinite(au):
            ax.text(au + 0.012, idx_s + 0.17, f"{au:.3f}", va="center", fontsize=7.8)
        else:
            ax.text(0.02, idx_s + 0.17, "1-class (P/LP only)", va="center", fontsize=7.5, color="#555555")
    ax.axvline(0.90, linestyle="--", color="#333333", alpha=0.6)
    ax.set_yticks(y_p)
    ax.set_yticklabels(s_labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.32)
    ax.set_xlabel("Prospective Metric Value")
    ax.set_title("C. Full_Open_v2 Across Prospective Strata")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.92)
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    for ext in ("svg", "png"):
        p = FIG_DIR / f"fig3_pillar3_prospective_validation.{ext}"
        fig.savefig(p, bbox_inches="tight")
        saved.append(str(p.relative_to(REPO_ROOT)))
    plt.close(fig)

    return saved


def main() -> None:
    t0 = time.monotonic()
    seals = verify_all_seals()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    v1_df = pd.read_csv(PROC_DIR / "v1_v2_modeling_matrix.csv.gz")
    prosp_df = pd.read_csv(PROC_DIR / "prospective_v2_modeling_matrix.csv.gz")

    ms_oof = pd.read_csv(PRED_DIR / "pillar1_missense_oof.csv.gz")
    hl_oof = pd.read_csv(PRED_DIR / "pillar2_headline_oof.csv.gz")
    prosp_preds = pd.read_csv(PRED_DIR / "pillar3_prospective_predictions.csv.gz")
    diag_df = pd.read_csv(PRED_DIR / "fold_calibration_diagnostics.csv.gz")

    # ==================================================================
    # PILLAR 1: Solving the R90 Recall Paradox & Calibration
    # ==================================================================
    ms_truth = v1_df[v1_df["plm_scored"] == 1].copy().reset_index(drop=True)
    ms_meta, ms_prob, ms_dec = aggregate_repeated_oof(ms_oof, ms_truth)
    ms_arms = [
        "Original18_LegacySingleSplit_Uncal",
        "Original18_ESM1v_LegacySingleSplit_Uncal",
        "Repro18_LegacySingleSplit_Uncal",
        "Repro18_ESM1v_LegacySingleSplit_Uncal",
        "Repro18_PooledInnerOOF_Platt_Mondrian",
        "Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian",
        "Repro18_ESM1v_PooledInnerOOF_Isotonic_Mondrian",
        "Full_AllTracks_v2_PooledInnerOOF_Platt_Mondrian",
    ]
    ms_contrasts = [
        # Historical paradox reproduction
        ("Original18_ESM1v_LegacySingleSplit_Uncal", "Original18_LegacySingleSplit_Uncal", "v1_paradox_repro"),
        ("Repro18_ESM1v_LegacySingleSplit_Uncal", "Repro18_LegacySingleSplit_Uncal", "repro18_uncal_paradox"),
        # Confirmatory Pillar 1 contrasts
        ("Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian", "Repro18_ESM1v_LegacySingleSplit_Uncal", "primary_calibration_rescue"),
        ("Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian", "Repro18_LegacySingleSplit_Uncal", "primary_joint_superiority_vs_uncal_base"),
        ("Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian", "Repro18_PooledInnerOOF_Platt_Mondrian", "calibrated_esm1v_gain"),
        ("Repro18_ESM1v_PooledInnerOOF_Isotonic_Mondrian", "Repro18_ESM1v_LegacySingleSplit_Uncal", "secondary_isotonic_rescue"),
        ("Full_AllTracks_v2_PooledInnerOOF_Platt_Mondrian", "Repro18_LegacySingleSplit_Uncal", "full_v2_vs_uncal_base"),
    ]
    ms_boot = subset_boot(
        ms_meta, np.ones(len(ms_meta), dtype=bool), ms_prob, ms_dec, ms_arms, ms_contrasts
    )

    # Also evaluate Pillar 1 on Headline (7,125) and Coding Non-Truncating (3,121)
    hl_meta, hl_prob, hl_dec = aggregate_repeated_oof(hl_oof, v1_df)
    p1_hl_arms = [
        "Repro18_LegacySingleSplit_Uncal",
        "Full_Open_v2_LegacySingleSplit_Uncal",
        "Full_AllTracks_v2_LegacySingleSplit_Uncal",
        "Repro18_Calibrated",
        "Full_Open_v2_Calibrated",
        "Full_AllTracks_v2_Calibrated",
    ]
    p1_hl_contrasts = [
        ("Repro18_Calibrated", "Repro18_LegacySingleSplit_Uncal", "headline_calibration_effect"),
        ("Full_Open_v2_Calibrated", "Full_Open_v2_LegacySingleSplit_Uncal", "full_open_calibration_effect"),
        ("Full_AllTracks_v2_Calibrated", "Full_AllTracks_v2_LegacySingleSplit_Uncal", "full_all_calibration_effect"),
        ("Full_Open_v2_Calibrated", "Repro18_LegacySingleSplit_Uncal", "full_open_vs_legacy_repro18"),
    ]
    p1_hl_boot = subset_boot(hl_meta, np.ones(len(hl_meta), dtype=bool), hl_prob, hl_dec, p1_hl_arms, p1_hl_contrasts)
    p1_cnt_boot = subset_boot(
        hl_meta,
        (hl_meta["consequence_class"] == "coding_nontruncating").to_numpy(),
        hl_prob, hl_dec, p1_hl_arms, p1_hl_contrasts,
    )

    # ==================================================================
    # PILLAR 2: Reproducible Conservation & Orthogonal Foundation Ladder
    # ==================================================================
    p2_arms = [
        "Original18_Calibrated",
        "Repro18_phyloP1_Calibrated",
        "Repro18_Calibrated",
        "Repro18_GPN_FlagOnly_Calibrated",
        "Repro18_GPN_Calibrated",
        "Repro18_PLM_FlagOnly_Calibrated",
        "Repro18_PLM_Calibrated",
        "Repro18_AG_FlagOnly_Calibrated",
        "Repro18_AG_SplicePure_Calibrated",
        "Repro18_AM_FlagOnly_Calibrated",
        "Repro18_AlphaMissense_Calibrated",
        "Repro18_AG_Splice_plus_AM_Calibrated",
        "Repro18_AG_CompositeAVI_Calibrated",
        "Full_Open_v2_Calibrated",
        "Full_AllTracks_v2_Calibrated",
    ]
    p2_contrasts = [
        ("Repro18_Calibrated", "Original18_Calibrated", "conservation_parity_2track"),
        ("Repro18_phyloP1_Calibrated", "Original18_Calibrated", "conservation_parity_1track"),
        ("Repro18_GPN_Calibrated", "Repro18_Calibrated", "gpn_vs_repro18"),
        ("Repro18_GPN_Calibrated", "Repro18_GPN_FlagOnly_Calibrated", "gpn_beyond_availability"),
        ("Repro18_PLM_Calibrated", "Repro18_Calibrated", "plm_vs_repro18"),
        ("Repro18_PLM_Calibrated", "Repro18_PLM_FlagOnly_Calibrated", "plm_beyond_availability"),
        ("Repro18_AG_SplicePure_Calibrated", "Repro18_Calibrated", "pure_ag_splice_vs_repro18"),
        ("Repro18_AG_SplicePure_Calibrated", "Repro18_AG_FlagOnly_Calibrated", "pure_ag_splice_beyond_availability"),
        ("Repro18_AlphaMissense_Calibrated", "Repro18_Calibrated", "alphamissense_vs_repro18"),
        ("Repro18_AlphaMissense_Calibrated", "Repro18_AM_FlagOnly_Calibrated", "alphamissense_beyond_availability"),
        ("Repro18_AG_Splice_plus_AM_Calibrated", "Repro18_AG_CompositeAVI_Calibrated", "decomposed_splice_am_vs_composite_avi"),
        ("Full_Open_v2_Calibrated", "Repro18_Calibrated", "full_open_vs_repro18"),
        ("Full_AllTracks_v2_Calibrated", "Repro18_Calibrated", "full_alltracks_vs_repro18"),
    ]
    views_masks = {
        "headline_7125": np.ones(len(hl_meta), dtype=bool),
        "common_snv_4050": (hl_meta["in_common_4050"] == 1).to_numpy(),
        "common_nonmissense_snv_2722": ((hl_meta["in_common_4050"] == 1) & (hl_meta["plm_scored"] == 0)).to_numpy(),
        "scored_missense_1328": (hl_meta["plm_scored"] == 1).to_numpy(),
    }
    p2_results = {
        vname: subset_boot(hl_meta, vmask, hl_prob, hl_dec, p2_arms, p2_contrasts)
        for vname, vmask in views_masks.items()
    }

    # ==================================================================
    # PILLAR 3: Prospective Temporal ClinVar Holdout Validation
    # ==================================================================
    prosp_meta = prosp_df.sort_values("VariationID").reset_index(drop=True)
    prosp_strata = [
        "All_Prospective_Ge1Star",
        "HighConf_Ge2Star",
        "Stratum_P_UnseenGene",
        "Stratum_P_NewVariantInKnownGene",
        "Stratum_P_CodingNonTruncating",
        "Stratum_P_Missense",
    ]

    p3_results: dict[str, dict[str, Any]] = {}
    p3_panel_rows: list[dict[str, Any]] = []
    p3_routed_rows: list[dict[str, Any]] = []
    p3_contrasts_rows: list[dict[str, Any]] = []

    for r_mode in ("PanelDeployed_v1_CrossFit", "HeldOutGene_Routed"):
        sub_pred = prosp_preds[prosp_preds["routing_mode"] == r_mode]
        mode_arms = sorted(set(sub_pred["arm"]))
        p_prob: dict[str, np.ndarray] = {}
        p_dec: dict[str, np.ndarray] = {}
        for a in mode_arms:
            ap = sub_pred[sub_pred["arm"] == a].sort_values("VariationID").reset_index(drop=True)
            if not np.array_equal(ap["VariationID"].to_numpy(), prosp_meta["VariationID"].to_numpy()):
                raise RuntimeError(f"Prospective ID alignment mismatch for {r_mode}/{a}")
            p_prob[a] = ap["cal_prob"].to_numpy(dtype=np.float64)
            p_dec[a] = ap["decision"].to_numpy(dtype=int)

        mode_contrasts = [
            ("Full_Open_v2_Calibrated", "Repro18_Calibrated", "prospective_full_open_vs_repro18"),
            ("Repro18_GPN_Calibrated", "Repro18_Calibrated", "prospective_gpn_vs_repro18"),
        ]
        if "Repro18_Uncalibrated_GlobalR90" in mode_arms:
            mode_contrasts.append(
                ("Repro18_Calibrated", "Repro18_Uncalibrated_GlobalR90", "prospective_calibration_gain")
            )

        p3_results[r_mode] = {}
        for st_name in prosp_strata:
            st_mask = (prosp_meta[st_name] == 1).to_numpy()
            if int(st_mask.sum()) == 0:
                continue
            b_res = subset_boot(prosp_meta, st_mask, p_prob, p_dec, mode_arms, mode_contrasts)
            p3_results[r_mode][st_name] = b_res
            flat = flatten_arm_table(st_name, b_res)
            for r in flat:
                r["routing_mode"] = r_mode
            if r_mode == "PanelDeployed_v1_CrossFit":
                p3_panel_rows.extend(flat)
            else:
                p3_routed_rows.extend(flat)
            for c_row in b_res["contrasts"]:
                p3_contrasts_rows.append({"routing_mode": r_mode, "stratum": st_name, **c_row})

    # Write clean CSV tables
    p1_arm_rows = (
        flatten_arm_table("scored_missense_1328", ms_boot)
        + flatten_arm_table("headline_7125", p1_hl_boot)
        + flatten_arm_table("coding_nontruncating_3121", p1_cnt_boot)
    )
    p1_contrast_rows = (
        [{"cohort": "scored_missense_1328", **c} for c in ms_boot["contrasts"]]
        + [{"cohort": "headline_7125", **c} for c in p1_hl_boot["contrasts"]]
        + [{"cohort": "coding_nontruncating_3121", **c} for c in p1_cnt_boot["contrasts"]]
    )
    atomic_write_csv(RESULTS_DIR / "pillar1_calibration_metrics.csv", pd.DataFrame(p1_arm_rows))
    atomic_write_csv(RESULTS_DIR / "pillar1_calibration_contrasts.csv", pd.DataFrame(p1_contrast_rows))

    p2_arm_rows = []
    p2_contrast_rows = []
    for vname, b_res in p2_results.items():
        p2_arm_rows.extend(flatten_arm_table(vname, b_res))
        p2_contrast_rows.extend([{"view": vname, **c} for c in b_res["contrasts"]])
    atomic_write_csv(RESULTS_DIR / "pillar2_ladder_metrics.csv", pd.DataFrame(p2_arm_rows))
    atomic_write_csv(RESULTS_DIR / "pillar2_ladder_contrasts.csv", pd.DataFrame(p2_contrast_rows))

    atomic_write_csv(RESULTS_DIR / "pillar3_prospective_metrics.csv", pd.DataFrame(p3_panel_rows + p3_routed_rows))
    atomic_write_csv(RESULTS_DIR / "pillar3_prospective_contrasts.csv", pd.DataFrame(p3_contrasts_rows))

    # Render SVG & PNG figures
    saved_figs = render_figures(
        ms_meta, ms_prob, ms_dec, ms_boot, diag_df, p2_results, prosp_df, prosp_preds, p3_panel_rows
    )

    # Master locked summary JSON
    ms_diag_sub = diag_df[diag_df["cohort"] == "scored_missense_1328"]
    leg_2grp = int((ms_diag_sub[ms_diag_sub["arm"] == "Repro18_ESM1v_LegacySingleSplit_Uncal"]["n_val_gene_groups"] == 2).sum())
    oof_min_grp = int(ms_diag_sub[ms_diag_sub["arm"] == "Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian"]["n_val_gene_groups"].min())
    oof_max_grp = int(ms_diag_sub[ms_diag_sub["arm"] == "Repro18_ESM1v_PooledInnerOOF_Platt_Mondrian"]["n_val_gene_groups"].max())

    master_summary = {
        "protocol_id": PROTOCOL_VERSION,
        "evaluated_utc": utc_now(),
        "elapsed_seconds": float(time.monotonic() - t0),
        "verified_seals_sha256": seals,
        "inner_split_diversity_audit": {
            "legacy_single_split_with_only_2_missense_groups_out_of_50": leg_2grp,
            "v2_pooled_inner_oof_missense_groups_range": [oof_min_grp, oof_max_grp],
        },
        "pillar_1_missense_summary": ms_boot,
        "pillar_1_headline_summary": p1_hl_boot,
        "pillar_1_coding_nontruncating_summary": p1_cnt_boot,
        "pillar_2_views": p2_results,
        "pillar_3_prospective": p3_results,
        "figures": saved_figs,
    }
    sum_sha = atomic_write_json(RESULTS_DIR / "summary_v2.json", master_summary)
    print(json.dumps({"status": "STAGE_3_EVALUATION_OK", "summary_v2_sha256": sum_sha, "figures": saved_figs}, indent=2))


if __name__ == "__main__":
    main()
