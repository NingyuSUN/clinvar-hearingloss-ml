"""Locked evaluation metrics & 2,000-draw paired whole-gene-group cluster bootstrap."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def weighted_roc_auc(y: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None) -> float | None:
    """Exact Mann-Whitney ROC-AUC with 0.5 tie credit and cluster multiplicity weights."""
    yv = np.asarray(y, dtype=int)
    sv = np.asarray(score, dtype=np.float64)
    wv = np.ones(len(yv), dtype=np.float64) if weight is None else np.asarray(weight, dtype=np.float64)
    _, bins = np.unique(sv, return_inverse=True)
    pos = np.bincount(bins, weights=wv * yv)
    neg = np.bincount(bins, weights=wv * (1 - yv))
    p_tot, n_tot = float(pos.sum()), float(neg.sum())
    if p_tot <= 0.0 or n_tot <= 0.0:
        return None
    lower_neg = np.cumsum(neg) - neg
    return float(np.sum(pos * (lower_neg + 0.5 * neg)) / (p_tot * n_tot))


def weighted_auprc(y: np.ndarray, score: np.ndarray, weight: np.ndarray | None = None) -> float | None:
    """Weighted Average Precision (AUPRC) handling tied scores exactly."""
    yv = np.asarray(y, dtype=int)
    sv = np.asarray(score, dtype=np.float64)
    wv = np.ones(len(yv), dtype=np.float64) if weight is None else np.asarray(weight, dtype=np.float64)
    mask = wv > 0
    if not mask.any():
        return None
    yv, sv, wv = yv[mask], sv[mask], wv[mask]
    p_tot = float(np.sum(wv * yv))
    n_tot = float(np.sum(wv * (1 - yv)))
    if p_tot <= 0.0 or n_tot <= 0.0:
        return None
    # Group by unique descending score
    uniq_s, inv = np.unique(-sv, return_inverse=True)
    tp_bin = np.bincount(inv, weights=wv * yv)
    fp_bin = np.bincount(inv, weights=wv * (1 - yv))
    cum_tp = np.cumsum(tp_bin)
    cum_fp = np.cumsum(fp_bin)
    denom = cum_tp + cum_fp
    prec = np.where(denom > 0, cum_tp / denom, 0.0)
    recall_step = tp_bin / p_tot
    return float(np.sum(prec * recall_step))


def weighted_brier(y: np.ndarray, prob: np.ndarray, weight: np.ndarray | None = None) -> float | None:
    yv = np.asarray(y, dtype=np.float64)
    pv = np.asarray(prob, dtype=np.float64)
    wv = np.ones(len(yv), dtype=np.float64) if weight is None else np.asarray(weight, dtype=np.float64)
    tot = float(wv.sum())
    if tot <= 0.0:
        return None
    return float(np.sum(wv * (pv - yv) ** 2) / tot)


def weighted_ece(y: np.ndarray, prob: np.ndarray, weight: np.ndarray | None = None, n_bins: int = 10) -> float | None:
    """Expected Calibration Error across ``n_bins`` equal-width [0, 1] probability bins."""
    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    wv = np.ones(len(yv), dtype=np.float64) if weight is None else np.asarray(weight, dtype=np.float64)
    tot = float(wv.sum())
    if tot <= 0.0:
        return None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Assign 1.0 cleanly into last bin
    bin_idx = np.minimum(np.searchsorted(edges[1:], pv, side="right"), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bin_idx == b
        wb = float(wv[m].sum())
        if wb > 0.0:
            avg_p = float(np.sum(wv[m] * pv[m]) / wb)
            avg_y = float(np.sum(wv[m] * yv[m]) / wb)
            ece += (wb / tot) * abs(avg_p - avg_y)
    return float(ece)


def point_metrics(
    y: np.ndarray,
    prob: np.ndarray,
    decision: np.ndarray,
    weight: np.ndarray | None = None,
) -> dict[str, Any]:
    yv = np.asarray(y, dtype=int)
    pv = np.asarray(prob, dtype=np.float64)
    dv = np.asarray(decision, dtype=int)
    wv = np.ones(len(yv), dtype=np.int64) if weight is None else np.asarray(weight, dtype=np.int64)

    tp = int(wv[(yv == 1) & (dv == 1)].sum())
    fn = int(wv[(yv == 1) & (dv == 0)].sum())
    fp = int(wv[(yv == 0) & (dv == 1)].sum())
    tn = int(wv[(yv == 0) & (dv == 0)].sum())
    pos = tp + fn
    neg = fp + tn
    tot = pos + neg

    wf = wv.astype(np.float64)
    return {
        "n": tot,
        "positive": pos,
        "negative": neg,
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "auc": weighted_roc_auc(yv, pv, wf),
        "auprc": weighted_auprc(yv, pv, wf),
        "brier": weighted_brier(yv, pv, wf),
        "ece": weighted_ece(yv, pv, wf),
        "recall": float(tp / pos) if pos > 0 else None,
        "specificity": float(tn / neg) if neg > 0 else None,
        "fpr": float(fp / neg) if neg > 0 else None,
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else None,
        "mean_prob": float(np.sum(wf * pv) / wf.sum()) if wf.sum() > 0 else None,
    }


BOOTSTRAP_METRICS = ("auc", "auprc", "brier", "ece", "recall", "specificity", "fpr", "precision", "mean_prob")


def paired_group_bootstrap(
    y: np.ndarray,
    groups: np.ndarray,
    arms_prob: dict[str, np.ndarray],
    arms_decision: dict[str, np.ndarray],
    contrasts: list[tuple[str, str, str]] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """2,000-draw whole-gene-group cluster bootstrap for both single-arm CIs and paired deltas.

    ``contrasts`` is a list of ``(arm_new, arm_ref, role)`` computing ``arm_new - arm_ref``
    on identical resampled gene-group multiplicities!
    """
    yv = np.asarray(y, dtype=int)
    gv = np.asarray(groups, dtype=str)
    if len(yv) == 0:
        raise ValueError("Empty evaluation vector")
    uniq_g, inv = np.unique(gv, return_inverse=True)
    ng = len(uniq_g)
    contrasts = contrasts or []

    arm_names = list(arms_prob.keys())
    summary = {a: point_metrics(yv, arms_prob[a], arms_decision[a]) for a in arm_names}

    if ng < 2 or n_boot < 100:
        return {
            "summary": summary,
            "arm_intervals": {},
            "contrasts": [],
            "bootstrap_meta": {
                "status": "insufficient_groups",
                "n_groups": ng,
                "n_variants": len(yv),
                "n_boot": n_boot,
                "seed": seed,
            },
        }

    rng = np.random.default_rng(seed)
    arm_draws: dict[str, dict[str, list[float]]] = {
        a: {m: [] for m in BOOTSTRAP_METRICS} for a in arm_names
    }
    diff_draws: dict[str, dict[str, list[float]]] = {
        f"{a}_vs_{b}": {m: [] for m in BOOTSTRAP_METRICS} for a, b, _ in contrasts
    }
    mult_hash = hashlib.sha256()

    for _ in range(n_boot):
        chosen = rng.integers(0, ng, size=ng)
        mult = np.bincount(chosen, minlength=ng).astype("<i8")
        mult_hash.update(mult.tobytes())
        w = mult[inv]
        res = {a: point_metrics(yv, arms_prob[a], arms_decision[a], w) for a in arm_names}
        for a in arm_names:
            for m in BOOTSTRAP_METRICS:
                val = res[a][m]
                if val is not None and np.isfinite(val):
                    arm_draws[a][m].append(float(val))
        for a, b, _ in contrasts:
            key = f"{a}_vs_{b}"
            for m in BOOTSTRAP_METRICS:
                va, vb = res[a][m], res[b][m]
                if va is not None and vb is not None and np.isfinite(va) and np.isfinite(vb):
                    diff_draws[key][m].append(float(va - vb))

    min_valid = max(100, int(np.ceil(0.90 * n_boot)))
    arm_intervals: dict[str, dict[str, Any]] = {}
    for a in arm_names:
        arm_intervals[a] = {}
        for m in BOOTSTRAP_METRICS:
            vals = np.asarray(arm_draws[a][m], dtype=np.float64)
            est = summary[a][m]
            ok = est is not None and len(vals) >= min_valid
            arm_intervals[a][m] = {
                "estimate": float(est) if est is not None else None,
                "ci95_low": float(np.quantile(vals, 0.025, method="linear")) if ok else None,
                "ci95_high": float(np.quantile(vals, 0.975, method="linear")) if ok else None,
                "valid_draws": int(len(vals)),
                "status": "ok" if ok else ("single_class_or_undefined" if est is None else "insufficient_valid_draws"),
            }

    contrast_rows: list[dict[str, Any]] = []
    for a, b, role in contrasts:
        key = f"{a}_vs_{b}"
        for m in BOOTSTRAP_METRICS:
            vals = np.asarray(diff_draws[key][m], dtype=np.float64)
            ea, eb = summary[a][m], summary[b][m]
            diff = float(ea - eb) if (ea is not None and eb is not None) else None
            ok = diff is not None and len(vals) >= min_valid
            contrast_rows.append({
                "contrast": f"{a} - {b}",
                "arm_new": a,
                "arm_ref": b,
                "role": role,
                "metric": m,
                "arm_new_estimate": float(ea) if ea is not None else None,
                "arm_ref_estimate": float(eb) if eb is not None else None,
                "difference": diff,
                "ci95_low": float(np.quantile(vals, 0.025, method="linear")) if ok else None,
                "ci95_high": float(np.quantile(vals, 0.975, method="linear")) if ok else None,
                "valid_draws": int(len(vals)),
                "status": "ok" if ok else "withheld",
            })

    return {
        "summary": summary,
        "arm_intervals": arm_intervals,
        "contrasts": contrast_rows,
        "bootstrap_meta": {
            "status": "ok",
            "method": "paired_whole_gene_group_percentile_bootstrap",
            "confidence_level": 0.95,
            "n_groups": int(ng),
            "n_variants": int(len(yv)),
            "n_boot": int(n_boot),
            "seed": int(seed),
            "multiplicities_sha256": mult_hash.hexdigest(),
        },
    }


def reliability_curve_bins(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> list[dict[str, Any]]:
    """Compute reliability diagram bin statistics."""
    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.minimum(np.searchsorted(edges[1:], pv, side="right"), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bin_idx == b
        cnt = int(m.sum())
        rows.append({
            "bin": b,
            "bin_low": float(edges[b]),
            "bin_high": float(edges[b + 1]),
            "count": cnt,
            "mean_pred": float(pv[m].mean()) if cnt > 0 else None,
            "empirical_pos_rate": float(yv[m].mean()) if cnt > 0 else None,
        })
    return rows
