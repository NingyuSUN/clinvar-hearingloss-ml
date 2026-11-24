"""XGBoost training engines: v1 single-inner-split vs v2 5-inner-fold cross-fitted calibrated."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from .calibration import StratifiedMondrianCalibrator, legacy_r90_threshold

NUM_BOOST_ROUND = 700
POSTHOC_MIN_ITER = 10


def xgb_params(seed: int, nthread: int = 8) -> dict[str, Any]:
    return {
        "objective": "binary:logistic",
        "eval_metric": ["auc", "logloss"],
        "eta": 0.03,
        "max_depth": 5,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "lambda": 1.0,
        "min_child_weight": 1,
        "tree_method": "hist",
        "seed": int(seed),
        "nthread": int(nthread),
    }


def impute_train_only(
    train_df: pd.DataFrame,
    *others: pd.DataFrame,
    continuous_cols: set[str],
) -> tuple[tuple[pd.DataFrame, ...], dict[str, float]]:
    """Impute continuous columns with train-only median (or 0.0 if all-missing in train); binaries -> 0.0."""
    cols = list(train_df.columns)
    medians: dict[str, float] = {}
    tr_num = train_df.apply(pd.to_numeric, errors="coerce").astype("float64")
    for c in cols:
        if c in continuous_cols:
            med = tr_num[c].median(skipna=True)
            medians[c] = float(med) if (pd.notna(med) and np.isfinite(med)) else 0.0

    def _fill(df: pd.DataFrame) -> pd.DataFrame:
        out = df.loc[:, cols].apply(pd.to_numeric, errors="coerce").astype("float64")
        for c in cols:
            out[c] = out[c].fillna(medians.get(c, 0.0))
        if not np.isfinite(out.to_numpy(dtype=np.float64)).all():
            raise ValueError("Non-finite feature values remain after train-only imputation")
        return out

    filled = (_fill(train_df), *(_fill(o) for o in others))
    return filled, medians


def select_posthoc_iteration(logloss_curve: list[float] | np.ndarray) -> int:
    ll = np.asarray(logloss_curve, dtype=np.float64)
    if len(ll) > POSTHOC_MIN_ITER:
        return int(np.argmin(ll[POSTHOC_MIN_ITER:]) + POSTHOC_MIN_ITER)
    return int(np.argmin(ll))


def fit_legacy_single_inner(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    continuous_cols: set[str],
    seed: int,
    nthread: int = 8,
    target_recall: float = 0.90,
) -> dict[str, Any]:
    """Exact v1 single-inner-split XGBoost + uncalibrated validation R90 threshold."""
    (x_tr, x_va, x_te), medians = impute_train_only(
        train_df[features], val_df[features], test_df[features], continuous_cols=continuous_cols
    )
    y_tr = train_df["y"].astype(int).to_numpy()
    y_va = val_df["y"].astype(int).to_numpy()

    dtr = xgb.DMatrix(x_tr.to_numpy(dtype=np.float64), label=y_tr, feature_names=features)
    dva = xgb.DMatrix(x_va.to_numpy(dtype=np.float64), label=y_va, feature_names=features)
    dte = xgb.DMatrix(x_te.to_numpy(dtype=np.float64), feature_names=features)

    hist: dict[str, Any] = {}
    booster = xgb.train(
        xgb_params(seed, nthread=nthread),
        dtr,
        num_boost_round=NUM_BOOST_ROUND,
        evals=[(dva, "val")],
        evals_result=hist,
        verbose_eval=False,
    )
    best_iter = select_posthoc_iteration(hist["val"]["logloss"])
    rng = (0, best_iter + 1)
    val_scores = np.asarray(booster.predict(dva, iteration_range=rng), dtype=np.float64)
    test_scores = np.asarray(booster.predict(dte, iteration_range=rng), dtype=np.float64)

    thr, ok, reason = legacy_r90_threshold(y_va, val_scores, target=target_recall)
    if not ok or thr is None:
        raise RuntimeError(f"Legacy R90 threshold failed: {reason}")

    return {
        "booster": booster,
        "best_iteration": int(best_iter),
        "imputation_medians": medians,
        "raw_test_scores": test_scores,
        "cal_test_probs": test_scores,
        "test_thresholds": np.full(len(test_df), float(thr), dtype=np.float64),
        "test_decisions": (test_scores >= float(thr)).astype(int),
        "threshold": float(thr),
        "threshold_reason": reason,
    }


def fit_pooled_inner_oof_calibrated(
    outer_train_df: pd.DataFrame,
    inner_fold_map: dict[str, int],
    test_df: pd.DataFrame,
    features: list[str],
    continuous_cols: set[str],
    seed: int,
    nthread: int = 8,
    calibration_method: str = "platt",
    stratify_consequence: bool = True,
    target_recall: float = 0.90,
    group_equal_weight: float = 0.5,
    eval_filter_col: str | None = None,
) -> dict[str, Any]:
    """5-Inner-Fold Cross-Fitted Ensemble + Pooled Inner-OOF Stratified Mondrian Calibration.

    Zero outer-test leakage:
      1. ``outer_train_df`` contains ONLY outer-training gene groups.
      2. Each inner fold ``k in 0..4`` fits ``booster_k`` on ``inner_fold != k`` using
         inner-train-only medians and chooses ``best_iter_k`` on ``inner_fold == k``
         (restricted to ``eval_filter_col == 1`` when evaluating a targeted subcohort
         such as scored missense).
      3. Every row in ``outer_train_df`` (or its targeted subcohort) receives a strictly
         out-of-fold inner prediction ``inner_oof_raw[i]`` from the booster that held out
         its gene group!
      4. ``StratifiedMondrianCalibrator`` fits on ALL ~108 missense / ~133 full-cohort
         inner-OOF gene groups (solving v1's 2-gene inner validation bottleneck!).
      5. On ``test_df`` (outer-test or prospective holdout), predictions average the 5
         inner boosters ``mean_k booster_k(x_test_imputed_k)`` and pass through the
         frozen Pooled-Inner-OOF calibrator and Mondrian threshold!
    """
    g_col = outer_train_df["p4_gene_group"].astype(str)
    if not g_col.isin(inner_fold_map).all():
        raise ValueError("Missing gene group in inner_fold_map")
    in_folds = g_col.map(inner_fold_map).to_numpy()
    k_inner = int(max(inner_fold_map.values()) + 1)

    inner_oof_raw = np.full(len(outer_train_df), np.nan, dtype=np.float64)
    test_member_preds: list[np.ndarray] = []
    boosters: list[xgb.Booster] = []
    best_iters: list[int] = []
    member_medians: list[dict[str, float]] = []

    for k in range(k_inner):
        va_mask = in_folds == k
        tr_mask = ~va_mask
        sub_tr = outer_train_df.iloc[np.flatnonzero(tr_mask)]
        sub_va_all = outer_train_df.iloc[np.flatnonzero(va_mask)]
        # If targeting a subpopulation (e.g. plm_scored == 1 in mixed training), monitor logloss on it
        if eval_filter_col is not None:
            sub_va_eval = sub_va_all[sub_va_all[eval_filter_col] == 1]
            if len(sub_va_eval) == 0 or sub_va_eval["y"].nunique() < 2:
                sub_va_eval = sub_va_all
        else:
            sub_va_eval = sub_va_all

        (x_tr, x_va_eval, x_va_all, x_te), meds = impute_train_only(
            sub_tr[features], sub_va_eval[features], sub_va_all[features], test_df[features],
            continuous_cols=continuous_cols,
        )
        y_tr = sub_tr["y"].astype(int).to_numpy()
        y_va_eval = sub_va_eval["y"].astype(int).to_numpy()

        dtr = xgb.DMatrix(x_tr.to_numpy(dtype=np.float64), label=y_tr, feature_names=features)
        dva_eval = xgb.DMatrix(x_va_eval.to_numpy(dtype=np.float64), label=y_va_eval, feature_names=features)
        dva_all = xgb.DMatrix(x_va_all.to_numpy(dtype=np.float64), feature_names=features)
        dte = xgb.DMatrix(x_te.to_numpy(dtype=np.float64), feature_names=features)

        hist: dict[str, Any] = {}
        booster = xgb.train(
            xgb_params(seed * 31 + k, nthread=nthread),
            dtr,
            num_boost_round=NUM_BOOST_ROUND,
            evals=[(dva_eval, "val")],
            evals_result=hist,
            verbose_eval=False,
        )
        best_iter = select_posthoc_iteration(hist["val"]["logloss"])
        rng = (0, best_iter + 1)

        inner_oof_raw[va_mask] = np.asarray(booster.predict(dva_all, iteration_range=rng), dtype=np.float64)
        test_member_preds.append(np.asarray(booster.predict(dte, iteration_range=rng), dtype=np.float64))
        boosters.append(booster)
        best_iters.append(int(best_iter))
        member_medians.append(meds)

    if not np.isfinite(inner_oof_raw).all():
        raise RuntimeError("Incomplete inner-OOF predictions")

    # Fit calibrator & Mondrian threshold strictly on Pooled Inner-OOF target population
    if eval_filter_col is not None:
        cal_mask = (outer_train_df[eval_filter_col] == 1).to_numpy()
    else:
        cal_mask = np.ones(len(outer_train_df), dtype=bool)

    cal_df = outer_train_df.iloc[np.flatnonzero(cal_mask)]
    cal_raw = inner_oof_raw[cal_mask]
    cal_y = cal_df["y"].astype(int).to_numpy()
    cal_strata = cal_df["consequence_class"].astype(str).to_numpy() if stratify_consequence else None
    cal_groups = cal_df["p4_gene_group"].astype(str).to_numpy()

    calibrator = StratifiedMondrianCalibrator(
        method=calibration_method,
        stratify=stratify_consequence,
        target_recall=target_recall,
        group_equal_weight=group_equal_weight,
    )
    calibrator.fit(cal_raw, cal_y, strata=cal_strata, groups=cal_groups)

    raw_test_scores = np.mean(np.vstack(test_member_preds), axis=0)
    test_strata = test_df["consequence_class"].astype(str).to_numpy() if stratify_consequence else None
    cal_test_probs = calibrator.predict_proba(raw_test_scores, strata=test_strata)
    test_thresholds = calibrator.thresholds_for(test_strata, len(test_df))
    test_decisions = (cal_test_probs >= test_thresholds).astype(int)

    return {
        "boosters": boosters,
        "best_iterations": best_iters,
        "member_medians": member_medians,
        "calibrator": calibrator,
        "inner_oof_raw": inner_oof_raw,
        "n_cal_groups": int(cal_df["p4_gene_group"].nunique()),
        "n_cal_variants": int(len(cal_df)),
        "raw_test_scores": raw_test_scores,
        "cal_test_probs": cal_test_probs,
        "test_thresholds": test_thresholds,
        "test_decisions": test_decisions,
    }
