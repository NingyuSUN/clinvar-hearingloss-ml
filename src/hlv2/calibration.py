"""Pooled Inner-OOF Stratified Probability Calibration & Mondrian Conformal R90 Thresholding."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def clip_prob(p: np.ndarray | float) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    return np.clip(arr, EPS, 1.0 - EPS)


def logit(p: np.ndarray | float) -> np.ndarray:
    c = clip_prob(p)
    return np.log(c / (1.0 - c))


def expit(z: np.ndarray | float) -> np.ndarray:
    z_arr = np.clip(np.asarray(z, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_arr))


def legacy_r90_threshold(y_true: np.ndarray, y_prob: np.ndarray, target: float = 0.90) -> tuple[float | None, bool, str]:
    """Exact v1 empirical validation R90 threshold: smallest FP with recall >= target, tie-break highest thr."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=np.float64)
    if not np.isfinite(p).all():
        return None, False, "non_finite_scores"
    if len(np.unique(y)) < 2:
        return None, False, "one_class_validation"
    n_pos = int((y == 1).sum())
    best = None
    for thr in np.unique(p):
        pred = (p >= thr).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        if tp / n_pos >= target:
            key = (fp, -float(thr))
            if best is None or key < best[0]:
                best = (key, float(thr))
    if best is None:
        return float(p.min()), True, "target_unreachable_use_min_threshold"
    return best[1], True, "ok"


def mondrian_conformal_r90_threshold(
    y_true: np.ndarray,
    cal_prob: np.ndarray,
    groups: np.ndarray | None = None,
    target_recall: float = 0.90,
    group_equal_weight: float = 0.5,
) -> tuple[float, str]:
    """Finite-sample Mondrian Conformal R90 threshold over Pooled Inner-OOF positives.

    Why v1's threshold collapsed on held-out genes:
      1. v1 picked R90 on a single inner split with 2 mega-genes (e.g. GJB2), where
         PLM scores are ultra-confident;
      2. Even across all ~108 training missense genes, variant-weighted quantiles let
         2-3 huge genes dominate ~35% of positive rows.

    By blending the variant-level finite-sample conformal quantile
    ``k = floor((1 - target_recall) * (n_pos + 1))`` with the inverse-group-size
    cluster-weighted quantile (``group_equal_weight = 0.5`` -> 50% variant weight +
    50% equal-gene-cluster weight across all positive gene groups), extreme mega-genes
    cannot inflate the operating threshold above hypomorphic/multi-domain disease genes!
    Strictly computed on inner-OOF training data only (zero outer-test leakage).
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(cal_prob, dtype=np.float64)
    pos_mask = y == 1
    n_pos = int(pos_mask.sum())
    if n_pos == 0:
        raise ValueError("Cannot select R90 threshold with zero positive inner-OOF examples")

    p_pos = p[pos_mask]
    alpha = 1.0 - float(target_recall)

    # 1. Finite-sample split/cross-conformal order statistic on positive probabilities:
    # Retain at least ceil((n_pos + 1) * target_recall) positives -> index floor(alpha * (n_pos + 1)) - 1
    sorted_p = np.sort(p_pos)
    idx_conf = max(0, int(np.floor(alpha * (n_pos + 1))) - 1)
    thr_conformal = float(sorted_p[min(idx_conf, n_pos - 1)])

    if groups is None or group_equal_weight <= 0.0:
        return thr_conformal, "conformal_variant_quantile"

    g_pos = np.asarray(groups, dtype=str)[pos_mask]
    uniq_g, counts_g = np.unique(g_pos, return_counts=True)
    if len(uniq_g) < 3:
        return thr_conformal, "conformal_variant_quantile_few_groups"

    size_map = dict(zip(uniq_g, counts_g))
    # Mixture weight per positive variant: (1 - lam) * (1 / n_pos) + lam * (1 / (G_+ * n_g))
    lam = float(np.clip(group_equal_weight, 0.0, 1.0))
    inv_cluster_w = np.array([1.0 / (len(uniq_g) * size_map[g]) for g in g_pos], dtype=np.float64)
    var_w = np.full(n_pos, 1.0 / n_pos, dtype=np.float64)
    w = (1.0 - lam) * var_w + lam * inv_cluster_w
    w /= w.sum()

    order = np.argsort(p_pos, kind="mergesort")
    p_ord = p_pos[order]
    w_ord = w[order]
    cdf = np.cumsum(w_ord)
    # Largest threshold where >= target_recall of mixture weight lies at or above threshold
    # Equivalent to alpha-quantile with finite-sample (G_+ / (G_+ + 1)) conservatism
    eff_alpha = alpha * (len(uniq_g) / (len(uniq_g) + 1.0))
    idx_w = int(np.searchsorted(cdf, eff_alpha, side="left"))
    thr_cluster = float(p_ord[min(max(idx_w, 0), n_pos - 1)])

    # Take the more conservative (smaller) of variant-conformal and cluster-balanced conformal
    # to guarantee target sensitivity across both variant-dense and novel rare genes
    thr_final = min(thr_conformal, thr_cluster)
    return float(thr_final), "mondrian_cluster_conformal_r90"


@dataclass
class StratifiedMondrianCalibrator:
    """Consequence-stratified probability calibrator + Mondrian conformal R90 selector.

    Supports ``method in {'platt', 'isotonic', 'none'}``.
    When ``stratify=True`` and multiple consequence classes exist, fits per-stratum
    calibrators and Mondrian thresholds when a stratum has sufficient inner-OOF support
    (>= min_stratum_pos positives and >= min_stratum_neg negatives for calibration;
    >= min_stratum_pos_thr positives for stratum-specific threshold), smoothly falling
    back to the pooled inner-OOF calibrator/threshold for near-deterministic strata
    (e.g. ``truncating`` where 99.9% are pathogenic).
    """

    method: str = "platt"
    stratify: bool = True
    target_recall: float = 0.90
    group_equal_weight: float = 0.5
    min_stratum_pos: int = 15
    min_stratum_neg: int = 15
    min_stratum_pos_thr: int = 25

    global_calibrator_: Any = field(default=None, init=False)
    stratum_calibrators_: dict[str, Any] = field(default_factory=dict, init=False)
    global_threshold_: float = field(default=0.5, init=False)
    stratum_thresholds_: dict[str, float] = field(default_factory=dict, init=False)
    threshold_meta_: dict[str, str] = field(default_factory=dict, init=False)

    def _fit_single_calibrator(self, raw_scores: np.ndarray, y: np.ndarray) -> Any:
        if self.method == "none":
            return None
        if len(np.unique(y)) < 2:
            return None
        if self.method == "platt":
            z = logit(raw_scores).reshape(-1, 1)
            lr = LogisticRegression(C=10.0, solver="lbfgs", max_iter=500)
            lr.fit(z, y.astype(int))
            # Enforce non-negative slope on logit so calibration is strictly monotonic
            if float(lr.coef_[0, 0]) <= 0.0:
                return None
            return ("platt", float(lr.coef_[0, 0]), float(lr.intercept_[0]))
        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=EPS, y_max=1.0 - EPS, out_of_bounds="clip")
            iso.fit(clip_prob(raw_scores), y.astype(np.float64))
            return ("isotonic", iso)
        raise ValueError(f"Unknown calibration method: {self.method!r}")

    @staticmethod
    def _apply_calibrator(cal: Any, raw_scores: np.ndarray) -> np.ndarray:
        s = clip_prob(raw_scores)
        if cal is None:
            return s
        kind = cal[0]
        if kind == "platt":
            _, slope, intercept = cal
            return clip_prob(expit(slope * logit(s) + intercept))
        if kind == "isotonic":
            _, iso = cal
            return clip_prob(iso.predict(s))
        raise ValueError(f"Invalid calibrator tuple: {kind!r}")

    def fit(
        self,
        raw_scores: np.ndarray,
        y: np.ndarray,
        strata: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> "StratifiedMondrianCalibrator":
        s = np.asarray(raw_scores, dtype=np.float64)
        yv = np.asarray(y, dtype=int)
        if not np.isfinite(s).all():
            raise ValueError("Non-finite inner-OOF scores passed to calibrator")

        self.global_calibrator_ = self._fit_single_calibrator(s, yv)
        self.stratum_calibrators_ = {}

        if self.stratify and strata is not None:
            st = np.asarray(strata, dtype=str)
            for c in sorted(set(st)):
                mask = st == c
                n_pos = int((yv[mask] == 1).sum())
                n_neg = int((yv[mask] == 0).sum())
                if n_pos >= self.min_stratum_pos and n_neg >= self.min_stratum_neg:
                    cal_c = self._fit_single_calibrator(s[mask], yv[mask])
                    if cal_c is not None:
                        self.stratum_calibrators_[c] = cal_c

        cal_oof = self.predict_proba(s, strata=strata)
        self.global_threshold_, reason_g = mondrian_conformal_r90_threshold(
            yv, cal_oof, groups=groups, target_recall=self.target_recall,
            group_equal_weight=self.group_equal_weight,
        )
        self.threshold_meta_ = {"__global__": reason_g}
        self.stratum_thresholds_ = {}

        if self.stratify and strata is not None:
            st = np.asarray(strata, dtype=str)
            for c in sorted(set(st)):
                mask = st == c
                n_pos = int((yv[mask] == 1).sum())
                n_neg = int((yv[mask] == 0).sum())
                # Only assign a dedicated stratum threshold if the stratum is non-degenerate
                # (has enough positives AND at least some negatives so R90 doesn't Collapse on 99.9% P/LP truncating!)
                if n_pos >= self.min_stratum_pos_thr and n_neg >= 5:
                    g_sub = np.asarray(groups, dtype=str)[mask] if groups is not None else None
                    thr_c, reason_c = mondrian_conformal_r90_threshold(
                        yv[mask], cal_oof[mask], groups=g_sub,
                        target_recall=self.target_recall,
                        group_equal_weight=self.group_equal_weight,
                    )
                    self.stratum_thresholds_[c] = thr_c
                    self.threshold_meta_[c] = reason_c
                else:
                    # Near-deterministic classes (e.g. truncating 99.9% P/LP, noncoding 95% B/LB):
                    # use calibrated Bayes probability threshold min(global_threshold, 0.50)
                    self.stratum_thresholds_[c] = min(self.global_threshold_, 0.50)
                    self.threshold_meta_[c] = "fallback_global_or_bayes_half"

        return self

    def predict_proba(self, raw_scores: np.ndarray, strata: np.ndarray | None = None) -> np.ndarray:
        s = np.asarray(raw_scores, dtype=np.float64)
        out = self._apply_calibrator(self.global_calibrator_, s)
        if self.stratify and strata is not None and self.stratum_calibrators_:
            st = np.asarray(strata, dtype=str)
            for c, cal_c in self.stratum_calibrators_.items():
                mask = st == c
                if mask.any():
                    out[mask] = self._apply_calibrator(cal_c, s[mask])
        return out

    def thresholds_for(self, strata: np.ndarray | None, n: int) -> np.ndarray:
        if not self.stratify or strata is None or not self.stratum_thresholds_:
            return np.full(n, self.global_threshold_, dtype=np.float64)
        st = np.asarray(strata, dtype=str)
        return np.array([self.stratum_thresholds_.get(c, self.global_threshold_) for c in st], dtype=np.float64)

    def to_JSON_dict(self) -> dict[str, Any]:
        """Serialize Platt parameters & thresholds cleanly (for standalone CLI bundle)."""
        def _ser_cal(cal: Any) -> dict[str, Any]:
            if cal is None:
                return {"type": "identity"}
            if cal[0] == "platt":
                return {"type": "platt", "slope": float(cal[1]), "intercept": float(cal[2])}
            if cal[0] == "isotonic":
                iso = cal[1]
                return {
                    "type": "isotonic",
                    "X_thresholds": [float(v) for v in iso.X_thresholds_],
                    "y_thresholds": [float(v) for v in iso.y_thresholds_],
                }
            raise ValueError(f"Unsupported serializer for {cal[0]!r}")

        return {
            "method": self.method,
            "stratify": self.stratify,
            "target_recall": self.target_recall,
            "group_equal_weight": self.group_equal_weight,
            "global_calibrator": _ser_cal(self.global_calibrator_),
            "stratum_calibrators": {k: _ser_cal(v) for k, v in self.stratum_calibrators_.items()},
            "global_threshold": float(self.global_threshold_),
            "stratum_thresholds": {k: float(v) for k, v in self.stratum_thresholds_.items()},
            "threshold_meta": dict(self.threshold_meta_),
        }

    @classmethod
    def from_JSON_dict(cls, d: dict[str, Any]) -> "StratifiedMondrianCalibrator":
        obj = cls(
            method=d["method"],
            stratify=bool(d["stratify"]),
            target_recall=float(d["target_recall"]),
            group_equal_weight=float(d["group_equal_weight"]),
        )

        def _deser_cal(rec: dict[str, Any]) -> Any:
            t = rec["type"]
            if t == "identity":
                return None
            if t == "platt":
                return ("platt", float(rec["slope"]), float(rec["intercept"]))
            if t == "isotonic":
                iso = IsotonicRegression(y_min=EPS, y_max=1.0 - EPS, out_of_bounds="clip")
                x_thr = np.asarray(rec["X_thresholds"], dtype=np.float64)
                y_thr = np.asarray(rec["y_thresholds"], dtype=np.float64)
                iso.fit(x_thr, y_thr)
                return ("isotonic", iso)
            raise ValueError(f"Unknown serialized calibrator: {t!r}")

        obj.global_calibrator_ = _deser_cal(d["global_calibrator"])
        obj.stratum_calibrators_ = {k: _deser_cal(v) for k, v in d.get("stratum_calibrators", {}).items()}
        obj.global_threshold_ = float(d["global_threshold"])
        obj.stratum_thresholds_ = {k: float(v) for k, v in d.get("stratum_thresholds", {}).items()}
        obj.threshold_meta_ = dict(d.get("threshold_meta", {}))
        return obj
