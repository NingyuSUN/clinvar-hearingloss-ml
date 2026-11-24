"""Gene-group split mechanics preserving exact v1 outer fold parity plus 5-way inner OOF."""
from __future__ import annotations

import numpy as np
import pandas as pd

K_OUTER = 5
K_INNER = 5
SEEDS = tuple(range(101, 111))


def balanced_group_folds(sizes: dict[str, int], prev: dict[str, float], k: int, seed: int) -> dict[str, int]:
    """Exact v1 greedy LPT + 50-step refinement assignment of gene groups to ``k`` folds.

    Deterministic given ``seed`` and identical to ``hlpath.pipeline.balanced_group_folds``.
    """
    rng = np.random.default_rng(seed)
    groups = list(sizes)
    rng.shuffle(groups)
    groups.sort(key=lambda g: sizes[g], reverse=True)
    total = max(1, sum(sizes.values()))
    target = total / k
    overall_prev = sum(prev[g] * sizes[g] for g in groups) / total
    fold_rows, fold_pos, fold_tot = [0] * k, [0.0] * k, [0] * k
    assign: dict[str, int] = {}
    for g in groups:
        s, p = sizes[g], prev[g]
        best, best_cost = 0, None
        for f in range(k):
            after_tot = fold_tot[f] + s
            prev_after = (fold_pos[f] + p * s) / after_tot
            cost = (fold_rows[f] + s) / target + 3.0 * abs(prev_after - overall_prev)
            if best_cost is None or cost < best_cost:
                best, best_cost = f, cost
        assign[g] = best
        fold_rows[best] += s
        fold_pos[best] += p * s
        fold_tot[best] += s
    for _ in range(50):
        hi, lo = int(np.argmax(fold_rows)), int(np.argmin(fold_rows))
        if fold_rows[hi] - fold_rows[lo] <= target * 0.06:
            break
        moved = False
        for g in sorted((g for g, f in assign.items() if f == hi), key=lambda g: sizes[g]):
            if sizes[g] <= fold_rows[hi] - fold_rows[lo]:
                assign[g] = lo
                for arr, val in ((fold_rows, sizes[g]), (fold_pos, prev[g] * sizes[g]), (fold_tot, sizes[g])):
                    arr[hi] -= val
                    arr[lo] += val
                moved = True
                break
        if not moved:
            break
    return assign


def build_outer_and_inner_folds(
    df: pd.DataFrame,
    group_col: str = "p4_gene_group",
    label_col: str = "y",
    seeds: tuple[int, ...] = SEEDS,
    k_outer: int = K_OUTER,
    k_inner: int = K_INNER,
) -> tuple[dict[int, dict[str, int]], dict[tuple[int, int], dict[str, int]]]:
    """Build outer ``k_outer`` and inner ``k_inner`` gene-group assignments.

    Note: ``inner_folds[(seed, out_fold)][group]`` maps every outer-training gene group
    to an inner fold index ``0 .. k_inner - 1``.
      * Legacy v1 single-split mode uses ONLY ``inner_fold == 0`` as validation and
        ``inner_fold != 0`` as inner-train (leaving 40/50 missense splits with just 2 groups!).
      * v2 Pooled Inner-OOF mode cross-fits across ALL ``k_inner`` inner folds ``0 .. k_inner - 1``
        so 100% of outer-training gene groups (~108 missense groups / ~133 full groups)
        contribute out-of-fold validation predictions without touching outer-test groups!
    """
    g_series = df[group_col].astype(str)
    y_series = df[label_col].astype(int)
    sizes = g_series.groupby(g_series).size().to_dict()
    prev = y_series.groupby(g_series).mean().to_dict()

    outer_map: dict[int, dict[str, int]] = {}
    inner_map: dict[tuple[int, int], dict[str, int]] = {}

    for seed in seeds:
        outer = balanced_group_folds(sizes, prev, k_outer, seed)
        outer_map[seed] = outer
        for out_fold in range(k_outer):
            tr_groups = [g for g, f in outer.items() if f != out_fold]
            tsz = {g: sizes[g] for g in tr_groups}
            tpv = {g: prev[g] for g in tr_groups}
            inner = balanced_group_folds(tsz, tpv, k_inner, seed * 97 + out_fold)
            # Strict zero-leakage assertion
            te_groups = {g for g, f in outer.items() if f == out_fold}
            if set(inner.keys()) & te_groups:
                raise RuntimeError("Outer test gene group leaked into inner fold map")
            inner_map[(seed, out_fold)] = inner

    return outer_map, inner_map
