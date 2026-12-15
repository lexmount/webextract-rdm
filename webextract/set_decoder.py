"""Set decoding for multi-value extraction."""

from __future__ import annotations

from typing import Any


def poisson_binomial_pmf(probs: list[float]) -> list[float]:
    """Exact O(m^2) PMF of sum_{i=1}^m Bernoulli(probs[i]). Returns array `dp` of length m+1."""
    m = len(probs)
    dp = [0.0] * (m + 1)
    dp[0] = 1.0
    for idx, p in enumerate(probs):
        p_c = min(1.0, max(0.0, float(p)))
        q_c = 1.0 - p_c
        for k in range(idx + 1, 0, -1):
            dp[k] = dp[k] * q_c + dp[k - 1] * p_c
        dp[0] *= q_c
    return dp


def gfm_decode_set(
    probs: list[float],
    p_empty_override: float | None = None,
    min_nonempty_score: float = 0.0,
) -> tuple[list[int], float, dict[str, Any]]:
    """Choose a subset by expected F1, returning its indices in DOM order."""
    m = len(probs)
    if m == 0:
        return [], 1.0, {"k_opt": 0, "p_empty": 1.0, "u_empty": 1.0, "u_best_nonempty": 0.0}

    p_c = [min(1.0, max(0.0, float(p))) for p in probs]
    prod_empty = 1.0
    for p in p_c:
        prod_empty *= (1.0 - p)

    if p_empty_override is not None:
        p_emp = min(1.0, max(0.0, float(p_empty_override)))
        nonemp_scale = (1.0 - p_emp) / max(1e-9, 1.0 - prod_empty) if prod_empty < 1.0 - 1e-9 else (1.0 - p_emp)
    else:
        p_emp = prod_empty
        nonemp_scale = 1.0

    # Score prefixes by decreasing probability, breaking ties by DOM order.
    order = sorted(range(m), key=lambda i: (-p_c[i], i))
    p_sorted = [p_c[i] for i in order]

    # Prune low-probability candidates after computing the full empty prior.
    active_pos = [idx for idx, p in enumerate(p_sorted) if p >= 0.015]
    m_act = len(active_pos)
    if m_act == 0:
        return [], max(p_emp, prod_empty), {"k_opt": 0, "p_empty": p_emp, "u_empty": p_emp, "u_best_nonempty": 0.0}

    p_act = [p_sorted[idx] for idx in active_pos]
    pmf_all = poisson_binomial_pmf(p_act)  # length m_act + 1

    # Recover the count distribution with one candidate removed.
    def deconvolve_safe(pmf: list[float], p_i: float) -> list[float]:
        L = len(pmf) - 1
        out = [0.0] * L
        q_i = 1.0 - p_i
        if q_i >= p_i and q_i > 1e-12:
            out[0] = pmf[0] / q_i
            for r in range(1, L):
                out[r] = max(0.0, (pmf[r] - p_i * out[r - 1]) / q_i)
        elif p_i > 1e-12:
            out[L - 1] = pmf[L] / p_i
            for r in range(L - 2, -1, -1):
                out[r] = max(0.0, (pmf[r + 1] - q_i * out[r + 1]) / p_i)
        return out

    loo_pmfs = [deconvolve_safe(pmf_all, p_act[r]) for r in range(m_act)]

    # Reuse the prefix sum of inclusion weights for successive subset sizes.
    acc_s = [0.0] * m_act
    best_k = 0
    u_empty = p_emp
    best_u = max(u_empty, min_nonempty_score)
    best_nonempty = 0.0

    for k in range(1, m_act + 1):
        j = k - 1
        two_pj = 2.0 * p_act[j] * nonemp_scale
        loo_j = loo_pmfs[j]
        u_k = 0.0
        inv_base = k + 1
        for s in range(m_act):
            acc_s[s] += two_pj * loo_j[s]
            u_k += acc_s[s] / (inv_base + s)
        if u_k > best_nonempty:
            best_nonempty = u_k
        if u_k > best_u + 1e-12:
            best_u = u_k
            best_k = k

    if best_k == 0:
        return [], u_empty, {"k_opt": 0, "p_empty": round(p_emp, 4), "u_empty": round(u_empty, 4), "u_best_nonempty": round(best_nonempty, 4)}

    chosen_orig = sorted(order[active_pos[r]] for r in range(best_k))
    return chosen_orig, best_u, {
        "k_opt": best_k,
        "p_empty": round(p_emp, 4),
        "u_empty": round(u_empty, 4),
        "u_best_nonempty": round(best_nonempty, 4),
    }
