# -*- coding: utf-8 -*-
"""Двухканальный recall: плотное поле (Махаланобис) + граф-верификация (proofreading).

Идея near/far field: «ближнее» взаимодействие — локальные ассоциации (граф),
«дальнее» — глобальная близость (вектор). Итоговый score — их взвешенная сумма.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from nwf.charge import Charge
from nwf.metric import mahalanobis_symmetric


def dense_scores(query: Charge, charges: List[Charge]) -> np.ndarray:
    """Махаланобис-расстояния запроса до всех зарядов (дальнее поле).

    Возвращает массив длины N (меньше = ближе).
    """
    if not charges:
        return np.zeros((0,), dtype=np.float64)
    Z = np.stack([c.z.astype(np.float64) for c in charges])
    S = np.stack([c.sigma.astype(np.float64) for c in charges])
    qz = np.atleast_2d(query.z.astype(np.float64))
    qs = np.atleast_2d(query.sigma.astype(np.float64))
    d = mahalanobis_symmetric(qz, qs, Z, S)
    return np.asarray(d, dtype=np.float64).reshape(-1)


def fused_recall(
    query: Charge,
    charges: List[Charge],
    adjacency: Optional[Dict[int, Dict[int, float]]] = None,
    k: int = 5,
    alpha: float = 0.3,
    candidate_multiplier: int = 4,
) -> Tuple[List[int], List[float]]:
    """Двухканальный recall + proofreading.

    score_i = -dense_i + alpha * graph_support_i

    - `dense_i` — Махаланобис-расстояние (дальнее поле);
    - `graph_support_i` — согласие соседей графа (ближнее поле, proofreading);
    - `alpha` — вес графа. alpha=0 — чистый Махаланобис (как раньше).

    Возвращает (индексы top-k, их score). Индексы — в исходном списке charges.
    """
    d = dense_scores(query, charges)
    n = len(charges)
    if n == 0:
        return [], []
    k_act = min(k, n)
    # кандидаты: расширенный топ по плотному (для верификации)
    cand_n = min(n, k_act * candidate_multiplier)
    cand = np.argsort(d)[:cand_n]
    support = np.zeros(n, dtype=np.float64)
    if adjacency is not None and cand_n > 1:
        cand_set = set(int(i) for i in cand)
        for i in cand:
            support[i] = sum(
                w for j, w in adjacency.get(int(i), {}).items() if int(j) in cand_set
            )
    score = -d + alpha * support
    final = np.argsort(score)[::-1][:k_act]
    return final.tolist(), score[final].tolist()
