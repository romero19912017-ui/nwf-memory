# -*- coding: utf-8 -*-
"""Ассоциативный граф: близость зарядов внутри label-групп.

Рёбра — mean-centered косинус векторов z. Сырой косинус анизотропен (у любых
пар ~0.9), поэтому векторы центрируются средним по группе и нормируются —
это убирает анизотропию и делает близость информативной.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from nwf.charge import Charge


def mean_centered_cosine(Z: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Косинусная матрица по mean-centered векторам. Диагональ обнулена."""
    Z = np.asarray(Z, dtype=np.float64)
    c = Z - Z.mean(axis=0, keepdims=True)
    nrm = np.linalg.norm(c, axis=1, keepdims=True)
    nrm[nrm < eps] = eps
    u = c / nrm
    sim = u @ u.T
    np.fill_diagonal(sim, 0.0)
    return sim


def build_adjacency(
    charges: List[Charge],
    labels: Optional[List[Any]] = None,
    top_m: int = 4,
    threshold: float = 0.3,
) -> Dict[int, Dict[int, float]]:
    """Симметричная top-m близость (mean-centered cosine) внутри каждого label-кластера.

    Рёбра обрезаются до top_m ближайших соседей и порога threshold.
    Возвращает {i: {j: score}} — словарь смежности по индексам.
    """
    n = len(charges)
    if labels is None:
        labels = [0] * n
    groups: Dict[Any, List[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        groups[lab].append(i)

    adj: Dict[int, Dict[int, float]] = {}
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        Z = np.stack([charges[i].z.astype(np.float64) for i in idxs])
        sim = mean_centered_cosine(Z)
        for a_local in range(len(idxs)):
            i = idxs[a_local]
            row = sim[a_local]
            order = np.argsort(row)[::-1]
            nbrs: Dict[int, float] = {}
            for b_local in order:
                s = float(row[b_local])
                if s <= threshold or len(nbrs) >= top_m:
                    break
                nbrs[idxs[b_local]] = s
            if nbrs:
                adj[i] = nbrs

    # симметризация
    for i in list(adj):
        for j, s in list(adj[i].items()):
            adj.setdefault(j, {})[i] = s
    return adj


def reinforce(
    adj: Dict[int, Dict[int, float]],
    i: int,
    j: int,
    amount: float = 0.1,
    cap: float = 1.0,
) -> Dict[int, Dict[int, float]]:
    """Хебб / стигмергия: усилить ребро (заряды «вспомнили вместе» → стали ближе).

    Возвращает НОВУЮ копию графа — исходный не мутируется.
    """
    out = {k: dict(v) for k, v in adj.items()}
    s = min(cap, out.get(i, {}).get(j, 0.0) + amount)
    out.setdefault(i, {})[j] = s
    out.setdefault(j, {})[i] = s
    return out


def decay(
    adj: Dict[int, Dict[int, float]],
    rate: float = 0.9,
    min_weight: float = 1e-6,
) -> Dict[int, Dict[int, float]]:
    """Забывание: ослабить все рёбра (старые «следы» затухают, актуальные — нет).

    rate < 1 — мультипликативное затухание; рёбра слабее min_weight удаляются.
    """
    out: Dict[int, Dict[int, float]] = {}
    for i, nbrs in adj.items():
        new = {j: s * rate for j, s in nbrs.items() if s * rate > min_weight}
        if new:
            out[i] = new
    return out


def support(
    adj: Dict[int, Dict[int, float]],
    node: int,
    candidate_set,
) -> float:
    """Proofreading-поддержка: насколько соседи графа «голосуют за» кандидата.

    Сумма весов рёбер от узла к соседям, которые тоже входят в множество кандидатов.
    Высокая поддержка = кандидат согласован со своим контекстом.
    """
    cand = set(int(c) for c in candidate_set)
    return float(sum(w for j, w in adj.get(node, {}).items() if int(j) in cand))
