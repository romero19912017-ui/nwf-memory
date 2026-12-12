# -*- coding: utf-8 -*-
"""Консолидация зарядов: байесовское слияние близких зарядов (inverse-variance).

Теория NWF: память конденсируется, а не дублируется. Близкие заряды (в смысле
Махаланобис-расстояния) сливаются в один по правилу обратной дисперсии —
это точное байесовское слияние двух гауссиан.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from nwf.charge import Charge


def similarity_sq(a: Charge, b: Charge, eps: float = 1e-8) -> float:
    """Махаланобис-квадрат между двумя зарядами (критерий «сливать ли»).

    d² = Σ (z_a - z_b)² / (σ_a + σ_b). Сумма дисперсий: два заряда с большой
    неопределённостью считаются ближе друг к другу.
    """
    za = a.z.astype(np.float64)
    zb = b.z.astype(np.float64)
    sa = a.sigma.astype(np.float64)
    sb = b.sigma.astype(np.float64)
    return float((((za - zb) ** 2) / (sa + sb + eps)).sum())


def merge(a: Charge, b: Charge, eps: float = 1e-8) -> Charge:
    """Байесовское слияние двух зарядов (precision-weighted / inverse-variance).

    w_a = 1/σ_a, w_b = 1/σ_b; σ' = 1/(w_a + w_b); z' = σ'(w_a·z_a + w_b·z_b).
    """
    za = a.z.astype(np.float64)
    zb = b.z.astype(np.float64)
    sa = a.sigma.astype(np.float64)
    sb = b.sigma.astype(np.float64)
    wa = 1.0 / (sa + eps)
    wb = 1.0 / (sb + eps)
    sn = 1.0 / (wa + wb)
    zn = sn * (wa * za + wb * zb)
    return Charge(z=zn.astype(np.float32), sigma=sn.astype(np.float32))


def consolidate(
    charges: List[Charge],
    threshold: float = 0.05,
    eps: float = 1e-8,
) -> Tuple[List[Charge], int]:
    """Слить все пары зарядов с d² < threshold.

    Порядок = порядок вставки (неассоциативность слияния сохраняется — как в
    последовательной байесовской суперпозиции). Возвращает (выжившие заряды, число слияний).
    """
    n = len(charges)
    if n < 2:
        return list(charges), 0
    Z = [c.z.astype(np.float64) for c in charges]
    S = [c.sigma.astype(np.float64) for c in charges]
    dead: set = set()
    merged = 0
    for a in range(n):
        if a in dead:
            continue
        for b in range(a + 1, n):
            if b in dead:
                continue
            d2 = float((((Z[a] - Z[b]) ** 2) / (S[a] + S[b] + eps)).sum())
            if d2 < threshold:
                wa = 1.0 / (S[a] + eps)
                wb = 1.0 / (S[b] + eps)
                Sn = 1.0 / (wa + wb)
                Z[a] = Sn * (wa * Z[a] + wb * Z[b])
                S[a] = Sn
                dead.add(b)
                merged += 1
    out = [
        Charge(z=Z[i].astype(np.float32), sigma=S[i].astype(np.float32))
        for i in range(n)
        if i not in dead
    ]
    return out, merged


def field_temperature(charges: List[Charge]) -> float:
    """«Температура» поля — средняя неопределённость (шум памяти).

    Аналог температуры в статфизике: высокая температура = размытые, неуверенные знания.
    """
    if not charges:
        return 0.0
    return float(np.mean([np.mean(c.sigma) for c in charges]))


def should_consolidate(charges: List[Charge], threshold: float = 0.2) -> bool:
    """Порог Эйгена: пора ли конденсировать память.

    В вирусологии выше порога ошибок информация рассыпается; здесь — если «шум» памяти
    (температура) превышает порог, качество извлечения падает → запускаем консолидацию.
    """
    return field_temperature(charges) > threshold


def kmedoids_consensus(cluster: List[Charge], eps: float = 1e-8) -> Charge:
    """Консенсус облака зарядов (квазивид): модальный центр + разброс.

    В отличие от mean-merge (среднее), берётся **медоид** — заряд, ближайший ко всем
    остальным. Устойчив к выбросам: один «сумасшедший» заряд не утянет консенсус.
    σ = разброс облака (стандартное отклонение z по кластеру).
    """
    if not cluster:
        raise ValueError("cluster is empty")
    if len(cluster) == 1:
        return cluster[0]
    Z = np.stack([c.z.astype(np.float64) for c in cluster])
    D = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
    medoid_idx = int(np.argmin(D.sum(axis=1)))
    z = Z[medoid_idx]
    sigma = np.maximum(Z.std(axis=0), eps)
    return Charge(z=z.astype(np.float32), sigma=sigma.astype(np.float32))


def adaptive_threshold(charges: List[Charge], base: float = 0.05, k: float = 1.0) -> float:
    """Self-organized criticality: порог консолидации растёт с температурой.

    Горячее поле (высокая σ) → агрессивнее конденсируем; холодное — почти не трогаем.
    Удерживает память на «краю критичности»: не переуплотнена и не фрагментирована.
    """
    return float(base * (1.0 + k * field_temperature(charges)))
