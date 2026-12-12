# -*- coding: utf-8 -*-
"""Тесты v2-механизмов: порог Эйгена, k-medoids, SOC, стигмергия, proofreading, fused recall."""
import numpy as np

from nwf import (
    Charge,
    adaptive_threshold,
    build_adjacency,
    decay,
    field_temperature,
    fused_recall,
    kmedoids_consensus,
    reinforce,
    should_consolidate,
    support,
)


# ---- Порог Эйгена (температура поля) ----
def test_field_temperature():
    charges = [
        Charge(z=[0.0], sigma=[0.1]),
        Charge(z=[1.0], sigma=[0.3]),
    ]
    assert np.isclose(field_temperature(charges), 0.2)


def test_should_consolidate():
    noisy = [Charge(z=[0.0], sigma=[0.5]), Charge(z=[1.0], sigma=[0.5])]
    confident = [Charge(z=[0.0], sigma=[0.01]), Charge(z=[1.0], sigma=[0.01])]
    assert should_consolidate(noisy, threshold=0.2) is True
    assert should_consolidate(confident, threshold=0.2) is False


# ---- k-medoids консенсус (квазивид) ----
def test_kmedoids_consensus_picks_medoid():
    cluster = [
        Charge(z=[0.0], sigma=[0.1]),
        Charge(z=[0.1], sigma=[0.1]),
        Charge(z=[0.2], sigma=[0.1]),
        Charge(z=[50.0], sigma=[0.1]),  # выброс
    ]
    c = kmedoids_consensus(cluster)
    # медоид — один из плотного ядра, не выброс
    assert -0.3 < c.z[0] < 0.3
    assert c.sigma[0] > 0.1  # разброс облака (std) больше, чем у одиночного


# ---- SOC: адаптивный порог ----
def test_adaptive_threshold_grows_with_temperature():
    cold = [Charge(z=[0.0], sigma=[0.01])]
    hot = [Charge(z=[0.0], sigma=[0.5])]
    assert adaptive_threshold(cold, base=0.05, k=1.0) < adaptive_threshold(hot, base=0.05, k=1.0)


# ---- Стигмергия: усиление + забывание ----
def test_reinforce_strengthens_edge():
    adj = {0: {1: 0.3}}
    out = reinforce(adj, 0, 1, amount=0.2, cap=1.0)
    assert np.isclose(out[0][1], 0.5)
    assert np.isclose(out[1][0], 0.5)  # симметрично


def test_reinforce_caps():
    adj = {0: {1: 0.95}}
    out = reinforce(adj, 0, 1, amount=0.2, cap=1.0)
    assert np.isclose(out[0][1], 1.0)


def test_decay_weakens_and_prunes():
    adj = {0: {1: 0.8, 2: 0.01}}
    out = decay(adj, rate=0.9, min_weight=0.05)
    assert np.isclose(out[0][1], 0.72)
    assert 2 not in out[0]  # 0.009 < 0.05 — обрезано


# ---- Proofreading: граф-поддержка ----
def test_support_counts_candidate_neighbors():
    adj = {0: {1: 0.5, 2: 0.3, 3: 0.9}}
    s = support(adj, 0, candidate_set={1, 3})
    assert np.isclose(s, 0.5 + 0.9)  # 2 не в кандидатах


# ---- Fused recall (near/far) ----
def test_fused_recall_alpha_zero_matches_mahalanobis():
    charges = [
        Charge(z=[0.0, 0.0], sigma=[0.1, 0.1]),
        Charge(z=[0.5, 0.0], sigma=[0.1, 0.1]),
        Charge(z=[5.0, 0.0], sigma=[0.1, 0.1]),
    ]
    q = Charge(z=[0.0, 0.0], sigma=[0.1, 0.1])
    idx, _ = fused_recall(q, charges, adjacency=None, k=2, alpha=0.0)
    assert idx[0] == 0 and idx[1] == 1


def test_fused_recall_graph_boosts_consistent_candidate():
    # 0 — ближайший; 1 — чуть дальше, но сильно связан с 0 (контекст)
    charges = [
        Charge(z=[0.0, 0.0], sigma=[0.1, 0.1]),
        Charge(z=[0.6, 0.0], sigma=[0.1, 0.1]),
        Charge(z=[5.0, 0.0], sigma=[0.1, 0.1]),
    ]
    adj = {0: {1: 1.0}, 1: {0: 1.0}}  # 0↔1 связаны
    q = Charge(z=[0.0, 0.0], sigma=[0.1, 0.1])
    idx, _ = fused_recall(q, charges, adjacency=adj, k=2, alpha=1.0)
    assert set(idx) == {0, 1}  # оба связанных поднимаются
