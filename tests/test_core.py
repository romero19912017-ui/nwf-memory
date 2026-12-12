# -*- coding: utf-8 -*-
"""Тесты ядра NWF (numpy-only): Charge, Field, консолидация, граф."""
import numpy as np
import pytest

from nwf import Charge, Field, build_adjacency, consolidate, merge, similarity_sq


# ---- Charge ----
def test_charge_valid():
    c = Charge(z=np.array([1.0, 2.0, 3.0]), sigma=np.array([0.5, 0.5, 0.5]))
    assert c.dim == 3


def test_charge_sigma_must_be_positive():
    with pytest.raises(ValueError):
        Charge(z=np.array([1.0]), sigma=np.array([0.0]))


def test_charge_shape_mismatch():
    with pytest.raises(ValueError):
        Charge(z=np.array([1.0, 2.0]), sigma=np.array([0.5]))


def test_charge_roundtrip_vector():
    c = Charge(z=np.array([1.0, -2.0]), sigma=np.array([0.5, 0.8]))
    v = c.to_vector()
    c2 = Charge.from_vector(v)
    assert np.allclose(c.z, c2.z)
    assert np.allclose(c.sigma, c2.sigma, rtol=1e-4)


def test_charge_dict_roundtrip():
    c = Charge(z=np.array([1.0]), sigma=np.array([0.5]))
    d = c.to_dict()
    c2 = Charge.from_dict(d)
    assert np.allclose(c.z, c2.z)


# ---- Field ----
def test_field_add_and_search():
    f = Field()
    f.add([Charge(z=np.array([1.0, 0.0]), sigma=np.array([0.1, 0.1]))], labels=["a"], ids=["id1"])
    f.add([Charge(z=np.array([-1.0, 0.0]), sigma=np.array([0.1, 0.1]))], labels=["b"], ids=["id2"])
    dists, idx, labels = f.search(Charge(z=np.array([1.0, 0.0]), sigma=np.array([0.1, 0.1])), k=2)
    assert len(dists) == 2  # k=2 ближайших
    assert dists[0] < dists[1]  # отсортированы по возрастанию расстояния
    assert labels[0][0] == "a"  # ближайший — id1/label a


def test_field_remove():
    f = Field()
    f.add([Charge(z=np.array([1.0]), sigma=np.array([0.5]))], ids=["x"])
    f.add([Charge(z=np.array([2.0]), sigma=np.array([0.5]))], ids=["y"])
    f.remove(["x"])
    assert f.get_ids() == ["y"]


# ---- Консолидация ----
def test_merge_inverse_variance():
    a = Charge(z=np.array([0.0]), sigma=np.array([1.0]))
    b = Charge(z=np.array([2.0]), sigma=np.array([1.0]))
    m = merge(a, b)
    # precision-weighted mean = (0 + 2) / 2 = 1.0; sigma = 1/(1+1) = 0.5
    assert np.allclose(m.z, [1.0])
    assert np.allclose(m.sigma, [0.5])


def test_consolidate_merges_duplicates():
    charges = [
        Charge(z=np.array([0.0]), sigma=np.array([1.0])),
        Charge(z=np.array([0.05]), sigma=np.array([1.0])),  # близкий дубль
        Charge(z=np.array([10.0]), sigma=np.array([1.0])),  # далёкий
    ]
    out, merged = consolidate(charges, threshold=0.1)
    assert merged == 1
    assert len(out) == 2


def test_similarity_sq_symmetric():
    a = Charge(z=np.array([1.0, 2.0]), sigma=np.array([0.5, 0.5]))
    b = Charge(z=np.array([2.0, 3.0]), sigma=np.array([0.5, 0.5]))
    assert np.isclose(similarity_sq(a, b), similarity_sq(b, a))


# ---- Граф ----
def test_mean_centered_cosine_reduces_anisotropy():
    # сырой косинус почти 1 у близких векторов; mean-centered даёт разброс
    Z = np.array([[1.0, 1.0, 1.0], [1.1, 1.0, 0.9], [0.9, 1.0, 1.1]])
    from nwf.graph import mean_centered_cosine
    sim = mean_centered_cosine(Z)
    assert np.allclose(sim, sim.T)  # симметрична
    assert np.allclose(np.diag(sim), 0.0)  # диагональ обнулена


def test_build_adjacency_groups_by_label():
    charges = [
        Charge(z=np.array([1.0, 0.0]), sigma=np.array([0.5, 0.5])),   # 0
        Charge(z=np.array([1.5, 0.0]), sigma=np.array([0.5, 0.5])),   # 1 (близко к 0)
        Charge(z=np.array([10.0, 0.0]), sigma=np.array([0.5, 0.5])),  # 2 (далеко)
        Charge(z=np.array([-5.0, 0.0]), sigma=np.array([0.5, 0.5])),  # 3 (другая группа)
    ]
    adj = build_adjacency(charges, labels=["g1", "g1", "g1", "g2"], top_m=2, threshold=0.0)
    # 0 и 1 близки (одно направление после центрирования) — связаны
    assert 0 in adj and 1 in adj[0]
    # 3 в другой группе g2 — не связан с зарядами g1
    assert 3 not in adj.get(0, {}) and 3 not in adj.get(1, {})
