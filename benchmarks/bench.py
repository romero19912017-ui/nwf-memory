# -*- coding: utf-8 -*-
"""NWF benchmark: recall@k, MRR, латентность, память — NWF (Махаланобис) vs baselines.

Запуск: PYTHONPATH=. python benchmarks/bench.py
"""
import time
import numpy as np

from nwf import Charge, mahalanobis_symmetric, cosine, euclidean


def generate(n=5000, d=128, seed=42):
    """Синтетический корпус: n фактов (единичные z) + неопределённость sigma (логнормальная)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, d))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    sigma = np.exp(rng.normal(loc=-2.3, scale=1.0, size=(n, d)))
    return z.astype(np.float32), sigma.astype(np.float32)


def make_queries(z, m=500, noise=0.2, seed=7):
    """m запросов: зашумлённые якоря. noise большой → задача трудная (recall@1 < 1)."""
    rng = np.random.default_rng(seed)
    anchors = rng.choice(len(z), size=m, replace=False)
    q = z[anchors] + rng.normal(scale=noise, size=(m, z.shape[1]))
    return q.astype(np.float32), anchors


def _rank_from_dist(d, anchors):
    order = np.argsort(d, axis=1)
    rank = np.argmax(order == anchors[:, None], axis=1) + 1
    return rank


def bench_retrieval():
    z, sigma = generate()
    q, anchors = make_queries(z)
    qs = np.full_like(q, 0.1)

    t0 = time.perf_counter()
    d_nwf = mahalanobis_symmetric(q, qs, z, sigma)
    t_nwf = time.perf_counter() - t0
    t0 = time.perf_counter()
    d_cos = cosine(q, z)
    t_cos = time.perf_counter() - t0
    t0 = time.perf_counter()
    d_euc = euclidean(q, z)
    t_euc = time.perf_counter() - t0

    def report(name, d, t):
        rank = _rank_from_dist(d, anchors)
        r1, r5, r10 = (float((rank <= k).mean()) for k in (1, 5, 10))
        mrr = float((1.0 / rank).mean())
        print(f"  {name:12s} recall@1={r1:.3f}  recall@5={r5:.3f}  "
              f"recall@10={r10:.3f}  MRR={mrr:.3f}  t={t*1000:.1f}мс")

    print(f"Retrieval (hard): N={len(z)}, D={z.shape[1]}, queries={len(q)}")
    report("NWF (Mahal)", d_nwf, t_nwf)
    report("Cosine", d_cos, t_cos)
    report("Euclidean", d_euc, t_euc)
    print()


def bench_latency():
    z, sigma = generate()
    print("Latency (brute-force recall, один запрос):")
    for n in (1000, 5000, 10000, 50000):
        zz, ss = z[:n], sigma[:n]
        q = zz[:1] + np.random.default_rng(0).normal(scale=0.1, size=zz[:1].shape)
        qs = np.full_like(q, 0.1)
        t0 = time.perf_counter()
        mahalanobis_symmetric(q, qs, zz, ss)
        t = (time.perf_counter() - t0) * 1000
        print(f"  N={n:6d}: {t:6.2f} мс   ({n*2*4/1024/1024:.2f} МБ векторов z+sigma)")
    print()


def bench_sigma_selectivity():
    """σ задаёт СЕЛЕКТИВНОСТЬ заряда (а не «штраф за неуверенность»).

    Симметричный Махаланобис d²=(z_q-z_i)²/(σ_q+σ_i): широкий σ → большой знаменатель
    → заряд «ближе» к дальним запросам. То есть размытое знание совпадает часто, но
    неточно; точное — редко, но метко.
    """
    confident = Charge(z=np.array([1.0, 0.0]), sigma=np.array([0.01, 0.01]))
    uncertain = Charge(z=np.array([1.0, 0.0]), sigma=np.array([5.0, 5.0]))  # тот же z!
    far = Charge(z=np.array([1.5, 0.0]), sigma=np.array([0.01, 0.01]))  # далёкий запрос

    Z = np.stack([confident.z, uncertain.z])
    S = np.stack([confident.sigma, uncertain.sigma])
    d = mahalanobis_symmetric(far.z, far.sigma, Z, S).reshape(-1)

    print("σ = селективность (оба заряда в точке z=1.0, запрос на z=1.5):")
    print(f"  уверенный (σ=0.01): Махаланобис d={d[0]:.3f}  — НЕ совпал (далеко)")
    print(f"  размытый  (σ=5.0):  Махаланобис d={d[1]:.3f}  — совпал (σ «дотянулась»)")
    print("  Вывод: узкая σ = точный/селективный; широкая σ = размытый/совпадает с бóльшим.")
    print()


if __name__ == "__main__":
    bench_retrieval()
    bench_latency()
    bench_sigma_selectivity()
