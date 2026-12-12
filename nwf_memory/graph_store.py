"""Граф «связанные факты» для памяти NWF (MVP, без LLM).

Рёбра — близость charge-векторов ``z`` внутри одного namespace. Сырой косинус ``z``
анизотропен (у любых пар ~0.9), поэтому векторы центрируются средним по namespace и
только затем нормируются. Для каждой записи храним ``top_m`` ближайших соседей;
рёбра симметричны и обрезаются до ``top_m`` при добавлении.

Хранение: ``graph.npz`` (src/dst/score) + ``graph_meta.json`` в ``DATA_DIR``.
Все обновления — фоновые (см. app.py), в request-пути только чтение ``related``.
"""

import json
import os
import threading
import time
import uuid

import numpy as np

from . import config


class GraphStore:
    def __init__(self, data_dir=config.DATA_DIR, threshold=None, top_m=None,
                 max_nodes=None):
        self.data_dir = data_dir
        self.threshold = config.GRAPH_THRESHOLD if threshold is None else float(threshold)
        self.top_m = config.GRAPH_TOP_M if top_m is None else int(top_m)
        self.max_nodes = config.GRAPH_MAX_NODES if max_nodes is None else int(max_nodes)
        self._lock = threading.Lock()
        self.adj = {}
        self.built = 0.0
        self._load()

    # ---- persistence ----
    def _npz(self):
        return os.path.join(self.data_dir, "graph.npz")

    def _meta_path(self):
        return os.path.join(self.data_dir, "graph_meta.json")

    def _load(self):
        try:
            data = np.load(self._npz(), allow_pickle=True)
            src = list(data["src"])
            dst = list(data["dst"])
            score = list(data["score"])
        except Exception:
            self.adj = {}
            return
        adj = {}
        for a, b, s in zip(src, dst, score):
            adj.setdefault(str(a), {})[str(b)] = float(s)
        self.adj = adj
        try:
            meta = json.load(open(self._meta_path(), encoding="utf-8"))
            self.built = float(meta.get("built") or 0)
        except Exception:
            self.built = 0.0

    @staticmethod
    def _tmp(path):
        # Уникальный временный файл; суффикс ставим ПЕРЕД расширением, чтобы
        # np.savez(_compressed) не дописывал ещё один ".npz".
        base, ext = os.path.splitext(path)
        return f"{base}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}{ext}"

    def _save(self):
        with self._lock:
            edges = [(a, b, s) for a, nbrs in self.adj.items() for b, s in nbrs.items()]
        os.makedirs(self.data_dir, exist_ok=True)
        tmp_npz = self._tmp(self._npz())
        try:
            np.savez_compressed(
                tmp_npz,
                src=np.array([a for a, _b, _s in edges], dtype=object),
                dst=np.array([b for _a, b, _s in edges], dtype=object),
                score=np.array([s for _a, _b, s in edges], dtype=np.float32),
            )
            os.replace(tmp_npz, self._npz())
        finally:
            if os.path.exists(tmp_npz):
                os.remove(tmp_npz)
        meta = {"built": self.built, "edges": len(edges), "nodes": len(self.adj),
                "threshold": self.threshold, "top_m": self.top_m}
        tmp_meta = self._tmp(self._meta_path())
        try:
            with open(tmp_meta, "w", encoding="utf-8") as fh:
                json.dump(meta, fh, ensure_ascii=False)
            os.replace(tmp_meta, self._meta_path())
        finally:
            if os.path.exists(tmp_meta):
                os.remove(tmp_meta)

    # ---- helpers ----
    @staticmethod
    def _meta_snapshot(store):
        """Согласованная копия store.meta под lock стора: защита от «dict changed size»."""
        with store._lock:
            return dict(store.meta)

    def _group(self, store, namespaces):
        """namespace -> [(id, z, created)], не больше max_nodes самых новых."""
        meta = self._meta_snapshot(store)
        groups = {}
        for rid, m in meta.items():
            ns = m.get("namespace")
            if ns not in namespaces:
                continue
            z = m.get("z")
            if z is None:
                continue
            groups.setdefault(ns, []).append(
                (rid, np.asarray(z, np.float32), float(m.get("created") or 0)))
        if self.max_nodes:
            for ns, items in groups.items():
                items.sort(key=lambda x: x[2], reverse=True)
                groups[ns] = items[: self.max_nodes]
        return groups

    @staticmethod
    def _centered(items):
        Z = np.stack([item[1] for item in items]).astype(np.float32)
        C = Z - Z.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(C, axis=1, keepdims=True)
        norms[norms < 1e-8] = 1.0
        return C / norms

    def _put(self, a, b, score, adj=None):
        adj = self.adj if adj is None else adj
        if a == b:
            return
        neighbours = adj.setdefault(a, {})
        if neighbours.get(b, -1.0) >= score:
            return
        neighbours[b] = float(score)
        if self.top_m and len(neighbours) > self.top_m:
            keep = sorted(neighbours.items(), key=lambda kv: -kv[1])[: self.top_m]
            adj[a] = dict(keep)

    def _link_top(self, row_ids, matrix, all_ids, adj=None):
        """matrix[i, j] = сходство row_ids[i] с узлом all_ids[j]."""
        for row, rid in enumerate(row_ids):
            order = np.argsort(-matrix[row])[: self.top_m or len(matrix[row])]
            for j in order:
                j = int(j)
                score = float(matrix[row][j])
                if score < self.threshold:
                    continue
                other = all_ids[j]
                if other == rid:
                    continue
                self._put(rid, other, score, adj)
                self._put(other, rid, score, adj)

    def _store_namespaces(self, store):
        meta = self._meta_snapshot(store)
        return {m.get("namespace") for m in meta.values()}

    # ---- public ----
    def rebuild(self, store, namespace=None):
        """Полная пересборка (все namespace или один). Дороже update, только в фоне."""
        namespaces = {namespace} if namespace else self._store_namespaces(store)
        adj = {}
        for ns, items in self._group(store, namespaces).items():
            # Меньше трёх записей — центрирование вырождено (у пары косинус всегда -1).
            if len(items) < 3:
                continue
            C = self._centered(items)
            sims = C @ C.T
            np.fill_diagonal(sims, -1.0)
            ids = [item[0] for item in items]
            self._link_top(ids, sims, ids, adj)
        with self._lock:
            self.adj = adj
        self.built = time.time()
        self._save()
        return {"mode": "full", "edges": self.edge_count(), "nodes": len(self.adj)}

    def update(self, store, ids=None, namespace=None):
        """Инкрементально связать новые/изменённые записи с соседями по namespace."""
        meta = self._meta_snapshot(store)
        new_ids = [i for i in (ids or []) if i in meta and meta[i].get("z") is not None]
        if not new_ids:
            return {"mode": "incremental", "added": 0, "edges": self.edge_count()}
        namespaces = {meta[i].get("namespace") for i in new_ids}
        if namespace:
            namespaces = {namespace}
        for ns, items in self._group(store, namespaces).items():
            if len(items) < 3:
                continue
            present = {item[0] for item in items}
            targets = [rid for rid in new_ids if rid in present]
            if not targets:
                continue
            C = self._centered(items)
            ids = [item[0] for item in items]
            index = {rid: pos for pos, rid in enumerate(ids)}
            rows = [index[rid] for rid in targets]
            sims = C[rows] @ C.T
            with self._lock:
                self._link_top(targets, sims, ids)
        self.built = time.time()
        self._save()
        return {"mode": "incremental", "added": len(new_ids), "edges": self.edge_count()}

    def related(self, store, ids, k=3):
        seen = set(ids or [])
        best = {}
        meta = self._meta_snapshot(store)
        with self._lock:
            for rid in seen:
                for other, score in (self.adj.get(rid) or {}).items():
                    if other in seen or score < self.threshold:
                        continue
                    if other not in meta:
                        continue
                    best[other] = max(best.get(other, 0.0), float(score))
        out = []
        for rid, score in sorted(best.items(), key=lambda kv: -kv[1]):
            m = meta.get(rid) or {}
            text = (m.get("text") or "").strip()
            if not text:
                continue
            out.append({"id": rid, "text": text, "score": round(score, 3),
                        "namespace": m.get("namespace")})
            if len(out) >= max(1, k):
                break
        return out

    def prune(self, valid_ids):
        """Удалить рёбра на записи, которых больше нет (forget/consolidate/verify)."""
        valid = set(valid_ids or [])
        changed = False
        with self._lock:
            for a in list(self.adj):
                if a not in valid:
                    del self.adj[a]
                    changed = True
                    continue
                kept = {b: s for b, s in self.adj[a].items() if b in valid}
                if len(kept) != len(self.adj[a]):
                    self.adj[a] = kept
                    changed = True
        if changed:
            self._save()
        return {"pruned": changed, "edges": self.edge_count()}

    def edge_count(self):
        with self._lock:
            return sum(len(nbrs) for nbrs in self.adj.values())

    def stats(self):
        return {"nodes": len(self.adj), "edges": self.edge_count(),
                "threshold": self.threshold, "top_m": self.top_m,
                "built": self.built, "enabled": config.GRAPH_ENABLED}
