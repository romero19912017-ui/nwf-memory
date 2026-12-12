import os
import json
import time
import uuid
import threading

import numpy as np
import torch
import nwf

from . import config


class MemoryStore:
    def __init__(self, model, registry, data_dir=config.DATA_DIR, device="cpu"):
        self.model = model
        self.registry = registry
        self.device = device
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        self.field = nwf.Field()
        self.ids = []
        self.meta = {}
        self._lock = threading.Lock()
        self._sparse_dirty = True
        self._faiss = None
        self._faiss_ids = None
        self._vectorizer = None
        self._sparse = None
        self.graph = None  # ссылка на GraphStore (ставится в app.py) — для fused recall
        self._load()

    # ---- persistence ----
    def _npz(self):
        return os.path.join(self.data_dir, "charges.npz")

    def _meta_path(self):
        return os.path.join(self.data_dir, "meta.json")

    @staticmethod
    def _tmp(path):
        # Уникальный временный файл; суффикс ставим ПЕРЕД расширением, чтобы
        # np.savez(_compressed) не дописывал ещё один ".npz" (иначе os.replace не найдёт файл).
        base, ext = os.path.splitext(path)
        return f"{base}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}{ext}"

    def save(self):
        with self._lock:
            if self.ids:
                Z = np.stack([self.meta[i]["z"] for i in self.ids]).astype(np.float32)
                S = np.stack([self.meta[i]["sigma"] for i in self.ids]).astype(np.float32)
            else:
                Z = np.zeros((0, config.Z_DIM), np.float32)
                S = np.zeros((0, config.Z_DIM), np.float32)
            tmp_npz = self._tmp(self._npz())
            try:
                np.savez_compressed(tmp_npz, z=Z, sigma=S, ids=np.array(self.ids, dtype=object))
                os.replace(tmp_npz, self._npz())
            finally:
                if os.path.exists(tmp_npz):
                    os.remove(tmp_npz)
            meta = {i: {k: v for k, v in m.items() if k not in ("z", "sigma")} for i, m in self.meta.items()}
            tmp_meta = self._tmp(self._meta_path())
            try:
                with open(tmp_meta, "w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False)
                os.replace(tmp_meta, self._meta_path())
            finally:
                if os.path.exists(tmp_meta):
                    os.remove(tmp_meta)

    def _rebuild_field(self):
        self.field = nwf.Field()
        charges = []
        for i in self.ids:
            m = self.meta[i]
            charges.append(nwf.Charge(z=np.asarray(m["z"], np.float32), sigma=np.asarray(m["sigma"], np.float32)))
        if charges:
            self.field.add(charges, labels=[self.meta[i]["namespace"] for i in self.ids], ids=list(self.ids))

    def _load(self):
        if os.path.exists(self._meta_path()) and os.path.exists(self._npz()):
            meta = json.load(open(self._meta_path(), encoding="utf-8"))
            data = np.load(self._npz(), allow_pickle=True)
            ids = list(data["ids"])
            Z = data["z"]
            S = data["sigma"]
            for k, i in enumerate(ids):
                m = meta.get(i, {})
                m["z"] = Z[k].astype(np.float32)
                m["sigma"] = S[k].astype(np.float32)
                self.meta[i] = m
            self.ids = ids
            self._rebuild_field()
        self._sparse_dirty = True

    # ---- core ----
    @torch.no_grad()
    def _to_charge_vecs(self, e_np):
        e = torch.tensor(np.asarray(e_np, dtype=np.float32), device=self.device)
        if e.ndim == 1:
            e = e[None, :]
        z_mean, sigma, _ = self.model.encode(e)
        return z_mean.cpu().numpy(), sigma.cpu().numpy()

    @staticmethod
    def _md(metadata):
        md = dict(metadata or {})
        md.setdefault("ts", time.time())
        md.setdefault("source", "agent")
        md.setdefault("status", "verified")
        md.setdefault("confidence", 1.0)
        md.setdefault("url", "")
        md.setdefault("ttl", 0)
        return md

    @staticmethod
    def _norm(t):
        return " ".join((t or "").lower().split()).strip(" .!?,;:")

    def remember(self, text, namespace="default", modality="text", tags=None, metadata=None):
        md = self._md(metadata)
        norm = self._norm(text)
        ext_id = md.get("id")  # внешний id (arXiv/DOI) для дедупа
        with self._lock:
            hit = None
            for i in self.ids:
                m = self.meta.get(i)
                if not m or m.get("namespace") != namespace:
                    continue
                same_text = self._norm(m.get("text", "")) == norm
                same_id = bool(ext_id) and (m.get("metadata") or {}).get("id") == ext_id
                if same_text or same_id:
                    emd = m.get("metadata") or {}
                    emd["confidence"] = min(1.0, float(emd.get("confidence") or 0.5) + 0.1)
                    emd["ts"] = time.time()
                    m["metadata"] = emd
                    hit = i
                    break
        if hit:
            self.save()
            return {"id": hit, "namespace": namespace, "boosted": True,
                    "confidence": self.meta[hit]["metadata"]["confidence"]}
        e = self.registry.encode([text], modality=modality, kind="passage")
        z, sigma = self._to_charge_vecs(e)
        z, sigma = z[0], sigma[0]
        rid = uuid.uuid4().hex
        with self._lock:
            self.meta[rid] = {
                "id": rid, "text": text, "namespace": namespace, "modality": modality,
                "tags": tags or [], "metadata": md, "created": time.time(),
                "z": z.astype(np.float32), "sigma": sigma.astype(np.float32),
            }
            self.ids.append(rid)
            self.field.add([nwf.Charge(z=z.astype(np.float32), sigma=sigma.astype(np.float32))],
                           labels=[namespace], ids=[rid])
            self._sparse_dirty = True
        self.save()
        return {"id": rid, "namespace": namespace, "modality": modality,
                "confidence": float(md.get("confidence") or 1.0),
                "z_dim": int(z.shape[0]), "sigma_mean": float(sigma.mean()),
                "bytes": int(z.shape[0] * 4 * 2)}

    def bulk_remember(self, items, modality="text"):
        """items: list of {text, namespace, modality?, tags?, metadata?}. One encode pass + one save.
        Дедуп: по нормализованному тексту и по metadata.id (arXiv/DOI) в рамках одного namespace."""
        items = [it for it in items if it.get("text")]
        if not items:
            return {"added": 0}
        with self._lock:
            existing = {}
            for m in self.meta.values():
                ns = m.get("namespace")
                existing.setdefault(ns, {"text": set(), "ids": set()})
                existing[ns]["text"].add(self._norm(m.get("text", "")))
                ext = (m.get("metadata") or {}).get("id")
                if ext:
                    existing[ns]["ids"].add(ext)
            fresh = []
            boosted = 0
            for it in items:
                ns = it.get("namespace", "default")
                e = existing.setdefault(ns, {"text": set(), "ids": set()})
                norm = self._norm(it["text"])
                ext = self._md(it.get("metadata", {})).get("id")
                if norm in e["text"] or (ext and ext in e["ids"]):
                    boosted += 1
                    continue
                it = dict(it)
                it["metadata"] = self._md(it.get("metadata", {}))
                fresh.append(it)
                e["text"].add(norm)
                if ext:
                    e["ids"].add(ext)
        if not fresh:
            return {"added": 0, "boosted": boosted}
        texts = [it["text"] for it in fresh]
        E = self.registry.encode(texts, modality=modality, kind="passage")
        z, sigma = self._to_charge_vecs(E)
        with self._lock:
            for i, it in enumerate(fresh):
                rid = uuid.uuid4().hex
                self.meta[rid] = {
                    "id": rid, "text": it["text"], "namespace": it.get("namespace", "default"),
                    "modality": it.get("modality", "text"), "tags": it.get("tags", []),
                    "metadata": it.get("metadata", {}), "created": time.time(),
                    "z": z[i].astype(np.float32), "sigma": sigma[i].astype(np.float32),
                }
                self.ids.append(rid)
            self._rebuild_field()
            self._sparse_dirty = True
        self.save()
        return {"added": len(fresh), "boosted": boosted}

    def forget(self, namespace):
        with self._lock:
            keep = [i for i in self.ids if self.meta[i]["namespace"] != namespace]
            removed = len(self.ids) - len(keep)
            for i in list(self.meta):
                if self.meta[i]["namespace"] == namespace:
                    del self.meta[i]
            self.ids = keep
            self._rebuild_field()
            self._sparse_dirty = True
        self.save()
        return {"removed": removed}

    def forget_ids(self, ids):
        wanted = {i for i in (ids or []) if i}
        with self._lock:
            if not wanted:
                return {"removed": 0}
            keep = [i for i in self.ids if i not in wanted]
            removed = len(self.ids) - len(keep)
            for i in wanted:
                self.meta.pop(i, None)
            self.ids = keep
            if removed:
                self._rebuild_field()
                self._sparse_dirty = True
        if removed:
            self.save()
        return {"removed": removed, "ids": sorted(wanted)}

    GENERIC_MARKERS = ("серия", "фреймворк для", "специализированные процессоры",
                       "представляет собой", "я — ассистент", "я знаю", "я работаю", "упомянут")
    SIGNAL_MARKERS = ("gtx", "rtx", "ip", "порт", "http", "lxc", "модель", "версия",
                      "решили", "решено", "конфиг", "путь", "команд", "фикс", "ошибк",
                      "параметр", "namespace", "диск", "ram", "vram", "gguf")
    ADVICE_MARKERS = ("для проброса", "необходимо", "требуется", "нужно установить",
                      "следует", "рекомендуется")
    STRONG_MARKERS = ("gtx", "rtx", "xeon", "ryzen", "qwen", "llama", "nwf",
                      "кластер", "мбит", "гбит", " мс", "vram")

    def verify(self):
        """Удалить просроченные/общие факты; продвинуть уверенные проектные в infra."""
        now = time.time()
        promoted = deleted = 0
        with self._lock:
            for i in list(self.ids):
                m = self.meta.get(i)
                if not m:
                    continue
                md = m.get("metadata") or {}
                ttl = md.get("ttl") or 0
                drop = bool(ttl) and (md.get("ts", 0) + ttl) < now
                if not drop and m.get("namespace") == "facts_pending":
                    t = (m.get("text") or "").lower()
                    conf = float(md.get("confidence") or 0.5)
                    generic = any(g in t for g in self.GENERIC_MARKERS)
                    advice = any(g in t for g in self.ADVICE_MARKERS)
                    signal = any(g in t for g in self.SIGNAL_MARKERS) or any(ch.isdigit() for ch in t)
                    strong = any(g in t for g in self.STRONG_MARKERS)
                    if generic or advice or not signal:
                        drop = True
                    elif conf >= 0.85 or (conf >= 0.5 and strong):
                        m["namespace"] = "infra"
                        md["status"] = "verified"
                        m["metadata"] = md
                        promoted += 1
                if drop:
                    del self.meta[i]
                    self.ids.remove(i)
                    deleted += 1
            # умное слияние почти-дублей фактов (Jaccard >= 0.85) + boost confidence
            facts = [i for i in self.ids if self.meta.get(i, {}).get("namespace") in ("infra", "facts_pending")]
            merged = 0
            dead = set()
            for a in range(len(facts)):
                ia = facts[a]
                if ia in dead:
                    continue
                ta = set(self._norm(self.meta[ia].get("text", "")).split())
                if not ta:
                    continue
                for b in range(a + 1, len(facts)):
                    ib = facts[b]
                    if ib in dead or ib == ia:
                        continue
                    tb = set(self._norm(self.meta[ib].get("text", "")).split())
                    if not tb:
                        continue
                    if len(ta & tb) / max(1, len(ta | tb)) < 0.85:
                        continue
                    ma, mb = self.meta[ia], self.meta[ib]
                    ca = float((ma.get("metadata") or {}).get("confidence") or 0.5)
                    cb = float((mb.get("metadata") or {}).get("confidence") or 0.5)
                    if cb > ca:
                        ia, ib = ib, ia
                        ma, mb = mb, ma
                        ca, cb = cb, ca
                        ta = tb
                    wa = 1.0 / (ma["sigma"].astype(np.float64) + 1e-8)
                    wb = 1.0 / (mb["sigma"].astype(np.float64) + 1e-8)
                    sn = 1.0 / (wa + wb)
                    zn = sn * (wa * ma["z"].astype(np.float64) + wb * mb["z"].astype(np.float64))
                    ma["z"] = zn.astype(np.float32)
                    ma["sigma"] = sn.astype(np.float32)
                    emd = ma.get("metadata") or {}
                    emd["confidence"] = min(1.0, max(ca, cb) + 0.05)
                    emd["ts"] = time.time()
                    ma["metadata"] = emd
                    dead.add(ib)
                    merged += 1
            for ib in dead:
                del self.meta[ib]
            if dead:
                self.ids = [i for i in self.ids if i not in dead]
            if promoted or deleted or merged:
                self._rebuild_field()
                self._sparse_dirty = True
        if promoted or deleted or merged:
            self.save()
        return {"promoted": promoted, "deleted": deleted, "merged": merged}

    def recall(self, query, k=5, namespace=None, modality="text", sigma_mode=None, with_vectors=False, fused=False, alpha=0.3, topic=None):
        if not self.ids:
            return {"query": query, "k": k, "results": []}
        mode = sigma_mode or config.RECALL_SIGMA
        e = self.registry.encode([query], modality=modality, kind="query")
        qz, qs = self._to_charge_vecs(e)
        qz, qs = qz[0], qs[0]
        with self._lock:
            ids = list(self.ids)
            meta = {i: self.meta[i] for i in ids if i in self.meta}
        ids = [i for i in ids if i in meta]
        if not ids:
            return {"query": query, "k": k, "sigma_mode": mode, "results": []}
        Z = np.stack([meta[i]["z"] for i in ids])
        S = np.stack([meta[i]["sigma"] for i in ids])
        if mode == "query":
            # A3/5.3: Махаланобис нормируется ковариацией ЗАПРОСА (Sigma_q)
            d2 = (((Z - qz) ** 2) / (qs + 1e-8)).sum(axis=1)
        else:
            # legacy симметричная форма: Sigma_i + Sigma_q
            d2 = (((Z - qz) ** 2) / (S + qs + 1e-8)).sum(axis=1)
        kappa_all = np.exp(-d2 / 2.0)  # A3: ядро kappa(d)=exp(-d^2/2)
        ns_w = np.array([config.NS_WEIGHTS.get(meta[i]["namespace"], 1.0) for i in ids])
        rank = kappa_all * ns_w  # приоритет фактов над сырыми диалогами
        if fused and self.graph is not None:
            # proofreading: граф-поддержка кандидатов (ближнее поле)
            adj = getattr(self.graph, "adj", None) or {}
            cand_ids = {ids[int(r)] for r in np.argsort(-rank)[: max(k, 5) * 4]}
            sup = np.zeros(len(ids), dtype=np.float64)
            for idx, rid in enumerate(ids):
                nbrs = adj.get(rid, {})
                sup[idx] = sum(w for j, w in nbrs.items() if j in cand_ids)
            rank = rank + alpha * sup
        order = np.argsort(-rank)
        out = []
        for r in order:
            rid = ids[int(r)]
            m = meta[rid]
            if namespace and m["namespace"] != namespace:
                continue
            md = m.get("metadata") or {}
            if topic and md.get("topic") != topic:
                continue
            ttl = md.get("ttl") or 0
            if ttl and (md.get("ts", 0) + ttl) < time.time():
                continue
            kappa = float(kappa_all[r])
            score = float(rank[r])
            item = {
                "id": rid, "text": m["text"], "namespace": m["namespace"], "modality": m["modality"],
                "score": score, "kappa": kappa, "distance": float(d2[r]), "sigma_mode": mode,
                "sigma_mean": float(m["sigma"].mean()), "tags": m.get("tags", []),
                "metadata": m.get("metadata", {}),
            }
            if with_vectors:
                item["z"] = m["z"].tolist()
                item["sigma"] = m["sigma"].tolist()
            out.append(item)
            if len(out) >= k:
                break
        res = {"query": query, "k": k, "sigma_mode": mode, "results": out}
        if with_vectors:
            res["query_z"] = qz.tolist()
            res["query_sigma"] = qs.tolist()
        return res

    def _ensure_sparse(self):
        if not self._sparse_dirty and self._sparse is not None:
            return
        from sklearn.feature_extraction.text import TfidfVectorizer
        with self._lock:
            texts = [self.meta[i]["text"] for i in self.ids]
        if not texts:
            self._vectorizer = None
            self._sparse = None
        else:
            self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
            self._sparse = self._vectorizer.fit_transform(texts)
        self._sparse_dirty = False

    def hybrid_recall(self, query, k=5, namespace=None, rrf_k=60):
        dense = self.recall(query, k=max(k * 5, 20), namespace=namespace)["results"]
        self._ensure_sparse()
        sparse = []
        if self._vectorizer is not None and len(self.ids):
            qv = self._vectorizer.transform([query])
            sims = (self._sparse @ qv.T).toarray().ravel()
            order = np.argsort(-sims)[:max(k * 5, 20)]
            for idx in order:
                rid = self.ids[int(idx)]
                m = self.meta[rid]
                if namespace and m["namespace"] != namespace:
                    continue
                if sims[idx] <= 0:
                    continue
                sparse.append({"id": rid, "text": m["text"], "namespace": m["namespace"], "score": float(sims[idx])})
        fused = {}
        for rank, r in enumerate(dense):
            fused.setdefault(r["id"], {"id": r["id"], "text": r["text"], "namespace": r["namespace"], "dense": 0.0, "sparse": 0.0})
            fused[r["id"]]["dense"] = 1.0 / (rrf_k + rank + 1)
        for rank, r in enumerate(sparse):
            fused.setdefault(r["id"], {"id": r["id"], "text": r["text"], "namespace": r["namespace"], "dense": 0.0, "sparse": 0.0})
            fused[r["id"]]["sparse"] = 1.0 / (rrf_k + rank + 1)
        ranked = sorted(fused.values(), key=lambda x: x["dense"] + x["sparse"], reverse=True)[:k]
        for r in ranked:
            r["score"] = r["dense"] + r["sparse"]
        return {"query": query, "k": k, "results": ranked}

    def consolidate(self, namespace=None, threshold=0.05, dry_run=False, max_charges=None, adaptive=False):
        """Байесовская суперпозиция ⊕ (СА, ур. 2-3) близких зарядов вместо удаления дублей.
        Порядок = порядок вставки (неассоциативность сохраняется).
        dry_run=True — только посчитать. max_charges — предохранитель от O(N^2)."""
        eps = 1e-8
        merged = 0
        dead = set()
        with self._lock:
            ids = [i for i in self.ids if (namespace is None or self.meta[i]["namespace"] == namespace)]
            if len(ids) < 2:
                return {"merged": 0, "removed": 0, "dry_run": dry_run}
            mc = max_charges if max_charges is not None else config.CONSOLIDATE_MAX
            if mc and len(ids) > mc:
                return {"merged": 0, "removed": 0, "skipped": True, "charges": len(ids),
                        "max": mc, "reason": "namespace too large for O(N^2) consolidate"}
            if adaptive:
                # SOC: порог консолидации растёт с температурой поля (самонастройка)
                _charges = [nwf.Charge(z=self.meta[i]["z"].astype(np.float32),
                                       sigma=self.meta[i]["sigma"].astype(np.float32)) for i in ids]
                threshold = nwf.adaptive_threshold(_charges, base=threshold)
            Z = {i: self.meta[i]["z"].astype(np.float64).copy() for i in ids}
            S = {i: self.meta[i]["sigma"].astype(np.float64).copy() for i in ids}
            for a in range(len(ids)):
                ia = ids[a]
                if ia in dead:
                    continue
                for b in range(a + 1, len(ids)):
                    ib = ids[b]
                    if ib in dead:
                        continue
                    d2 = float((((Z[ia] - Z[ib]) ** 2) / (S[ia] + S[ib] + eps)).sum())
                    if d2 < threshold:
                        wa = 1.0 / (S[ia] + eps)
                        wb = 1.0 / (S[ib] + eps)
                        Sn = 1.0 / (wa + wb)
                        Z[ia] = Sn * (wa * Z[ia] + wb * Z[ib])
                        S[ia] = Sn
                        dead.add(ib)
                        merged += 1
            if merged and not dry_run:
                for ia in ids:
                    if ia in dead:
                        continue
                    self.meta[ia]["z"] = Z[ia].astype(np.float32)
                    self.meta[ia]["sigma"] = S[ia].astype(np.float32)
                for ib in dead:
                    del self.meta[ib]
                self.ids = [i for i in self.ids if i not in dead]
                self._rebuild_field()
                self._sparse_dirty = True
        if merged and not dry_run:
            self.save()
        return {"merged": merged, "would_remove": len(dead), "removed": 0 if dry_run else len(dead),
                "dry_run": dry_run, "threshold": threshold}

    def auto_consolidate(self, threshold=None):
        """Порог Эйгена: если «температура» поля выше порога — сконденсировать.

        Проверяет среднюю неопределённость (шум памяти) и, если она превышает порог,
        запускает консолидацию с адаптивным порогом. Возвращает результат consolidate
        или {"skipped": True, ...} если поле «холодное».
        """
        if not self.ids:
            return {"skipped": True, "temperature": 0.0, "reason": "empty"}
        with self._lock:
            ids = list(self.ids)
            charges = [nwf.Charge(z=self.meta[i]["z"].astype(np.float32),
                                  sigma=self.meta[i]["sigma"].astype(np.float32)) for i in ids]
        temp = nwf.field_temperature(charges)
        thresh = threshold if threshold is not None else config.AUTO_CONSOLIDATE_THRESHOLD
        if temp <= thresh:
            return {"skipped": True, "temperature": temp, "threshold": thresh}
        res = self.consolidate(threshold=0.05, adaptive=True)
        res["temperature"] = temp
        return res

    def _faiss_index(self):
        import faiss
        if self._faiss is not None and self._faiss_ids == tuple(self.ids):
            return self._faiss
        if not self.ids:
            self._faiss = None
            self._faiss_ids = tuple()
            return None
        Z = np.stack([self.meta[i]["z"] for i in self.ids]).astype(np.float32)
        idx = faiss.IndexFlatL2(Z.shape[1])
        try:
            if faiss.get_num_gpus() > 0:
                res = faiss.StandardGpuResources()
                idx = faiss.index_cpu_to_gpu(res, 0, idx)
        except Exception:
            pass
        idx.add(Z)
        self._faiss = idx
        self._faiss_ids = tuple(self.ids)
        return self._faiss

    def faiss_search(self, query, k=5, namespace=None):
        """GPU/CPU brute-force L2 по charge-векторам (задел на рост). Не заменяет recall (Махаланобис)."""
        if not self.ids:
            return {"query": query, "k": k, "backend": "faiss", "results": []}
        e = self.registry.encode([query], modality="text", kind="query")
        qz, _ = self._to_charge_vecs(e)
        qz = np.asarray(qz[0], np.float32).reshape(1, -1)
        with self._lock:
            idx = self._faiss_index()
            ids_snapshot = list(self.ids)
            if idx is None:
                return {"query": query, "k": k, "backend": "faiss", "results": []}
            D, I = idx.search(qz, k)
        out = []
        for d, pos in zip(D[0].tolist(), I[0].tolist()):
            if pos < 0:
                continue
            rid = ids_snapshot[int(pos)]
            m = self.meta.get(rid)
            if not m:
                continue
            if namespace and m["namespace"] != namespace:
                continue
            out.append({"id": rid, "text": m["text"], "namespace": m["namespace"],
                        "modality": m["modality"], "distance": float(d)})
        return {"query": query, "k": k, "backend": "faiss", "results": out}


    def stats(self):
        ns = {}
        mod = {}
        size = 0
        for i in self.ids:
            m = self.meta[i]
            ns[m["namespace"]] = ns.get(m["namespace"], 0) + 1
            mod[m["modality"]] = mod.get(m["modality"], 0) + 1
            size += int(m["z"].shape[0] * 4 + m["sigma"].shape[0] * 4)
        return {"charges": len(self.ids), "namespaces": ns, "modality_counts": mod,
                "dim": config.Z_DIM, "size_bytes": size}
