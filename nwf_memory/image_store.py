"""Отдельный CLIP-индекс образов: сырые 512-dim векторы, косинусный поиск.

Не смешивается с текстовым полем NWF (e5-large + ансамбль голов): иные латентные
пространства, иные расстояния. Хранение — PNG-файлы + npz/meta рядом с текстовой памятью.
"""
import io
import json
import os
import re
import threading
import time
import uuid

import numpy as np

from . import config

_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class ImageStore:
    def __init__(self, registry, data_dir=config.DATA_DIR, device="cpu"):
        self.registry = registry
        self.device = device
        self.data_dir = data_dir
        self.dir = config.IMAGE_DIR if os.path.isabs(config.IMAGE_DIR) else os.path.join(data_dir, config.IMAGE_DIR)
        os.makedirs(self.dir, exist_ok=True)
        self._index_path = os.path.join(data_dir, "images.npz")
        self._meta_path = os.path.join(data_dir, "images_meta.json")
        self._lock = threading.RLock()
        self.meta = {}
        self.ids = []
        self.V = np.zeros((0, config.ENCODERS["image"]["dim"]), np.float32)
        self.C = np.zeros((0, config.ENCODERS["image_text"]["dim"]), np.float32)
        self._load()

    # ---- persistence ----
    def _load(self):
        if not (os.path.exists(self._meta_path) and os.path.exists(self._index_path)):
            return
        try:
            meta = json.load(open(self._meta_path, encoding="utf-8"))
            data = np.load(self._index_path, allow_pickle=True)
            ids = [str(i) for i in data["ids"]]
            V = data["vectors"].astype(np.float32)
            C = data["captions"].astype(np.float32) if "captions" in data else None
        except Exception:
            return
        rows = {i: k for k, i in enumerate(ids)}
        keep_ids = [i for i in ids if i in meta and i in rows]
        if keep_ids:
            self.ids = keep_ids
            self.V = np.stack([V[rows[i]] for i in keep_ids]).astype(np.float32)
            if C is not None and len(C) >= len(ids):
                self.C = np.stack([C[rows[i]] for i in keep_ids]).astype(np.float32)
            else:
                self.C = np.zeros((len(keep_ids), config.ENCODERS["image_text"]["dim"]), np.float32)
            self.meta = {i: meta[i] for i in keep_ids}
        else:
            self.ids, self.V, self.meta = [], np.zeros((0, config.ENCODERS["image"]["dim"]), np.float32), {}
            self.C = np.zeros((0, config.ENCODERS["image_text"]["dim"]), np.float32)

    def _save_locked(self):
        ids = np.array(self.ids, dtype=object)
        tmp_idx = self._index_path + ".tmp.npz"
        np.savez_compressed(tmp_idx, ids=ids, vectors=self.V, captions=self.C)
        os.replace(tmp_idx, self._index_path)
        tmp_meta = self._meta_path + ".tmp"
        with open(tmp_meta, "w", encoding="utf-8") as fh:
            json.dump(self.meta, fh, ensure_ascii=False)
        os.replace(tmp_meta, self._meta_path)

    def _path_for(self, rid):
        return os.path.join(self.dir, f"{rid}.png")

    # ---- limits ----
    def _drop_locked(self, ids):
        ids = set(ids)
        if not ids:
            return 0
        keep = [i for i in self.ids if i not in ids]
        removed = len(self.ids) - len(keep)
        rows = [k for k, i in enumerate(self.ids) if i in keep]
        self.V = self.V[rows] if rows else np.zeros((0, config.ENCODERS["image"]["dim"]), np.float32)
        self.C = self.C[rows] if rows else np.zeros((0, config.ENCODERS["image_text"]["dim"]), np.float32)
        self.ids = keep
        for rid in ids:
            self.meta.pop(rid, None)
            try:
                os.remove(self._path_for(rid))
            except OSError:
                pass
        return removed

    def _prune_locked(self):
        now = time.time()
        expired = []
        for rid in self.ids:
            md = (self.meta.get(rid) or {}).get("metadata") or {}
            ttl = int(md.get("ttl") or 0)
            if ttl and float(md.get("ts") or 0) + ttl < now:
                expired.append(rid)
        removed = self._drop_locked(expired)
        overflow = len(self.ids) - config.IMAGINE_MAX_IMAGES
        if overflow > 0:
            oldest = sorted(self.ids, key=lambda i: self.meta[i].get("created", 0))[:overflow]
            removed += self._drop_locked(oldest)
        return removed

    def prune(self):
        with self._lock:
            removed = self._prune_locked()
            if removed:
                self._save_locked()
        return {"removed": removed, "images": len(self.ids)}

    # ---- write ----
    def add(self, data, caption="", namespace="images", tags=None, metadata=None, filename=""):
        from PIL import Image

        if not data:
            raise ValueError("empty image")
        if len(data) > config.IMAGE_MAX_BYTES:
            raise ValueError(f"image too large (max {config.IMAGE_MAX_BYTES} bytes)")
        image = Image.open(io.BytesIO(data)).convert("RGB")
        vec = self.registry.encode_images([image])[0]
        caption = (caption or "")[:2000]
        try:
            cvec = self.registry.encode([caption], modality="image_text", kind="passage")[0] if caption else None
            if cvec is not None:
                cvec = (cvec / (float(np.linalg.norm(cvec)) + 1e-8)).astype(np.float32)
        except Exception:
            cvec = None
        md = dict(metadata or {})
        md.setdefault("ts", time.time())
        md.setdefault("source", "agent")
        md.setdefault("status", "verified")
        md.setdefault("confidence", 1.0)
        md.setdefault("ttl", config.IMAGINE_TTL)
        md.setdefault("prompt", "")
        md.setdefault("event_id", "")
        rid = uuid.uuid4().hex
        os.makedirs(self.dir, exist_ok=True)
        tmp = self._path_for(rid) + ".tmp"
        image.save(tmp, format="PNG", optimize=True)
        os.replace(tmp, self._path_for(rid))
        with self._lock:
            rec = {
                "id": rid, "caption": (caption or "")[:2000], "namespace": namespace or "images",
                "tags": tags or [], "metadata": md, "created": time.time(),
                "file": f"{rid}.png", "dim": int(vec.shape[0]),
            }
            self.meta[rid] = rec
            self.ids.append(rid)
            self.V = np.vstack([self.V, vec[None, :]]) if len(self.ids) > 1 else vec[None, :]
            zero = np.zeros((1, config.ENCODERS["image_text"]["dim"]), np.float32)
            crow = cvec[None, :] if cvec is not None else zero
            self.C = np.vstack([self.C, crow]) if len(self.ids) > 1 else crow
            self._prune_locked()
            self._save_locked()
        return {"id": rid, "namespace": rec["namespace"], "caption": rec["caption"],
                "url": f"/images/{rid}", "url_lan": f"{config.PUBLIC_URL}/images/{rid}",
                "url_remote": f"{config.PUBLIC_URL_REMOTE}/images/{rid}",
                "dim": rec["dim"], "bytes": len(data), "filename": filename or ""}

    def _backfill_captions_locked(self):
        rows, texts = [], []
        for k, rid in enumerate(self.ids):
            if k >= len(self.C) or np.linalg.norm(self.C[k]) > 0:
                continue
            caption = (self.meta.get(rid) or {}).get("caption") or ""
            if caption:
                rows.append(k)
                texts.append(caption)
        if not texts:
            return 0
        E = self.registry.encode(texts, modality="image_text", kind="passage")
        E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        for k, vec in zip(rows, E):
            self.C[k] = vec.astype(np.float32)
        return len(rows)

    def recall(self, query, k=5, namespace=None, min_score=None):
        query = (query or "").strip()
        if not query or not self.ids:
            return {"query": query, "k": k, "results": []}
        q = self.registry.encode([query], modality="image_text", kind="query")[0]
        q = q / (float(np.linalg.norm(q)) + 1e-8)
        with self._lock:
            if self._backfill_captions_locked():
                self._save_locked()
            ids = list(self.ids)
            V = self.V.copy()
            C = self.C.copy()
            meta = {i: dict(self.meta[i]) for i in ids if i in self.meta}
        if not ids:
            return {"query": query, "k": k, "results": []}
        s_img = V @ q
        s_cap = C @ q if C.shape[0] == len(ids) else np.zeros_like(s_img)
        has_cap = np.linalg.norm(C, axis=1) > 0 if C.shape[0] == len(ids) else np.zeros(len(ids), bool)
        scores = s_img.copy()
        w = max(0.0, min(1.0, config.IMAGE_TEXT_WEIGHT))
        # Мультиязычные caption-косинусы имеют высокий общий фон (~0.8). Центрируем их
        # по запросу, чтобы подпись работала как tie-breaker, а не раздувала все score.
        if has_cap.any():
            centered = s_cap - float(s_cap[has_cap].mean())
            scores[has_cap] = s_img[has_cap] + w * centered[has_cap]
        threshold = config.IMAGE_MIN_SCORE if min_score is None else float(min_score)
        order = np.argsort(-scores)
        out = []
        now = time.time()
        for idx in order:
            rid = ids[int(idx)]
            m = meta.get(rid)
            if not m:
                continue
            if namespace and m.get("namespace") != namespace:
                continue
            md = m.get("metadata") or {}
            ttl = int(md.get("ttl") or 0)
            if ttl and float(md.get("ts") or 0) + ttl < now:
                continue
            score = float(scores[int(idx)])
            if score < threshold:
                continue
            out.append({"id": rid, "caption": m.get("caption", ""), "namespace": m.get("namespace"),
                        "tags": m.get("tags", []), "metadata": md, "score": score,
                        "score_image": float(s_img[int(idx)]),
                        "score_caption": float(s_cap[int(idx)]) if bool(has_cap[int(idx)]) else None,
                        "url": f"/images/{rid}", "url_lan": f"{config.PUBLIC_URL}/images/{rid}",
                        "url_remote": f"{config.PUBLIC_URL_REMOTE}/images/{rid}"})
            if len(out) >= k:
                break
        gap = (out[0]["score"] - out[1]["score"]) if len(out) > 1 else (out[0]["score"] if out else 0.0)
        return {"query": query, "k": k, "min_score": threshold, "gap": gap, "results": out}

    def forget_ids(self, ids):
        wanted = {str(i) for i in (ids or []) if i}
        with self._lock:
            removed = self._drop_locked([i for i in wanted if i in self.meta])
            if removed:
                self._save_locked()
        return {"removed": removed, "ids": sorted(wanted)}

    def stats(self):
        with self._lock:
            namespaces = {}
            size = 0
            for rid in self.ids:
                m = self.meta.get(rid) or {}
                ns = m.get("namespace", "images")
                namespaces[ns] = namespaces.get(ns, 0) + 1
                try:
                    size += os.path.getsize(self._path_for(rid))
                except OSError:
                    pass
            return {"images": len(self.ids), "namespaces": namespaces, "dim": self.V.shape[1],
                    "disk_bytes": size, "index_bytes": int(self.V.nbytes),
                    "max_images": config.IMAGINE_MAX_IMAGES, "ttl_s": config.IMAGINE_TTL}

    def available(self):
        for key in ("image", "image_text"):
            path = config.ENCODERS[key].get("path") or ""
            if not (path and os.path.isdir(path)):
                return False
        return True

    def file_path(self, rid):
        if not _ID_RE.match(str(rid or "")):
            return None
        with self._lock:
            if rid not in self.meta:
                return None
            md = (self.meta[rid].get("metadata") or {})
            ttl = int(md.get("ttl") or 0)
            if ttl and float(md.get("ts") or 0) + ttl < time.time():
                return None
        path = self._path_for(rid)
        return path if os.path.isfile(path) else None
