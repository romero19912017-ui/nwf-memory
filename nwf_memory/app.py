import json
import os
import queue
import threading
import time

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional, Union

from . import config
from .graph_store import GraphStore
from .image_store import ImageStore
from .model import EncoderRegistry, NWFModel
from .store import MemoryStore

app = FastAPI(title="NWF Memory", version="0.1.0")
STATE = {"ready": False, "start": time.time()}

DEVICE = os.environ.get("NWF_DEVICE", "cpu")  # энкодер на CPU по умолчанию (1660 делится с 8B — OOM)
torch.set_num_threads(int(os.environ.get("NWF_TORCH_THREADS", "1")))  # нет оверсабскрипшена CPU-энкодера


class EmbeddingsReq(BaseModel):
    input: Union[str, List[str]]
    model: Optional[str] = "nwf-e5"
    modality: Optional[str] = "text"


class RememberReq(BaseModel):
    text: str
    namespace: str = "default"
    modality: str = "text"
    tags: Optional[List[str]] = None
    metadata: Optional[dict] = None


class RecallReq(BaseModel):
    query: str
    k: int = 5
    namespace: Optional[str] = None
    topic: Optional[str] = None
    modality: str = "text"
    with_vectors: bool = False
    fused: bool = False
    alpha: float = 0.3


class ConsolidateReq(BaseModel):
    namespace: Optional[str] = None
    threshold: float = 0.05
    dry_run: bool = False
    adaptive: bool = False


class BulkItem(BaseModel):
    text: str
    namespace: str = "default"
    modality: str = "text"
    tags: Optional[List[str]] = None
    metadata: Optional[dict] = None


class BulkReq(BaseModel):
    items: List[BulkItem]


class ForgetReq(BaseModel):
    namespace: Optional[str] = None
    ids: Optional[List[str]] = None


class ImageRecallReq(BaseModel):
    query: str
    k: int = 5
    namespace: Optional[str] = None
    min_score: Optional[float] = None


class ImageForgetReq(BaseModel):
    ids: List[str]


class GraphRelatedReq(BaseModel):
    query: Optional[str] = None
    ids: Optional[List[str]] = None
    k: int = 3
    namespace: Optional[str] = None


class GraphRebuildReq(BaseModel):
    namespace: Optional[str] = None


# ---- граф знаний: фоновая очередь (никогда в request-пути) ----
_GRAPH_JOBS: "queue.Queue" = queue.Queue()
_GRAPH_WORKER = {"started": False}
_STORE_LOCK = threading.RLock()  # сериализует мутации стора и граф-операции (фикс гонки запись/граф)


def _graph_worker() -> None:
    while True:
        job = _GRAPH_JOBS.get()
        try:
            with _STORE_LOCK:
                job()
        except Exception:
            import traceback
            traceback.print_exc()  # граф-ошибки больше не теряются
        finally:
            _GRAPH_JOBS.task_done()


def _graph_queue(job) -> None:
    if not config.GRAPH_ENABLED or STATE.get("graph") is None:
        return
    if not _GRAPH_WORKER["started"]:
        _GRAPH_WORKER["started"] = True
        threading.Thread(target=_graph_worker, daemon=True, name="nwf-graph").start()
    _GRAPH_JOBS.put(job)


def _graph_prune() -> None:
    store = STATE.get("store")
    graph = STATE.get("graph")
    if store is not None and graph is not None:
        graph.prune(store.ids)


def _graph_bootstrap() -> None:
    time.sleep(5)
    store = STATE.get("store")
    graph = STATE.get("graph")
    if store is None or graph is None:
        return
    # Через очередь: пересборка не должна гоняться с инкрементальными обновлениями.
    _graph_queue(lambda: graph.rebuild(store))


def _auto_consolidate_worker() -> None:
    """Порог Эйгена (фон): периодически проверяет «температуру» поля и конденсирует при перегреве."""
    while True:
        time.sleep(config.AUTO_CONSOLIDATE_INTERVAL)
        store = STATE.get("store")
        if store is None or not STATE.get("ready"):
            continue
        try:
            with _STORE_LOCK:
                res = store.auto_consolidate()
            if not res.get("skipped"):
                print(f"auto-consolidate: merged={res.get('merged')} "
                      f"temp={res.get('temperature', 0):.4f}", flush=True)
        except Exception:
            import traceback
            traceback.print_exc()


def _image_store(require_clip=True):
    store = STATE.get("images")
    if store is None:
        raise HTTPException(status_code=503, detail="image index not ready")
    if require_clip and not store.available():
        raise HTTPException(status_code=503,
                            detail=("image encoders missing: clip="
                                    f"{config.ENCODERS['image'].get('path')}, clip-text="
                                    f"{config.ENCODERS['image_text'].get('path')}"))
    return store


@app.on_event("startup")
def _startup():
    reg = EncoderRegistry(device=DEVICE)
    head_path = os.path.join(config.MODEL_DIR, "nwf_head.pt")
    if not os.path.exists(head_path):
        raise RuntimeError(f"model not found: {head_path}. Run train.py first.")
    model = NWFModel.load(head_path, device=DEVICE)
    store = MemoryStore(model=model, registry=reg, data_dir=config.DATA_DIR, device=DEVICE)
    STATE["registry"] = reg
    STATE["model"] = model
    STATE["store"] = store
    STATE["images"] = ImageStore(registry=reg, data_dir=config.DATA_DIR, device=DEVICE)
    STATE["graph"] = GraphStore(data_dir=config.DATA_DIR)
    store.graph = STATE["graph"]  # для fused recall (proofreading по графу)
    try:
        reg.encode(["прогрев энкодера"], kind="query")  # eager: убрать cold-start и занять VRAM детерминированно
    except Exception:
        pass
    STATE["ready"] = True
    STATE["start"] = time.time()
    graph = STATE["graph"]
    if (config.GRAPH_ENABLED and config.GRAPH_BOOTSTRAP
            and time.time() - (graph.built or 0) > config.GRAPH_REBUILD_AFTER):
        threading.Thread(target=_graph_bootstrap, daemon=True, name="nwf-graph-boot").start()
    if config.AUTO_CONSOLIDATE:
        threading.Thread(target=_auto_consolidate_worker, daemon=True, name="nwf-autocons").start()


def _require_ready():
    if not STATE.get("ready"):
        raise HTTPException(status_code=503, detail="not ready")


@app.get("/health")
def health():
    images = STATE.get("images")
    graph = STATE.get("graph")
    return {"status": "ok" if STATE["ready"] else "starting",
            "model": os.path.basename(config.MODEL_DIR) + "/nwf_head.pt",
            "encoder": config.ENCODERS["text"]["model"],
            "device": DEVICE, "z_dim": config.Z_DIM,
            "image_encoder": config.ENCODERS["image"]["model"],
            "image_text_encoder": config.ENCODERS["image_text"]["model"],
            "image_available": bool(images and images.available()),
            "graph": bool(graph is not None and config.GRAPH_ENABLED),
            "graph_edges": graph.edge_count() if graph is not None else 0,
            "uptime_s": round(time.time() - STATE["start"], 1)}


@app.get("/stats")
def stats():
    _require_ready()
    result = STATE["store"].stats()
    images = STATE.get("images")
    if images is not None:
        result["images"] = images.stats()
    graph = STATE.get("graph")
    if graph is not None:
        result["graph"] = graph.stats()
    return result


@app.post("/v1/embeddings")
def embeddings(req: EmbeddingsReq):
    _require_ready()
    texts = [req.input] if isinstance(req.input, str) else req.input
    e = STATE["registry"].encode(texts, modality=req.modality, kind="passage")
    z, sigma = STATE["store"]._to_charge_vecs(e)
    data = [{"object": "embedding", "index": i, "embedding": z[i].tolist()} for i in range(len(texts))]
    return {"object": "list", "data": data, "model": req.model,
            "usage": {"prompt_tokens": 0, "total_tokens": 0}}


@app.post("/remember")
def remember(req: RememberReq):
    _require_ready()
    with _STORE_LOCK:
        result = STATE["store"].remember(req.text, namespace=req.namespace, modality=req.modality,
                                         tags=req.tags, metadata=req.metadata)
        rid = result.get("id")
        if rid:
            _graph_queue(lambda: STATE["graph"].update(STATE["store"], ids=[rid]))
    return result


@app.post("/bulk_remember")
def bulk_remember(req: BulkReq):
    _require_ready()
    with _STORE_LOCK:
        result = STATE["store"].bulk_remember([i.model_dump() for i in req.items])
        _graph_queue(lambda: STATE["graph"].rebuild(STATE["store"]))
    return result


@app.post("/forget")
def forget(req: ForgetReq):
    _require_ready()
    with _STORE_LOCK:
        if req.ids:
            result = STATE["store"].forget_ids(req.ids)
        elif req.namespace:
            result = STATE["store"].forget(req.namespace)
        else:
            raise HTTPException(status_code=400, detail="namespace or ids required")
        _graph_queue(_graph_prune)
    return result


@app.post("/recall")
def recall(req: RecallReq):
    _require_ready()
    return STATE["store"].recall(req.query, k=req.k, namespace=req.namespace, topic=req.topic, modality=req.modality, with_vectors=req.with_vectors, fused=req.fused, alpha=req.alpha)


@app.post("/hybrid_recall")
def hybrid_recall(req: RecallReq):
    _require_ready()
    return STATE["store"].hybrid_recall(req.query, k=req.k, namespace=req.namespace)


@app.post("/faiss_search")
def faiss_search(req: RecallReq):
    _require_ready()
    return STATE["store"].faiss_search(req.query, k=req.k, namespace=req.namespace)


@app.post("/auto_consolidate")
def auto_consolidate():
    _require_ready()
    with _STORE_LOCK:
        return STATE["store"].auto_consolidate()


@app.post("/verify")
def verify():
    _require_ready()
    with _STORE_LOCK:
        result = STATE["store"].verify()
        images = STATE.get("images")
        if images is not None:
            result["images"] = images.prune()
        _graph_queue(_graph_prune)
    return result


@app.post("/consolidate")
def consolidate(req: ConsolidateReq):
    _require_ready()
    with _STORE_LOCK:
        result = STATE["store"].consolidate(namespace=req.namespace, threshold=req.threshold, dry_run=req.dry_run, adaptive=req.adaptive)
        if not req.dry_run:
            _graph_queue(_graph_prune)
    return result


# ---- граф знаний: чтение и ручная пересборка ----

@app.post("/graph/related")
def graph_related(req: GraphRelatedReq):
    _require_ready()
    graph = STATE.get("graph")
    if graph is None or not config.GRAPH_ENABLED:
        return {"related": [], "ids": [], "reason": "graph disabled"}
    ids = [i for i in (req.ids or []) if i]
    if not ids and req.query:
        found = STATE["store"].hybrid_recall(req.query, k=max(req.k, 5),
                                             namespace=req.namespace).get("results") or []
        ids = [item.get("id") for item in found if item.get("id")]
    if not ids:
        return {"related": [], "ids": []}
    return {"related": graph.related(STATE["store"], ids, k=req.k), "ids": ids,
            "threshold": graph.threshold}


@app.post("/graph/rebuild")
def graph_rebuild(req: GraphRebuildReq):
    _require_ready()
    graph = STATE.get("graph")
    if graph is None or not config.GRAPH_ENABLED:
        raise HTTPException(status_code=503, detail="graph disabled")
    namespace = req.namespace
    _graph_queue(lambda: graph.rebuild(STATE["store"], namespace=namespace))
    return {"scheduled": True, "namespace": namespace}


@app.get("/graph/stats")
def graph_stats():
    _require_ready()
    graph = STATE.get("graph")
    if graph is None:
        return {"enabled": False}
    return graph.stats()


# ---- image index (CLIP) ----

def _json_field(raw, default):
    if raw is None or raw == "":
        return default
    if isinstance(raw, (list, dict)):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        if isinstance(default, list):
            return [x.strip() for x in str(raw).split(",") if x.strip()]
        return default


@app.post("/image/remember")
async def image_remember(file: UploadFile = File(...), caption: str = Form(""),
                         namespace: str = Form("images"), tags: str = Form(""),
                         metadata: str = Form("")):
    _require_ready()
    store = _image_store()
    data = await file.read(config.IMAGE_MAX_BYTES + 1)
    if len(data) > config.IMAGE_MAX_BYTES:
        raise HTTPException(status_code=413, detail="image too large")
    md = _json_field(metadata, {})
    if not isinstance(md, dict):
        md = {}
    md.setdefault("source", "agent")
    try:
        return store.add(data, caption=caption, namespace=namespace or "images",
                         tags=_json_field(tags, []), metadata=md, filename=file.filename or "")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"image encode failed: {exc}")


@app.post("/image/recall")
def image_recall(req: ImageRecallReq):
    _require_ready()
    return _image_store().recall(req.query, k=req.k, namespace=req.namespace, min_score=req.min_score)


@app.post("/image/forget")
def image_forget(req: ImageForgetReq):
    _require_ready()
    return _image_store(require_clip=False).forget_ids(req.ids)


@app.get("/image/stats")
def image_stats():
    _require_ready()
    return _image_store(require_clip=False).stats()


@app.get("/images/{image_id}")
def image_file(image_id: str):
    _require_ready()
    store = STATE.get("images")
    path = store.file_path(image_id) if store is not None else None
    if not path:
        raise HTTPException(status_code=404, detail="image not found")
    return FileResponse(path, media_type="image/png")
