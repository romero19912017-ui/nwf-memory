#!/usr/bin/env python3
"""Bulk-load real memories into the NWF store (one encode pass, one save)."""
import json
import time
import uuid
import argparse

import numpy as np
import torch

from . import config
from .model import EncoderRegistry, NWFModel
from .store import MemoryStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--namespaces", default="", help="comma-separated filter, empty = all")
    args = ap.parse_args()
    keep = {x.strip() for x in args.namespaces.split(",") if x.strip()}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    reg = EncoderRegistry(device=device)
    model = NWFModel.load(config.MODEL_DIR + "/nwf_head.pt", device=device)
    store = MemoryStore(model, reg, data_dir=config.DATA_DIR, device=device)

    rows = [json.loads(l) for l in open(config.DATA_DIR + "/memories.jsonl", encoding="utf-8")]
    if keep:
        rows = [r for r in rows if r.get("namespace") in keep]
    texts = [r["text"] for r in rows]
    print("encoding", len(texts), "records ...")
    E = reg.encode(texts, kind="passage", batch_size=64)
    z, sigma = store._to_charge_vecs(E)
    for i, r in enumerate(rows):
        rid = uuid.uuid4().hex
        ns = r.get("namespace", "none")
        store.meta[rid] = {
            "id": rid, "text": r["text"], "namespace": ns,
            "modality": "code" if ns == "codebase" else "text",
            "tags": [], "metadata": {}, "created": time.time(),
            "z": z[i].astype(np.float32), "sigma": sigma[i].astype(np.float32),
        }
        store.ids.append(rid)
    store._rebuild_field()
    store._sparse_dirty = True
    store.save()
    print("imported:", len(store.ids), "z_dim:", z.shape[1])


if __name__ == "__main__":
    main()
