#!/usr/bin/env python3
"""Train the amortized NWF head with an ENSEMBLE of mu-heads.

z = mean(z_i), Sigma = std(z_i) across heads (epistemic disagreement).
Loss = lam_rec*MSE(decoder(z),e) + lam_geo*geometry(cos(z),cos(e))
     + lam_cons*consistency(heads -> consensus) + lam_div*relu(target - sigma.mean())
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from . import config
from .model import EncoderRegistry, NWFModel


def set_seed(s=0):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(config.DATA_DIR, "memories.jsonl"))
    ap.add_argument("--out", default=os.path.join(config.MODEL_DIR, "nwf_head.pt"))
    ap.add_argument("--z", type=int, default=config.Z_DIM)
    ap.add_argument("--ensemble", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam-rec", type=float, default=1.0)
    ap.add_argument("--lam-geo", type=float, default=1.0)
    ap.add_argument("--lam-cons", type=float, default=0.1)
    ap.add_argument("--lam-div", type=float, default=0.9)
    ap.add_argument("--sigma-target", type=float, default=0.05)
    args = ap.parse_args()

    set_seed()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    rows = load_jsonl(args.data)
    texts = [r["text"] for r in rows]
    print(f"records: {len(rows)}")

    cache = os.path.join(config.DATA_DIR, "emb_e5.npy")
    if os.path.exists(cache) and np.load(cache).shape[0] == len(texts):
        E = np.load(cache)
    else:
        reg = EncoderRegistry(device=device)
        E = reg.encode(texts, modality="text", kind="passage")
        np.save(cache, E)
    E = torch.tensor(E, dtype=torch.float32, device=device)
    print("embeddings:", tuple(E.shape))

    model = NWFModel(E.shape[1], args.z, ensemble=args.ensemble).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n = E.shape[0]

    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        agg = []
        for i in range(0, n, args.batch):
            e = E[perm[i:i + args.batch]]
            e_hat, z_mean, sigma, zs = model(e)
            rec = F.mse_loss(e_hat, e)
            en = F.normalize(e, dim=1)
            zmn = F.normalize(z_mean, dim=1)
            geo = F.mse_loss(zmn @ zmn.t(), (en @ en.t()).detach())
            cons = ((zs - z_mean.detach().unsqueeze(1)) ** 2).mean()
            div = torch.relu(args.sigma_target - sigma.mean())
            loss = args.lam_rec * rec + args.lam_geo * geo + args.lam_cons * cons + args.lam_div * div
            opt.zero_grad()
            loss.backward()
            opt.step()
            agg.append((loss.item(), rec.item(), float(geo.detach()), float(sigma.mean().detach())))
        if ep % 10 == 0 or ep == args.epochs - 1:
            a = np.mean(agg, axis=0)
            print(f"epoch {ep:03d} loss={a[0]:.4f} rec={a[1]:.4f} geo={a[2]:.4f} sigma={a[3]:.4f}")

    model.eval()
    model.save(args.out)
    with torch.no_grad():
        z_mean, sigma, _ = model.encode(E)
        sigma = sigma.cpu().numpy()
        z_mean = z_mean.cpu().numpy()
    stats = {
        "records": n, "in_dim": int(E.shape[1]), "z_dim": args.z, "ensemble": args.ensemble,
        "sigma_mean": float(sigma.mean()),
        "sigma_std_obj": float(sigma.mean(axis=1).std()),
        "sigma_std_dim": float(sigma.std(axis=0).mean()),
        "model_path": args.out,
    }
    json.dump(stats, open(os.path.join(config.MODEL_DIR, "train_stats.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
