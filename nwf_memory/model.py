import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config


class EncoderRegistry:
    """modality -> pretrained encoder -> e (input embedding). Frozen backbone; trainable part is the NWF head."""

    def __init__(self, device="cpu"):
        self.device = device
        self._models = {}

    def _load(self, modality):
        key = modality if modality in config.ENCODERS else config.DEFAULT_MODALITY
        cfg = config.ENCODERS[key]
        if not cfg.get("installed", True):
            raise NotImplementedError(
                f"modality '{key}' not installed yet (kind={cfg.get('kind')}); set installed=true and add a loader")
        if key not in self._models:
            kind = cfg.get("kind", "sentence_transformer")
            if kind == "sentence_transformer":
                from sentence_transformers import SentenceTransformer
                model_id = cfg["model"]
                path = cfg.get("path")
                if path:
                    if not os.path.isdir(path):
                        raise FileNotFoundError(f"encoder weights not found at {path}")
                    model_id = path
                m = SentenceTransformer(model_id, device=self.device,
                                        model_kwargs={"torch_dtype": torch.float16})
                if str(self.device).startswith("cuda"):
                    m = m.half()
                self._models[key] = m
            elif kind == "whisper":
                raise NotImplementedError("whisper loader not implemented yet")
            elif kind == "clip":
                from transformers import CLIPModel, CLIPProcessor
                path = cfg.get("path") or cfg["model"]
                local_only = os.path.isdir(path)
                if not local_only:
                    raise FileNotFoundError(
                        f"CLIP weights not found at {path}; copy a snapshot to models/clip")
                m = CLIPModel.from_pretrained(path, local_files_only=True).to(self.device).eval()
                p = CLIPProcessor.from_pretrained(path, local_files_only=True)
                self._models[key] = {"model": m, "processor": p}
            else:
                raise ValueError(f"unknown encoder kind: {kind}")
        return key, self._models[key]

    def _load_clip(self, modality="image"):
        key, model = self._load(modality)
        if not isinstance(model, dict) or "processor" not in model:
            raise ValueError(f"encoder '{key}' is not a CLIP model")
        return key, model["model"], model["processor"]

    def encode(self, texts, modality="text", kind="passage", batch_size=32):
        if isinstance(texts, str):
            texts = [texts]
        key, model = self._load(modality)
        cfg = config.ENCODERS[key]
        if cfg.get("kind") == "clip":
            _, clip, processor = self._load_clip(modality)
            inputs = processor(text=[str(t) for t in texts], return_tensors="pt",
                               padding=True, truncation=True, max_length=77)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                f = clip.get_text_features(**inputs)
            f = f.pooler_output if hasattr(f, "pooler_output") else f
            f = F.normalize(f, dim=-1)
            return f.cpu().numpy().astype(np.float32)
        prefix = cfg["query_prefix"] if kind == "query" else cfg["passage_prefix"]
        if prefix:
            texts = [prefix + t for t in texts]
        return model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                            normalize_embeddings=False, show_progress_bar=False).astype(np.float32)

    def encode_images(self, images, modality="image", batch_size=16):
        """images: PIL.Image objects. Returns L2-normalised CLIP image embeddings."""
        _, clip, processor = self._load_clip(modality)
        if not isinstance(images, (list, tuple)):
            images = [images]
        out = []
        for start in range(0, len(images), batch_size):
            chunk = images[start:start + batch_size]
            inputs = processor(images=chunk, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                f = clip.get_image_features(**inputs)
            f = f.pooler_output if hasattr(f, "pooler_output") else f
            f = F.normalize(f, dim=-1)
            out.append(f.cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, config.ENCODERS["image"]["dim"]), np.float32)

    def input_dim(self, modality="text"):
        key = modality if modality in config.ENCODERS else config.DEFAULT_MODALITY
        return config.ENCODERS[key]["dim"]


class Decoder(nn.Module):
    def __init__(self, z_dim, out_dim, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z):
        return self.net(z)


class NWFModel(nn.Module):
    """Amortized NWF with an ENSEMBLE of mu-heads.
    z = mean(z_i); Sigma = std(z_i) across heads (epistemic disagreement)."""

    def __init__(self, in_dim, z_dim, ensemble=5, dropout=0.1):
        super().__init__()
        self.in_dim = in_dim
        self.z_dim = z_dim
        self.ensemble = ensemble
        self.dropout = dropout
        self.heads = nn.ModuleList([nn.Linear(in_dim, z_dim) for _ in range(ensemble)])
        self.decoder = Decoder(z_dim, in_dim)

    def encode(self, e):
        zs = []
        for h in self.heads:
            ei = F.dropout(e, self.dropout, self.training)
            zs.append(h(ei))
        zs = torch.stack(zs, dim=1)          # (B, K, z)
        z_mean = zs.mean(dim=1)              # (B, z)
        sigma = zs.std(dim=1)               # (B, z) ensemble disagreement
        return z_mean, sigma, zs

    def forward(self, e):
        z_mean, sigma, zs = self.encode(e)
        e_hat = self.decoder(z_mean)
        return e_hat, z_mean, sigma, zs

    def save(self, path):
        torch.save({"in_dim": self.in_dim, "z_dim": self.z_dim, "ensemble": self.ensemble,
                    "state": self.state_dict()}, path)

    @staticmethod
    def load(path, device="cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        m = NWFModel(ckpt["in_dim"], ckpt["z_dim"], ckpt.get("ensemble", 5)).to(device)
        m.load_state_dict(ckpt["state"])
        m.eval()
        return m
