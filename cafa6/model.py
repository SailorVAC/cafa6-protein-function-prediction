"""Frozen ESM-2 representations and a supervised multilabel head."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, AutoTokenizer

MODEL_ID = "facebook/esm2_t6_8M_UR50D"
MODEL_REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"


class EmbeddingModel:
    def __init__(self, device, token_budget=8192):
        self.device = torch.device(device)
        self.token_budget = token_budget
        self.dtype = torch.float32
        if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            self.dtype = torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self.encoder = AutoModel.from_pretrained(
            MODEL_ID,
            revision=MODEL_REVISION,
            use_safetensors=True,
            add_pooling_layer=False,
            dtype=self.dtype,
            attn_implementation="sdpa",
        ).to(self.device).eval()

    @torch.inference_mode()
    def encode(self, sequences, progress=False):
        features = np.empty((len(sequences), self.encoder.config.hidden_size), dtype=np.float32)
        ordered = sorted(range(len(sequences)), key=lambda index: len(sequences[index]), reverse=True)
        start = 0
        report_at = 2000
        while start < len(ordered):
            length = len(sequences[ordered[start]]) + 2
            batch_size = max(1, min(128, self.token_budget // length))
            indices = ordered[start:start + batch_size]
            batch = self.tokenizer(
                [sequences[index] for index in indices],
                padding=True,
                return_tensors="pt",
                return_special_tokens_mask=True,
            ).to(self.device)
            special = batch.pop("special_tokens_mask").bool()
            residues = batch.attention_mask.bool() & ~special
            layer = self.encoder(**batch).last_hidden_state
            pooled = (layer.float() * residues.unsqueeze(-1)).sum(dim=1)
            pooled /= residues.sum(dim=1, keepdim=True).clamp_min(1)
            features[indices] = pooled.cpu().numpy()
            start += len(indices)
            if progress and (start >= report_at or start == len(ordered)):
                print(f"ESM-2 embeddings {start:,}/{len(ordered):,}", flush=True)
                report_at = start + 2000
        return features


def embeddings(sequences, directory, device, token_budget):
    digest = hashlib.sha256()
    digest.update(f"{MODEL_REVISION}/{device}/{token_budget}/mean-residues-v1".encode())
    for sequence in sequences:
        digest.update(sequence.encode("ascii"))
        digest.update(b"\n")
    path = Path(directory) / f"embeddings-{digest.hexdigest()[:20]}.npy"
    if path.exists():
        print(f"Using cached embeddings from {path}", flush=True)
        return np.load(path, allow_pickle=False)
    model = EmbeddingModel(device, token_budget)
    result = model.encode(sequences, progress=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".part").open("wb") as output:
        np.save(output, result, allow_pickle=False)
    path.with_suffix(".part").replace(path)
    return result


class MultilabelHead(nn.Module):
    def __init__(self, feature_count, label_count):
        super().__init__()
        self.register_buffer("mean", torch.zeros(feature_count))
        self.register_buffer("scale", torch.ones(feature_count))
        self.layers = nn.Sequential(
            nn.Linear(feature_count, 512), nn.GELU(), nn.Dropout(0.20),
            nn.Linear(512, label_count),
        )

    def forward(self, features):
        return self.layers((features - self.mean) / self.scale)


def fit(features, labels, splits, *, epochs, seed, device):
    torch.manual_seed(seed)
    x = torch.from_numpy(features).to(device)
    y = torch.from_numpy(labels).to(device)
    train = torch.tensor(splits["train"], device=device)
    dev = torch.tensor(splits["dev"], device=device)
    head = MultilabelHead(x.shape[1], y.shape[1]).to(device)
    with torch.no_grad():
        head.mean.copy_(x[train].mean(dim=0))
        head.scale.copy_(x[train].std(dim=0).clamp_min(1e-5))
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    loss_function = nn.BCEWithLogitsLoss()
    history = []
    best_loss = float("inf")
    best_state = None
    batch_size = 256
    for epoch in range(1, epochs + 1):
        head.train()
        train_loss = torch.zeros((), device=device)
        order = train[torch.randperm(len(train), device=device)]
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(head(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
            train_loss += loss.detach() * len(indices)
        head.eval()
        with torch.inference_mode():
            dev_loss = loss_function(head(x[dev]), y[dev]).item()
        history.append({"epoch": epoch, "train_bce": train_loss.item() / len(train), "dev_bce": dev_loss})
        print(f"Epoch {epoch:02d}/{epochs}: dev BCE {dev_loss:.5f}", flush=True)
        if dev_loss < best_loss:
            best_loss = dev_loss
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head, history


@torch.inference_mode()
def probabilities(head, features):
    head.eval()
    device = head.mean.device
    x = torch.from_numpy(features)
    return torch.cat([head(batch.to(device)).sigmoid().cpu() for batch in x.split(512)]).numpy()


def save_head(head, vocabulary, thresholds, max_length, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    save_file({key: tensor.cpu().contiguous() for key, tensor in head.state_dict().items()},
              destination / "head.safetensors")
    metadata = {
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "max_length": max_length, "features": len(head.mean),
        "terms": vocabulary, "thresholds": thresholds,
    }
    (destination / "head.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def load_head(directory, device):
    directory = Path(directory)
    metadata = json.loads((directory / "head.json").read_text(encoding="utf-8"))
    if (metadata["model_id"], metadata["model_revision"]) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("Checkpoint ESM-2 revision does not match the installed pipeline")
    head = MultilabelHead(metadata["features"], len(metadata["terms"])).to(device)
    head.load_state_dict(load_file(directory / "head.safetensors"))
    return head.eval(), metadata
