"""CPU training, held-out evaluation and request-level prediction."""

import math
import random
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import Vocab, batches, fit_vocab, pack, read, sizes
from .metrics import report
from .model import Config, UniMixer


@torch.inference_mode()
def evaluate(model: UniMixer, vocab: Vocab, rows: list[dict], batch_size: int = 32) -> dict:
    model.eval()
    scores, labels = [], []
    cfg = model.cfg
    for chunk in batches(rows, batch_size):
        inputs = pack(chunk, vocab, cfg.history, cfg.tasks)
        scores.append(model(inputs))
        labels.append(inputs["labels"])
    return report(torch.cat(scores), torch.cat(labels), cfg.tasks)


@torch.inference_mode()
def predict(
    model: UniMixer, vocab: Vocab, rows: list[dict], batch_size: int = 32
) -> list[dict]:
    model.eval()
    cfg = model.cfg
    results = []
    for chunk in batches(rows, batch_size):
        logits = model(pack(chunk, vocab, cfg.history))
        if not torch.isfinite(logits).all():
            raise ValueError("non-finite predictions")
        probabilities = iter(logits.sigmoid().tolist())
        for row in chunk:
            items = []
            for candidate in row["candidates"]:
                scores = dict(zip(cfg.tasks, next(probabilities), strict=True))
                items.append({"video": candidate["video"], "probabilities": scores})
            results.append({"request": row["request"], "candidates": items})
    return results


def load_checkpoint(path: Path) -> tuple[UniMixer, Vocab]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != 1:
        raise ValueError("unsupported checkpoint format")
    vocab = state["vocab"]
    model = UniMixer(Config(**state["config"]), sizes(vocab))
    model.load_state_dict(state["model"], strict=True)
    return model.eval(), vocab


def train(
    cfg: Config,
    data: Path,
    checkpoint: Path,
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 0.003,
    seed: int = 17,
) -> list[dict]:
    if epochs < 1 or lr <= 0 or not math.isfinite(lr):
        raise ValueError("positive epochs and a finite positive learning rate required")
    train_set = read(data / "train.jsonl", cfg.tasks)
    valid_set = read(data / "valid.jsonl", cfg.tasks)
    if max(r["time"] for r in train_set) >= min(r["time"] for r in valid_set):
        raise ValueError("training must precede validation")
    if {r["request"] for r in train_set}.intersection(r["request"] for r in valid_set):
        raise ValueError("request overlap across splits")
    vocab = fit_vocab(train_set)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = UniMixer(cfg, sizes(vocab))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best = math.inf
    results = []
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for rows in batches(train_set, batch_size, rng):
            batch = pack(rows, vocab, cfg.history, cfg.tasks)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(batch), batch["labels"])
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            n = len(batch["owner"])
            total += loss.detach().item() * n
            count += n
        valid = evaluate(model, vocab, valid_set, batch_size)
        selected = valid["log_loss"] < best
        if selected:
            best = valid["log_loss"]
            state = {
                "version": 1,
                "config": asdict(cfg),
                "vocab": vocab,
                "model": model.state_dict(),
                "epoch": epoch,
                "valid": valid,
                "training": {
                    "seed": seed,
                    "lr": lr,
                    "batch_size": batch_size,
                    "epochs": epochs,
                },
            }
            temp = checkpoint.with_name(checkpoint.name + ".tmp")
            torch.save(state, temp)
            temp.replace(checkpoint)
        results.append(
            {"epoch": epoch, "train_log_loss": total / count, "valid": valid, "saved": selected}
        )
    return results
