"""Training loop: AdamW, warm-up + cosine decay, clipping, checkpointing.

    python -m src.train --config configs/tiny.json \
        --data data/sample/bengali_sample.txt --out artifacts/tiny

Full proposal model (needs a real corpus + GPU for sensible speed):
    python -m src.train --config configs/default.json \
        --data data/processed --out artifacts/default
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import Config
from .data import corpus_stats, load_splits
from .model import BornoBoononGPT
from .tokenizer import BPETokenizer


def get_lr(step: int, cfg: Config) -> float:
    """Linear warm-up, then cosine decay to min_lr_ratio * learning_rate."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    progress = min(1.0, progress)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    floor = cfg.min_lr_ratio
    return cfg.learning_rate * (floor + (1.0 - floor) * cosine)


def encode_documents(tokenizer: BPETokenizer, documents: list[str]) -> np.ndarray:
    ids: list[int] = []
    for doc in documents:
        ids.extend(tokenizer.encode(doc, add_bos=True, add_eos=True))
    return np.array(ids, dtype=np.int64)


def get_batch(data: np.ndarray, cfg: Config, device, generator=None):
    starts = torch.randint(len(data) - cfg.context_length - 1, (cfg.batch_size,),
                           generator=generator)
    x = torch.stack([torch.from_numpy(data[s:s + cfg.context_length]) for s in starts])
    y = torch.stack([torch.from_numpy(data[s + 1:s + cfg.context_length + 1]) for s in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, data: np.ndarray, cfg: Config, device) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(cfg.seed)
    losses = []
    for _ in range(cfg.eval_batches):
        x, y = get_batch(data, cfg, device, generator=gen)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(path: Path, model, optimizer, cfg: Config, step: int, val_loss: float):
    torch.save({
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer else None,
        "config": cfg.to_dict(),
        "step": step,
        "val_loss": val_loss,
    }, path)


def train(cfg: Config, data_path: str, out_dir: str,
          tokenizer_path: str | None = None, resume: str | None = None,
          device_name: str | None = None, log=print) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_docs, val_docs, test_docs = load_splits(data_path, seed=cfg.seed)
    if tokenizer_path and Path(tokenizer_path).exists():
        tokenizer = BPETokenizer.load(tokenizer_path)
        log(f"Loaded tokenizer: vocab {tokenizer.vocab_size}")
    else:
        log(f"Training byte-level BPE tokenizer (target vocab {cfg.vocab_size}) ...")
        tokenizer = BPETokenizer.train(train_docs, cfg.vocab_size)
        log(f"Tokenizer done: vocab {tokenizer.vocab_size}")
    tokenizer.save(out / "tokenizer.json")
    cfg.vocab_size = tokenizer.vocab_size  # model must match the real vocab

    train_ids = encode_documents(tokenizer, train_docs)
    val_ids = encode_documents(tokenizer, val_docs)
    if len(train_ids) <= cfg.context_length + 1:
        raise ValueError("Training corpus is smaller than one context window; add more text.")
    stats = {"train": corpus_stats(train_docs), "val": corpus_stats(val_docs),
             "test": corpus_stats(test_docs),
             "train_tokens": int(len(train_ids)), "val_tokens": int(len(val_ids))}
    (out / "data_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                         encoding="utf-8")
    log(f"Tokens: train {len(train_ids):,} | val {len(val_ids):,} | device {device}")

    model = BornoBoononGPT(cfg).to(device)
    log(f"Model parameters: {model.count_parameters():,} "
        f"({cfg.n_layers} layers, d_model {cfg.d_model}, {cfg.n_heads} heads)")
    # AdamW: weight decay only on matrices, not on biases / norm gains.
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.learning_rate, betas=(0.9, 0.95))
    start_step = 0
    if resume:
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        if ckpt.get("optimizer_state"):
            optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt.get("step", 0))
        log(f"Resumed from {resume} at step {start_step}")

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history_path = out / "history.jsonl"
    best_val, bad_evals, started = float("inf"), 0, time.time()
    model.train()
    for step in range(start_step, cfg.max_steps):
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_ids, cfg, device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if (step + 1) % cfg.eval_interval == 0 or step == cfg.max_steps - 1:
            val_loss = estimate_loss(model, val_ids, cfg, device)
            train_loss = estimate_loss(model, train_ids, cfg, device)
            record = {"step": step + 1, "lr": lr, "train_loss": train_loss,
                      "val_loss": val_loss, "val_perplexity": math.exp(val_loss),
                      "elapsed_sec": round(time.time() - started, 1)}
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
            log(f"step {step + 1:>6} | train {train_loss:.4f} | val {val_loss:.4f} "
                f"| val ppl {math.exp(val_loss):.2f} | lr {lr:.2e}")
            if val_loss < best_val:
                best_val, bad_evals = val_loss, 0
                save_checkpoint(out / "best.pt", model, optimizer, cfg, step + 1, val_loss)
            else:
                bad_evals += 1
                if cfg.patience and bad_evals >= cfg.patience:
                    log(f"Early stopping: no val improvement for {bad_evals} evals.")
                    break
        if (step + 1) % cfg.checkpoint_interval == 0:
            save_checkpoint(out / "last.pt", model, optimizer, cfg, step + 1, best_val)

    save_checkpoint(out / "last.pt", model, optimizer, cfg, cfg.max_steps, best_val)
    if not (out / "best.pt").exists():
        save_checkpoint(out / "best.pt", model, optimizer, cfg, cfg.max_steps, best_val)
    metrics = {"best_val_loss": best_val, "best_val_perplexity": math.exp(best_val),
               "parameters": model.count_parameters(), "vocab_size": cfg.vocab_size,
               "device": str(device), "train_tokens": int(len(train_ids)),
               "seconds": round(time.time() - started, 1)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    log(f"Done. Best val loss {best_val:.4f} (ppl {math.exp(best_val):.2f}) -> {out}/best.pt")
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description="Train BornoBoonon")
    ap.add_argument("--config", default="configs/tiny.json")
    ap.add_argument("--data", default="data/sample/bengali_sample.txt")
    ap.add_argument("--out", default="artifacts/tiny")
    ap.add_argument("--tokenizer", default=None, help="existing tokenizer.json (optional)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default=None, help="cpu / cuda (default: auto)")
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()
    cfg = Config.from_json(args.config)
    if args.max_steps:
        cfg.max_steps = args.max_steps
    train(cfg, args.data, args.out, args.tokenizer, args.resume, args.device)


if __name__ == "__main__":
    main()
