"""Text completion: load a checkpoint and continue a Bengali prompt.

    python -m src.generate --checkpoint artifacts/demo/checkpoint.pt \
        --prompt "বাংলা ভাষা" --max-new-tokens 80 --temperature 0.8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .config import Config
from .model import BornoBoononGPT
from .tokenizer import BOS_ID, EOS_ID, BPETokenizer


def load_model(checkpoint: str, tokenizer_path: str | None = None,
               device_name: str | None = None):
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = Config.from_dict(ckpt["config"])
    model = BornoBoononGPT(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    if tokenizer_path is None:
        candidate = Path(checkpoint).parent / "tokenizer.json"
        tokenizer_path = str(candidate)
    tokenizer = BPETokenizer.load(tokenizer_path)
    return model, tokenizer, device


def complete_text(model, tokenizer, device, prompt: str, max_new_tokens: int = 80,
                  temperature: float = 0.8, top_k: int | None = 40,
                  top_p: float | None = None, seed: int | None = None) -> str:
    if seed is not None:
        torch.manual_seed(seed)
    ids = [BOS_ID] + tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens, temperature=temperature,
                         top_k=top_k, top_p=top_p, eos_id=EOS_ID)
    return tokenizer.decode(out[0].tolist())


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Bengali text with BornoBoonon")
    ap.add_argument("--checkpoint", default="artifacts/demo/checkpoint.pt")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--prompt", default="বাংলা ভাষা")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    model, tokenizer, device = load_model(args.checkpoint, args.tokenizer, args.device)
    print(complete_text(model, tokenizer, device, args.prompt, args.max_new_tokens,
                        args.temperature, args.top_k, args.top_p, args.seed))


if __name__ == "__main__":
    main()
