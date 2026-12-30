"""Configuration for BornoBoonon model and training."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Config:
    # Model (defaults follow the project proposal)
    vocab_size: int = 8000
    context_length: int = 256
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    dropout: float = 0.1
    # Training
    batch_size: int = 32
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    max_steps: int = 20000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_batches: int = 20
    checkpoint_interval: int = 1000
    patience: int = 8  # eval rounds without improvement before stopping; 0 = off
    seed: int = 42

    def validate(self) -> "Config":
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.vocab_size < 259:
            raise ValueError("vocab_size must be at least 259 (3 specials + 256 bytes)")
        if self.context_length < 2 or self.n_layers < 1:
            raise ValueError("context_length >= 2 and n_layers >= 1 required")
        return self

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**data).validate()

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known}).validate()

    def to_dict(self) -> dict:
        return asdict(self)
