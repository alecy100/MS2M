"""Run configuration. One Config = one training run; variants are cfg.but(field=value).

Configs are plain JSON on disk (models/configs/*.json) and are copied next to every run's
checkpoints, so any result can be traced back to the exact settings that produced it.

AI usage: AI used for refactoring.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Config:
    name: str = "stage1_resampler8"
    stage: int = 1                      # 1 = bridge only; 2 = bridge + LoRA on the decoder
    init_from: str | None = None        # run name whose best.pt initialises the bridge (stage 2)

    # --- model ---
    bridge: str = "resampler"           # "resampler" | "mlp"
    n_queries: int = 8                  # resampler prefix length
    proj_dropout: float = 0.1           # MLP bridge only
    decoder: str = "gpmolformer"
    decoder_revision: str = "6eca879581e2302b4e1ab07bb02908636bddb4a2"   # pins weights AND remote code
    encoder_ckpt: str = "ssl_model.ckpt"
    feature_seed: int = 0               # seed for the decoder's fixed random attention features

    # --- auxiliary MACCS head (interpretability + regulariser for the bridge) ---
    aux_weight: float = 0.0             # 0 = no head; >0 = add aux_weight * MACCS BCE to the training loss
    maccs_hidden: int = 512
    maccs_dropout: float = 0.1

    # --- LoRA (stage 2) ---
    lora_targets: tuple = ()            # module-name suffixes, e.g. ("query", "value"); see list_linear_modules
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0

    # --- optimisation ---
    epochs: float = 3.0
    max_steps: int | None = None        # optimizer steps; overrides epochs (useful for quick tests)
    batch_size: int = 16                # micro-batch; effective batch = batch_size * grad_accum
    grad_accum: int = 2
    lr_bridge: float = 3e-4
    lr_lora: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    min_lr_frac: float = 0.1
    clip: float = 1.0
    bf16: bool = False                  # untested with the fallback attention: measure before relying on it

    # --- spectrum augmentation (raw peaks, train only) ---
    intensity_noise: float = 0.02
    peak_dropout: float = 0.05
    mz_jitter: float = 0.005

    # --- data ---
    data_path: str = "data/MassSpecGym1_5.tsv"
    stereo: str = "keep"                # GP-MoLFormer's vocabulary covers E/Z marks
    train_max_len: int | None = 128
    num_workers: int = 4

    # --- monitoring ---
    log_every: int = 50                 # optimizer steps
    eval_every: int = 1000              # optimizer steps; also the checkpoint interval
    val_n: int = 1500                   # fixed validation subset for the periodic losses
    patience: int = 4                   # evals without improvement before stopping
    seed: int = 0

    def but(self, **kw) -> "Config":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path) -> "Config":
        d = json.loads(Path(path).read_text())
        d["lora_targets"] = tuple(d.get("lora_targets", ()))
        return cls(**d)           # unknown keys raise, which catches typos in config files