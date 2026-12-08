"""Training for SpecToSmiles. One stage per call to run(cfg).

    from src.config import Config
    from src.train import run, generate_eval
    run(Config(name="stage1_resampler8"))                       # stage 1: bridge only
    run(cfg.but(name="stage2_lora", stage=2, init_from="stage1_resampler8", lora_targets=(...)))
    generate_eval(cfg, n_spectra=300)                           # 25 candidates per spectrum -> metrics

Everything a run produces lives in models/checkpoints/<cfg.name>/:
    config.json   the exact settings          log.jsonl    training loss / lr every log_every steps
    evals.jsonl   validation losses           last.pt      full state for resuming
    best.pt       trainable weights only      metrics.json final summary (also marks the run as finished)

Re-running a finished run returns its metrics.json; an unfinished run resumes from last.pt.

AI usage: AI used for autocomplete, refactoring, debugging. Difficult or verbose implementations like training loop were AI assisted.
"""
from __future__ import annotations

import functools
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models.spec_to_smiles import MACCS_BITS, build_model
from src import data as D
from src import evaluate as E
from src.config import Config

CKPT_ROOT = Path("models/checkpoints")


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _bridge_kwargs(cfg: Config) -> dict:
    if cfg.bridge == "resampler":
        return {"n_queries": cfg.n_queries}
    if cfg.bridge == "mlp":
        return {"dropout": cfg.proj_dropout}
    return {}


def build_model_from_cfg(cfg: Config, device):
    model, tokenizer = build_model(
        bridge=cfg.bridge, bridge_kwargs=_bridge_kwargs(cfg), encoder_ckpt=cfg.encoder_ckpt,
        decoder=cfg.decoder, decoder_revision=cfg.decoder_revision,
        maccs_dim=MACCS_BITS if cfg.aux_weight > 0 else 0, maccs_hidden=cfg.maccs_hidden,
        maccs_dropout=cfg.maccs_dropout, aux_weight=cfg.aux_weight)
    model = model.to(device)
    n_fixed = model.fix_random_features(cfg.feature_seed)     # deterministic decoder (0 modules = no-op)
    print(f"model built | fixed random-feature modules: {n_fixed} | {model.summary()}")
    return model, tokenizer


def build_data(cfg: Config, model, tokenizer, folds=("train", "val")):
    """Returns ({fold: DataLoader}, pad_id). The test fold is only built if asked for."""
    df = D.load_table(cfg.data_path, stereo=cfg.stereo)
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    cache = D.build_token_cache(df["smiles"].unique(), tokenizer, bos, eos)
    maccs = D.build_maccs_cache(df["smiles"].unique()) if cfg.aux_weight > 0 else None
    pre = D.make_preprocessor(model.encoder)
    aug = D.Augment(cfg.intensity_noise, cfg.peak_dropout, cfg.mz_jitter)
    loaders = D.make_loaders(df, pre, cache, pad_id=pad, batch_size=cfg.batch_size, augment=aug,
                             train_max_len=cfg.train_max_len, maccs_cache=maccs,
                             num_workers=cfg.num_workers, folds=folds)
    return loaders, pad


def fixed_subset(n: int, total: int, seed: int = 0) -> list:
    """The same n indices every time, so every run is compared on the same spectra."""
    return np.random.default_rng(seed).permutation(total)[:min(n, total)].tolist()


def molecule_disjoint_subset(ds, n: int, val_n: int, seed: int = 0) -> list:
    """n spectra of `ds` (the val dataset) whose molecules are absent from the early-stopping subset.

    The early-stopping subset is fixed_subset(val_n, len(ds)), exactly what make_val_loader uses. A molecule is its
    InChIKey first block (connectivity), as in data.check_split, so stereoisomers count as the same molecule.
    Walks a seed-`seed` permutation and keeps every spectrum whose molecule is not in that subset.
    """
    mol = lambda i: ds.inchikey[i][:14]
    es = fixed_subset(val_n, len(ds))
    es_mols = {mol(i) for i in es}
    order = np.random.default_rng(seed).permutation(len(ds)).tolist()
    idx = [i for i in order if mol(i) not in es_mols][:n]
    if len(idx) < n:
        raise ValueError(f"only {len(idx)} spectra have molecules outside the early-stopping subset; asked for {n}")
    overlap = {mol(i) for i in idx} & es_mols
    assert not overlap and not set(idx) & set(es), f"overlap with early-stopping subset: {len(overlap)} molecules"
    return idx


def make_val_loader(loaders, cfg: Config, pad: int) -> DataLoader:
    ds = loaders["val"].dataset
    return DataLoader(Subset(ds, fixed_subset(cfg.val_n, len(ds))), batch_size=cfg.batch_size,
                      shuffle=False, num_workers=2, collate_fn=functools.partial(D.collate, pad_id=pad))


def list_linear_modules(decoder) -> list:
    """Name suffixes of every nn.Linear in the decoder: candidates for cfg.lora_targets."""
    return sorted({n.split(".")[-1] for n, m in decoder.named_modules() if isinstance(m, torch.nn.Linear)})


def apply_lora(model, cfg: Config):
    """Wrap the decoder with LoRA adapters (needs `pip install peft`). Base weights stay frozen."""
    from peft import LoraConfig, get_peft_model
    if not cfg.lora_targets:
        raise ValueError("Stage 2 needs cfg.lora_targets. Linear layer names in this decoder: "
                         f"{list_linear_modules(model.decoder)}")
    lcfg = LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=list(cfg.lora_targets), bias="none")
    model.decoder = get_peft_model(model.decoder, lcfg)
    print("LoRA applied |", model.summary())


def make_optimizer(model, cfg: Config):
    bridge_decay, bridge_plain, other = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("bridge.", "maccs_head.")):
            (bridge_plain if p.ndim == 1 else bridge_decay).append(p)   # no decay on norms/biases
        else:
            other.append(p)                                            # LoRA adapters
    groups = [
        {"params": bridge_decay, "lr": cfg.lr_bridge, "weight_decay": cfg.weight_decay},
        {"params": bridge_plain, "lr": cfg.lr_bridge, "weight_decay": 0.0},
        {"params": other, "lr": cfg.lr_lora, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW([g for g in groups if g["params"]])


def lr_factor(step: int, total: int, warmup: int, min_frac: float) -> float:
    """Linear warmup, then cosine decay to min_frac of the base learning rate."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _save(path: Path, obj):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _append(path: Path, row: dict):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def evaluate_step(model, val_loader, device, alone: float) -> dict:
    c = E.teacher_forced_loss(model, val_loader, device, "correct")
    s = E.teacher_forced_loss(model, val_loader, device, "shuffled")
    return {"val_correct": c, "val_shuffled": s, "gap": s - c, "val_alone": alone}


# --------------------------------------------------------------------------- #
# The training loop
# --------------------------------------------------------------------------- #
def train(cfg: Config, model, train_loader, val_loader, run_dir: Path, device, alone: float) -> dict:
    opt = make_optimizer(model, cfg)
    params = [p for g in opt.param_groups for p in g["params"]]
    steps_per_epoch = max(1, len(train_loader) // cfg.grad_accum)
    total = cfg.max_steps if cfg.max_steps is not None else int(cfg.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, total, cfg.warmup_steps, cfg.min_lr_frac))

    step, best, best_step, bad, elapsed0 = 0, math.inf, 0, 0, 0.0
    last = run_dir / "last.pt"
    if last.exists():                                   # resume (data order restarts at an epoch boundary)
        ck = torch.load(last, map_location="cpu")
        model.load_trainable_state_dict(ck["trainable"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best, best_step, bad = ck["step"], ck["best"], ck["best_step"], ck["bad"]
        elapsed0 = ck.get("elapsed", 0.0)
        print(f"resumed from step {step} ({elapsed0:.1f} min already trained)")

    def batches():
        while True:
            for b in train_loader:
                yield b

    it = batches()
    model.train()                                       # frozen encoder/decoder stay in eval mode
    print(f"training: {total} optimizer steps ({steps_per_epoch}/epoch), "
          f"effective batch {cfg.batch_size * cfg.grad_accum}")
    t0, running, running_aux, stopped_early = time.time() - 60 * elapsed0, [], [], False     # minutes are cumulative over resumes
    while step < total:
        for _ in range(cfg.grad_accum):
            b = next(it)
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg.bf16):
                out = model(b["spec"], b["input_ids"], b["attention_mask"], b["labels"],
                            maccs=b["maccs"] if cfg.aux_weight > 0 else None)
            loss = out.loss                              # with the aux head: lm + aux_weight * maccs
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            (loss / cfg.grad_accum).backward()
            if cfg.aux_weight > 0:                       # log the LM part so runs stay comparable
                running.append(out.lm_loss.item())
                running_aux.append(out.maccs_loss.item())
            else:
                running.append(loss.item())
        torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % cfg.log_every == 0:
            row = {"step": step, "train_loss": float(np.mean(running)),
                   "lr": opt.param_groups[0]["lr"], "minutes": (time.time() - t0) / 60}
            aux_txt = ""
            if running_aux:
                row["maccs_loss"] = float(np.mean(running_aux))
                aux_txt = f" | maccs {row['maccs_loss']:.3f}"
            _append(run_dir / "log.jsonl", row)
            print(f"step {step}/{total} | loss {row['train_loss']:.3f}{aux_txt} | lr {row['lr']:.2e} "
                  f"| {row['minutes']:.1f} min", flush=True)
            running, running_aux = [], []

        if step % cfg.eval_every == 0 or step == total:
            ev = evaluate_step(model, val_loader, device, alone)
            _append(run_dir / "evals.jsonl", {"step": step, **ev})
            print(f"  EVAL step {step}: correct {ev['val_correct']:.3f} | shuffled {ev['val_shuffled']:.3f} "
                  f"| gap {ev['gap']:.3f} | decoder alone {alone:.3f}", flush=True)
            if ev["val_correct"] < best - 1e-4:
                best, best_step, bad = ev["val_correct"], step, 0
                _save(run_dir / "best.pt", {"trainable": model.trainable_state_dict(), "step": step,
                                            "val_loss": best, "config": cfg.to_dict()})
            else:
                bad += 1
            _save(last, {"trainable": model.trainable_state_dict(), "opt": opt.state_dict(),
                         "sched": sched.state_dict(), "step": step, "best": best,
                         "best_step": best_step, "bad": bad, "elapsed": (time.time() - t0) / 60})
            if bad >= cfg.patience:
                print(f"early stopping: no improvement in {cfg.patience} evals")
                stopped_early = True
                break

    return {"steps": step, "total_steps": total, "best_step": best_step, "stopped_early": stopped_early,
            "minutes": (time.time() - t0) / 60}


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def run(cfg: Config, force: bool = False, device=None) -> dict:
    """Train one stage. Returns metrics.json (immediately, if the run already finished)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = CKPT_ROOT / cfg.name
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists() and not force:
        print(f"{cfg.name}: already finished, returning stored metrics")
        return json.loads(metrics_path.read_text())
    run_dir.mkdir(parents=True, exist_ok=True)
    if force:                                           # start over: remove the old state, including stale generations
        for fname in ("last.pt", "best.pt", "metrics.json", "log.jsonl", "evals.jsonl"):
            (run_dir / fname).unlink(missing_ok=True)
        for p_ in run_dir.glob("gen_*"):
            p_.unlink()
    cfg.save(run_dir / "config.json")

    seed_everything(cfg.seed)
    model, tokenizer = build_model_from_cfg(cfg, device)
    loaders, pad = build_data(cfg, model, tokenizer)
    val_loader = make_val_loader(loaders, cfg, pad)

    alone = E.teacher_forced_loss(model, val_loader, device, "alone")      # reference: no spectrum
    print(f"decoder alone, validation loss: {alone:.3f}")

    if cfg.init_from:
        ck = torch.load(CKPT_ROOT / cfg.init_from / "best.pt", map_location="cpu")
        model.load_trainable_state_dict(ck["trainable"])
        print(f"initialised from {cfg.init_from} (step {ck['step']}, val {ck['val_loss']:.3f})")
    if cfg.stage == 2:
        apply_lora(model, cfg)

    result = train(cfg, model, loaders["train"], val_loader, run_dir, device, alone)

    best = torch.load(run_dir / "best.pt", map_location="cpu")        # report the best checkpoint, not the last
    model.load_trainable_state_dict(best["trainable"])
    final = evaluate_step(model, val_loader, device, alone)
    metrics = {"name": cfg.name, "stage": cfg.stage, **result, **{f"best_{k}": v for k, v in final.items()},
               "trainable_M": model.summary()["trainable_M"]}
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


def load_for_eval(cfg: Config, device):
    """Rebuild the model for a finished run and load its best.pt."""
    model, tokenizer = build_model_from_cfg(cfg, device)
    if cfg.stage == 2:
        apply_lora(model, cfg)
    ck = torch.load(CKPT_ROOT / cfg.name / "best.pt", map_location="cpu")
    model.load_trainable_state_dict(ck["trainable"])
    return model.eval(), tokenizer


def generate_eval(cfg: Config, n_spectra: int = 300, n_candidates: int = 25, seed: int = 0,
                  split: str = "val", temperature: float = 1.0, device=None, skip: int = 0,
                  molecule_disjoint: bool = False) -> dict:
    """Sample candidates for a fixed subset of `split`, write them to a jsonl file, score them.

    Use split="val" while developing. split="test" is for the single final model, once.
    skip=cfg.val_n takes the spectra right after the fixed subset used for validation loss and early
    stopping: disjoint by spectrum, but other spectra of the same molecules can be in that subset.
    molecule_disjoint=True (val only) takes spectra whose molecules are absent from the early-stopping subset,
    so nothing in the scored set influenced checkpoint selection. Files are tagged _moldisj<val_n>.
    skip=0 (default) reproduces the original subset, which is contained in that early-stopping subset.
    """
    if molecule_disjoint and (skip or split != "val"):
        raise ValueError("molecule_disjoint=True is for split='val' and replaces skip; pass skip=0")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if split == "test":
        print("NOTE: scoring on the TEST fold. Do this once, for the final configuration only.")
    run_dir = CKPT_ROOT / cfg.name
    model, tokenizer = load_for_eval(cfg, device)
    loaders, _ = build_data(cfg, model, tokenizer, folds=(split,))
    ds = loaders[split].dataset
    if skip + n_spectra > len(ds):
        raise ValueError(f"skip={skip} + n_spectra={n_spectra} exceeds the {len(ds)} spectra in '{split}'")
    if molecule_disjoint:
        idx = molecule_disjoint_subset(ds, n_spectra, cfg.val_n, seed)
    else:
        idx = fixed_subset(skip + n_spectra, len(ds), seed)[skip:]   # same ordering as make_val_loader for seed=0
    torch.manual_seed(seed)
    tag = "" if temperature == 1.0 else f"_T{temperature}"      # different temperatures never share a file
    tag += f"_skip{skip}" if skip else ""                       # nor do different spectrum subsets
    tag += f"_moldisj{cfg.val_n}" if molecule_disjoint else ""
    out = run_dir / f"gen_{split}{tag}.jsonl"
    E.generate_file(model, tokenizer, ds, idx, out, device, n=n_candidates, temperature=temperature)
    df, summary = E.score_file(out)
    df.to_csv(run_dir / f"gen_{split}{tag}_scores.csv", index=False)
    (run_dir / f"gen_{split}{tag}_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary