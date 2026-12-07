# CLAUDE.md

Project context and working agreements for **SpecToSmiles**: de novo generation of SMILES strings from tandem mass spectra (MassSpecGym). This is also a class project graded against a rubric (see "Course rubric").

## Architecture

```
spectrum (61, 2) -> DreaMS encoder (frozen) -> bridge -> prefix vectors -> GP-MoLFormer decoder -> SMILES
                                                 |
                                                 +-> optional MACCS head (auxiliary, trains the bridge)
```

- **Encoder:** pretrained DreaMS (`ssl_model.ckpt`), always frozen.
- **Bridge** (`cfg.bridge`): `"mlp"` (one prefix vector per peak) or `"resampler"` (Perceiver/Q-Former-style, `n_queries` learned queries cross-attending to peaks; 2 layers, 8 heads). It is not a true Q-Former, so say how it differs when presenting. Every bridge exposes `out_norm`, and the model initialises its scale to the decoder's token-embedding std.
- **Decoder:** GP-MoLFormer (`ibm-research/GP-MoLFormer-Uniq`), pinned by `decoder_revision` (pins weights and remote code). Frozen in stage 1; LoRA adapters in stage 2 (peft).
- **Conditioning:** prefix conditioning. Prefix vectors are concatenated with token embeddings and passed as `inputs_embeds`.
- **Auxiliary head** (`aux_weight > 0`): `MACCSHead` predicts 166 MACCS bits (bit 0 dropped) from the masked mean of the bridge output. It is attached to the bridge output, not the encoder output, because the encoder is frozen and a head there would never influence the bridge.

## Repo layout (convention: everything under `src/` except the model file)

```
models/spec_to_smiles.py      model, bridges, MACCSHead, build_model, encoder/decoder loaders
models/configs/*.json         one JSON per run (plain Config, saved to disk)
models/checkpoints/<name>/    config.json, log.jsonl, evals.jsonl, last.pt, best.pt, metrics.json, gen_*
src/config.py                 frozen dataclass Config; variants via cfg.but(field=value)
src/data.py                   table loading, augmentation, tokenization cache, MACCS cache, dataset/collate
src/train.py                  run(cfg), generate_eval(cfg), optimizer/LR schedule, resume
src/evaluate.py               SMILES metrics, teacher-forced loss, sampling, scoring, signal_vs_null, compare_signal
src/run.py                    CLI entry point
notebooks/                    00 smoke test, 01 train stages, 02 stage-2 LoRA (one notebook per rubric item going forward)
```

## Commands

```bash
python -m src.run --config models/configs/stage1_resampler8.json
python -m src.run --config models/configs/stage1_resampler8.json --generate 300   # 25 candidates for 300 val spectra
python -m src.run --config <path> --force                                         # retrain from scratch
```

Python API: `run(cfg)`, `generate_eval(cfg, n_spectra=300, temperature=1.0, split="val")`.

- A finished run (has `metrics.json`) returns its stored metrics. An unfinished run resumes from `last.pt`.
- Stage 2 needs `init_from=<stage-1 run name>` and non-empty `lora_targets` (use `list_linear_modules(model.decoder)` to see candidates).
- If stage 1 used the MACCS head, stage 2 must too. A head-less checkpoint loaded into an aux run leaves the head randomly initialised without error.

## Conventions and gotchas (do not break these)

- **Configs are the source of truth.** Every result must be reproducible from `config.json` in its checkpoint folder. `Config.load` rejects unknown keys on purpose. Add new knobs as `Config` fields with defaults that preserve old behaviour (e.g. `aux_weight=0.0`).
- **Augmentation runs on raw peaks, before `SpectrumPreprocessor`.** DreaMS reads m/z == 0 as padding, so nothing may touch the padded rows afterwards.
- **Pad id equals EOS id for this tokenizer.** Labels are masked by attention mask, never by id. BOS is not predicted.
- **`model.forward` returns logits in packed order** (real positions first). Use the returned `.loss`, never re-derive loss from logits.
- **Validation loss is always pure LM loss.** The MACCS term is added only when targets are passed (training). Keep it that way so runs with and without the head stay comparable. `train_loss` in `log.jsonl` is the LM part; `maccs_loss` is logged separately.
- **GP-MoLFormer's random features:** call `fix_random_features(cfg.feature_seed)` (done in `build_model_from_cfg`) or outputs are nondeterministic. `gen_use_cache=False` for this decoder, and `sample_candidates` is a custom loop without KV cache.
- **Optimizer groups:** parameters named `bridge.*` and `maccs_head.*` use `lr_bridge` (no decay on 1-D params); everything else (LoRA) uses `lr_lora`.
- **Frozen parts stay in eval mode** inside `model.train()`. If the decoder is ever unfrozen directly, call `set_frozen(True, False)`.
- **The test fold is for the single final model, once.** Use `split="val"` while developing.
- `bf16` is untested with the fallback attention; leave it off unless measured.
- `train_max_len=128` applies to train only; generation caps at `max_new=140`; never drop validation/test samples.
- `data.load_table` defaults to `stereo="no_ez"` but `Config` defaults to `"keep"`. Training always passes the config value, so this only matters for direct calls.
- `make_loaders` supports `train_exclude`, but `build_data` does not pass it.

## Evaluation notes

- Metrics: validity, connectivity-match and full-InChIKey top-k (1/5/10/25), MRR, Tanimoto (top-1, best). Ranking of sampled candidates is by sample count, then best log-prob, then first appearance. That is a design choice, so state it in write-ups.
- Generation is expensive and resumable (jsonl). Generate once, then re-score freely.
- **Generate on molecules disjoint from early stopping:** `generate_eval(cfg, ..., molecule_disjoint=True)`. Validation loss and early stopping use `fixed_subset(val_n)` (the first 1,500 val spectra of a seed-0 permutation; 875 molecules). Val has about 6 spectra per molecule, so disjoint *spectra* are not enough: with `skip=cfg.val_n` (the next 300 spectra in that order; files tagged `_skip<N>`), 176 of the 300 share their molecule (InChIKey) with the early-stopping subset. `molecule_disjoint=True` keeps only spectra whose molecule is absent from that subset (verified 0 overlap by InChIKey and SMILES; 7,726 of 19,429 val spectra qualify), asserts it at selection time, and tags files `_moldisj<val_n>` (e.g. `gen_val_T0.7_moldisj1500.jsonl`). Caveat: molecules with many spectra are more likely to be in the early-stopping subset, so this set leans toward molecules with fewer spectra. The Ablation 1 notebooks were written with `skip=cfg.val_n`; their molecule-disjoint generations are a separate step. The default `skip=0` reproduces the old subset (fully inside the early-stopping subset) and is still what the CLI `--generate` uses; older `gen_val*.jsonl` files without a tag were made that way.
- `signal_vs_null` and `compare_signal` use mismatched spectrum-molecule pairings plus bootstrap CIs over spectra to separate spectrum-dependent gain from generic gain. The CI does not cover run-to-run training variance (one seed per config unless more are run).
- Define "best" before running comparisons. The leading proposal is generation metrics with `compare_signal` CIs, because val loss alone can hide whether the spectrum is used, and stage 2 usually wins on loss.

## Experiment plan (one notebook per item)

1. **Ablation 1:** bridge (MLP vs resampler-8) x auxiliary MACCS head (off/on), each through stage 1 then stage 2. This also yields the stage 1 vs stage 2 (frozen vs LoRA decoder) comparison.
2. **Hyperparameter tuning** on the best bridge: includes resampler width (n_queries 4/8/16, treated as hyperparameters, not as an architecture comparison), temperature, LoRA rank, and `aux_weight`. The current `aux_weight=0.2` is an untuned guess.
3. **Ablation 2:** SSL vs embedding-pretrained DreaMS weights, using the best bridge and hyperparameters. This fixes the final model.
4. **Final test evaluation, once:** `generate_eval(final_cfg, split="test")` on the final model only (as many of the 17,556 test spectra as affordable, at about 2 s each). These are the headline numbers. Every comparison in items 1-3 stays on validation: choosing between models on test would bias the final number upward.
5. **Error analysis notebook** (not started): failure breakdown (syntax errors, kekulization failures, other invalid), plus which inputs are hardest. Needs new code in `evaluate.py`. May use the item 4 test generations, provided nothing found there changes the model afterwards.

Known limitations to state: greedy sequential design (tuning assumes the bridge ranking holds), single seed per config.

## Still to do

- Error-analysis code and notebook (rubric item 4).

## Course rubric (select 15 items, at most 73 points awarded)

Evidence rule: no two items may point to the same code lines (the same file is fine). Items 2 and 7 are approved to stack.

| # | Item | Pts | Evidence |
|---|---|---|---|
| 1 | GPU/CUDA training | 3 | `device=cuda` |
| 2 | Fine-tuned a transformer LM for the task | 7 | GP-MoLFormer stage 2 (LoRA) training and results |
| 3 | ML in a specialized domain | 7 | Chemistry |
| 4 | Error analysis with visualization | 7 | Failure breakdown (not started) |
| 5 | Compared architectures, controlled setup | 7 | MLP vs resampler-8 (Ablation 1 results) |
| 6 | Ablation of at least two design choices | 7 | Stage 1 vs stage 2 (frozen vs LoRA decoder); MACCS auxiliary loss on vs off (Ablation 1) |
| 7 | PEFT (LoRA) | 3 | `apply_lora` (stacks with item 2) |
| 8 | Custom generation with sampling | 5 | `sample_candidates` (custom loop, temperature) |
| 9 | Multi-stage pipeline | 7 | `build_model`, `SpecToSmiles.encode` / `forward` (DreaMS -> bridge -> GP-MoLFormer) |
| 10 | Modular code design | 3 | `Config` dataclass, `src/` modules, reusable `run` / `generate_eval` |
| 11 | Regularization (>= two of L1/L2, dropout, early stopping) | 5 | Early stopping and weight decay in every run; dropout 0.1 in the MLP bridge (Ablation 1) |
| 12 | Systematic hyperparameter tuning (>= 3 configs) | 5 | LoRA rank x temperature grid |
| 13 | Tracked and visualized training curves | 3 | `log.jsonl` / `evals.jsonl` logging and the training-curve plots |
| 14 | Batch/layer norm | 3 | `out_norm` LayerNorm in the bridges |
| 15 | Learning rate scheduling | 3 | `lr_factor` (linear warmup + cosine decay) with `LambdaLR` |

Total: 75 points (2 above the 73 cap). Items 4 (7) and 11 (5) are the ones at risk; losing either drops below 73.
Item 11 notes: the final model (resampler-8, rank 16) has no dropout (resampler attention dropout 0.0, `lora_dropout=0.0`;
`proj_dropout` applies to the MLP bridge only). AdamW weight decay is decoupled, which some graders may not count as an L2 penalty.
With item 6 resting on stage + aux, Ablation 2 (SSL vs embedding weights) is no longer required by the rubric.

## Working agreements

- Wait for explicit instruction before starting a planned step. Do not start notebooks or experiments unprompted.
- Flag odd findings in existing code rather than silently changing it.
- Keep edits minimal and backward compatible with existing configs and checkpoints.
- Say plainly what was and was not tested. Do not claim a run passed if it was not run.
