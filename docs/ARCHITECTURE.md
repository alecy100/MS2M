# MS2M architecture

How a mass spectrum becomes a SMILES string. Shapes are written `(batch, length, width)`.

## 1. The pipeline

Two large pretrained models that have never seen each other, joined by one small trainable
module. The bridge is the only part of the system written for this task.

```
                         MassSpecGym row: peak list + precursor m/z
                                          │
                        SpectrumPreprocessor (from DreaMS)
              keep the 60 most intense peaks, prepend the precursor row,
                 pad to a fixed 61 rows with m/z = 0 ....... (B, 61, 2)
                                          │
        ┌─────────────────────────────────▼─────────────────────────────────┐
        │  DreaMS spectrum encoder            ssl_model.ckpt                │
        │  transformer over peaks                       95.5 M   [FROZEN]   │
        └─────────────────────────────────┬─────────────────────────────────┘
                                          │
                   h (B, 61, 1024)  +  mask (B, 61)   one vector per peak
                                          │
        ┌─────────────────────────────────▼─────────────────────────────────┐
        │  BRIDGE   the only module trained from scratch                    │
        │  resampler-8                                  15.0 M  [TRAINED]   │
        └─────────────────────────────────┬─────────────────────────────────┘
                                          │
                     prefix (B, 8, 768)  +  mask (all True)
                                          │
                         ┌────────────────┴────────────────┐
                         │          concatenate            │ ◄── SMILES token
                         └────────────────┬────────────────┘     embeddings (B, L, 768)
                                          │
                        inputs_embeds (B, 8 + L, 768)
                                          │
        ┌─────────────────────────────────▼─────────────────────────────────┐
        │  GP-MoLFormer decoder     12 layers, d = 768, vocab 2362          │
        │  ibm-research/GP-MoLFormer-Uniq               46.8 M              │
        │  stage 1 [FROZEN]   ·   stage 2 [LoRA r=16, 1.2 M TRAINED]        │
        └─────────────────────────────────┬─────────────────────────────────┘
                                          │
                        logits over the SMILES vocabulary
                                          │
                              C C ( = O ) O c 1 c c c c c 1 ...
```

The spectrum is never turned into text. It enters the decoder as 8 vectors sitting in front of
the token embeddings, occupying the same space the decoder's own embeddings live in — which is
why the bridge's final LayerNorm is initialised to the decoder's token-embedding standard
deviation, so the prefix starts out neither shouting nor whispering.

## 2. The resampler bridge

`K = 8` learned query vectors cross-attend to the peaks. Output length is always 8, however
many real peaks the spectrum had.

```
   peaks h (B, 61, 1024)                         queries (8, 768)
            │                                    an nn.Parameter — learned
       LayerNorm                                 weights, the SAME 8 vectors
            │                                    for every spectrum
   Linear 1024 ─► 768                                    │
            │                                    expand ─► (B, 8, 768)
     kv (B, 61, 768)                                      │
            │                                             ▼
            │                          ┌──────────── layer 0 ────────────┐
            ├────────── K, V ─────────►│  cross-attention, 8 heads       │
            │                          │    Q from the queries           │
            │                          │    x = x + attn(...)            │
            │                          │  feed-forward 768►3072►768      │
            │                          │    x = x + ff(norm_ff(x))       │
            │                          └────────────────┬────────────────┘
            │                                           │
            │                          ┌──────────── layer 1 ────────────┐
            │                          │  identical block; the queries   │
            └────────── K, V ─────────►│  re-read the peaks, conditioned │
                                       │  on what layer 0 retrieved      │
                                       └────────────────┬────────────────┘
                                                        │
                                              out_norm (LayerNorm)
                                                        │
                                              prefix (B, 8, 768)
```

**The 8 slots are independent.** Keys and values always come from the peaks, never from the
queries, and there is no self-attention layer. So slot *k* is a function of query *k* and the
spectrum alone — it never sees what the other seven slots found:

```
  slot 0 ──► [cross-attn + FF] ──► [cross-attn + FF] ──► prefix 0
  slot 1 ──► [cross-attn + FF] ──► [cross-attn + FF] ──► prefix 1
    ...            (weights shared across slots)            ...
  slot 7 ──► [cross-attn + FF] ──► [cross-attn + FF] ──► prefix 7
                   ▲                      ▲
                   └──── the peaks ───────┘      nothing flows between rows
```

Each query behaves like a fixed *question* put to the spectrum. The question is the same every
time; the answer is a spectrum-dependent weighted sum of peak values. Mixing between slots is
left to the decoder, whose own self-attention runs over the prefix together with the tokens.

Two details that matter in the code ([models/spec_to_smiles.py:82-87](../models/spec_to_smiles.py#L82-L87)):
PyTorch's `key_padding_mask` uses the opposite convention to this project's masks (`True` = ignore,
hence `kpm = ~mask`), and a spectrum with zero real peaks would mask every key, making softmax
return NaN and poisoning the gradients of the whole batch — so position 0 is force-unmasked for
such rows.

## 3. The MLP bridge (the comparison arm)

Pointwise, no attention. One prefix vector per peak, so the prefix length varies with the
spectrum and the padding mask has to be carried into the decoder.

```
  h (B, 61, 1024) ─► Linear 1024►768 ─► GELU ─► Dropout 0.1 ─► Linear 768►768 ─► LayerNorm
                                                                                     │
                                                              prefix (B, 61, 768) ◄──┘
                                                              mask passed through unchanged
```

It is about 11× smaller (1.38 M vs 15.0 M parameters) and lost by 0.017 top-1 Tanimoto in
stage 1, narrowing to 0.005 in stage 2.

## 4. Two-stage training

```
   STAGE 1                                    STAGE 2   (init_from stage 1's best.pt)
   ────────────────────────────────           ────────────────────────────────────────
   encoder   [FROZEN]   95.5 M                encoder   [FROZEN]   95.5 M
   bridge    [TRAIN]    15.0 M                bridge    [TRAIN]    15.0 M
   decoder   [FROZEN]   46.8 M                decoder   [FROZEN]   46.8 M
                                               └─ LoRA  [TRAIN]     1.2 M
                                                  r=16, alpha=32, on
   trainable: 15.0 M                               query / key / value /
   val loss:  0.72                                 attention.output.dense
   top-1:     0.103                                of all 12 layers

                                              trainable: 16.2 M  (10.2% of 158.5 M)
          learns to speak to a                 val loss:  0.54
          decoder that cannot adapt            top-1:     0.149
```

Frozen components are kept in `eval()` even inside `model.train()`, so their dropout and
norm statistics never move. Parameters named `bridge.*` use `lr_bridge`, everything else (the
LoRA adapters) uses `lr_lora`; in stage 1 the second group is empty and dropped. Stage 1 ran at
`lr_bridge` 3e-4 for 3 epochs, stage 2 at `lr_bridge` 1e-4 / `lr_lora` 2e-4 for 2 epochs — the
bridge is turned down once it is only being adjusted rather than learned. Both stages use linear
warmup into cosine decay, stepped per optimizer step, with early stopping on the fixed 1,500-
spectrum validation subset.

## 5. Parameter budget

| Component | Parameters | Stage 1 | Stage 2 |
|---|---|---|---|
| DreaMS encoder | 95,549,381 | frozen | frozen |
| Resampler-8 bridge | 14,975,744 | **trained** | **trained** |
| GP-MoLFormer decoder | 46,781,184 | frozen | frozen |
| LoRA adapters (r=16, 48 modules) | 1,179,648 | — | **trained** |
| **Total** | **158,485,957** | 9.5% trained | 10.2% trained |

`n_queries` barely touches the count — 4, 8 and 16 queries give 14.97 M, 14.98 M and 14.98 M,
because the queries are only `n × 768` numbers against a 14.2 M-parameter body. Changing it is
therefore not a capacity comparison; it changes how many prefix slots the decoder must attend over.

## 6. Generation

Teacher forcing at training time; at inference, a custom sampling loop
([src/evaluate.py:233](../src/evaluate.py#L233)) draws 25 candidates per spectrum at temperature
0.5, up to 140 new tokens, with no KV cache (GP-MoLFormer's cache path is unusable here, and its
linear attention redraws random features every pass unless `fix_random_features` pins them).
Candidates are ranked by how often they were sampled, ties broken by log-probability.

## 7. How this differs from a true Q-Former

The construction is standard — learned queries cross-attending to a frozen encoder's output is
the Perceiver / Perceiver Resampler / Q-Former family, and in set-learning terms it is Pooling by
Multihead Attention. But this implementation omits the self-attention **among** the queries that
most members of that family include, so the queries cannot coordinate or divide labour. Call it a
resampler rather than a Q-Former when presenting. See the discussion of the consequences in the
project notes.
