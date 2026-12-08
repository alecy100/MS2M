"""SpecToSmiles: spectrum encoder -> swappable bridge -> decoder-only SMILES LM.

The bridge turns per-peak encoder outputs into "prefix" vectors that are
prepended to the decoder's token embeddings (prefix conditioning).

Bridge interface (all bridges follow it):
    forward(h, mask) -> (prefix, prefix_mask)
        h:           (B, N, d_enc) encoder outputs, one vector per peak
        mask:        (B, N) bool, True for real peaks, False for padding
        prefix:      (B, K, d_dec)
        prefix_mask: (B, K) bool
    and every bridge exposes `out_norm`, a final nn.LayerNorm, so the model can
    set the prefix scale to match the decoder's token embeddings at init.

To add a bridge: write the class, add it to BRIDGES.

AI usage: AI used for autocomplete, refactoring, debugging.
"""
from __future__ import annotations

import inspect
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Bridges
# --------------------------------------------------------------------------- #
class MLPBridge(nn.Module):
    """One prefix vector per peak: Linear -> GELU -> Dropout -> Linear -> LayerNorm."""

    def __init__(self, d_enc: int, d_dec: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_enc, d_dec),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_dec, d_dec),
        )
        self.out_norm = nn.LayerNorm(d_dec)

    def forward(self, h, mask):
        return self.out_norm(self.net(h)), mask


class _ResamplerLayer(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d)
        self.norm_kv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, kv, key_padding_mask):
        kvn = self.norm_kv(kv)
        a, _ = self.attn(self.norm_q(x), kvn, kvn,
                         key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        return x + self.ff(self.norm_ff(x))


class ResamplerBridge(nn.Module):
    """Perceiver / Q-Former style: K learned queries cross-attend to the peaks.

    Output length is always n_queries, regardless of how many peaks there are.
    """

    def __init__(self, d_enc: int, d_dec: int, n_queries: int = 16,
                 n_layers: int = 2, n_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.kv_proj = nn.Sequential(nn.LayerNorm(d_enc), nn.Linear(d_enc, d_dec))
        self.queries = nn.Parameter(torch.randn(n_queries, d_dec) * 0.02)
        self.layers = nn.ModuleList(
            [_ResamplerLayer(d_dec, n_heads, dropout) for _ in range(n_layers)]
        )
        self.out_norm = nn.LayerNorm(d_dec)

    def forward(self, h, mask):
        B = h.shape[0]
        kv = self.kv_proj(h)
        kpm = ~mask                                   # True = ignore
        empty = ~mask.any(dim=1)                      # avoid all-masked rows (NaNs)
        if empty.any():
            kpm = kpm.clone()
            kpm[empty, 0] = False
        x = self.queries.unsqueeze(0).expand(B, -1, -1)
        for layer in self.layers:
            x = layer(x, kv, kpm)
        out = self.out_norm(x)
        pmask = torch.ones(B, out.shape[1], dtype=torch.bool, device=out.device)
        return out, pmask


BRIDGES = {"mlp": MLPBridge, "resampler": ResamplerBridge}


# --------------------------------------------------------------------------- #
# Auxiliary head (interpretability / regulariser)
# --------------------------------------------------------------------------- #
MACCS_BITS = 166      # RDKit's MACCS fingerprint has 167 bits; bit 0 is always 0, so it is dropped


class MACCSHead(nn.Module):
    """Predicts the MACCS keys of the molecule from the bridge's prefix vectors.

    LayerNorm -> Linear -> GELU -> Dropout -> Linear, on the masked mean of the prefix.
    The LayerNorm matters: the prefix is initialised at token-embedding scale (std ~ 0.02),
    far too small for a freshly initialised MLP to learn from directly.
    """

    def __init__(self, d_in: int, n_bits: int = MACCS_BITS, hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_bits),
        )

    def forward(self, prefix, mask):
        m = mask.unsqueeze(-1).to(prefix.dtype)                          # (B, K, 1)
        pooled = (prefix * m).sum(1) / m.sum(1).clamp(min=1.0)           # (B, d_in)
        return self.net(pooled)                                          # (B, n_bits) logits


def build_bridge(name: str, d_enc: int, d_dec: int, **kwargs) -> nn.Module:
    if name not in BRIDGES:
        raise ValueError(f"Unknown bridge '{name}'. Options: {sorted(BRIDGES)}")
    return BRIDGES[name](d_enc, d_dec, **kwargs)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class SpecToSmiles(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module,
                 bridge: str = "mlp", bridge_kwargs: dict | None = None,
                 d_enc: int = 1024,
                 freeze_encoder: bool = True, freeze_decoder: bool = True,
                 match_prefix_scale: bool = True, use_position_ids: bool = True,
                 gen_use_cache: bool = True,
                 maccs_dim: int = 0, maccs_hidden: int = 512, maccs_dropout: float = 0.1,
                 aux_weight: float = 0.0):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.gen_use_cache = gen_use_cache   # False for decoders whose KV-cache code is broken

        # what does this decoder's forward() accept?
        params = inspect.signature(decoder.forward).parameters
        takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if "inputs_embeds" not in params and not takes_kwargs:
            raise ValueError("decoder.forward() has no inputs_embeds argument; "
                             "prefix conditioning needs it")
        if use_position_ids and "position_ids" not in params:
            warnings.warn("decoder.forward() has no 'position_ids' argument; using default positions")
            use_position_ids = False
        self.use_position_ids = use_position_ids

        emb = decoder.get_input_embeddings().weight
        d_dec = emb.shape[1]
        self.bridge = build_bridge(bridge, d_enc, d_dec, **(bridge_kwargs or {}))

        if match_prefix_scale:
            # start the prefix at the same scale as ordinary token embeddings
            with torch.no_grad():
                self.bridge.out_norm.weight.fill_(emb.std().item())
                self.bridge.out_norm.bias.zero_()

        # optional auxiliary head on the bridge output; gradients flow into the bridge
        self.aux_weight = aux_weight
        self.maccs_head = (MACCSHead(d_dec, maccs_dim, maccs_hidden, maccs_dropout)
                           if maccs_dim > 0 else None)

        self.set_frozen(freeze_encoder, freeze_decoder)

    # ---- freezing ---------------------------------------------------------- #
    def set_frozen(self, freeze_encoder: bool, freeze_decoder: bool):
        self.freeze_encoder, self.freeze_decoder = freeze_encoder, freeze_decoder
        for p in self.encoder.parameters():
            p.requires_grad = not freeze_encoder
        for p in self.decoder.parameters():
            p.requires_grad = not freeze_decoder

    def fix_random_features(self, seed: int = 0) -> int:
        """Make a random-feature-attention decoder deterministic.

        GP-MoLFormer's linear attention redraws its random features on every forward pass unless a
        `deterministic` flag is set (it is always a redraw when the KV cache is off), so identical
        inputs give different outputs. This sets the flag and draws the features once, under `seed`.
        Returns the number of feature-map modules fixed (0 for decoders without them).
        """
        fms = [m for m in self.decoder.modules() if hasattr(m, "orthogonal_random_weights")]
        if not fms:
            return 0
        device = next(self.decoder.parameters()).device
        with torch.random.fork_rng():          # leave the global RNG state untouched
            torch.manual_seed(seed)
            for fm in fms:
                fm.deterministic = True
                fm.orthogonal_random_weights(device)
        return len(fms)

    def train(self, mode: bool = True):
        super().train(mode)
        # frozen parts stay in eval mode (no dropout) even during training.
        # NOTE: if you later add LoRA to the decoder, call set_frozen(True, False)
        # so the decoder's dropout is active again.
        if self.freeze_encoder:
            self.encoder.eval()
        if self.freeze_decoder:
            self.decoder.eval()
        return self

    # ---- core -------------------------------------------------------------- #
    def encode(self, spec: torch.Tensor, return_enc: bool = False):
        """spec: (B, N, 2) = [m/z, intensity], zero-padded on the right.

        Returns prefix (B, K, d_dec) and prefix_mask (B, K), with padding moved to
        the LEFT so real prefix vectors sit directly before BOS.
        """
        pmask = spec[..., 0] > 0                       # padded peaks have m/z == 0
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_encoder):
            h = self.encoder(spec)                     # (B, N, d_enc)
        prefix, pmask = self.bridge(h, pmask)

        order = torch.sort(pmask.int(), dim=1, stable=True).indices   # False first
        prefix = prefix.gather(1, order.unsqueeze(-1).expand_as(prefix))
        pmask = pmask.gather(1, order)
        return (prefix, pmask, h) if return_enc else (prefix, pmask)

    def forward(self, spec, input_ids, attention_mask, labels=None, maccs=None):
        """Teacher-forced pass. NOTE: returned logits are in *packed* order (real positions first,
        padding last), so use the returned .loss rather than re-deriving a loss from the logits.

        maccs: optional (B, MACCS_BITS) 0/1 targets. If given (training only), the returned .loss is
        lm_loss + aux_weight * maccs_loss, and the parts are attached as .lm_loss and .maccs_loss.
        Without it (validation, generation) .loss is the pure language-model loss, so runs with and
        without the auxiliary head stay directly comparable."""
        if maccs is not None and self.maccs_head is None:
            raise ValueError("maccs targets given but the model was built without a MACCS head")
        prefix, pmask = self.encode(spec)
        aux = None
        if maccs is not None:
            logits_m = self.maccs_head(prefix, pmask).float()
            aux = F.binary_cross_entropy_with_logits(logits_m, maccs.to(logits_m.dtype))
        tok = self.decoder.get_input_embeddings()(input_ids)
        x = torch.cat([prefix.to(tok.dtype), tok], dim=1)
        mask = torch.cat([pmask.long(), attention_mask.long()], dim=1)
        if labels is not None:                         # no loss on the prefix
            ignore = torch.full(pmask.shape, -100, dtype=labels.dtype, device=labels.device)
            labels = torch.cat([ignore, labels], dim=1)

        # Pack real positions first and padding last. In a causal decoder, trailing padding cannot
        # influence earlier positions, so this is correct even if the decoder ignores attention_mask.
        order = torch.sort((mask == 0).int(), dim=1, stable=True).indices
        x = x.gather(1, order.unsqueeze(-1).expand_as(x))
        mask = mask.gather(1, order)
        if labels is not None:
            labels = labels.gather(1, order)

        kwargs = {}
        if self.use_position_ids:                      # real positions are now 0..n-1 contiguous
            kwargs["position_ids"] = (mask.cumsum(1) - 1).clamp(min=0)
        out = self.decoder(inputs_embeds=x, attention_mask=mask, labels=labels,
                           use_cache=False, **kwargs)
        if aux is not None:
            out.lm_loss = out.loss.detach()
            out.maccs_loss = aux.detach()
            out.loss = out.loss + self.aux_weight * aux
        return out

    @torch.no_grad()
    def predict_maccs(self, spec) -> torch.Tensor:
        """(B, MACCS_BITS) probabilities of each MACCS key, for interpretability analysis."""
        if self.maccs_head is None:
            raise ValueError("model was built without a MACCS head")
        prefix, pmask = self.encode(spec)
        return torch.sigmoid(self.maccs_head(prefix, pmask).float())

    @torch.no_grad()
    def generate(self, spec, bos_id: int, batched: bool = False, **gen_kwargs):
        """Returns token ids, shape (B * num_return_sequences, T), grouped by spectrum.

        Default (batched=False): one decoder.generate call per spectrum, with the prompt
        [real prefix vectors, BOS] and no padding. Correct for any decoder.
        batched=True: left-padded prompts in one call. Faster, but only valid if the decoder
        honours attention_mask (see the mask test in the smoke-test notebook).
        """
        gen_kwargs.setdefault("use_cache", self.gen_use_cache)
        prefix, pmask = self.encode(spec)
        B = spec.shape[0]
        bos = self.decoder.get_input_embeddings()(
            torch.full((B, 1), bos_id, device=spec.device))

        if batched:
            x = torch.cat([prefix.to(bos.dtype), bos], dim=1)
            mask = torch.cat(
                [pmask.long(), torch.ones(B, 1, dtype=torch.long, device=spec.device)], dim=1)
            return self.decoder.generate(inputs_embeds=x, attention_mask=mask, **gen_kwargs)

        outs = []
        for i in range(B):
            x = torch.cat([prefix[i][pmask[i]].unsqueeze(0).to(bos.dtype), bos[i:i + 1]], dim=1)
            m = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
            outs.append(self.decoder.generate(inputs_embeds=x, attention_mask=m, **gen_kwargs))
        width = max(o.shape[1] for o in outs)
        pad_id = gen_kwargs.get("pad_token_id", 0)
        return torch.cat([F.pad(o, (0, width - o.shape[1]), value=pad_id) for o in outs], dim=0)

    # ---- checkpoints: save only what is trainable -------------------------- #
    def trainable_state_dict(self) -> dict:
        """Bridge (+ LoRA adapters / unfrozen parts, if any). A few MB, not GB."""
        return {n: p.detach().cpu().clone()
                for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, sd: dict):
        own = dict(self.named_parameters())
        unknown = [k for k in sd if k not in own]
        if unknown:
            raise KeyError(f"{len(unknown)} checkpoint keys not in model, e.g. {unknown[:3]}")
        with torch.no_grad():
            for k, v in sd.items():
                own[k].copy_(v)

    def summary(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_M": total / 1e6, "trainable_M": train / 1e6}


# --------------------------------------------------------------------------- #
# Loaders (lazy imports so this file imports without dreams installed)
# --------------------------------------------------------------------------- #
def load_dreams_encoder(ckpt_name: str = "ssl_model.ckpt", n_highest_peaks: int = 60):
    from dreams.api import PreTrainedModel
    from dreams.models.dreams.dreams import DreaMS as DreaMSModel
    from dreams.definitions import PRETRAINED
    return PreTrainedModel.from_ckpt(
        ckpt_path=str(Path(PRETRAINED) / ckpt_name),
        ckpt_cls=DreaMSModel,
        n_highest_peaks=n_highest_peaks,
    ).model


DECODERS = {
    "novomolgen": dict(
        repo="chandar-lab/NovoMolGen_157M_SMILES_AtomWise", tokenizer_repo=None,
        revision="hf-checkpoint", trust_remote_code=False, gen_use_cache=True),
    "gpmolformer": dict(
        repo="ibm-research/GP-MoLFormer-Uniq", tokenizer_repo="ibm-research/MoLFormer-XL-both-10pct",
        revision=None, trust_remote_code=True,
        gen_use_cache=False),   # its prepare_inputs_for_generation breaks with new transformers Cache objects
}


def load_decoder(decoder: str = "gpmolformer", dtype=None,
                 revision: str | None = None, tokenizer_revision: str | None = None):
    """Returns (decoder_model, tokenizer). `revision` pins a repo commit (recommended once it works:
    print model.config._commit_hash and pass it back in)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = DECODERS[decoder]
    rev = revision if revision is not None else cfg["revision"]
    trc = cfg["trust_remote_code"]

    kw = {"trust_remote_code": trc}
    if rev:
        kw["revision"] = rev
    if dtype is not None:
        kw["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(cfg["repo"], **kw)

    tok_repo = cfg["tokenizer_repo"] or cfg["repo"]
    tok_rev = tokenizer_revision if tokenizer_revision else (None if cfg["tokenizer_repo"] else rev)
    tok_kw = {"trust_remote_code": trc}
    if tok_rev:
        tok_kw["revision"] = tok_rev
    tokenizer = AutoTokenizer.from_pretrained(tok_repo, **tok_kw)
    return model, tokenizer


def build_model(bridge: str = "mlp", bridge_kwargs: dict | None = None,
                encoder_ckpt: str = "ssl_model.ckpt", n_highest_peaks: int = 60,
                decoder: str = "gpmolformer", decoder_revision: str | None = None,
                tokenizer_revision: str | None = None, dtype=None, **model_kwargs):
    """Returns (model, tokenizer). Extra kwargs go to SpecToSmiles."""
    encoder = load_dreams_encoder(encoder_ckpt, n_highest_peaks)
    dec, tokenizer = load_decoder(decoder, dtype, decoder_revision, tokenizer_revision)
    model_kwargs.setdefault("gen_use_cache", DECODERS[decoder]["gen_use_cache"])
    model = SpecToSmiles(encoder, dec, bridge, bridge_kwargs, **model_kwargs)
    return model, tokenizer