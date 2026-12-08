"""MassSpecGym data pipeline for SpecToSmiles.

One sample = (spectrum tensor (61, 2) built by DreaMS's own preprocessor, SMILES token ids).

Pipeline per sample:
    raw peaks (from the tsv) -> [train only] augmentation on the RAW peak list
    -> SpectrumPreprocessor (trim to top-60 peaks, pad, relative intensity, prepend precursor)
    -> float32 tensor (61, 2)

Augmentation happens BEFORE the preprocessor on purpose: the preprocessor adds the
zero padding, and DreaMS reads m/z == 0 as "padding", so nothing may touch the
padded rows afterwards (e.g. DreaMS's built-in mz-shift augmentation would).

AI usage: AI used for autocomplete, refactoring, debugging, especially for the preprocessing steps.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from rdkit import Chem
from dreams.utils.data import SpectrumPreprocessor


# --------------------------------------------------------------------------- #
# Table + preprocessor
# --------------------------------------------------------------------------- #
def normalize_smiles(smiles: str, stereo: str = "keep") -> str:
    """Rewrite a SMILES for tokenizers whose vocabulary lacks some stereo symbols.

    stereo = "keep"   leave as is
             "no_ez"  drop double-bond cis/trans marks ('/' and '\\'), keep @/@@ chirality
             "none"   drop all stereochemistry
    Connectivity (the InChIKey first block) is unchanged in every mode.
    Returns the input unchanged if RDKit cannot parse it.
    """
    if stereo == "keep":
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return smiles
    if stereo == "no_ez":
        for b in mol.GetBonds():
            b.SetStereo(Chem.BondStereo.STEREONONE)
            b.SetBondDir(Chem.BondDir.NONE)
        return Chem.MolToSmiles(mol)
    if stereo == "none":
        return Chem.MolToSmiles(mol, isomericSmiles=False)
    raise ValueError(f"stereo must be 'keep', 'no_ez' or 'none', got {stereo!r}")


def load_table(path: str = "data/MassSpecGym1_5.tsv", stereo: str = "no_ez") -> pd.DataFrame:
    """Load the table. `stereo` rewrites the 'smiles' column (original kept in 'smiles_orig')."""
    df = pd.read_csv(path, sep="\t")
    df["precursor_mz"] = pd.to_numeric(df["precursor_mz"])
    if stereo != "keep":
        df["smiles_orig"] = df["smiles"]
        mapping = {s: normalize_smiles(s, stereo) for s in df["smiles"].unique()}
        df["smiles"] = df["smiles"].map(mapping)
    return df


def make_preprocessor(encoder):
    """Fresh SpectrumPreprocessor built from the values stored in the checkpoint.

    The stored object comes from an older class version (it lacks
    `to_relative_intensities`), so we rebuild it instead of using it directly.
    """
    old = encoder.spec_preproc
    return SpectrumPreprocessor(
        dformat=old.dformat,
        prec_intens=old.prec_intens,            # 1.1
        n_highest_peaks=old.n_highest_peaks,    # 60 for ssl_model.ckpt
        normalize_mzs=old.normalize_mzs,        # False: the encoder normalizes m/z itself
        precision=old.precision,
        to_relative_intensities=True,
    )


# --------------------------------------------------------------------------- #
# Augmentation (on raw peak lists)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Augment:
    intensity_noise: float = 0.0   # sigma of multiplicative log-normal noise (0.02 = about 2%)
    peak_dropout: float = 0.0      # probability of dropping each peak
    mz_jitter: float = 0.0         # sigma in Da, added to each peak independently

    @property
    def active(self) -> bool:
        return self.intensity_noise > 0 or self.peak_dropout > 0 or self.mz_jitter > 0


def augment_peaks(mz: np.ndarray, inten: np.ndarray, aug: Augment, rng: np.random.Generator):
    mz, inten = mz.copy(), inten.copy()
    if aug.mz_jitter > 0:
        mz = mz + rng.normal(0.0, aug.mz_jitter, mz.shape).astype(np.float32)
    if aug.intensity_noise > 0:
        inten = inten * np.exp(rng.normal(0.0, aug.intensity_noise, inten.shape)).astype(np.float32)
    if aug.peak_dropout > 0:
        keep = rng.random(len(mz)) >= aug.peak_dropout
        if not keep.any():                      # never drop everything
            keep[np.argmax(inten)] = True
        mz, inten = mz[keep], inten[keep]
    ok = mz > 0                                 # m/z == 0 means "padding" to DreaMS
    if not ok.any():
        return mz, inten
    return mz[ok], inten[ok]


# --------------------------------------------------------------------------- #
# SMILES tokenization (done once per unique molecule)
# --------------------------------------------------------------------------- #
def build_token_cache(smiles, tokenizer, bos_id: int, eos_id: int, chunk: int = 2048) -> dict:
    """{smiles: [bos, tok..., eos]} for every unique SMILES."""
    smiles = list(dict.fromkeys(smiles))
    cache = {}
    for i in range(0, len(smiles), chunk):
        part = smiles[i:i + chunk]
        enc = tokenizer(part, add_special_tokens=False)["input_ids"]
        for s, ids in zip(part, enc):
            cache[s] = [bos_id] + list(ids) + [eos_id]
    return cache


# --------------------------------------------------------------------------- #
# MACCS labels (done once per unique molecule; only for the auxiliary head)
# --------------------------------------------------------------------------- #
def build_maccs_cache(smiles) -> dict:
    """{smiles: float32 array (166,)} of MACCS keys (bit 0 of RDKit's 167 is always 0, so dropped)."""
    from rdkit.Chem import MACCSkeys
    cache, n_bad = {}, 0
    for s in dict.fromkeys(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            n_bad += 1
            cache[s] = np.zeros(166, dtype=np.float32)
        else:
            cache[s] = np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32)[1:]
    if n_bad:
        print(f"WARNING: {n_bad} SMILES could not be parsed; their MACCS labels are all zeros")
    return cache


# --------------------------------------------------------------------------- #
# Dataset + collate
# --------------------------------------------------------------------------- #
def _parse(s: str) -> np.ndarray:
    return np.array(s.split(","), dtype=np.float32)


class SpecSmilesDataset(Dataset):
    def __init__(self, df: pd.DataFrame, pre, token_cache: dict,
                 augment: Augment | None = None, max_len: int | None = None,
                 exclude: set | None = None, maccs_cache: dict | None = None):
        """max_len: if set, drop samples whose token sequence (with BOS/EOS) is longer.
        exclude: set of SMILES strings to drop (e.g. those the tokenizer cannot represent).
        Use both for train only; never drop validation/test samples."""
        if max_len is not None:
            keep = df["smiles"].map(lambda s: len(token_cache[s]) <= max_len).values
            print(f"max_len={max_len}: dropping {(~keep).sum()} of {len(df)} samples")
            df = df[keep]
        if exclude:
            keep = ~df["smiles"].isin(exclude).values
            print(f"exclude: dropping {(~keep).sum()} of {len(df)} samples")
            df = df[keep]
        df = df.reset_index(drop=True)

        self.pre = pre
        self.cache = token_cache
        self.maccs_cache = maccs_cache      # None = no MACCS labels in the samples
        self.augment = augment if (augment is not None and augment.active) else None
        self.mz = [_parse(s) for s in df["mzs"]]
        self.inten = [_parse(s) for s in df["intensities"]]
        self.prec = df["precursor_mz"].to_numpy(dtype=np.float64)
        self.smiles = df["smiles"].tolist()
        self.inchikey = df["inchikey"].tolist()
        self._rng = None

    def __len__(self):
        return len(self.smiles)

    def _get_rng(self):
        # created lazily so each DataLoader worker gets its own stream
        if self._rng is None:
            self._rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
        return self._rng

    def __getitem__(self, i):
        mz, inten = self.mz[i], self.inten[i]
        if self.augment is not None:
            mz, inten = augment_peaks(mz, inten, self.augment, self._get_rng())
        peaks = np.stack([mz, inten], axis=1)                       # (n, 2)
        spec = self.pre(peaks, prec_mz=float(self.prec[i]), high_form=True)   # (61, 2)
        item = {
            "spec": torch.from_numpy(np.ascontiguousarray(spec)),
            "ids": self.cache[self.smiles[i]],
            "smiles": self.smiles[i],
            "inchikey": self.inchikey[i],
        }
        if self.maccs_cache is not None:
            item["maccs"] = torch.from_numpy(self.maccs_cache[self.smiles[i]])
        return item


def collate(batch, pad_id: int):
    B = len(batch)
    T = max(len(b["ids"]) for b in batch)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((B, T), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["ids"])
        input_ids[i, :n] = torch.tensor(b["ids"])
        attention_mask[i, :n] = 1
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100      # mask by attention mask, not by id (pad id == eos id here)
    labels[:, 0] = -100                     # BOS is not predicted from the prefix
    out = {
        "spec": torch.stack([b["spec"] for b in batch]),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "smiles": [b["smiles"] for b in batch],
        "inchikey": [b["inchikey"] for b in batch],
    }
    if "maccs" in batch[0]:
        out["maccs"] = torch.stack([b["maccs"] for b in batch])
    return out


def make_loaders(df, pre, token_cache, pad_id: int, batch_size: int = 64,
                 augment: Augment | None = None, train_max_len: int | None = None,
                 train_exclude: set | None = None, maccs_cache: dict | None = None,
                 num_workers: int = 2, folds=("train", "val", "test")) -> dict:
    loaders = {}
    for fold in folds:
        sub = df[df["fold"] == fold]
        is_train = fold == "train"
        ds = SpecSmilesDataset(sub, pre, token_cache,
                               augment=augment if is_train else None,
                               max_len=train_max_len if is_train else None,
                               exclude=train_exclude if is_train else None,
                               maccs_cache=maccs_cache)
        loaders[fold] = DataLoader(
            ds, batch_size=batch_size, shuffle=is_train, drop_last=is_train,
            num_workers=num_workers, pin_memory=True,
            collate_fn=functools.partial(collate, pad_id=pad_id),
        )
    return loaders


# --------------------------------------------------------------------------- #
# Sanity checks (run these once before training)
# --------------------------------------------------------------------------- #
def check_split(df: pd.DataFrame):
    """No molecule (InChIKey first block) may appear in two folds."""
    sets = {f: set(g["inchikey"]) for f, g in df.groupby("fold")}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        if a in sets and b in sets:
            print(f"molecule overlap {a}/{b}: {len(sets[a] & sets[b])}")
    print({f: (len(g), len(sets[f])) for f, g in df.groupby("fold")}, "(spectra, molecules)")


def check_intensities(df: pd.DataFrame, n: int = 2000, seed: int = 0):
    """Are table intensities already scaled so that the base peak is 1.0?"""
    sub = df.sample(min(n, len(df)), random_state=seed)
    maxes = np.array([_parse(s).max() for s in sub["intensities"]])
    print(f"base-peak max: min={maxes.min():.4f} median={np.median(maxes):.4f} max={maxes.max():.4f}; "
          f"fraction within 1e-3 of 1.0: {np.mean(np.abs(maxes - 1) < 1e-3):.3f}")
    n_peaks = np.array([len(s.split(",")) for s in sub["mzs"]])
    print(f"peaks per spectrum: median={int(np.median(n_peaks))}, "
          f"p95={int(np.percentile(n_peaks, 95))}, max={n_peaks.max()}")


def check_tokenizer(tokenizer, token_cache: dict, show: int = 5):
    """Round-trip every SMILES and count unknown tokens; also print the length distribution."""
    bad, n_unk = [], 0
    unk = getattr(tokenizer, "unk_token_id", None)
    for s, ids in token_cache.items():
        if unk is not None and unk in ids:
            n_unk += 1
        back = tokenizer.decode(ids[1:-1]).replace(" ", "")
        if back != s:
            bad.append((s, back))
    print(f"round-trip failures: {len(bad)} / {len(token_cache)} | molecules with <unk>: {n_unk}")
    for s, back in bad[:show]:
        print("  ", s, "->", back)
    lens = np.array([len(v) for v in token_cache.values()])
    print("token length (with BOS/EOS):",
          {p: int(np.percentile(lens, p)) for p in (50, 90, 99)}, "max", int(lens.max()))
    return bad