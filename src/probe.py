"""Linear probes: how well can structural properties be read out of a representation?

A probe trains a *linear* model (ridge regression) from a representation (encoder features, or
the bridge's prefix vectors) to properties of the true molecule, on training spectra, and scores
it on validation spectra whose molecules never occur in training. It measures what is linearly
decodable from the representation; it does not say whether the decoder uses that information.

Targets:
  8 scalar properties   mass, heavy atoms, rings, aromatic rings, N / O / S / halogen counts
  N Morgan bits         the bits whose training frequency is closest to 50%
Scores: R2 for the scalar properties, mean AUROC over the fingerprint bits.
No torch needed: features arrive as numpy arrays.
"""
from __future__ import annotations

import warnings

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")
PROPERTY_NAMES = ["mass", "heavy_atoms", "rings", "aromatic_rings", "n_N", "n_O", "n_S", "n_halogen"]
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def molecule_targets(smiles):
    """(scalar properties (8,), Morgan bits (2048,)) for one SMILES, or None if it does not parse."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    sym = [a.GetSymbol() for a in mol.GetAtoms()]
    props = [ExactMolWt(mol), mol.GetNumHeavyAtoms(),
             rdMolDescriptors.CalcNumRings(mol), rdMolDescriptors.CalcNumAromaticRings(mol),
             sym.count("N"), sym.count("O"), sym.count("S"),
             sum(sym.count(x) for x in ("F", "Cl", "Br", "I"))]
    return np.array(props, dtype=np.float64), _MORGAN.GetFingerprintAsNumPy(mol).astype(np.uint8)


def build_targets(smiles_list):
    """Stack targets for a list of SMILES: (n, 8) properties and (n, 2048) bits."""
    props, bits = [], []
    for s in smiles_list:
        r = molecule_targets(s)
        if r is None:
            raise ValueError(f"unparseable SMILES: {s!r}")
        props.append(r[0])
        bits.append(r[1])
    return np.stack(props), np.stack(bits)


def select_bits(bits_train, n_bits=200, lo=0.05, hi=0.95):
    """Indices of the n_bits fingerprint bits whose TRAINING frequency is closest to 50%
    (within [lo, hi]); informative bits, and no validation information is used to pick them."""
    f = bits_train.mean(axis=0)
    ok = np.where((f >= lo) & (f <= hi))[0]
    return ok[np.argsort(np.abs(f[ok] - 0.5))][:n_bits]


def fit_probe(X_train, X_val, props_train, props_val, bits_train, bits_val,
              n_components=256, alphas=None, seed=0):
    """Fit one ridge probe for all targets at once and score it on validation.

    Features are standardized and, if wider than n_components, reduced by PCA fitted on the
    training features (so representations of different widths are compared at similar size).
    The ridge penalty is chosen per target by efficient leave-one-out cross-validation on the
    training data. Returns (R2 per scalar property as a dict, mean AUROC over the bits).
    """
    from sklearn.decomposition import PCA
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.preprocessing import StandardScaler

    alphas = np.logspace(-1, 5, 13) if alphas is None else alphas
    Xtr, Xva = np.asarray(X_train, dtype=np.float64), np.asarray(X_val, dtype=np.float64)
    n_bad = int((~np.isfinite(Xtr)).sum() + (~np.isfinite(Xva)).sum())
    if n_bad:
        warnings.warn(f"{n_bad} non-finite feature values were replaced by 0")
        Xtr, Xva = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0), np.nan_to_num(Xva, nan=0.0, posinf=0.0, neginf=0.0)

    scaler = StandardScaler().fit(Xtr)
    Ztr, Zva = scaler.transform(Xtr), scaler.transform(Xva)
    if n_components and Ztr.shape[1] > n_components:
        pca = PCA(n_components, svd_solver="randomized", random_state=seed).fit(Ztr)
        Ztr, Zva = pca.transform(Ztr), pca.transform(Zva)

    Ytr = np.concatenate([props_train, bits_train], axis=1).astype(np.float64)
    mu, sd = Ytr.mean(axis=0), Ytr.std(axis=0) + 1e-8
    model = RidgeCV(alphas=alphas, alpha_per_target=True).fit(Ztr, (Ytr - mu) / sd)
    pred = model.predict(Zva) * sd + mu

    k = props_train.shape[1]
    r2 = r2_score(props_val, pred[:, :k], multioutput="raw_values")
    aucs = [roc_auc_score(bits_val[:, j], pred[:, k + j])
            for j in range(bits_train.shape[1]) if 0 < bits_val[:, j].sum() < len(bits_val)]
    return dict(zip(PROPERTY_NAMES, (float(v) for v in r2))), float(np.mean(aucs))
