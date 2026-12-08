"""Evaluation for SpecToSmiles.

Two layers:
  1. Metric functions that take SMILES strings and know nothing about the model
     (validity, canonical form, connectivity match, Tanimoto, top-k, MRR). Torch is not needed.
  2. Procedures that take the model: teacher-forced loss, candidate generation (resumable,
     written to a jsonl file), and scoring of that file.

Generation is the expensive part, so it is split from scoring: generate once to a file,
then score (and re-score, with different metric definitions) in seconds.

AI usage: AI used for autocomplete, refactoring, debugging. Metrics and sampler helpers were written with AI assistance at the direction of the authors.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# --------------------------------------------------------------------------- #
# Layer 1: metrics on SMILES strings
# --------------------------------------------------------------------------- #
def _mol(smiles):
    if not smiles:
        return None
    RDLogger.DisableLog("rdApp.*")      # re-applied on every call: other libraries (e.g. dreams) can switch RDKit logging back on
    return Chem.MolFromSmiles(smiles)


def canonical(smiles):
    """RDKit canonical SMILES (stereo kept), or None if the string is not a valid molecule."""
    m = _mol(smiles)
    return Chem.MolToSmiles(m) if m is not None else None


def connectivity_key(smiles):
    """InChIKey first block: identifies the molecule while ignoring stereochemistry."""
    m = _mol(smiles)
    if m is None:
        return None
    key = Chem.MolToInchiKey(m)
    return key.split("-")[0] if key else None


def full_key(smiles):
    """Full InChIKey: stereo-aware identity."""
    m = _mol(smiles)
    if m is None:
        return None
    return Chem.MolToInchiKey(m) or None


def tanimoto(smiles_a, smiles_b):
    """Tanimoto similarity of Morgan fingerprints (radius 2, 2048 bits); 0.0 if either is invalid."""
    ma, mb = _mol(smiles_a), _mol(smiles_b)
    if ma is None or mb is None:
        return 0.0
    return float(DataStructs.TanimotoSimilarity(_MORGAN.GetFingerprint(ma), _MORGAN.GetFingerprint(mb)))


# --------------------------------------------------------------------------- #
# Layer 1b: error analysis (pure SMILES functions, no model, no torch)
# --------------------------------------------------------------------------- #
def failure_type(smiles):
    """None if `smiles` is a valid molecule, else why RDKit rejected it.

    Categories: "empty", "syntax" (parse failure: parentheses, ring closures), "kekulization"
    (an aromatic ring RDKit cannot kekulize), "valence" (too many bonds on an atom), "other".
    """
    if not smiles:
        return "empty"
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles, sanitize=False)
    if m is None:
        return "syntax"
    try:
        Chem.SanitizeMol(m)
        return None
    except Chem.KekulizeException:
        return "kekulization"
    except Chem.AtomValenceException:
        return "valence"
    except Exception:
        return "other"


def formula(smiles):
    """Molecular formula in Hill notation, or None if `smiles` is not a valid molecule."""
    from rdkit.Chem import rdMolDescriptors
    m = _mol(smiles)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None


def exact_mass(smiles):
    """Monoisotopic mass of the neutral molecule, or None if `smiles` is not valid.

    About 0.0005 Da above MassSpecGym's `parent_mass` column for the same molecule (a different
    electron-mass convention), which is negligible next to the whole-Dalton errors of a wrong molecule.
    """
    from rdkit.Chem import Descriptors
    m = _mol(smiles)
    return float(Descriptors.ExactMolWt(m)) if m is not None else None


def nn_similarity(query_smiles, ref_smiles, progress_every=0):
    """For each query SMILES, the highest Tanimoto to any molecule in `ref_smiles` (0.0 if invalid).

    Used to measure how far a test molecule is from the training set. Reference fingerprints are
    computed once; invalid or duplicate references are dropped.
    """
    ref_fp = []
    for s in dict.fromkeys(ref_smiles):
        m = _mol(s)
        if m is not None:
            ref_fp.append(_MORGAN.GetFingerprint(m))
    if not ref_fp:
        raise ValueError("no valid reference molecules")
    out = []
    for i, s in enumerate(query_smiles, 1):
        m = _mol(s)
        out.append(0.0 if m is None else
                   float(max(DataStructs.BulkTanimotoSimilarity(_MORGAN.GetFingerprint(m), ref_fp))))
        if progress_every and i % progress_every == 0:
            print(f"  nn_similarity {i}/{len(query_smiles)}", flush=True)
    return np.array(out)


def rank_candidates(cands, logps=None):
    """Unique valid candidates (by canonical SMILES), best first.

    Ranking: how many of the samples produced it (more is better), then its best sequence
    log-probability, then first appearance. This is a choice: sampling has no natural order.
    """
    stats = {}
    for i, c in enumerate(cands):
        can = canonical(c)
        if can is None:
            continue
        s = stats.setdefault(can, [0, -math.inf, i])
        s[0] += 1
        if logps is not None:
            s[1] = max(s[1], logps[i])
    return sorted(stats, key=lambda k: (-stats[k][0], -stats[k][1], stats[k][2]))


def score_spectrum(true_smiles, cands, logps=None, ks=(1, 5, 10, 25)):
    """Per-spectrum metrics. Invalid candidates score 0 and count against validity."""
    n = len(cands)
    ranked = rank_candidates(cands, logps)
    n_valid = sum(canonical(c) is not None for c in cands)
    true_conn, true_full = connectivity_key(true_smiles), full_key(true_smiles)

    def first_rank(key_fn, target):
        if target is None:
            return None
        for r, c in enumerate(ranked, 1):
            if key_fn(c) == target:
                return r
        return None

    r_conn, r_full = first_rank(connectivity_key, true_conn), first_rank(full_key, true_full)
    tans = [tanimoto(true_smiles, c) for c in ranked]
    out = {
        "n_cands": n,
        "n_unique_valid": len(ranked),
        "validity": n_valid / n if n else 0.0,
        "tanimoto_top1": tans[0] if tans else 0.0,
        "tanimoto_best": max(tans) if tans else 0.0,
        "mrr_conn": 1.0 / r_conn if r_conn else 0.0,
        "mrr_full": 1.0 / r_full if r_full else 0.0,
    }
    for k in ks:
        out[f"top{k}_conn"] = float(r_conn is not None and r_conn <= k)
        out[f"top{k}_full"] = float(r_full is not None and r_full <= k)
    return out


def summarize(df: pd.DataFrame) -> dict:
    """Mean of every metric column, plus the number of spectra."""
    out = {c: float(df[c].mean()) for c in df.columns if c not in ("idx", "smiles", "inchikey")}
    out["n_spectra"] = int(len(df))
    return out


# --------------------------------------------------------------------------- #
# Layer 2a: teacher-forced loss (cheap, used during training)
# --------------------------------------------------------------------------- #
def _to_device(batch, device):
    import torch
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def teacher_forced_loss(model, loader, device, mode="correct"):
    """Mean per-token loss over a loader.

    mode = "correct"   the model with each sample's own spectrum
           "shuffled"  spectra rolled by one position inside each batch (a different molecule's spectrum)
           "alone"     the decoder with no spectrum at all (the reference the bridge has to beat)
    The shuffled-minus-correct gap shows whether the decoder actually reads the spectrum.
    """
    import torch
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            b = _to_device(batch, device)
            labels = b["labels"]
            n_tok = int((labels[:, 1:] != -100).sum().item())
            if mode == "alone":
                loss = model.decoder(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                                     labels=labels, use_cache=False).loss
            else:
                spec = b["spec"].roll(1, dims=0) if mode == "shuffled" else b["spec"]
                loss = model(spec, b["input_ids"], b["attention_mask"], labels).loss
            total += loss.item() * n_tok
            count += n_tok
    model.train(was_training)
    return total / count


# --------------------------------------------------------------------------- #
# Layer 2b: candidate generation (slow) and scoring (fast)
# --------------------------------------------------------------------------- #
def sample_candidates(model, spec1, bos, eos, pad, tokenizer, n=25, chunk=25,
                      max_new=140, temperature=1.0):
    """Sample n SMILES for ONE spectrum. spec1: (1, 61, 2) on the model's device.

    Own decoding loop (no generate(), no KV cache; the decoder's random features are fixed,
    so recomputing the full sequence each step is consistent). The prompt is
    [real prefix vectors, BOS] with no padding. Returns (smiles list, sequence log-probs).
    """
    import torch
    model.eval()
    smiles, logps = [], []
    with torch.no_grad():
        prefix, pm = model.encode(spec1)
        pre = prefix[0][pm[0]]
        emb = model.decoder.get_input_embeddings()
        for start in range(0, n, chunk):
            nb = min(chunk, n - start)
            ids = torch.full((nb, 1), bos, device=spec1.device)
            lp = torch.zeros(nb, device=spec1.device)
            done = torch.zeros(nb, dtype=torch.bool, device=spec1.device)
            for _ in range(max_new):
                x = torch.cat([pre.unsqueeze(0).expand(nb, -1, -1), emb(ids)], dim=1)
                mask = torch.ones(x.shape[:2], dtype=torch.long, device=x.device)
                logits = model.decoder(inputs_embeds=x, attention_mask=mask, use_cache=False).logits[:, -1].float()
                logp = torch.log_softmax(logits, dim=-1)
                nxt = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1)
                lp += logp.gather(1, nxt).squeeze(1) * (~done)
                nxt[done] = pad
                ids = torch.cat([ids, nxt], dim=1)
                done |= nxt.squeeze(1) == eos
                if bool(done.all()):
                    break
            dec = tokenizer.batch_decode(ids[:, 1:], skip_special_tokens=True)
            smiles += [s.replace(" ", "") for s in dec]
            logps += lp.tolist()
            torch.cuda.empty_cache()
    return smiles, logps


def generate_file(model, tokenizer, dataset, indices, out_path, device, n=25, chunk=25,
                  max_new=140, temperature=1.0, log_every=10):
    """Generate candidates for dataset[i], i in indices, appending one json line per spectrum.

    Resumable: spectra already in out_path are skipped, so a killed job picks up where it stopped.
    """
    import time
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["idx"] for line in out_path.read_text().splitlines() if line.strip()}
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    todo = [i for i in indices if i not in done]
    print(f"generation: {len(done)} done, {len(todo)} to do -> {out_path}")
    t0 = time.time()
    with open(out_path, "a") as f:
        for j, i in enumerate(todo, 1):
            item = dataset[i]
            spec = item["spec"].unsqueeze(0).to(device)
            cands, logps = sample_candidates(model, spec, bos, eos, pad, tokenizer, n=n, chunk=chunk,
                                             max_new=max_new, temperature=temperature)
            f.write(json.dumps({"idx": int(i), "smiles": item["smiles"], "inchikey": item["inchikey"],
                                "cands": cands, "logps": logps}) + "\n")
            f.flush()
            if j % log_every == 0:
                print(f"  {j}/{len(todo)} spectra | {(time.time() - t0) / j:.1f}s each", flush=True)


def signal_vs_null(path, first=None, shifts=(1, 7, 13, 23, 37),
                   keys=("tanimoto_top1", "tanimoto_best"), n_boot=2000, seed=0):
    """Does the spectrum steer the generated molecules? Compare real vs mismatched pairings.

    For each spectrum, its candidates are scored against its own true molecule ("correct") and
    against other spectra's true molecules ("mismatched", averaged over several shifts). The
    mismatched score absorbs anything generic about the candidate set. `diff` is the average
    per-spectrum difference; the 95% interval is a bootstrap over spectra (it does not cover
    run-to-run training variation).
    """
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()][:first]
    n = len(rows)
    shifts = [s for s in shifts if s % n != 0]
    if not shifts:
        raise ValueError("too few spectra for the requested shifts")

    def per_shift(shift):
        return pd.DataFrame([score_spectrum(rows[(i + shift) % n]["smiles"], r["cands"], r.get("logps"))
                             for i, r in enumerate(rows)])

    real = per_shift(0)
    nulls = [per_shift(s) for s in shifts]
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    out = {}
    for k in keys:
        null = np.mean([x[k].to_numpy() for x in nulls], axis=0)
        d = real[k].to_numpy() - null
        boots = d[idx].mean(axis=1)
        out[k] = {"correct": real[k].mean(), "mismatched": null.mean(), "diff": d.mean(),
                  "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)}
    return pd.DataFrame(out).T.round(3)


def compare_signal(path_a, path_b, shifts=(1, 7, 13, 23, 37),
                   keys=("tanimoto_top1", "tanimoto_best"), n_boot=2000, seed=0):
    """Paired comparison of two candidate files (same spectra): where did B's gain over A come from?

    For each key it reports how much the *correct-pairing* score changed, how much the *mismatched*
    (generic) score changed, and the difference of the two, `signal_change`: the part of the gain that
    depends on having the right spectrum. The 95% interval is a bootstrap over spectra of the
    per-spectrum paired difference, so it is valid for comparing the two runs on these same spectra.
    """
    def load(path):
        return {r["idx"]: r for r in (json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())}

    A, B = load(path_a), load(path_b)
    ids = sorted(set(A) & set(B))
    n = len(ids)
    shifts = [s for s in shifts if s % n != 0]
    if not shifts:
        raise ValueError("too few shared spectra for the requested shifts")
    truth = [A[i]["smiles"] for i in ids]

    def scores(rows, shift):
        return pd.DataFrame([score_spectrum(truth[(j + shift) % n], rows[i]["cands"], rows[i].get("logps"))
                             for j, i in enumerate(ids)])

    ra, rb = scores(A, 0), scores(B, 0)
    na, nb = [scores(A, s) for s in shifts], [scores(B, s) for s in shifts]
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    out = {}
    for k in keys:
        d_correct = rb[k].to_numpy() - ra[k].to_numpy()
        d_null = np.mean([x[k].to_numpy() for x in nb], axis=0) - np.mean([x[k].to_numpy() for x in na], axis=0)
        d_signal = d_correct - d_null
        boots = d_signal[idx].mean(axis=1)
        out[k] = {"correct_change": d_correct.mean(), "mismatched_change": d_null.mean(),
                  "signal_change": d_signal.mean(),
                  "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)}
    return pd.DataFrame(out).T.round(3)


def score_file(path, ks=(1, 5, 10, 25)):
    """Score a candidates file. Returns (per-spectrum DataFrame, summary dict)."""
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        m = score_spectrum(r["smiles"], r["cands"], r.get("logps"), ks)
        rows.append({"idx": r["idx"], "smiles": r["smiles"], "inchikey": r["inchikey"], **m})
    df = pd.DataFrame(rows)
    return df, summarize(df)