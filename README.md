# MS2M: De-novo generation of molecular structures from mass spectra using encoder-decoder bridging

MS2M predicts a molecule's structure directly from its tandem mass spectrum. Given a spectrum,
it generates SMILES strings — a text representation of chemical structure — with no candidate
database and no molecular formula supplied as a hint. The aim is to support structure
elucidation in biology and chemistry, where unknown compounds are a routine bottleneck in
drug discovery and metabolomics. Our goal is to de-novo predict molecular structure, as accurately as possible.

## What it Does

This project was inspired by the Enveda CASMI 2026 competition, which challenges participants to
perform molecular structure elucidation by predicting a molecule's 2D chemical structure, encoded
in a standardized string representation, from its corresponding mass spectrometry data. To address
this task we implemented an encoder-decoder architecture that connects two pretrained models: one
for spectral representation learning, one for molecular structure generation. A small trainable
**bridge** between them is the only component that learns the spectrum-to-structure mapping:

```
spectrum (61 peaks) -> DreaMS encoder (frozen) -> bridge -> prefix vectors -> GP-MoLFormer decoder -> SMILES
```

Training runs in two stages. Stage 1 trains only the bridge against a frozen decoder; stage 2
additionally adapts the decoder with LoRA adapters. We evaluated multiple bridging architectures
and hyperparameter configurations to optimize information transfer between the encoder and decoder,
systematically comparing their performance to identify the configuration that achieved the best
predictive results. Data is the [MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym)
benchmark, whose train/validation/test folds are split so that no molecule appears in more than one.

## Quick Start

```bash
git clone https://github.com/alecy100/MS2M.git
cd MS2M
```

Next, please see [docs/SETUP.md](docs/SETUP.md) for full installation instructions and
requirements. It walks through setting up the conda environment, installing the DreaMS library,
and downloading the dataset and pretrained weights.

Once set up, every run is launched from a JSON config. To reproduce the final model, train
stage 1 (bridge only), then stage 2 (which loads that checkpoint and adds LoRA adapters):

```bash
# Stage 1 — train the bridge against the frozen decoder
python -m src.run --config models/configs/resampler8_stage1_no_aux.json

# Stage 2 — the final model: adds LoRA rank 16 on top of the stage-1 bridge
python -m src.run --config models/configs/hparam_lora_r16.json

# Generate 25 candidate molecules for 300 validation spectra and score them
python -m src.run --config models/configs/hparam_lora_r16.json --generate 300
```

Training resumes automatically from the last checkpoint, and a run that has already finished just
reports its stored metrics instead of retraining. Because a run is defined entirely by its config,
any result in this repo can be reproduced from the `config.json` saved in its checkpoint folder.

```
MS2M/
├── src/                      # config, data pipeline, training loop, evaluation, CLI
├── models/
│   ├── spec_to_smiles.py     # model, bridges, auxiliary head, model builder
│   ├── configs/              # one JSON per run (the source of truth for that run)
│   └── checkpoints/          # weights, training logs, metrics, generated candidates
├── notebooks/                # one notebook per experiment
├── scripts/                  # Slurm submission scripts
├── results/                  # result tables exported by the notebooks
├── docs/                     # SETUP.md, ATTRIBUTION.md
└── data/                     # MassSpecGym dataset (not in git — see SETUP.md)
```

## Video Links

Video links are below since they exceed the GitHub file size limit.

| Video | Length | Link |
|---|---|---|
| Demo | 4:24 | https://youtu.be/NfuiO344AWA |
| Technical walkthrough | 9:36 | https://youtu.be/KMwPcDtP48c |

## Evaluation

Every comparison below was made on the **validation** fold. The test fold was held back and used
exactly once, on the single final model, so the test numbers are not inflated by model selection.

### Metrics

For each spectrum the model samples 25 candidate molecules. Candidates are ranked by how many
times the sampler produced them, breaking ties by log-probability.

- **Top-1 Tanimoto similarity** — structural similarity between the single highest-ranked
  candidate and the true molecule. Each molecule is encoded as a Morgan fingerprint, a bit vector
  marking which local substructures it contains, and Tanimoto similarity is the fraction of bits
  the two fingerprints share (shared bits ÷ bits set in either). 1.0 means the fingerprints are
  identical; 0.0 means no substructure in common. This is the "one guess" score.
- **Top-25 Tanimoto similarity** — the best Tanimoto similarity among all 25 candidates. This
  reflects the realistic use case, where a chemist is handed a shortlist rather than one answer,
  and credits the model for finding the right structure anywhere in that list. It is always at
  least as high as top-1.
- **Validity** — the fraction of generated strings that RDKit can parse into a chemically
  sensible molecule: correct SMILES syntax, legal valences, and rings that can be kekulized. It
  measures whether the decoder produces real chemistry at all, separately from whether it produces
  the *right* chemistry.

### Model architecture comparison

We tested two types of projection bridge — MLP-based and transformer-based (a resampler with 8
learned queries) — each with and without an auxiliary head predicting Molecular Access System
(MACCS) fingerprints, and each through both training stages. That is 8 runs in a controlled setup.
Results are documented in [notebooks/ablation1_eval_moldisj1500.ipynb](notebooks/ablation1_eval_moldisj1500.ipynb).

![Ablation 1 results: top-1 Tanimoto, top-25 Tanimoto and validity for all 8 runs](image.png)

The bridges performed similarly, and all of them improved substantially in stage 2 over stage 1
(for example 0.103 to 0.139 top-1 Tanimoto for the resampler), confirming that adapting the
decoder with LoRA is worth the extra stage. The auxiliary head didn't seem to make much of a
difference. We settled on resampler-8 without the auxiliary head, since it slightly outperformed
the rest.

### Hyperparameter tuning

Next we tuned the two hyperparameters with the most influence on the chosen architecture: LoRA
rank (4, 8, 16, 32) and sampling temperature (0.3, 0.5, 0.7, 1.0), as a full 16-configuration
grid. Results are in [notebooks/hparam_tuning.ipynb](notebooks/hparam_tuning.ipynb).

![Hyperparameter grid: top-1 Tanimoto across LoRA rank and sampling temperature](image-1.png)

We settled on LoRA rank 16 at temperature 0.5. It had the highest top-1 (0.149) and top-25 (0.242)
Tanimoto similarity, and while its validity wasn't the highest, it wasn't far behind (0.965 against
0.978 for the best). Temperature 1.0 was clearly too high: validity collapsed to roughly 0.80-0.85
across every rank.

### Final model on the test fold

The selected model — resampler-8 bridge, no auxiliary head, LoRA rank 16, temperature 0.5 — was
then run once on 3,000 held-out test spectra. Brackets are 95% bootstrap confidence intervals.

| Metric | Test (3,000 spectra) | Validation (reference) |
|---|---|---|
| Top-1 Tanimoto | **0.149** [0.146, 0.153] | 0.149 [0.140, 0.159] |
| Top-25 Tanimoto | **0.255** [0.249, 0.260] | 0.242 [0.230, 0.256] |
| Validity | **0.953** [0.951, 0.956] | 0.965 [0.958, 0.972] |

Test performance matched validation almost exactly, which indicates the tuning process did not
overfit the validation fold. On 0.7% of test spectra the exact correct structure appeared somewhere
in the 25 candidates. A full failure breakdown is in
[notebooks/final_test_error_analysis.ipynb](notebooks/final_test_error_analysis.ipynb).

## Individual Contributions

**Alec Yang**: model architecture design, ablation testing, hyperparameter tuning, statistical tests

**Zachary Kuo**: model architecture, source files, Slurm scripts
