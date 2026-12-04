Project Title and short (1-3 sentence) description of what your project does,
a What it Does section that describes in one paragraph what your project does,
a Quick Start section that concisely explains how to run your project,
a Video Links section with direct links to your demo and technical walkthrough videos,
an Evaluation section that presents any quantitative results, accuracy metrics, or qualitative outcomes from testing,
and an Individual Contributions section for group projects that describes who did what.

# **MS2M: De-Novo generation of molecular structures from mass spectra using encoder-decoder bridging**

## What it Does
Our project was developed in response to the Enveda CASMI 2026 competition, which challenges participants to perform molecular structure elucidation by predicting a molecule's 2D chemical structure, encoded in a standardized string representation, from its corresponding mass spectrometry data. To address this task, we implemented an encoder-decoder architecture that integrates pretrained models for spectral representation learning and molecular structure generation. We evaluated multiple bridging architectures and hyperparameter configurations to optimize information transfer between the encoder and decoder, systematically comparing their performance to identify the configuration that achieved the best predictive results.

## Quick Start
Please see SETUP.md for full installation instructions and requirements.

Once set up, you will see the following project structure:

src/ — Core source code shared across the project. Contains data.py for data loading.

models/ — Standalone Python implementations of.

notebooks/ — Jupyter notebooks for exploration, experimentation, and final evaluation.

## Video Links


## Evaluation
We tested 4 different bridges (auxiliary model mlp, auxiliary resampler, no auxiliary model mlp, and no auxiliary resampler).

## Individual Contributions


project/
├── src/
│   ├── data.py          # SpecSmiles Dataset, collate fn, spectrum augmentations
│   ├── train.py         # train_one_stage(model, cfg, ...), early stopping, LR schedule, logging
│   ├── evaluate.py      # validity, MRR@25, top-k, Tanimoto, shuffled-spectra test
│   └── utils.py         # seeding, checkpoint save/load, InChIKey split helpers
├── models/
│   ├── spec_to_smiles.py   # the SpecToSmiles class
│   ├── configs/            # one yaml/json per run (stage, lr, prefix length, bridge type...)
│   └── checkpoints/        # bridge-only .pt files (git-ignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_train_stages.ipynb
│   ├── 03_ablations.ipynb
│   └── 04_error_analysis.ipynb
├── data/
│   ├── MassSpecGym.tsv     # git-ignored
│   └── make_split.py       # builds and saves the fold file (committed)
├── docs/                   # results tables, figures, design notes
├── videos/
├── environment.yml
├── ATTRIBUTION.md
└── README.md

Stage 1: train only the bridge. Freeze the encoder and decoder and train the projection at a high learning rate (roughly 1e-4 to 1e-3). A random bridge can't damage either pretrained model this way, and it learns to translate encoder outputs into something the decoder can read. An auxiliary fingerprint-prediction loss on the encoder side is a useful extra signal here.
Stage 2: unfreeze the decoder gently. Use LoRA, or full fine-tuning at a low learning rate (around 1e-5), while the bridge continues at a moderate rate. The decoder now learns to actually use the prefix. Watch SMILES validity as a forgetting detector.
Stage 3 (optional): unfreeze the encoder at a very low learning rate, if validation is still improving. Many setups skip it.
