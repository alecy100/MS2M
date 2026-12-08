# Setup

Step-by-step installation for **MS2M** (De-Novo Generation of Molecular Structures from Mass Spectra using Encoder-Decoder Bridging.).

Everything runs in a single Conda environment named `dreams`.

> **Note:** The DreaMS library is not on PyPI and has to be
> built on your machine, and it pins older versions of several packages. We provided an environment.yml, but we don't recommend 
> installing from it, since tends to resolve to newer versions that then break DreaMS. Follow the steps below
> instead; they are adapted from the DreaMS authors' instructions to fit this project.

## 1. Install DreaMS (the spectrum encoder)

Clone DreaMS **outside this project**:

```bash
git clone https://github.com/pluskal-lab/DreaMS.git
cd DreaMS
```

DreaMS's setup reads `CONDA_CHANNELS`. Set it before creating the environment, or conda raises a syntax
error on some versions:

```bash
export CONDA_CHANNELS=conda-forge,nvidia,bioconda
```

Create and activate the environment. The Python version is pinned because DreaMS's dependencies do not
all resolve on newer Python:

```bash
conda create -n dreams python==3.11.0 --yes
conda activate dreams
```

Install DreaMS in editable mode, which also pulls in PyTorch, PyTorch Lightning, RDKit, pandas and NumPy:

```bash
pip install -e .            # run this from inside the DreaMS clone
```

## 2. Add this project's extra packages

This project also needs Hugging Face `transformers` (the GP-MoLFormer decoder) and `peft` (the LoRA
adapters). Installing them normally would upgrade packages DreaMS depends on, so first record the versions
pip just installed:

```bash
pip list --format=freeze --exclude-editable > ~/dreams-constraints.txt
```

Then install with that file as a constraints list (`-c`). Constraints let pip add new packages but forbid it
from changing the pinned ones:

```bash
pip install transformers accelerate peft -c ~/dreams-constraints.txt
```

**Use `-c ~/dreams-constraints.txt` for every later `pip install` in this environment,** for the same reason.

Optional, only if you want to execute notebooks headlessly from inside this environment
(`scripts/run_notebook.sbatch` does not need it — see step 6):

```bash
pip install nbconvert -c ~/dreams-constraints.txt
```

## 3. Get the dataset

The project reads [MassSpecGym](https://huggingface.co/datasets/roman-bushuiev/MassSpecGym) (MIT licensed),
a single ~260 MB TSV of 231,104 spectra that already carries the official `fold` column
(`train` / `val` / `test`), so no splitting is needed. Download `data/MassSpecGym1.5.tsv` from the Hugging Face
repository and save it in this project as:

```
data/MassSpecGym1_5.tsv
```

That filename is what `Config.data_path` expects; rename the download, or point `data_path` at your own path.
The `data/` directory is git-ignored, so the file never lands in the repository.

Expected contents: columns `identifier, mzs, intensities, smiles, inchikey, formula, precursor_formula,
parent_mass, precursor_mz, adduct, instrument_type, collision_energy, fold, simulation_challenge`, split
194,119 / 19,429 / 17,556 spectra across train / val / test. 

## 4. Pretrained weights

DreaMS downloads a checkpoint on first use and caches it in your DreaMS clone under
`dreams/models/pretrained/` (`ssl_model.ckpt`). 

The GP-MoLFormer decoder (`ibm-research/GP-MoLFormer-Uniq`, about 157 M parameters) is downloaded from
Hugging Face on first use and cached in `~/.cache/huggingface/`. It needs `trust_remote_code=True` because
the model ships its own modelling code.

## 5. Register the Jupyter kernel

So notebooks can select this environment:

```bash
python -m ipykernel install --user --name dreams --display-name "Python (dreams)"
```

## Running the project

Configs are JSONs that configure each run, stored in `models/configs/`. It's copied into the run's checkpoint
directory so any result can be traced back to the settings that produced it.

```bash
# train one run (resumes automatically if interrupted; returns immediately if already finished)
python -m src.run --config models/configs/resampler8_stage1_no_aux.json

# train, then sample 25 candidates for 300 validation spectra and score them
python -m src.run --config models/configs/resampler8_stage1_no_aux.json --generate 300

# discard an existing run and train it from scratch
python -m src.run --config models/configs/resampler8_stage1_no_aux.json --force
```

Stage 2 configs set `init_from` to a finished stage 1 run, so train stage 1 first.

### On a Slurm cluster

Both scripts below take their target as an argument, create no files outside the project, and are safe to
resubmit: training resumes from `last.pt` and generation skips spectra it has already done. `logs/` must
exist first, because Slurm will not create it.

```bash
mkdir -p logs

# train one config on a GPU node
sbatch --job-name=lora_r16 scripts/train_config.sbatch models/configs/hparam_lora_r16.json

# execute a notebook headlessly; outputs are written back into the .ipynb
sbatch --job-name=ablation1 scripts/run_notebook.sbatch notebooks/resampler8_stage1-2_no_aux.ipynb

# request a particular GPU type (command-line flags override the #SBATCH lines in the script)
sbatch --gres=gpu:a5000:1 --job-name=final_test scripts/run_notebook.sbatch notebooks/final_test_error_analysis.ipynb

squeue -u $USER                       # PD = queued, R = running
tail -f logs/<job-name>_<job-id>.out  # progress
```

`scripts/run_notebook.sbatch` runs `jupyter nbconvert` from the base Conda installation and launches the
`dreams` kernel registered in step 5, so `nbconvert` does not have to be installed inside the environment.
Override the interpreter it uses with `JUPYTER=/path/to/jupyter` if your base install has no `jupyter`.

## Troubleshooting
**`fast_transformers` warnings during training:** Harmless. GP-MoLFormer prefers a custom attention kernel
and falls back to a standard implementation. The notebooks filter these messages out for readability.