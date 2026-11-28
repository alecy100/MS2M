"""Command-line entry point (used by Slurm):

    python -m src.run --config models/configs/stage1_resampler8.json
    python -m src.run --config models/configs/stage1_resampler8.json --generate 300
"""
import argparse
import json

from src.config import Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true", help="retrain even if metrics.json exists")
    ap.add_argument("--generate", type=int, default=0,
                    help="after training, sample 25 candidates for this many validation spectra and score them")
    args = ap.parse_args()

    from src.train import generate_eval, run          # imported late so --help works without torch
    cfg = Config.load(args.config)
    run(cfg, force=args.force)
    if args.generate:
        generate_eval(cfg, n_spectra=args.generate)


if __name__ == "__main__":
    main()
