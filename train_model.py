"""Train, tune and evaluate all churn models and save every artefact.

Usage (from the project folder):
    python train_model.py           # full tuning (about 2-6 minutes)
    python train_model.py --fast    # quick run with a smaller search
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the bank churn models.")
    parser.add_argument("--fast", action="store_true", help="smaller hyper-parameter search (quick test)")
    args = parser.parse_args()

    from src.modeling import train_and_save

    train_and_save(fast=args.fast)


if __name__ == "__main__":  # required on Windows: joblib spawns worker processes
    main()
