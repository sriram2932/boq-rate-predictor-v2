"""Command line interface for the BOQ rate predictor v2."""

import argparse
import os
import sys

import joblib

from .data import load_history
from .train import MODEL_FILENAME, RESULTS_FILENAME, format_results, run_training


def _default_history():
    """Find data/history.csv, from the working directory or the repo."""
    local = os.path.join(os.getcwd(), "data", "history.csv")
    if os.path.exists(local):
        return local
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(repo, "data", "history.csv")


def _default_output_dir():
    """Default output folder: models/ next to this package, or under cwd."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(repo, "models")


def cmd_train(args):
    """Train all three models, compare them, save the best."""
    results = run_training(args.history, args.output_dir, seed=args.seed)
    print(format_results(results))
    print("")
    print(f"Best model saved to {os.path.join(args.output_dir, MODEL_FILENAME)}")
    print(f"Full results saved to {os.path.join(args.output_dir, RESULTS_FILENAME)}")
    return 0


def cmd_predict(args):
    """Predict a rate for one item with the saved best model.

    If no saved model exists yet, training runs first so there is one.
    """
    model_path = args.model or os.path.join(_default_output_dir(), MODEL_FILENAME)
    if not os.path.exists(model_path):
        print("No saved model found, training first.")
        run_training(_default_history(), _default_output_dir())
    model = joblib.load(model_path)
    row = {
        "description": args.description,
        "unit": args.unit,
        "quantity": args.quantity,
    }
    rate = float(model.predict_rows([row])[0])
    print(f"Predicted rate: SGD {rate:.2f} per {args.unit}")
    print(f"Model: {model.name}")
    return 0


def build_parser():
    """Build the argument parser for the train and predict commands."""
    parser = argparse.ArgumentParser(
        prog="boq_rate_predictor_v2",
        description="Predict BOQ item rates with scikit-learn and PyTorch.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser(
        "train", help="Train three models, compare them, save the best."
    )
    train.add_argument("history", help="Path to a history CSV file.")
    train.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for the splits (default 42).",
    )
    train.add_argument(
        "--output-dir",
        default=None,
        help="Where to save the model and results (default models/).",
    )
    train.set_defaults(func=cmd_train)

    predict = subparsers.add_parser("predict", help="Predict a rate for one item.")
    predict.add_argument("--description", required=True, help="BOQ item description.")
    predict.add_argument("--unit", required=True, help="Unit, e.g. m3, kg, m2.")
    predict.add_argument("--quantity", type=float, required=True, help="Quantity.")
    predict.add_argument(
        "--model",
        default=None,
        help="Path to a saved model file (default models/best_model.joblib).",
    )
    predict.set_defaults(func=cmd_predict)
    return parser


def main(argv=None):
    """Entry point for the command line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "output_dir", None) is None and args.command == "train":
        args.output_dir = _default_output_dir()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
