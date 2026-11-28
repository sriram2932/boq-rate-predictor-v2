"""End to end tests for the command line interface."""

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args, cwd=REPO_ROOT, timeout=600):
    return subprocess.run(
        [sys.executable, "-m", "boq_rate_predictor_v2", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_train_runs_and_saves_model_and_results(tmp_path):
    output_dir = tmp_path / "models"
    result = run_cli("train", "data/history.csv", "--output-dir", str(output_dir))
    assert result.returncode == 0, result.stderr
    assert "Best on validation" in result.stdout
    assert "Test set" in result.stdout
    assert (output_dir / "best_model.joblib").exists()
    results = json.loads((output_dir / "results.json").read_text())
    assert results["n_items"] == 122
    assert results["split"] == {"train": 73, "validation": 24, "test": 25}
    assert results["winner"] in results["models"]
    assert results["winner_test_mae"] > 0


def test_predict_uses_saved_model(tmp_path):
    output_dir = tmp_path / "models"
    trained = run_cli("train", "data/history.csv", "--output-dir", str(output_dir))
    assert trained.returncode == 0, trained.stderr
    result = run_cli(
        "predict",
        "--description",
        "Grade 30 concrete in foundations",
        "--unit",
        "m3",
        "--quantity",
        "120",
        "--model",
        str(output_dir / "best_model.joblib"),
    )
    assert result.returncode == 0, result.stderr
    assert "Predicted rate: SGD" in result.stdout
    assert "Model:" in result.stdout
