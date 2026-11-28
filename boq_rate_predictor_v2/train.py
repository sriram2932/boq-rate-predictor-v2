"""Train all three models, compare them honestly, save the best.

The order of the work matters, and it is the same order a real ML
project follows:

1. Split the data first, stratified by trade, so no model ever sees
   the test items while it is being built or picked.
2. Pick the ridge alpha by cross-validation on train plus validation.
3. Score every model on the validation set, and pick the winner there.
   The test set is only touched once, at the end, to report the
   winner honestly.
4. Refit the winning kind of model on train plus validation, so the
   saved model has seen everything except the test items.
"""

import json
import os

from .data import load_history, split_data
from .models import (
    cross_val_mae,
    evaluate,
    pick_ridge_alpha,
    train_random_forest,
    train_ridge,
    train_torch_model,
)
from sklearn.ensemble import RandomForestRegressor

RESULTS_FILENAME = "results.json"
MODEL_FILENAME = "best_model.joblib"


def _fit_on(rows, model):
    """Refit a model of the same kind on a different set of rows."""
    if model.name.startswith("ridge"):
        return train_ridge(rows, alpha=model.estimator.alpha)
    if model.name.startswith("random forest"):
        return train_random_forest(rows)
    raise ValueError(f"Cannot refit model type: {model.name}")


def run_training(history_path, output_dir, seed=42):
    """Train, compare and save. Returns the full results dict."""
    rows = load_history(history_path)
    train_rows, val_rows, test_rows = split_data(rows, seed=seed)
    train_val_rows = train_rows + val_rows

    results = {
        "seed": seed,
        "n_items": len(rows),
        "split": {
            "train": len(train_rows),
            "validation": len(val_rows),
            "test": len(test_rows),
        },
        "models": {},
    }

    alpha, alpha_cv_mae, alpha_scores = pick_ridge_alpha(train_val_rows, seed=seed)
    ridge = train_ridge(train_rows, alpha=alpha)
    forest = train_random_forest(train_rows, seed=seed)
    net, best_epoch = train_torch_model(train_rows, val_rows, seed=seed)

    forest_cv_mae = cross_val_mae(
        train_val_rows,
        lambda: RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1),
        seed=seed,
    )

    for model in (ridge, forest, net):
        entry = {}
        if model is ridge:
            entry["cv_mae"] = alpha_cv_mae
            entry["alpha_scores"] = {str(k): v for k, v in alpha_scores.items()}
            entry["alpha"] = alpha
        elif model is forest:
            entry["cv_mae"] = forest_cv_mae
        else:
            entry["cv_mae"] = None
            entry["best_epoch"] = best_epoch
        entry["validation"] = evaluate(model, val_rows)
        results["models"][model.name] = entry

    val_scores = {
        name: entry["validation"]["mae"] for name, entry in results["models"].items()
    }
    winner_name = min(val_scores, key=val_scores.get)
    by_name = {ridge.name: ridge, forest.name: forest, net.name: net}
    winner = by_name[winner_name]

    if winner is net:
        final_model, final_epoch = train_torch_model(
            train_val_rows, epochs=best_epoch, early_stop=False, seed=seed
        )
        results["models"][winner_name]["best_epoch_final"] = final_epoch
        results["models"][winner_name]["test"] = evaluate(final_model, test_rows)
    else:
        final_model = _fit_on(train_val_rows, winner)
        results["models"][winner_name]["test"] = evaluate(final_model, test_rows)

    results["winner"] = winner_name
    results["winner_test_mae"] = results["models"][winner_name]["test"]["mae"]
    results["winner_test_r_squared"] = results["models"][winner_name]["test"][
        "r_squared"
    ]

    os.makedirs(output_dir, exist_ok=True)
    final_model.save(os.path.join(output_dir, MODEL_FILENAME))
    with open(os.path.join(output_dir, RESULTS_FILENAME), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    return results


def format_results(results):
    """Render the comparison table as plain text."""
    lines = [
        f"Items: {results['n_items']} "
        f"(train {results['split']['train']}, "
        f"validation {results['split']['validation']}, "
        f"test {results['split']['test']})",
        "",
        f"{'Model':<28} {'CV MAE':>10} {'Val MAE':>10} {'Val R2':>8}",
    ]
    for name, entry in results["models"].items():
        cv = f"SGD {entry['cv_mae']:.2f}" if entry["cv_mae"] is not None else "n/a"
        val = entry["validation"]
        lines.append(
            f"{name:<28} {cv:>10} SGD {val['mae']:>6.2f} {val['r_squared']:>8.3f}"
        )
    lines.append("")
    lines.append(f"Best on validation: {results['winner']}")
    test = results["models"][results["winner"]]["test"]
    lines.append(
        f"Test set (held out, {results['split']['test']} items): "
        f"MAE SGD {test['mae']:.2f}, R-squared {test['r_squared']:.3f}, "
        f"mean actual rate SGD {test['mean_actual']:.2f}"
    )
    return "\n".join(lines)
