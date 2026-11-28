"""The three models this repo compares.

All three learn the same thing, the log of the rate, from the same
features. Working in log space matters because rates here run from
about SGD 2 per kg of steel to SGD 450 for a water closet suite, so
an error of SGD 10 means something very different at each end.
Predictions are converted back to dollars before any metric is
computed, so every number you see is in real money.

- Ridge regression on TF-IDF features. Simple, fast, and hard to beat
  on 122 items. The alpha is picked by cross-validation.
- Random forest. It can learn that a rate depends on combinations,
  like grade and element together, which a linear model cannot.
- A small PyTorch neural net. Two hidden layers, dropout, early
  stopping on the validation set. Included to show the framework
  comparison honestly, not because it is expected to win on data
  this small.
"""

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_predict, KFold

from .features import FeatureBuilder
from .metrics import mae, r_squared

RIDGE_ALPHAS = [0.1, 1.0, 10.0, 100.0]
FOREST_TREES = 300


def _log_rates(rows):
    return np.log([row["rate"] for row in rows])


def _to_rates(log_predictions):
    return np.exp(np.asarray(log_predictions, dtype=float))


class SklearnRateModel:
    """A scikit-learn estimator plus its feature builder, saved together."""

    def __init__(self, name, estimator, builder):
        self.name = name
        self.estimator = estimator
        self.builder = builder

    def predict_rows(self, rows):
        """Predict rates in dollars for a list of BOQ rows."""
        features = self.builder.transform(rows)
        return _to_rates(self.estimator.predict(features))

    def save(self, path):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        return joblib.load(path)


def train_ridge(train_rows, alpha=1.0):
    """Fit a ridge model on the training rows."""
    builder = FeatureBuilder()
    features = builder.fit_transform(train_rows)
    estimator = Ridge(alpha=alpha)
    estimator.fit(features, _log_rates(train_rows))
    return SklearnRateModel(f"ridge (alpha={alpha})", estimator, builder)


def train_random_forest(train_rows, n_estimators=FOREST_TREES, seed=42):
    """Fit a random forest on the training rows."""
    builder = FeatureBuilder()
    features = builder.fit_transform(train_rows)
    estimator = RandomForestRegressor(
        n_estimators=n_estimators, random_state=seed, n_jobs=-1
    )
    estimator.fit(features, _log_rates(train_rows))
    return SklearnRateModel(
        f"random forest ({n_estimators} trees)", estimator, builder
    )


def cross_val_mae(rows, make_model, cv=5, seed=42):
    """Out-of-fold MAE in dollars, from 5-fold cross-validation.

    The model is rebuilt from scratch on each fold, so the score is
    an honest estimate of how it does on items it has not seen.
    Only used for the scikit-learn models. The neural net is compared
    on the validation split instead, because early stopping needs a
    fixed validation set inside each fold.
    """
    builder = FeatureBuilder()
    features = builder.fit_transform(rows)
    targets = _log_rates(rows)
    folds = KFold(n_splits=cv, shuffle=True, random_state=seed)
    out_of_fold = cross_val_predict(
        make_model(), features, targets, cv=folds
    )
    return mae([row["rate"] for row in rows], _to_rates(out_of_fold))


def pick_ridge_alpha(rows, cv=5, seed=42):
    """Pick the ridge alpha with the lowest cross-validated MAE."""
    best_alpha, best_mae = None, float("inf")
    scores = {}
    for alpha in RIDGE_ALPHAS:
        score = cross_val_mae(rows, lambda a=alpha: Ridge(alpha=a), cv=cv, seed=seed)
        scores[alpha] = score
        if score < best_mae:
            best_alpha, best_mae = alpha, score
    return best_alpha, best_mae, scores


class RateNet(nn.Module):
    """Small feed-forward net: input, 64, 32, one output."""

    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class TorchRateModel:
    """A PyTorch net plus its feature builder, saved together."""

    def __init__(self, name, model, builder):
        self.name = name
        self.model = model
        self.builder = builder

    def predict_rows(self, rows):
        """Predict rates in dollars for a list of BOQ rows."""
        self.model.eval()
        features = self.builder.transform(rows)
        with torch.no_grad():
            tensor = torch.tensor(features, dtype=torch.float32)
            predictions = self.model(tensor).numpy()
        return _to_rates(predictions)

    def save(self, path):
        joblib.dump(self, path)

    @classmethod
    def load(cls, path):
        return joblib.load(path)


def train_torch_model(
    train_rows, val_rows=None, epochs=300, patience=25, seed=42, early_stop=True
):
    """Train the neural net, with early stopping on the validation set.

    Returns the model and the number of epochs it actually ran. With
    early stopping, the best weights seen on validation are kept, not
    the last ones. With early_stop off, pass the epoch count directly
    and the final weights are kept, which is how the final model is
    refit on train plus validation without touching the test set.
    """
    if early_stop and val_rows is None:
        raise ValueError("Early stopping needs a validation set.")
    torch.manual_seed(seed)
    np.random.seed(seed)
    builder = FeatureBuilder()
    train_x = builder.fit_transform(train_rows)
    train_y = _log_rates(train_rows)

    train_tensor = torch.tensor(train_x, dtype=torch.float32)
    train_target = torch.tensor(train_y, dtype=torch.float32)

    if early_stop:
        val_x = builder.transform(val_rows)
        val_y = _log_rates(val_rows)
        val_tensor = torch.tensor(val_x, dtype=torch.float32)
        val_target = torch.tensor(val_y, dtype=torch.float32)

    model = RateNet(train_x.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=0.01)
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    quiet_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimiser.zero_grad()
        loss = loss_fn(model(train_tensor), train_target)
        loss.backward()
        optimiser.step()

        if not early_stop:
            best_epoch = epoch
            continue

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_tensor), val_target))
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            quiet_epochs = 0
        else:
            quiet_epochs += 1
        if quiet_epochs >= patience:
            break

    if early_stop:
        model.load_state_dict(best_state)
    model.eval()
    wrapped = TorchRateModel("pytorch neural net", model, builder)
    return wrapped, best_epoch


def evaluate(model, rows):
    """MAE and R-squared in dollars for a model on these rows."""
    actual = [row["rate"] for row in rows]
    predicted = model.predict_rows(rows)
    return {
        "mae": mae(actual, predicted),
        "r_squared": r_squared(actual, predicted),
        "mean_actual": float(np.mean(actual)),
    }
