# BOQ Rate Predictor v2

I am a quantity surveyor learning machine learning, and this is the second version of my BOQ rate predictor. Version 1 was ridge regression that I wrote from scratch with the standard library only. This version rebuilds it with real ML tools, scikit-learn and PyTorch, and compares three models properly instead of assuming one is best.

It learns from past priced BOQ items and predicts a rate for a new item, from the words in its description, its unit and its quantity. Same question as v1, better process.

## What it does

You give it a history file of priced BOQ items. It trains three models, a ridge regression, a random forest and a small PyTorch neural net, and picks the winner on a validation set it held back. Then it reports how the winner does on a test set it never touched during training or selection, and saves the winner so you can predict rates with it.

## Results

These are the real numbers from running `train` on the sample data, seed 42. All errors are in Singapore dollars.

| Model | CV MAE | Validation MAE | Validation R2 |
| --- | --- | --- | --- |
| Ridge (alpha 0.1) | SGD 12.22 | SGD 17.29 | 0.822 |
| Random forest (300 trees) | SGD 15.87 | SGD 17.86 | 0.896 |
| PyTorch neural net | not run | SGD 45.22 | 0.437 |

The winner on validation was ridge, alpha 0.1. On the held out test set of 25 items it scored MAE SGD 2.99 and R-squared 0.996, against a mean actual rate of SGD 71.36.

Read that test score with care. The test set is small and it happens to hold no expensive M and E items, while the validation set held two kitchen sinks near SGD 280. The sample data also has near duplicate descriptions across the splits, so items in the test set look a lot like items the model trained on. The cross validated MAE of SGD 12.22 is the number I trust most. It says the model is typically within about SGD 12 of the true rate, which is good for a starting point and not good enough to put in a tender unchecked.

The honest headline is that the simple model won. The neural net did worst by a clear margin, which is what you expect on 122 items. A net with thousands of weights and 73 training rows has far more freedom than data, so it memorises instead of learning. I kept it in the repo because the comparison is the point: on small data, the simple model wins, and saying so is better than hiding it.

Version 1 scored MAE SGD 10.72 and R-squared 0.968 on its own 80/20 split. The splits are different, so the two numbers are not directly comparable, but they tell the same story. The v1 model was already decent. What v2 adds is the process: proper splits, cross-validation, and a comparison instead of a single model.

## Sample data

The file `data/history.csv` holds the same 122 priced items as v1, across concrete, reinforcement steel, formwork, blockwork, finishes and M and E. These are sample rates I made up to follow realistic Singapore construction patterns. They are not prices from a real project or a real client. Treat them as practice data.

## How to run it

You need Python 3.10 or newer.

Install the dependencies. PyTorch comes from the CPU index so the download stays small and does not pull in CUDA libraries:

```bash
pip install -r requirements.txt
```

Train all three models, compare them, and save the best:

```bash
python -m boq_rate_predictor_v2 train data/history.csv
```

Predict a rate for a new item:

```bash
python -m boq_rate_predictor_v2 predict --description "Grade 30 concrete in foundations" --unit m3 --quantity 120
```

Options for training: `--seed` sets the random seed (default 42), and `--output-dir` sets where the model and results go (default `models/`).

Run the tests:

```bash
python -m pytest tests/ -v
```

## How it works

The data is split before anything is trained: 60 percent train, 20 percent validation, 20 percent test, stratified by trade so every trade appears in each set. The split happens first so no model ever sees the test items while it is being built or picked.

Features come from the item in three parts. Words in the description become TF-IDF weights, so "Grade 40" and "columns" each push the rate in their own direction and common words like "in" count for almost nothing. The unit is one-hot encoded, because a rate per m3 and a rate per kg live on very different scales. The quantity goes in as log1p then standardised, since doubling a quantity does not double a rate.

Every model predicts the log of the rate, then converts back to dollars. That matters because rates here run from about SGD 2 per kg of steel to SGD 450 for a water closet suite, so an error of SGD 10 means something very different at each end. Every metric is computed in dollars after converting back.

Model selection follows the order a real project follows. The ridge alpha is picked by 5-fold cross-validation on train plus validation. Each model is scored on the validation set, and the lowest validation MAE wins. The winner is refit on train plus validation, so the saved model has seen everything except the test items, and the test set is scored once at the end.

The neural net is a small feed-forward net, 64 then 32 hidden units with dropout, trained with Adam and early stopping on the validation set. When it wins, the final model is refit for the same number of epochs without early stopping, so the test set is never used to decide when to stop.

## Honest scope

This is a learning project, not a pricing service. It works best on items that look like the ones in its history file, and it will be wrong on anything unusual. The sample data is small and made up, so the predictions are a starting point for a human to check, not a number to put in a tender. If you use your own history file with real rates, it will do better, but you should still check every rate before it goes anywhere near a client.

The neural net result is part of the lesson. On a bigger dataset it might earn its place. On 122 items it does not, and the repo says so plainly.

## Project structure

- `boq_rate_predictor_v2/data.py` - loading the history CSV and the stratified train/validation/test split
- `boq_rate_predictor_v2/features.py` - TF-IDF description, one-hot unit, log quantity
- `boq_rate_predictor_v2/models.py` - ridge, random forest and the PyTorch net, plus save and load
- `boq_rate_predictor_v2/metrics.py` - MAE and R-squared in dollars
- `boq_rate_predictor_v2/train.py` - the training run: cross-validation, comparison, saving the winner
- `boq_rate_predictor_v2/cli.py` - the command line interface
- `data/history.csv` - sample priced BOQ items
- `tests/` - pytest tests for data, features, models and the CLI

## Related

- [boq-rate-predictor](https://github.com/sriram2932/boq-rate-predictor) - version 1, ridge regression written from scratch with the standard library only.

## Licence

MIT. See `LICENSE`.
