"""Bayesian hyperparameter search (Optuna), as used to obtain the paper's Table 2.

This reproduces the tuning procedure from the original per-case scripts: each trial
proposes an architecture and learning rates (plus penalty settings for the constrained
case), trains a fresh network, and scores it by the objective on the dense grid. It is
provided for completeness; a full study is expensive (hours on CPU) and is not required
to use the shipped, already-tuned models.

Example
-------
    python -m src.tune --case 1 --trials 30
"""

import argparse
from dataclasses import replace
from pathlib import Path

import optuna
import pandas as pd

from . import config
from .evaluate import evaluate
from .train import train_case

ROOT = Path(__file__).resolve().parent.parent


def _objective(trial, base_case):
    params = dict(
        num_hidden_layers=trial.suggest_int("num_hidden_layers", 2, 6),
        num_neurons=trial.suggest_int("num_neurons", 10, 100),
        pretrain_lr=trial.suggest_float("pretrain_lr", 1e-4, 1e-2, log=True),
        retrain_lr=trial.suggest_float("retrain_lr", 1e-5, 1e-3, log=True),
    )
    if base_case.constraints_exist:
        params["penalty_weight_base"] = trial.suggest_float("penalty_weight_base", 1e6, 1e7, log=True)
        params["penalty_inc_epoch"] = int(
            trial.suggest_float("penalty_inc_epoch", 0.01, 0.25) * config.RETRAIN_EPOCHS)

    case = replace(base_case, **params)
    model = train_case(case, verbose=False)
    objective, constraint_loss, *_ = evaluate(case, model)

    # Reject trials that violate the constraint (matches the original scripts).
    if base_case.constraints_exist and constraint_loss > 1e-4:
        return 0.0
    return objective


def main(argv=None):
    parser = argparse.ArgumentParser(description="Optuna hyperparameter search for a case study.")
    parser.add_argument("--case", type=int, required=True, choices=sorted(config.CASES))
    parser.add_argument("--trials", type=int, default=30, help="number of Optuna trials")
    parser.add_argument("--out", type=str, default=None,
                        help="CSV path for trial results (default: results/optuna_<case>.csv)")
    args = parser.parse_args(argv)

    base_case = config.CASES[args.case]
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: _objective(t, base_case), n_trials=args.trials)

    print("Best hyperparameters:", study.best_params)
    print("Best objective value:", study.best_value)

    out = Path(args.out) if args.out else ROOT / "results" / f"optuna_{base_case.name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**t.params, "objective": t.value} for t in study.trials]
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved results -> {out}")


if __name__ == "__main__":
    main()
