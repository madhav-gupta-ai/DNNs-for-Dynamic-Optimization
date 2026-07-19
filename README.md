# Deep Neural Networks for ODE-Based Dynamic Optimization in Chemical Processes

Code for the paper:

> Madhav Gupta and Jayaraman K. Valadi, **"Deep Neural Networks for ODE-Based Dynamic
> Optimization in Chemical Processes,"** *Data Management, Analytics and Innovation
> (ICDMAI 2025)*, Lecture Notes in Networks and Systems, Springer Nature Singapore,
> Kolkata, India, 2025, pp. 211–226.
> DOI: [10.1007/978-981-96-6534-1_13](https://doi.org/10.1007/978-981-96-6534-1_13)

This repository trains a deep neural network to learn a smooth, continuous profile for the control
variable `u(t)` in dynamic optimisation problems from chemical processes, where an objective is
optimised subject to a system of ODEs. The predicted control is propagated through the fourth-order
Runge-Kutta method to approximate the state trajectory, and the objective computed from that
trajectory is maximised by gradient descent through the rollout. The learnt control profile is
continuous, whereas traditional intelligent optimisation methods produce discrete solutions. The
method is tested on four chemical-process case studies (a batch reactor, a tubular reactor with
parallel reactions, a plug flow reactor with a catalyst blend, and fed-batch ethanol fermentation)
and compared against published results.

## Setup

Python 3.10:

```
pip install -r requirements.txt
```

The pretrained models ship with the repository (`models/`), so inference works out of the box.
Running the notebooks additionally needs Jupyter (`pip install jupyter`).

## Usage

Run inference from a pretrained model. This prints the objective on the 5000-point grid and compares
it against the published value:

```
python -m src.infer --case 1
python -m src.infer --case 4 --plot case4_u.png   # also save the predicted control profile
```

| Option | Meaning |
|---|---|
| `--case {1,2,3,4}` | case study to run (required) |
| `--model PATH` | model file to load (default: `models/case<N>.pt`) |
| `--points N` | time points for evaluation (default: 5000) |
| `--plot PATH` | save the predicted control profile to an image |
| `--cpu` | force CPU even if CUDA is available |

Train a case from scratch (seeded, using the tuned hyperparameters reported in the paper):

```python
from src import config
from src.train import train_case
from src.evaluate import evaluate, summary

case = config.CASES[1]
model = train_case(case)
objective, constraint_loss, *_ = evaluate(case, model)
print(summary(case, objective, constraint_loss))
```

The hyperparameters were selected with Bayesian optimisation, reproducible with
`python -m src.tune --case <N>` (expensive; the shipped models are already tuned). The pretrained
models reproduce the paper's objectives to within about 0.4% on the 5000-point grid, which
`python -m src.infer` reports per case; the original runs fixed no random seed, so training from
scratch lands within the same margin rather than at the exact published digits.

## Notebooks

The notebooks are committed with their outputs, so the figures are viewable directly on GitHub.

- [case1_batch_reactor.ipynb](notebooks/case1_batch_reactor.ipynb) to [case4_ethanol_fedbatch.ipynb](notebooks/case4_ethanol_fedbatch.ipynb): train or load a model, evaluate, and plot the optimal control and state profiles for each case

## License

The code is released under the [MIT License](LICENSE), © 2025 Madhav Gupta. The benchmark problems
are from the cited literature and remain the property of their respective authors.
