"""Command-line inference from a pretrained control network.

Loads a saved model for a case study, integrates the state trajectory on a dense grid,
and prints the achieved objective alongside the published value. Optionally saves the
predicted control profile as a figure.

Examples
--------
    python -m src.infer --case 1
    python -m src.infer --case 4 --model models/case4.pt --plot case4_u.png
"""

import argparse
from pathlib import Path

from . import config
from .evaluate import evaluate, load_model, summary

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    parser = argparse.ArgumentParser(description="Inference from a pretrained control network.")
    parser.add_argument("--case", type=int, required=True, choices=sorted(config.CASES),
                        help="case study number (1-4)")
    parser.add_argument("--model", type=str, default=None,
                        help="path to a saved .pt model (default: models/<case>.pt)")
    parser.add_argument("--points", type=int, default=config.TEST_POINTS,
                        help=f"time points for evaluation (default: {config.TEST_POINTS})")
    parser.add_argument("--plot", type=str, default=None,
                        help="optional path to save the predicted u(t) figure")
    parser.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    args = parser.parse_args(argv)

    import torch
    device = torch.device("cpu") if args.cpu else config.DEVICE

    case = config.CASES[args.case]
    model_path = Path(args.model) if args.model else ROOT / "models" / f"{case.name}.pt"
    if not model_path.exists():
        parser.error(f"model file not found: {model_path}")

    model = load_model(case, str(model_path), device)
    objective, constraint_loss, t, u_pred, x_profiles = evaluate(case, model, args.points, device)

    print(summary(case, objective, constraint_loss))
    finals = ", ".join(f"x{i + 1}(tf)={x[-1]:.6g}" for i, x in enumerate(x_profiles))
    print(f"  final states: {finals}")

    if args.plot:
        from .plots import plot_u_profile
        control_label = "T(t)" if case.num == 1 else "u(t)"
        plot_u_profile(t, u_pred, control_label=control_label,
                       title=f"Case {case.num}: predicted {control_label}", save_path=args.plot)
        print(f"  saved plot -> {args.plot}")


if __name__ == "__main__":
    main()
