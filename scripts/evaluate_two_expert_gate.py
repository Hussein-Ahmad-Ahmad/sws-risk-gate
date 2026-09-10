"""Evaluate two stored expert forecast streams."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from risk_aware_sws import RiskAwareGate, evaluate_stream


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a two-expert gate from an NPZ forecast file.")
    parser.add_argument("--input", type=Path, required=True, help="NPZ file with targets, pred_patchtst, and pred_dlinear arrays")
    parser.add_argument("--output", type=Path, required=True, help="JSON metrics file")
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--distress-threshold", type=float, default=None)
    args = parser.parse_args()

    with np.load(args.input) as arrays:
        required = ("targets", "pred_patchtst", "pred_dlinear")
        missing = [name for name in required if name not in arrays]
        if missing:
            raise ValueError(f"Missing NPZ arrays: {', '.join(missing)}")
        predictions = np.stack((arrays["pred_patchtst"], arrays["pred_dlinear"]), axis=1)
        metrics = evaluate_stream(
            predictions,
            arrays["targets"],
            RiskAwareGate(args.alpha, args.beta, args.distress_threshold),
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics.__dict__, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
