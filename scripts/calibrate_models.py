"""Calibrate all detection models using held-out validation set."""

import argparse
from pathlib import Path

import numpy as np

from astraea.models.fusion.calibration import (
    CalibrationParams,
    expected_calibration_error,
    isotonic_fit,
    platt_scaling_fit,
    save_calibration,
    temperature_scaling_fit,
)


def main():
    parser = argparse.ArgumentParser(description="Calibrate detection models")
    parser.add_argument("--scores-dir", type=str, required=True,
                        help="Directory with {model_name}_scores.npz files (arrays: logits, labels)")
    parser.add_argument("--output-dir", type=str, default="./calibration")
    parser.add_argument("--method", type=str, default="platt", choices=["platt", "isotonic", "temperature"])
    args = parser.parse_args()

    scores_dir = Path(args.scores_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for npz_file in sorted(scores_dir.glob("*_scores.npz")):
        model_name = npz_file.stem.replace("_scores", "")
        data = np.load(npz_file)
        logits = data["logits"]
        labels = data["labels"]

        print(f"\nCalibrating {model_name} ({args.method})...")
        print(f"  Samples: {len(logits)}")

        # Pre-calibration ECE
        probs_pre = 1.0 / (1.0 + np.exp(-logits))
        ece_pre = expected_calibration_error(probs_pre, labels)
        print(f"  Pre-calibration ECE: {ece_pre:.4f}")

        # Fit calibration
        if args.method == "platt":
            params = platt_scaling_fit(logits, labels)
        elif args.method == "isotonic":
            params = isotonic_fit(probs_pre, labels)
        else:
            params = temperature_scaling_fit(logits, labels)

        # Post-calibration ECE
        from astraea.models.fusion.calibration import calibrate
        probs_post = calibrate(logits if args.method != "isotonic" else probs_pre, params)
        ece_post = expected_calibration_error(probs_post, labels)
        print(f"  Post-calibration ECE: {ece_post:.4f}")
        print(f"  Improvement: {ece_pre - ece_post:.4f}")

        save_calibration(params, output_dir / f"{model_name}_{args.method}.pkl")

    print("\nCalibration complete.")


if __name__ == "__main__":
    main()
