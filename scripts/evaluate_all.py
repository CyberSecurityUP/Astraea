"""Run full evaluation suite: in-domain, cross-domain, robustness, calibration."""

import argparse

import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, roc_curve

from astraea.models.fusion.calibration import expected_calibration_error


def compute_eer(scores, labels):
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return (fpr[idx] + fnr[idx]) / 2


def evaluate_model(name, scores, labels):
    auc = roc_auc_score(labels, scores)
    preds = (np.array(scores) >= 0.5).astype(int)
    f1 = f1_score(labels, preds)
    eer = compute_eer(scores, labels)
    ece = expected_calibration_error(np.array(scores), np.array(labels))
    print(f"  {name}: AUC={auc:.4f} F1={f1:.4f} EER={eer:.4f} ECE={ece:.4f}")
    return {"auc": auc, "f1": f1, "eer": eer, "ece": ece}


def main():
    parser = argparse.ArgumentParser(description="Run full evaluation suite")
    parser.add_argument("--results-dir", type=str, required=True,
                        help="Dir with {model}_{dataset}_results.npz (scores, labels)")
    args = parser.parse_args()

    from pathlib import Path
    results_dir = Path(args.results_dir)

    print("=" * 60)
    print("ASTRAEA — Full Evaluation Report")
    print("=" * 60)

    for npz_file in sorted(results_dir.glob("*.npz")):
        data = np.load(npz_file)
        name = npz_file.stem
        evaluate_model(name, data["scores"], data["labels"])

    print("\n" + "=" * 60)
    print("Evaluation complete.")


if __name__ == "__main__":
    main()
