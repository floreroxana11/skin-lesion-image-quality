"""Reproduce the JPEG 90 contrast and brightness 1.8 class counts from saved predictions."""

import numpy as np
import pandas as pd

from bootstrap_results import PROJECT_ROOT, SEED, lesion_weights


def paired_predictions(original, variants, kind, setting):
    rows = variants.loc[
        (variants.degradation == kind) & (variants.parameter == setting)
    ].set_index("image_id")
    if not rows.index.is_unique or not original.index.is_unique:
        raise ValueError(f"Duplicate image IDs for {kind} {setting} or original")
    if not rows.index.sort_values().equals(original.index.sort_values()):
        raise ValueError(f"Image IDs differ for {kind} {setting}")
    rows = rows.loc[original.index]
    for column in ("lesion_id", "true_label"):
        if not rows[column].equals(original[column]):
            raise ValueError(f"Inconsistent {column} for {kind} {setting}")
    return rows.predicted_label


def main():
    root = PROJECT_ROOT / "results"
    columns = ["image_id", "lesion_id", "true_label", "predicted_label"]
    original = pd.read_csv(root / "original_predictions.csv", usecols=columns)
    original = original.set_index("image_id")
    variants = pd.read_csv(
        root / "degraded_predictions.csv", usecols=columns + ["degradation", "parameter"]
    )
    jpeg = paired_predictions(original, variants, "jpeg", 90)
    bright = paired_predictions(original, variants, "brightness", 1.8)
    labels = original.true_label
    before = original.predicted_label
    delta = (jpeg == labels).astype(int) - (before == labels).astype(int)
    weights = lesion_weights(original.lesion_id, np.random.default_rng(SEED))
    samples = [np.average(delta, weights=w) for w in weights]
    low, high = np.percentile(samples, [2.5, 97.5])
    print(f"JPEG 90 vs original ({len(delta)} images, {len(samples)} lesion resamples)")
    print(f"Corrected: {(delta == 1).sum()}, newly incorrect: {(delta == -1).sum()}")
    print(f"Accuracy change: {100*delta.mean():.2f} pp (95% CI {100*low:.2f} to {100*high:.2f})")

    nv = labels == "nv"
    for name, prediction in [("Original", before), ("Brightness 1.8", bright)]:
        correct = (prediction[nv] == "nv").sum()
        recall = (prediction == labels).groupby(labels).mean()
        print(f"{name}: accuracy {(prediction == labels).mean():.2%}, "
              f"balanced accuracy {recall.mean():.2%}")
        print(f"Predicted nv: {(prediction == 'nv').sum()}, "
              f"nv recall: {correct}/{nv.sum()} ({recall['nv']:.2%})")
    errors = bright[nv & (bright != "nv")]
    print(f"Misclassified naevi at brightness 1.8 ({len(errors)}): {errors.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
