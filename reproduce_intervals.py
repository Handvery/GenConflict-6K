"""Recompute the conditional 95% intervals from GenConflict-6K paired responses."""
import argparse
import csv
from pathlib import Path
from statistics import NormalDist
from tempfile import TemporaryDirectory

import numpy as np

from reproduce_tables import MODELS, ROOT, archived_runs, load_manifest, scored_rows


CLASSES = ("real", "synthetic")
OUTCOMES = ("I", "T", "O")
SEED = 20261207
REPLICATES = 50_000
Z = NormalDist().inv_cdf(0.975)
LEFT, RIGHT = np.triu_indices(len(MODELS), k=1)


def wilson(count, n):
    """Pointwise Wilson score limits for a single model, image class and outcome."""
    p = count / n
    scale = 1 + Z ** 2 / n
    center = (p + Z ** 2 / (2 * n)) / scale
    radius = Z * np.sqrt(p * (1 - p) / n + Z ** 2 / (4 * n ** 2)) / scale
    return (0 if count == 0 else center - radius, 1 if count == n else center + radius)


def load_outcomes():
    """One row per sorted image ID. For ineligible model–image pairs all three flags are 0."""
    manifest = load_manifest(ROOT)
    ids = sorted(manifest)
    index = {sid: i for i, sid in enumerate(ids)}
    labels = np.array([manifest[sid]["label"] for sid in ids])
    outcomes = np.zeros((len(ids), len(MODELS), len(OUTCOMES)), dtype=np.int8)
    for j, (model, predictions) in enumerate(archived_runs()):
        for sid, image_ok, text_ok, outcome in scored_rows(model, manifest, predictions):
            if image_ok and text_ok:
                outcomes[index[sid], j, OUTCOMES.index(outcome)] = 1
    return [outcomes[labels == label] for label in CLASSES]


def bootstrap_class(outcomes, rng):
    """Resample images with all model responses together. Recompute every denominator."""
    n, models, _ = outcomes.shape
    eligible = outcomes.any(axis=2)
    shared = eligible[:, LEFT] & eligible[:, RIGHT]
    image = outcomes[:, :, 0]
    differences = shared * (image[:, LEFT] - image[:, RIGHT])

    # Multiplication by resampling frequencies is equivalent to summing the sampled
    # rows, and avoids materializing a large replicate x image x model tensor.
    features = np.column_stack((outcomes.reshape(n, -1), shared, differences)).astype(float)
    responses = np.empty((REPLICATES, models, len(OUTCOMES)))
    contrasts = np.empty((REPLICATES, len(LEFT)))
    batch_size = 256
    cut = models * len(OUTCOMES)
    for start in range(0, REPLICATES, batch_size):
        stop = min(start + batch_size, REPLICATES)
        batch = stop - start
        draws = rng.integers(n, size=(batch, n), dtype=np.int32)
        draws += n * np.arange(batch, dtype=np.int32)[:, None]
        weights = np.bincount(draws.ravel(), minlength=batch * n).reshape(batch, n)
        totals = weights.astype(float) @ features
        counts = totals[:, :cut].reshape(batch, models, len(OUTCOMES))
        denominators = counts.sum(axis=2, keepdims=True)
        common_n, difference_sums = np.split(totals[:, cut:], 2, axis=1)
        if np.any(denominators == 0) or np.any(common_n == 0):
            raise ValueError("Bootstrap replicate with empty eligible subset")
        responses[start:stop] = counts / denominators
        contrasts[start:stop] = difference_sums / common_n

    shared_n = shared.sum(axis=0)
    shared_gap = differences.sum(axis=0) / shared_n
    return responses, shared_n, shared_gap, contrasts


def limits(draws):
    return np.quantile(draws, (0.025, 0.975), axis=0, method="linear")


def percent(value):
    return f"{100 * value:.2f}"


def write_rates(path, counts):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "image_class", "outcome", "eligible_N", "count",
                         "rate_pct", "wilson_low_pct", "wilson_high_pct"])
        for label, per_class in zip(CLASSES, counts):
            for model, row in zip(MODELS, per_class):
                n = int(row.sum())
                for outcome, count in zip(OUTCOMES, row):
                    low, high = wilson(count, n)
                    writer.writerow([model, label, outcome, n, count, percent(count / n),
                                     percent(low), percent(high)])


def write_summary(path, rates, draws):
    real, synthetic = rates.mean(axis=1)
    real_boot, synthetic_boot = (sample.mean(axis=1) for sample in draws)
    comparisons = [
        ("real", "%", real, real_boot),
        ("synthetic", "%", synthetic, synthetic_boot),
        ("synthetic_minus_real", "pp", synthetic - real, synthetic_boot - real_boot),
        ("class_balanced", "%", (real + synthetic) / 2, (real_boot + synthetic_boot) / 2),
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["group", "outcome", "unit", "estimate", "bootstrap_low", "bootstrap_high"])
        for group, unit, point, distribution in comparisons:
            low, high = limits(distribution)
            for k, outcome in enumerate(OUTCOMES):
                writer.writerow([group, outcome, unit, percent(point[k]), percent(low[k]), percent(high[k])])
            print(f"{group} I: {percent(point[0])} {unit} "
                  f"(95% CI {percent(low[0])} to {percent(high[0])})")


def write_gaps(path, counts, rates, draws):
    low, high = limits(draws[1] - draws[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["model", "outcome", "real_eligible_N", "synthetic_eligible_N",
                         "real_pct", "synthetic_pct", "synthetic_minus_real_pp",
                         "bootstrap_low_pp", "bootstrap_high_pp"])
        for j, model in enumerate(MODELS):
            sizes = counts[:, j].sum(axis=1)
            for k, outcome in enumerate(OUTCOMES):
                real, synthetic = rates[:, j, k]
                writer.writerow([model, outcome, *sizes, percent(real), percent(synthetic),
                                 percent(synthetic - real), percent(low[j, k]), percent(high[j, k])])


def write_pairs(path, rates, bootstrap):
    """Compare conditional I on each model's own subset and on each pair's intersection."""
    # One simultaneous family across 105 pairs x 2 classes on shared-eligible images.
    maxima = np.zeros(REPLICATES)
    standard_errors = []
    for _, _, gap, samples in bootstrap:
        se = samples.std(axis=0, ddof=1)
        if np.any(se == 0):
            raise ValueError("Cannot standardize a pair with zero bootstrap variance")
        maxima = np.maximum(maxima, np.abs((samples - gap) / se).max(axis=1))
        standard_errors.append(se)
    critical = np.quantile(maxima, 0.95, method="linear")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["image_class", "model_A", "model_B", "shared_N", "own_gap_pp",
                         "own_low_pp", "own_high_pp", "shared_gap_pp", "shared_low_pp",
                         "shared_high_pp", "simultaneous_low_pp", "simultaneous_high_pp"])
        for i, label in enumerate(CLASSES):
            draws, shared_n, shared_gap, shared_draws = bootstrap[i]
            own_gap = rates[i, LEFT, 0] - rates[i, RIGHT, 0]
            own_lo, own_hi = limits(draws[:, LEFT, 0] - draws[:, RIGHT, 0])
            shared_lo, shared_hi = limits(shared_draws)
            radius = critical * standard_errors[i]
            for j, (a, b) in enumerate(zip(LEFT, RIGHT)):
                values = [own_gap[j], own_lo[j], own_hi[j], shared_gap[j], shared_lo[j],
                          shared_hi[j], max(-1, shared_gap[j] - radius[j]),
                          min(1, shared_gap[j] + radius[j])]
                writer.writerow([label, MODELS[a], MODELS[b], shared_n[j], *map(percent, values)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/intervals"),
                        help="Destination for the four CSVs (default: runs/intervals).")
    args = parser.parse_args()
    outcomes = load_outcomes()
    counts = np.stack([x.sum(axis=0) for x in outcomes])
    rates = counts / counts.sum(axis=2, keepdims=True)
    streams = np.random.SeedSequence(SEED).spawn(len(CLASSES))
    bootstrap = []
    for label, data, seed in zip(CLASSES, outcomes, streams):
        print(f"{label}: {len(data):,} images, {REPLICATES:,} replicates", flush=True)
        bootstrap.append(bootstrap_class(data, np.random.Generator(np.random.PCG64(seed))))
    draws = [result[0] for result in bootstrap]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir) as temp:
        staging = Path(temp)
        write_rates(staging / "model_rates.csv", counts)
        write_summary(staging / "summary.csv", rates, draws)
        write_gaps(staging / "direction_gaps.csv", counts, rates, draws)
        write_pairs(staging / "model_pairs.csv", rates, bootstrap)
        for file in staging.iterdir():
            file.replace(args.output_dir / file.name)
    print(f"Saved intervals in {args.output_dir}")


if __name__ == "__main__":
    main()
