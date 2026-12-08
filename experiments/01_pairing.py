"""Experiment 1: eigenvalue pairing with fixed-penalty sensitivity analysis.

Strategy A samples 300 independent pairs of four-dimensional spectra.
For each pair, enumerate every permutation of the second spectrum at
five common penalties relative to the geometric-mean baseline. No ADMM
iterations or permutation-specific penalty optimization are performed.
Run from the repository root: python -m experiments.01_pairing
"""
# Standard library utilities for serialization, metadata, permutations, and paths
import json
import platform
from itertools import permutations
from pathlib import Path

# Numerical computation and software-version metadata
import numpy as np
import scipy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Reuse the tested sampling and analytical spectral routines.
from src.sampling import sample_log_spectrum
from src.spectral import commuting_convergence_factor

# ============================================================
# Experimental configuration
# ============================================================

# Fix the random seed and population size for reproducibility.
SEED = 2051
N_INSTANCES = 300
DIM = 4
# Uniform sampling of base-10 logarithms of eigenvalues.
LOG_EIG_LOW = -2.0
LOG_EIG_HIGH = 2.0
# Evaluate the same spectra and permutations at five
# penalties, holding rho fixed across permutations within each regime.
PENALTY_MULTIPLIERS = (0.1, 0.5, 1.0, 2.0, 10.0)
BASELINE_MULTIPLIER = 1.0
ATOL = 1e-12  # Absolute tolerance for identifying numerical ties
# Prespecify population quantiles for reporting the gap distribution.
QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)
# Resolve output paths relative to the repository, not the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "01_pairing"
FIGURE_DIR = PROJECT_ROOT / "figures" / "01_pairing"


# ============================================================
# Baseline penalty and randomized problem generation
# ============================================================

def compute_baseline_penalty(a, b):
    """Return the permutation-independent geometric mean of both spectra."""
    # Concatenate both spectra and average their natural logarithms.
    # Exponentiate to obtain the geometric mean without forming products.
    # This is the geometric mean of the scalar optimal penalties sqrt(a_i*b_pi(i)),
    # independent of pi. It need not minimize the multidimensional factor.
    return float(np.exp(np.mean(np.log(np.concatenate([a, b])))))


def generate_pairing_instances(rng, n_instances):
    """Sample independent spectra and sort each for interpretable pairings."""
    # Initialize the collection of independent spectral pairs.
    instances = []

    # Generate one pair of spectra per instance.
    for instance_id in range(n_instances):
        # Independently sample both spectra using Strategy A.
        # Sort ascending so identity and reversal represent aligned and
        # reversed pairings. Exhaustive enumeration preserves all pairings.
        a = np.sort(sample_log_spectrum(DIM, rng, low=LOG_EIG_LOW, high=LOG_EIG_HIGH))
        b = np.sort(sample_log_spectrum(DIM, rng, low=LOG_EIG_LOW, high=LOG_EIG_HIGH))
        # Calculate geometric curvature scales for both Hessians.
        c_Q = float(np.exp(np.mean(np.log(a))))
        c_R = float(np.exp(np.mean(np.log(b))))
        # Calculate spectral condition numbers using the sorted endpoints.
        kappa_Q = float(a[-1] / a[0])
        kappa_R = float(b[-1] / b[0])
        # Store the spectra, fixed baseline penalty, and descriptive
        # spectral statistics using JSON-compatible values.
        instances.append({
            "instance_id": instance_id, "n": DIM, "a": a.tolist(), "b": b.tolist(),
            "rho0": compute_baseline_penalty(a, b),
            "c_Q": c_Q, "c_R": c_R, "relative_scale": c_Q / c_R,
            "kappa_Q": kappa_Q, "kappa_R": kappa_R,
            "max_kappa": max(kappa_Q, kappa_R),
        })
    # Return the complete population for reuse at every penalty multiplier.
    return instances


# ============================================================
# Exhaustive permutation evaluation
# ============================================================

def evaluate_pairings(instance, permutation_indices):
    """Evaluate all permutations at each common penalty, retaining raw factors."""
    # Restore the sampled spectra as arrays for numerical indexing.
    a = np.asarray(instance["a"])
    b = np.asarray(instance["b"])
    # Initialize one result record per penalty regime.
    results = []

    # Iterate over the prescribed relative penalty multipliers.
    for gamma in PENALTY_MULTIPLIERS:
        # Scale the reference penalty once, keep it fixed for all 24 pairings.
        rho = gamma * instance["rho0"]
        # Hold a fixed and permute b by its index tuples. Evaluate the
        # maximum coordinate-wise factor analytically for each pairing.
        # Preserve permutation order so factors can be decoded from metadata.
        factors = np.array([
            commuting_convergence_factor(a, b[list(pi)], rho)
            for pi in permutation_indices
        ])
        # Reject nonfinite factors or violations of strict SPD convergence.
        if not np.all(np.isfinite(factors) & (factors > 0) & (factors < 1)):
            raise RuntimeError(f"Invalid factors: instance {instance['instance_id']}, gamma={gamma}")
        # Save the raw factor vector along with its instance and penalty.
        results.append({
            "instance_id": instance["instance_id"],
            "gamma": gamma, "rho": rho, "factors": factors.tolist(),
        })
    # Return all five penalty-regime records for this instance.
    return results


# ============================================================
# Instance-level and population-level statistics
# ============================================================

def summarize_pairing_instance(record, permutation_indices):
    """Calculate the pairing gap, distribution, reference pairings and ties."""
    # Extract the 24 factors for this instance at one fixed penalty.
    factors = np.asarray(record["factors"])

    # Identify the first minimizing and maximizing permutation indices.
    best = int(np.argmin(factors))
    worst = int(np.argmax(factors))
    q_min, q_max = float(factors[best]), float(factors[worst])
    # Locate the aligned and reversed reference permutations.
    aligned = permutation_indices.index(tuple(range(DIM)))
    reversed_index = permutation_indices.index(tuple(reversed(range(DIM))))
    # Retain all permutations within the absolute tie tolerance of each
    # extremum, not just the first index returned by argmin or argmax.
    best_ties = np.flatnonzero(np.isclose(factors, q_min, atol=ATOL, rtol=0))
    worst_ties = np.flatnonzero(np.isclose(factors, q_max, atol=ATOL, rtol=0))
    # Assemble the gap, descriptive statistics, extremal permutations,
    # tie indices, and reference-pairing classifications. Use ddof=0
    # because all permutations, rather than a sample of them, are evaluated.
    return {
        "instance_id": record["instance_id"], "gamma": record["gamma"], "rho": record["rho"],
        "q_min": q_min, "q_max": q_max, "pairing_gap": q_max - q_min,
        "q_mean": float(np.mean(factors)), "q_median": float(np.median(factors)),
        "q_std": float(np.std(factors, ddof=0)),
        "best_permutation": list(permutation_indices[best]),
        "worst_permutation": list(permutation_indices[worst]),
        "best_tie_indices": best_ties.tolist(), "worst_tie_indices": worst_ties.tolist(),
        "q_aligned": float(factors[aligned]), "q_reversed": float(factors[reversed_index]),
        "aligned_is_best": bool(aligned in best_ties),
        "aligned_is_worst": bool(aligned in worst_ties),
        "reversed_is_best": bool(reversed_index in best_ties),
        "reversed_is_worst": bool(reversed_index in worst_ties),
    }


def summarize_results(instance_results):
    """Summarize gaps separately by multiplier, using instances as sampling units."""
    # Aggregate the 300 independent spectral pairs separately for each gamma.
    by_multiplier = []
    for gamma in PENALTY_MULTIPLIERS:
        # Extract the instance-level records at this relative penalty.
        group = [r for r in instance_results if r["gamma"] == gamma]
        # Ensure every instance contributes exactly one record to the group.
        if len(group) != N_INSTANCES or len({r['instance_id'] for r in group}) != N_INSTANCES:
            raise RuntimeError(f"Incomplete or duplicate instance results at gamma={gamma}")
        # Extract the primary response: worst factor minus best factor.
        gaps = np.array([r["pairing_gap"] for r in group])

        # Record population summaries, sample standard deviation (ddof=1),
        # prespecified quantiles, and counts of extremal reference pairings.
        by_multiplier.append({
            "gamma": gamma, "n_instances": len(group),
            "mean_gap": float(np.mean(gaps)), "std_gap": float(np.std(gaps, ddof=1)),
            "gap_quantiles": {str(p): float(v) for p, v in zip(QUANTILES, np.quantile(gaps, QUANTILES))},
            "near_zero_gap_count": int(np.sum(gaps <= ATOL)),
            **{key + "_count": sum(r[key] for r in group) for key in (
                "aligned_is_best", "aligned_is_worst", "reversed_is_best", "reversed_is_worst")},
        })
    # Rank baseline instances by gap, breaking ties by instance ID.
    baseline = sorted((r for r in instance_results if r["gamma"] == BASELINE_MULTIPLIER),
                      key=lambda r: (r["pairing_gap"], r["instance_id"]))
    # Select minimum, nearest median rank, and maximum gap instances
    # using a prespecified order-statistic rule rather than hand-picking.
    representatives = {label: baseline[int(round(p * (len(baseline) - 1)))]["instance_id"]
                       for label, p in (("small", 0.0), ("median", 0.5), ("large", 1.0))}
    # Return the population summaries, evaluation counts and representative IDs.
    return {"n_instances": N_INSTANCES, "n_permutations": len(list(permutations(range(DIM)))),
            "n_factor_evaluations": len(instance_results) * len(list(permutations(range(DIM)))),
            "by_multiplier": by_multiplier, "representative_ids": representatives}


# ============================================================
# Data serialization
# ============================================================

def save_results(metadata, instances, raw_results, instance_results, summary):
    """Save strict JSON. Raw factors follow metadata's permutation index order."""
    # Create the output directory if it does not exist.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Associate each JSON filename with the corresponding data collection.
    for name, data in {
        "metadata.json": metadata, "instances.json": instances,
        "pairing_results.json": raw_results, "instance_summary.json": instance_results,
        "summary.json": summary,
    }.items():
        # Write human-readable, strict JSON (reject NaN and infinity).
        with (OUTPUT_DIR / name).open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")


# ============================================================
# Experimental figures
# ============================================================

def generate_figures(instances, raw_results, instance_results, summary):
    """Create baseline and sensitivity figures from measured results only."""
    # Create the figure directory and extract the primary baseline records.
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    baseline = [r for r in instance_results if r["gamma"] == BASELINE_MULTIPLIER]
    gaps = np.array([r["pairing_gap"] for r in baseline])
    # Build ID-indexed lookups to join summaries to spectra and raw factors.
    inputs = {r["instance_id"]: r for r in instances}
    raw_baseline = {r["instance_id"]: r for r in raw_results if r["gamma"] == BASELINE_MULTIPLIER}

    # Define a shared helper to save both vector and raster versions.
    def save(fig, name):
        # Adjust layout before export, then release the figure from memory.
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(FIGURE_DIR / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figure 1: distribution of baseline pairing gaps across spectral pairs.
    # Mark the median to summarize the typical observed sensitivity.
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(gaps, bins=25, edgecolor="white")
    ax.axvline(np.median(gaps), linestyle="--", label="Median")
    ax.set(xlabel=r"Pairing gap $\Delta_{\mathrm{pair}}$", ylabel="Number of spectral pairs",
           title="Pairing sensitivity at the baseline penalty")
    ax.legend(frameon=False)
    save(fig, "pairing_spread")

    # Figure 2: relate the baseline gap to maximum Hessian conditioning.
    # Color each instance by log10(c_Q/c_R) to show relative curvature scale.
    fig, ax = plt.subplots(figsize=(6, 4))
    kappa = [inputs[r["instance_id"]]["max_kappa"] for r in baseline]
    scale = [np.log10(inputs[r["instance_id"]]["relative_scale"]) for r in baseline]
    scatter = ax.scatter(kappa, gaps, c=scale, cmap="coolwarm", s=18, alpha=0.8)
    # Use a logarithmic conditioning axis because condition numbers span decades.
    ax.set_xscale("log")
    ax.set(xlabel=r"$\max(\kappa_Q,\kappa_R)$", ylabel=r"$\Delta_{\mathrm{pair}}$",
           title="Pairing gap versus conditioning")
    fig.colorbar(scatter, ax=ax, label=r"$\log_{10}(c_Q/c_R)$")
    save(fig, "gap_vs_conditioning")

    # Figure 3: compare each baseline instance’s best and worst factors.
    # The diagonal denotes no pairing effect, distance above it reflects the gap.
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter([r["q_min"] for r in baseline], [r["q_max"] for r in baseline], s=15, alpha=0.65)
    ax.plot([0, 1], [0, 1], "--", linewidth=1, label="Equal factors")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"Best factor $q_{\min}$",
           ylabel=r"Worst factor $q_{\max}$", title="Best versus worst pairing")
    ax.set_aspect("equal")
    ax.legend(frameon=False)
    save(fig, "best_vs_worst")

    # Figure 4: display sorted factor profiles for the prespecified examples.
    # Ranks are local to each instance, not shared permutation identities.
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, instance_id in summary["representative_ids"].items():
        factors = np.sort(raw_baseline[instance_id]["factors"])
        ax.plot(np.arange(1, len(factors) + 1), factors, marker=".",
                label=f"{label.capitalize()} gap (ID {instance_id})")
    ax.set(xlabel="Permutation rank (sorted within instance)", ylabel="Convergence factor",
           title="Representative baseline pairing profiles", ylim=(0, 1))
    ax.legend(frameon=False)
    save(fig, "representative_pairings")

    # Figure 5: compare the distribution of gaps across all five regimes.
    fig, ax = plt.subplots(figsize=(6, 4))
    # Same 300 instances at every multiplier: a repeated-measures design.
    groups = [[r["pairing_gap"] for r in instance_results if r["gamma"] == gamma]
              for gamma in PENALTY_MULTIPLIERS]
    ax.boxplot(groups, positions=np.arange(len(groups)))
    ax.set_xticks(np.arange(len(groups)), [str(g) for g in PENALTY_MULTIPLIERS])
    ax.set(xlabel=r"Relative penalty $\gamma=\rho/\rho_0$", ylabel=r"$\Delta_{\mathrm{pair}}$",
           title="Sensitivity to the common penalty")
    save(fig, "penalty_sensitivity")


# ============================================================
# Terminal reporting
# ============================================================

def print_summary(summary):
    """Report quantiles of the gap distribution at each relative penalty."""
    # Report the seed, population size, and total factor evaluations.
    print(f"Experiment 1 | seed={SEED} | {N_INSTANCES} spectral pairs")
    print(f"Convergence factor evaluations: {summary['n_factor_evaluations']:,}")
    # Print a compact table of the gap statistics by penalty multiplier.
    print(f"{'gamma':>7} {'mean':>10} {'10%':>10} {'median':>10} {'90%':>10} {'max':>10}")
    for r in summary["by_multiplier"]:
        q = r["gap_quantiles"]
        print(f"{r['gamma']:7g} {r['mean_gap']:10.4f} {q['0.1']:10.4f} "
              f"{q['0.5']:10.4f} {q['0.9']:10.4f} {q['1.0']:10.4f}")
    # Report the locations of all generated outputs.
    print(f"Data: {OUTPUT_DIR}\nFigures: {FIGURE_DIR}")


# ============================================================
# Main experimental workflow
# ============================================================

def main():
    """Run the exhaustive pairing experiment and save reproducible outputs."""
    # 1. Initialize the reproducible random number generator.
    rng = np.random.default_rng(SEED)
    # 2. Enumerate all 4! index permutations once for reuse across instances.
    permutation_indices = list(permutations(range(DIM)))
    # 3. Generate the complete population before evaluating any factors.
    instances = generate_pairing_instances(rng, N_INSTANCES)
    # 4. Initialize raw and summarized result collections.
    raw_results, instance_results = [], []
    # Evaluate every instance at all five penalties and all 24 pairings.
    for instance in instances:
        records = evaluate_pairings(instance, permutation_indices)
        # Retain raw factor arrays and compute instance-level statistics.
        raw_results.extend(records)
        instance_results.extend(summarize_pairing_instance(r, permutation_indices) for r in records)
    # 5. Aggregate population statistics separately by penalty multiplier.
    summary = summarize_results(instance_results)
    # 6. Record settings, permutation indexing, selection rules and versions
    # so that the experiment and its outputs can be reproduced.
    metadata = {
        "experiment": "01_pairing", "design": "B: fixed baseline and sensitivity analysis",
        "sampling_strategy": "A", "seed": SEED, "random_bit_generator": type(rng.bit_generator).__name__,
        "n_instances": N_INSTANCES, "dimension": DIM, "log_eig_low": LOG_EIG_LOW,
        "log_eig_high": LOG_EIG_HIGH, "penalty_multipliers": list(PENALTY_MULTIPLIERS),
        "baseline_multiplier": BASELINE_MULTIPLIER, "baseline_rule": "geometric mean of all eigenvalues",
        "spectra_sorted_ascending": True, "permutation_indexing": "zero-based indices into sorted b",
        "permutations": [list(p) for p in permutation_indices], "tie_atol": ATOL,
        "relative_scale_definition": "c_Q/c_R, geometric mean curvature scales",
        "representative_selection": "minimum, nearest median rank, maximum baseline gap; ties by instance ID",
        "python_version": platform.python_version(), "numpy_version": np.__version__,
        "scipy_version": scipy.__version__, "matplotlib_version": matplotlib.__version__,
    }
    # 7. Save the numerical results before generating figures.
    save_results(metadata, instances, raw_results, instance_results, summary)
    # 8. Generate figures from the measured data.
    generate_figures(instances, raw_results, instance_results, summary)
    # 9. Report results and output locations in the terminal.
    print_summary(summary)


# Execute the experiment only when invoked as a script/module.
if __name__ == "__main__":
    main()