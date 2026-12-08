"""Post-process Experiment 1: explain eigenvalue pairing sensitivity.

Read the saved Experiment 1 results, verify the transformed-eigenvalue
formula and structural predictions, and generate explanatory figures.
"""

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT_ROOT / "data" / "01_pairing"
OUTPUT_DIR = INPUT_DIR / "analysis"
FIGURE_DIR = PROJECT_ROOT / "figures" / "01_pairing" / "analysis"
ATOL = 1e-12
ERROR_REDUCTION = 1e-6


def load_results(input_dir):
    """Load and check the saved experimental inputs and raw results."""
    # Read the metadata, spectra, raw factors, and existing summaries.
    names = ("metadata", "instances", "pairing_results", "instance_summary", "summary")
    data = {}
    for name in names:
        with (input_dir / f"{name}.json").open(encoding="utf-8") as f:
            data[name] = json.load(f)

    # Check that the permutation list contains every possible assignment once.
    meta = data["metadata"]
    n = meta["dimension"]
    perms = [tuple(p) for p in meta["permutations"]]
    expected = set(permutations(range(n)))
    if len(perms) != len(expected) or set(perms) != expected:
        raise ValueError("Incomplete or duplicated permutation list")

    # Join records by instance ID and penalty multiplier, not file order.
    instances = {r["instance_id"]: r for r in data["instances"]}
    keys = {(i, g) for i in instances for g in meta["penalty_multipliers"]}
    if len(instances) != meta["n_instances"] or len(instances) != len(data["instances"]):
        raise ValueError("Invalid instance count or duplicate IDs")
    for name in ("pairing_results", "instance_summary"):
        rows = data[name]
        index = {(r["instance_id"], r["gamma"]): r for r in rows}
        if len(index) != len(rows) or set(index) != keys:
            raise ValueError(f"Missing or duplicated records in {name}")
        data[name] = index
    data["instances"] = instances
    return data


def compute_cost_matrix(a, b, rho):
    """Return transformed spectra and the matrix C_ij of scalar factors."""
    # Normalize curvatures relative to the common penalty.
    alpha = (a - rho) / (a + rho)
    beta = (b - rho) / (b + rho)
    # Each matrix entry represents one possible coordinate pairing.
    C = 0.5 * (1.0 + np.outer(alpha, beta))
    return alpha, beta, C


def analyze_instance(instance, raw, saved, perms, tie_atol):
    """Verify structural identities for one instance at one penalty."""
    a = np.asarray(instance["a"], dtype=float)
    b = np.asarray(instance["b"], dtype=float)
    n = len(a)
    rho = float(raw["rho"])
    gamma = raw["gamma"]
    factors = np.asarray(raw["factors"], dtype=float)
    if (a.shape != (perms.shape[1],) or b.shape != a.shape
            or not np.all(np.isfinite(np.r_[a, b, rho]))
            or np.any(a <= 0) or np.any(b <= 0) or rho <= 0
            or np.any(np.diff(a) < 0) or np.any(np.diff(b) < 0)
            or factors.shape != (len(perms),)
            or not np.all((factors > 0) & (factors < 1))):
        raise ValueError(f"Invalid inputs for instance {instance['instance_id']}")

    # Independently reconstruct every permutation factor from transformed spectra.
    alpha, beta, C = compute_cost_matrix(a, b, rho)
    predicted = C[np.arange(n)[None, :], perms].max(axis=1)
    q_min, q_max = float(factors.min()), float(factors.max())
    gap = q_max - q_min
    aligned = np.arange(n)
    reversed_order = aligned[::-1]
    q_aligned = float(C[aligned, aligned].max())
    q_reversed = float(C[aligned, reversed_order].max())

    # The worst assignment must attain the largest entry of the cost matrix.
    # Since alpha and beta are sorted, a maximum occurs at a corner.
    corner_max = float(C[np.ix_([0, n-1], [0, n-1])].max())
    matrix_max = float(C.max())

    # Every coordinate must pair opposite signs for q < 1/2.
    # If a curvature equals rho, strict inequality is impossible.
    m_Q = int(np.count_nonzero(alpha < 0))
    m_R = int(np.count_nonzero(beta < 0))
    has_zero = bool(np.any(alpha == 0) or np.any(beta == 0))
    predicts_fast = not has_zero and m_Q + m_R == n
    # Use a narrow tolerance band for numerically ambiguous threshold cases.
    observed_fast = None if abs(q_min - 0.5) <= ATOL else q_min < 0.5

    # Quantify how much the reversed heuristic loses relative to the optimum.
    reversed_regret = max(0.0, q_reversed - q_min)
    # Idealized dominant-mode iteration counts, not solver stopping times.
    k_best = int(np.ceil(np.log(ERROR_REDUCTION) / np.log(q_min)))
    k_worst = int(np.ceil(np.log(ERROR_REDUCTION) / np.log(q_max)))

    # Check both the theoretical predictions and consistency of saved summaries.
    close = lambda x, y: bool(np.allclose(x, y, atol=ATOL, rtol=0))
    checks = {
        "penalty": close(rho, gamma * instance["rho0"]) and close(rho, saved["rho"]),
        "transformed_formula": close(predicted, factors),
        "worst_matrix_entry": close(matrix_max, q_max),
        "worst_corner": close(corner_max, q_max),
        "sign_count": observed_fast is None or predicts_fast == observed_fast,
        "saved_summary": close([q_min, q_max, gap, q_aligned, q_reversed],
                               [saved[k] for k in ("q_min", "q_max", "pairing_gap", "q_aligned", "q_reversed")]),
    }
    # Retain numeric diagnostics and all information required for heatmaps.
    return {
        "instance_id": instance["instance_id"], "gamma": gamma, "rho": rho,
        "a": a, "b": b, "alpha": alpha, "beta": beta, "cost_matrix": C,
        "q_min": q_min, "q_max": q_max, "pairing_gap": gap,
        "q_aligned": q_aligned, "q_reversed": q_reversed,
        "aligned_is_worst": abs(q_aligned - q_max) <= tie_atol,
        "reversed_is_best": abs(q_reversed - q_min) <= tie_atol,
        "reversed_regret": reversed_regret,
        "best_permutation": perms[np.argmin(factors)],
        "worst_permutation": perms[np.argmax(factors)],
        "m_Q": m_Q, "m_R": m_R, "has_zero": has_zero,
        "predicts_fast": predicts_fast, "observed_fast": observed_fast,
        "min_kappa": min(instance["kappa_Q"], instance["kappa_R"]),
        "max_kappa": max(instance["kappa_Q"], instance["kappa_R"]),
        "kappa_Q": instance["kappa_Q"], "kappa_R": instance["kappa_R"],
        "log_scale_ratio": float(np.log10(instance["relative_scale"])),
        "ideal_iterations_best": k_best, "ideal_iterations_worst": k_worst,
        "ideal_iteration_ratio": k_worst / k_best,
        "formula_discrepancy": float(np.max(np.abs(predicted - factors))),
        "checks": checks, "passed": all(checks.values()),
    }


def describe(values):
    """Summarize a nonempty collection of numerical observations."""
    x = np.asarray(values, dtype=float)
    return {"min": float(x.min()), "mean": float(x.mean()),
            "median": float(np.median(x)), "max": float(x.max()),
            "p10": float(np.quantile(x, .1)), "p90": float(np.quantile(x, .9))}


def summarize_results(records, metadata):
    """Aggregate separately by penalty and compute exploratory baseline correlations."""
    by_multiplier = []
    # Do not pool the five repeated conditions as independent observations.
    for gamma in metadata["penalty_multipliers"]:
        group = [r for r in records if r["gamma"] == gamma]
        by_multiplier.append({
            "gamma": gamma, "n_instances": len(group),
            "aligned_worst_count": sum(r["aligned_is_worst"] for r in group),
            "reversed_best_count": sum(r["reversed_is_best"] for r in group),
            "reversed_regret": describe([r["reversed_regret"] for r in group]),
            "pairing_gap": describe([r["pairing_gap"] for r in group]),
            "q_min": describe([r["q_min"] for r in group]),
            "q_max": describe([r["q_max"] for r in group]),
            "sign_predicted_fast_count": sum(r["predicts_fast"] for r in group),
            "observed_fast_count": sum(r["observed_fast"] is True for r in group),
            "ambiguous_threshold_count": sum(r["observed_fast"] is None for r in group),
            "ideal_iteration_ratio": describe([r["ideal_iteration_ratio"] for r in group]),
        })
    # Compute rank correlations at the baseline only, preserving independent pairs.
    baseline = [r for r in records if r["gamma"] == metadata["baseline_multiplier"]]
    gaps = [r["pairing_gap"] for r in baseline]
    correlations = {}
    for key in ("min_kappa", "max_kappa", "kappa_Q", "kappa_R", "log_scale_ratio", "abs_log_scale_ratio"):
        values = [abs(r["log_scale_ratio"]) if key == "abs_log_scale_ratio" else r[key] for r in baseline]
        correlations[key] = float(spearmanr(values, gaps).statistic) if np.ptp(values) else None
    return {
        "n_conditions": len(records), "n_independent_pairs": len(baseline),
        "max_formula_discrepancy": max(r["formula_discrepancy"] for r in records),
        "failed_conditions": [{"instance_id": r["instance_id"], "gamma": r["gamma"],
                               "checks": r["checks"]} for r in records if not r["passed"]],
        "all_passed": all(r["passed"] for r in records),
        "error_reduction": ERROR_REDUCTION, "absolute_tolerance": ATOL,
        "baseline_spearman": correlations, "by_multiplier": by_multiplier,
    }


def _json_converter(obj):
    """Convert NumPy arrays and scalars for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Unsupported JSON object: {type(obj).__name__}")


def save_results(records, summary, output_dir):
    """Save analysis separately so original experimental outputs are unchanged."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in (("analysis_records", records), ("analysis_summary", summary)):
        with (output_dir / f"{name}.json").open("w", encoding="utf-8") as f:
            json.dump(data, f, default=_json_converter, indent=2, allow_nan=False)
            f.write("\n")


def generate_figures(records, summary, metadata, representative_ids, figure_dir):
    """Generate explanatory plots from the saved data and theoretical costs."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    baseline = [r for r in records if r["gamma"] == metadata["baseline_multiplier"]]
    groups = summary["by_multiplier"]
    labels = [str(g["gamma"]) for g in groups]
    def save(fig, name):
        # Save a vector version for the paper and a raster preview.
        fig.savefig(figure_dir / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(figure_dir / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # 1. Compare the frequency of extremal aligned and reversed assignments.
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(groups))
    for offset, key, label in ((-.18, "aligned_worst_count", "Aligned is worst"),
                               (.18, "reversed_best_count", "Reversed is best")):
        ax.bar(x + offset, [100*g[key]/g["n_instances"] for g in groups], .36, label=label)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 110), xlabel="Relative penalty γ", ylabel="Spectral pairs (%)")
    ax.legend(loc="lower right")
    save(fig, "reference_pairing_extrema")

    # 2. Compare minimum and maximum conditioning on identical samples.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, key in zip(axes, ("min_kappa", "max_kappa")):
        dots = ax.scatter([r[key] for r in baseline], [r["pairing_gap"] for r in baseline],
                          c=[abs(r["log_scale_ratio"]) for r in baseline], s=18, alpha=.75, cmap="viridis")
        corr = summary["baseline_spearman"][key]
        ax.set(xscale="log", xlabel=key.replace("_", " "), title=f"Spearman r = {corr:.3f}" if corr is not None else "Correlation undefined")
    axes[0].set_ylabel("Pairing gap")
    fig.colorbar(dots, ax=axes, label=r"$|\log_{10}(c_Q/c_R)|$")
    save(fig, "conditioning_comparison")

    # 3. Show how far reversed pairing falls short of the actual optimum.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([[r["reversed_regret"] for r in records if r["gamma"] == g["gamma"]] for g in groups])
    ax.set(xticks=np.arange(1, len(groups)+1), xticklabels=labels, xlabel="Relative penalty γ", ylabel=r"$q_{\rm reversed}-q_{\min}$")
    save(fig, "reversed_pairing_regret")

    # 4. Group best factors by the number of unmatched sign classes.
    # With no equality to rho, |m_Q+m_R-n|=0 iff all pairs can have opposite signs.
    fig, ax = plt.subplots(figsize=(7, 4))
    buckets = {}
    for r in baseline:
        if not r["has_zero"]:
            d = abs(r["m_Q"] + r["m_R"] - metadata["dimension"])
            buckets.setdefault(d, []).append(r["q_min"])
    if buckets:
        keys = sorted(buckets)
        ax.boxplot([buckets[k] for k in keys])
        ax.set(xticks=np.arange(1, len(keys)+1), xticklabels=[f"{k}\n(n={len(buckets[k])})" for k in keys])
    ax.axhline(.5, linestyle="--", color="gray", label="Threshold 0.5")
    ax.set(xlabel=r"$|m_Q+m_R-n|$", ylabel="Best convergence factor")
    ax.legend()
    save(fig, "sign_balance")

    # 5. Compare best and worst assignments for the original representative IDs.
    lookup = {r["instance_id"]: r for r in baseline}
    fig, axes = plt.subplots(len(representative_ids), 2, figsize=(8, 3.3*len(representative_ids)), squeeze=False, constrained_layout=True)
    for row, (label, instance_id) in enumerate(representative_ids.items()):
        r = lookup[instance_id]
        C = r["cost_matrix"]
        for col, kind in enumerate(("best", "worst")):
            ax = axes[row, col]
            p = r[f"{kind}_permutation"]
            im = ax.imshow(C, vmin=0, vmax=1, cmap="coolwarm")
            for i in range(len(p)):
                for j in range(len(p)):
                    ax.text(j, i, f"{C[i,j]:.3f}", ha="center", va="center", fontsize=8)
                ax.add_patch(plt.Rectangle((p[i]-.48, i-.48), .96, .96, fill=False, edgecolor="black", linewidth=2))
            ax.set(xticks=np.arange(len(p)), yticks=np.arange(len(p)),
                   xticklabels=[f"{v:.2g}" for v in r["b"]], yticklabels=[f"{v:.2g}" for v in r["a"]],
                   xlabel="R eigenvalues", ylabel="Q eigenvalues",
                   title=f"{label.capitalize()} ID {instance_id}: {kind}, q={C[np.arange(len(p)),p].max():.3f}")
    fig.colorbar(im, ax=axes, label="Coordinate factor")
    save(fig, "representative_cost_matrices")

    # 6. Translate paired spectral factors into idealized iteration ratios.
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist([r["ideal_iteration_ratio"] for r in baseline], bins=25)
    ax.set(xlabel="Worst / best idealized iteration count", ylabel="Spectral pairs",
           title=r"Dominant-mode error reduction by $10^{-6}$")
    save(fig, "ideal_iteration_ratio")


def print_summary(summary):
    """Report theoretical validation and primary explanatory statistics."""
    print("Experiment 1: structural analysis")
    print(f"Conditions: {summary['n_conditions']}; independent pairs: {summary['n_independent_pairs']}")
    print(f"Maximum formula discrepancy: {summary['max_formula_discrepancy']:.3e}")
    print(f"Validation: {'PASSED' if summary['all_passed'] else 'FAILED'}")
    print(" gamma   aligned worst   reversed best   q_min<0.5   predicted   median regret")
    for g in summary["by_multiplier"]:
        print(f"{g['gamma']:6g} {g['aligned_worst_count']:10d}/{g['n_instances']:<3d} "
              f"{g['reversed_best_count']:9d}/{g['n_instances']:<3d} "
              f"{g['observed_fast_count']:10d} {g['sign_predicted_fast_count']:11d} "
              f"{g['reversed_regret']['median']:14.6f}")
    print("\nBaseline Spearman correlations:")
    for key, value in summary["baseline_spearman"].items():
        print(f"  {key}: {value:.4f}" if value is not None else f"  {key}: undefined")


def main():
    """Run the post-processing workflow without modifying the original results."""
    # Accept alternate directories for reproducible analysis of archived runs.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--figure-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args()
    # Load and join the existing experimental records.
    data = load_results(args.input_dir)
    meta = data["metadata"]
    perms = np.asarray(meta["permutations"], dtype=int)
    # Validate each instance-penalty condition independently.
    records = [analyze_instance(data["instances"][key[0]], raw,
                                data["instance_summary"][key], perms, meta["tie_atol"])
               for key, raw in sorted(data["pairing_results"].items())]
    # Aggregate and save diagnostics before enforcing validation success.
    summary = summarize_results(records, meta)
    save_results(records, summary, args.output_dir)
    print_summary(summary)
    if not summary["all_passed"]:
        raise RuntimeError(f"Analysis checks failed; inspect {args.output_dir}")
    # Only produce explanatory figures when the underlying checks pass.
    generate_figures(records, summary, meta, data["summary"]["representative_ids"], args.figure_dir)
    print(f"Data: {args.output_dir}\nFigures: {args.figure_dir}")


if __name__ == "__main__":
    main()