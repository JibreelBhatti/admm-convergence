"""
Experiment 0: Computational validation of ADMM spectral theory.

Validate the mathematical relationship between the full and
reduced ADMM error iteration operators across randomized
symmetric positive definite quadratic consensus problems.

Additionally, compare independently computed ADMM iterates
and solution-error histories against the theoretical full
error recurrence.

Save experimental configurations, numerical diagnostics,
and aggregate validation results for reproducibility.
"""
import json
import platform
from pathlib import Path

import numpy as np
import scipy

from src.admm import admm_quadratic

from src.spectral import (
    full_operator,
    reduced_operator
)

from src.sampling import (
    sample_log_spectrum,
    random_orthogonal,
    make_spd
)


# EXPERIMENTAL CONFIGURATION

# Random seed for reproducibility
SEED = 2050

# Number of randomized problem configurations
N_INSTANCES = 50

# Range of problem dimensions (inclusive)
MIN_DIM = 1
MAX_DIM = 5

# Strategy A logarithmic eigenvalue sampling bounds
LOG_EIG_LOW = -2.0
LOG_EIG_HIGH = 2.0

# Logarithmic penalty sampling bounds
LOG_RHO_LOW = -2.0
LOG_RHO_HIGH = 2.0

# Numerical comparison tolerances
ATOL = 1e-12
RTOL = 1e-10

# Number of configurations selected for direct ADMM validation
N_ADMM_CASES = 10

# Maximum iterations for direct ADMM recurrence validation
ADMM_MAX_ITER = 20

# ADMM residual-based stopping tolerance
ADMM_TOL = 1e-12

# Output directory relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data" / "00_validation"


# RANDOMIZED PROBLEM GENERATION

def generate_validation_instances(rng, n_instances):
    """
    Generate independent randomized SPD quadratic
    configurations for computational validation.

    Sample problem dimensions, eigenvalue spectra,
    independent orthogonal eigenbases, and positive
    ADMM penalty parameters.
    """
    # Initialize an empty list of configurations
    instances = []

    # Iterate over the requested number of instances
    for instance_id in range(n_instances):
        # Sample the problem dimension n uniformly
        # from MIN_DIM through MAX_DIM, inclusive
        n = rng.integers(MIN_DIM, MAX_DIM + 1)

        # Sample spectrums a and b using Strategy A
        a = sample_log_spectrum(n, rng, LOG_EIG_LOW, LOG_EIG_HIGH)
        b = sample_log_spectrum(n, rng, LOG_EIG_LOW, LOG_EIG_HIGH)

        # Generate independent orthogonal eigenbases U_Q and U_R
        U_Q = random_orthogonal(n, rng)
        U_R = random_orthogonal(n, rng)

        # Construct Q and R using make_spd
        Q = make_spd(a, U_Q)
        R = make_spd(b, U_R)

        # Sample log10(rho) uniformly from the specified bounds
        log_rho = rng.uniform(LOG_RHO_LOW, LOG_RHO_HIGH)

        # Convert the logarithmic penalty to linear scale
        rho = 10.0 ** log_rho

        # Construct an instance dictionary:
        instance = {
            "instance_id": instance_id,
            "n": n,
            "a": a,
            "b": b,
            "U_Q": U_Q,
            "U_R": U_R,
            "Q": Q,
            "R": R,
            "log_rho": log_rho,
            "rho": rho
        }

        # Append the instance dictionary to the collection
        instances.append(instance)

    # Return the complete collection of instances
    return instances

# SPECTRAL EQUIVALENCE VALIDATION

def validate_spectral_equivalence(instance):
    """
    Validate spectral equivalence between the full and
    reduced ADMM error iteration operators.

    Verify that spr(M) = spr(T) and that the reduced
    spectral radius lies strictly between zero and one.
    """
    # Extract the problem configuration
    instance_id = instance["instance_id"]
    n = instance["n"]
    Q = instance["Q"]
    R = instance["R"]
    rho = instance["rho"]

    # Construct the two error iteration operators
    M = full_operator(Q, R, rho)
    T = reduced_operator(Q, R, rho)

    # Validate operator dimensions
    dimensions_passed = (
        M.shape == (2 * n, 2 * n)
        and T.shape == (n, n)
    )

    if not dimensions_passed:
        raise RuntimeError(
            f"Invalid operator dimensions for instance {instance_id}"
        )

    # Compute eigenvalues independently
    eigenvalues_M = np.linalg.eigvals(M)
    eigenvalues_T = np.linalg.eigvals(T)

    # Compute spectral radii
    radius_M = float(np.max(np.abs(eigenvalues_M)))
    radius_T = float(np.max(np.abs(eigenvalues_T)))

    # Compute absolute spectral discrepancy
    absolute_discrepancy = abs(radius_M - radius_T)

    # Compute relative discrepancy when meaningful
    relative_discrepancy = (
        absolute_discrepancy / radius_T
        if radius_T > ATOL
        else None
    )

    # Validate spectral equivalence
    spectral_equivalence_passed = np.isclose(
        radius_M,
        radius_T,
        atol=ATOL,
        rtol=RTOL
    )

    # Validate finiteness
    finite_passed = (
        np.all(np.isfinite(M))
        and np.all(np.isfinite(T))
        and np.all(np.isfinite(eigenvalues_M))
        and np.all(np.isfinite(eigenvalues_T))
        and np.isfinite(absolute_discrepancy)
    )

    # Verify strict spectral convergence
    strict_convergence_passed = (
        0.0 < radius_M < 1.0
        and 0.0 < radius_T < 1.0
    )

    # Combine all validation statuses
    passed = all([
        dimensions_passed,
        spectral_equivalence_passed,
        finite_passed,
        strict_convergence_passed
    ])

    # Assemble numerical diagnostics
    record = {
        "instance_id": instance_id,
        "n": n,
        "rho": rho,

        # Spectral radii
        "radius_M": radius_M,
        "radius_T": radius_T,

        # Numerical discrepancies
        "absolute_discrepancy": absolute_discrepancy,
        "relative_discrepancy": relative_discrepancy,

        # Eigenvalues stored as separate real and
        # imaginary components for JSON serialization
        "eigenvalues_M_real": eigenvalues_M.real,
        "eigenvalues_M_imag": eigenvalues_M.imag,
        "eigenvalues_T_real": eigenvalues_T.real,
        "eigenvalues_T_imag": eigenvalues_T.imag,

        # Validation statuses
        "dimensions_passed": bool(dimensions_passed),
        "spectral_equivalence_passed":
            bool(spectral_equivalence_passed),
        "finite_passed": bool(finite_passed),
        "strict_convergence_passed":
            bool(strict_convergence_passed),

        "passed": bool(passed)
    }

    return record


# DIRECT ADMM RECURRENCE VALIDATION

def validate_admm_recurrence(instance, rng, max_iter):
    """
    Validate the theoretical full ADMM error recurrence
    against a single independent ADMM simulation.

    For the combined error vector

        w^k = [z^k - y_star; u^k - u_star],

    the theoretical recurrence is

        w^{k+1} = M w^k.

    Compare the complete primal and scaled dual error
    trajectories against this recurrence. Additionally,
    verify the recorded solution-error and residual
    histories and check the solver's stopping behavior.

    All histories begin after the first completed iteration,
    so history index k-1 corresponds to ADMM iteration k.

    Successful validation requires agreement with the
    theoretical recurrence, not necessarily convergence
    to the optimizer within max_iter iterations.
    """

    # --------------------------------------------------
    # 1. Extract the problem configuration
    # --------------------------------------------------

    instance_id = instance["instance_id"]
    Q = instance["Q"]
    R = instance["R"]
    rho = instance["rho"]
    n = instance["n"]

    # --------------------------------------------------
    # 2. Generate targets and initial conditions
    # --------------------------------------------------

    # Use nonzero targets to validate the affine ADMM dynamics
    s = rng.standard_normal(n)
    t = rng.standard_normal(n)

    # Use general initial conditions to exercise all
    # four blocks of the full error iteration operator
    z0 = rng.standard_normal(n)
    u0 = rng.standard_normal(n)

    # --------------------------------------------------
    # 3. Compute the exact primal-dual fixed point
    # --------------------------------------------------

    # Exact consensus optimizer
    y_star = np.linalg.solve(
        Q + R,
        Q @ s + R @ t
    )

    # Exact optimal scaled multiplier
    u_star = R @ (y_star - t) / rho

    # Initial combined error state
    w0 = np.concatenate([
        z0 - y_star,
        u0 - u_star
    ])

    # Construct the theoretical full error iteration operator
    M = full_operator(Q, R, rho)

    # --------------------------------------------------
    # 4. Run actual ADMM once
    # --------------------------------------------------

    (
        x,
        z,
        u,
        primal_resids,
        dual_resids,
        solution_errors,
        n_iter,
        z_history,
        u_history
    ) = admm_quadratic(
        Q, R, s, t, rho,
        z0.copy(),
        u0.copy(),
        max_iter=max_iter,
        tol=ADMM_TOL,
        return_iterates=True
    )

    # --------------------------------------------------
    # 5. Validate returned history dimensions
    # --------------------------------------------------

    dimensions_passed = (
        1 <= n_iter <= max_iter
        and x.shape == (n,)
        and z.shape == (n,)
        and u.shape == (n,)
        and primal_resids.shape == (n_iter,)
        and dual_resids.shape == (n_iter,)
        and solution_errors.shape == (n_iter,)
        and z_history.shape == (n_iter, n)
        and u_history.shape == (n_iter, n)
        and M.shape == (2 * n, 2 * n)
    )

    # Subsequent calculations require correctly shaped histories
    if not dimensions_passed:
        raise RuntimeError(
            f"Invalid history dimensions for instance {instance_id}"
        )

    # --------------------------------------------------
    # 6. Construct the actual combined error trajectory
    # --------------------------------------------------

    # Subtract the exact primal and dual fixed points
    z_errors = z_history - y_star
    u_errors = u_history - u_star

    # Combine the error vectors along the coordinate axis
    # Shape: (n_iter, 2*n)
    actual_states = np.concatenate(
        [z_errors, u_errors],
        axis=1
    )

    # --------------------------------------------------
    # 7. Generate the theoretical error trajectory
    # --------------------------------------------------

    # Allocate storage for every theoretical error state
    predicted_states = np.empty((n_iter, 2 * n))

    # Begin at the original combined error state
    w = w0.copy()

    # Propagate the theoretical recurrence independently
    for k in range(n_iter):
        w = M @ w
        predicted_states[k] = w

    # --------------------------------------------------
    # 8. Validate the full vector-valued error recurrence
    # --------------------------------------------------

    # Euclidean discrepancy at every completed iteration
    state_discrepancies = np.linalg.norm(
        actual_states - predicted_states,
        axis=1
    )

    # Compare the complete actual and theoretical trajectories
    state_recurrence_passed = np.allclose(
        actual_states,
        predicted_states,
        atol=ATOL,
        rtol=RTOL
    )

    # Compute relative state discrepancies where the
    # theoretical state norm is sufficiently large
    predicted_state_norms = np.linalg.norm(
        predicted_states,
        axis=1
    )

    relative_state_discrepancies = np.zeros(n_iter)

    valid_relative = predicted_state_norms > ATOL

    relative_state_discrepancies[valid_relative] = (
        state_discrepancies[valid_relative]
        / predicted_state_norms[valid_relative]
    )

    # Relative discrepancies are undefined or uninformative
    # near zero. Use None for those entries when saving JSON
    relative_state_discrepancies = [
        float(value) if valid else None
        for value, valid in zip(
            relative_state_discrepancies,
            valid_relative
        )
    ]

    # --------------------------------------------------
    # 9. Validate the solution-error history
    # --------------------------------------------------

    # The first n components of each theoretical error
    # state represent z^k - y_star
    predicted_solution_errors = np.linalg.norm(
        predicted_states[:, :n],
        axis=1
    )

    # Compute absolute discrepancies between error histories
    history_discrepancies = np.abs(
        solution_errors - predicted_solution_errors
    )

    # Compare the recorded and theoretical error histories
    error_history_passed = np.allclose(
        solution_errors,
        predicted_solution_errors,
        atol=ATOL,
        rtol=RTOL
    )

    # --------------------------------------------------
    # 10. Validate the primal residual history
    # --------------------------------------------------

    # Construct the preceding multiplier iterates,
    # including the original initial multiplier
    previous_u = np.vstack([
        u0,
        u_history[:-1]
    ])

    # Reconstruct the primal residual vectors
    reconstructed_primal_vectors = (
        u_history - previous_u
    )

    # Reconstruct the primal residual norms
    reconstructed_primal_resids = np.linalg.norm(
        reconstructed_primal_vectors,
        axis=1
    )

    # Compare reconstructed and recorded primal residuals
    primal_residuals_passed = np.allclose(
        primal_resids,
        reconstructed_primal_resids,
        atol=ATOL,
        rtol=RTOL
    )

    # Compute absolute primal residual discrepancies
    primal_residual_discrepancies = np.abs(
        primal_resids - reconstructed_primal_resids
    )

    # --------------------------------------------------
    # 11. Validate the dual residual history
    # --------------------------------------------------

    # The dual residual is:
    #
    #   d^k = rho * (z^k - z^{k-1})

    # Construct the preceding consensus iterates,
    # including the original initial consensus variable
    previous_z = np.vstack([
        z0,
        z_history[:-1]
    ])

    # Reconstruct the dual residual norms
    reconstructed_dual_resids = rho * np.linalg.norm(
        z_history - previous_z,
        axis=1
    )

    # Compare reconstructed and recorded dual residuals
    dual_residuals_passed = np.allclose(
        dual_resids,
        reconstructed_dual_resids,
        atol=ATOL,
        rtol=RTOL
    )

    # Compute absolute dual residual discrepancies
    dual_residual_discrepancies = np.abs(
        dual_resids - reconstructed_dual_resids
    )

    # --------------------------------------------------
    # 12. Validate final iterate consistency
    # --------------------------------------------------

    # Verify that the final recorded vector iterates
    # match the final returned variables
    final_iterates_passed = (
        np.allclose(z_history[-1], z, atol=ATOL, rtol=RTOL)
        and np.allclose(u_history[-1], u, atol=ATOL, rtol=RTOL)
    )

    # Verify the final primal residual independently
    final_primal_passed = np.isclose(
        primal_resids[-1],
        np.linalg.norm(x - z),
        atol=ATOL,
        rtol=RTOL
    )

    # Verify the final solution error independently
    final_error_passed = np.isclose(
        solution_errors[-1],
        np.linalg.norm(z - y_star),
        atol=ATOL,
        rtol=RTOL
    )

    final_consistency_passed = (
        final_iterates_passed
        and final_primal_passed
        and final_error_passed
    )

    # --------------------------------------------------
    # 13. Validate residual-based stopping behavior
    # --------------------------------------------------

    # Identify iterations at which both residuals
    # satisfy the ADMM stopping criterion
    stopping_conditions = (
        (primal_resids <= ADMM_TOL)
        & (dual_resids <= ADMM_TOL)
    )

    # Determine whether ADMM satisfied its stopping criterion
    converged = bool(stopping_conditions[-1])

    # ADMM should not continue beyond an iteration at
    # which both residuals satisfied the tolerance
    no_late_termination = not np.any(
        stopping_conditions[:-1]
    )

    # If ADMM stopped before reaching the iteration limit,
    # both final residuals must satisfy the tolerance
    no_premature_termination = (
        n_iter == max_iter or converged
    )

    stopping_passed = (
        no_late_termination
        and no_premature_termination
    )

    # --------------------------------------------------
    # 14. Validate finiteness of numerical quantities
    # --------------------------------------------------

    numerical_quantities = [
        y_star,
        u_star,
        w0,
        M,
        x,
        z,
        u,
        z_history,
        u_history,
        actual_states,
        predicted_states,
        primal_resids,
        dual_resids,
        solution_errors,
        predicted_solution_errors,
        reconstructed_primal_resids,
        reconstructed_dual_resids,
        state_discrepancies,
        history_discrepancies,
        primal_residual_discrepancies,
        dual_residual_discrepancies
    ]

    finite_passed = all(
        np.all(np.isfinite(quantity))
        for quantity in numerical_quantities
    )

    # --------------------------------------------------
    # 15. Determine overall validation status
    # --------------------------------------------------

    passed = all([
        dimensions_passed,
        state_recurrence_passed,
        error_history_passed,
        primal_residuals_passed,
        dual_residuals_passed,
        final_consistency_passed,
        stopping_passed,
        finite_passed
    ])

    # --------------------------------------------------
    # 16. Assemble experimental results
    # --------------------------------------------------

    result = {
        # Problem identification
        "instance_id": instance_id,
        "n": n,
        "rho": rho,

        # Targets and initial conditions
        "s": s,
        "t": t,
        "z0": z0,
        "u0": u0,

        # Exact primal-dual fixed point
        "y_star": y_star,
        "u_star": u_star,
        "w0": w0,

        # Iteration information
        "requested_steps": max_iter,
        "completed_steps": n_iter,
        "converged": converged,
        "iterations": np.arange(1, n_iter + 1),

        # Actual and theoretical error trajectories
        "actual_states": actual_states,
        "predicted_states": predicted_states,

        # Actual vector iterate histories
        "z_history": z_history,
        "u_history": u_history,

        # Solution-error histories
        "actual_solution_errors": solution_errors,
        "predicted_solution_errors": predicted_solution_errors,

        # Residual histories
        "primal_residuals": primal_resids,
        "dual_residuals": dual_resids,
        "reconstructed_primal_residuals":
            reconstructed_primal_resids,
        "reconstructed_dual_residuals":
            reconstructed_dual_resids,

        # Iteration-wise discrepancies
        "state_discrepancies": state_discrepancies,
        "relative_state_discrepancies":
            relative_state_discrepancies,
        "history_discrepancies": history_discrepancies,
        "primal_residual_discrepancies":
            primal_residual_discrepancies,
        "dual_residual_discrepancies":
            dual_residual_discrepancies,

        # Aggregate state discrepancies
        "max_state_discrepancy":
            float(np.max(state_discrepancies)),
        "mean_state_discrepancy":
            float(np.mean(state_discrepancies)),
        "median_state_discrepancy":
            float(np.median(state_discrepancies)),

        # Aggregate history discrepancies
        "max_history_discrepancy":
            float(np.max(history_discrepancies)),
        "max_primal_residual_discrepancy":
            float(np.max(primal_residual_discrepancies)),
        "max_dual_residual_discrepancy":
            float(np.max(dual_residual_discrepancies)),

        # Final convergence diagnostics
        "final_primal_residual": float(primal_resids[-1]),
        "final_dual_residual": float(dual_resids[-1]),
        "final_solution_error": float(solution_errors[-1]),

        # Individual validation statuses
        "dimensions_passed": bool(dimensions_passed),
        "state_recurrence_passed": bool(state_recurrence_passed),
        "error_history_passed": bool(error_history_passed),
        "primal_residuals_passed": bool(primal_residuals_passed),
        "dual_residuals_passed": bool(dual_residuals_passed),
        "final_consistency_passed": bool(final_consistency_passed),
        "stopping_passed": bool(stopping_passed),
        "finite_passed": bool(finite_passed),

        # Overall validation status
        "passed": bool(passed)
    }

    return result


# ============================================================
# Aggregate diagnostics
# ============================================================

def summarize_results(spectral_results, recurrence_results):
    """
    Compute aggregate statistics for Stage 0.

    Summarize spectral equivalence discrepancies,
    full ADMM error-state discrepancies, solution-error
    history discrepancies, residual discrepancies,
    and overall validation statuses.
    """
    # --------------------------------------------------
    # 1. Extract spectral diagnostics
    # --------------------------------------------------

    spectral_discrepancies = np.array([
        result["absolute_discrepancy"]
        for result in spectral_results
    ])

    spectral_radii = np.array([
        result["radius_T"]
        for result in spectral_results
    ])

    # --------------------------------------------------
    # 2. Aggregate iteration-wise ADMM diagnostics
    # --------------------------------------------------

    state_discrepancies = np.concatenate([
        result["state_discrepancies"]
        for result in recurrence_results
    ])

    history_discrepancies = np.concatenate([
        result["history_discrepancies"]
        for result in recurrence_results
    ])

    primal_residual_discrepancies = np.concatenate([
        result["primal_residual_discrepancies"]
        for result in recurrence_results
    ])

    dual_residual_discrepancies = np.concatenate([
        result["dual_residual_discrepancies"]
        for result in recurrence_results
    ])

    # --------------------------------------------------
    # 3. Count spectral validation outcomes
    # --------------------------------------------------

    n_instances = len(spectral_results)

    spectral_passed_count = sum(
        result["passed"]
        for result in spectral_results
    )

    spectral_failed_count = (
        n_instances - spectral_passed_count
    )

    # --------------------------------------------------
    # 4. Count recurrence validation outcomes
    # --------------------------------------------------

    n_admm_cases = len(recurrence_results)

    n_admm_iterations = sum(
        result["completed_steps"]
        for result in recurrence_results
    )

    recurrence_passed_count = sum(
        result["passed"]
        for result in recurrence_results
    )

    recurrence_failed_count = (
        n_admm_cases - recurrence_passed_count
    )

    # Count configurations satisfying the ADMM stopping
    # criterion, independently of validation success
    admm_converged_count = sum(
        result["converged"]
        for result in recurrence_results
    )

    # --------------------------------------------------
    # 5. Identify failed configurations
    # --------------------------------------------------

    failed_spectral_ids = [
        result["instance_id"]
        for result in spectral_results
        if not result["passed"]
    ]

    failed_recurrence_ids = [
        result["instance_id"]
        for result in recurrence_results
        if not result["passed"]
    ]

    # --------------------------------------------------
    # 6. Determine overall validation status
    # --------------------------------------------------

    all_passed = (
        n_instances == N_INSTANCES
        and n_admm_cases == N_ADMM_CASES
        and spectral_failed_count == 0
        and recurrence_failed_count == 0
    )

    # --------------------------------------------------
    # 7. Assemble aggregate diagnostics
    # --------------------------------------------------

    summary = {
        # Experimental counts
        "n_instances": n_instances,
        "n_admm_cases": n_admm_cases,
        "n_admm_iterations": n_admm_iterations,

        # Spectral radius statistics
        "min_spectral_radius":
            float(np.min(spectral_radii)),
        "max_spectral_radius":
            float(np.max(spectral_radii)),
        "mean_spectral_radius":
            float(np.mean(spectral_radii)),
        "median_spectral_radius":
            float(np.median(spectral_radii)),

        # Spectral equivalence discrepancies
        "max_spectral_discrepancy":
            float(np.max(spectral_discrepancies)),
        "mean_spectral_discrepancy":
            float(np.mean(spectral_discrepancies)),
        "median_spectral_discrepancy":
            float(np.median(spectral_discrepancies)),

        # Full error-state discrepancies
        "max_state_discrepancy":
            float(np.max(state_discrepancies)),
        "mean_state_discrepancy":
            float(np.mean(state_discrepancies)),
        "median_state_discrepancy":
            float(np.median(state_discrepancies)),

        # Solution-error history discrepancies
        "max_history_discrepancy":
            float(np.max(history_discrepancies)),
        "mean_history_discrepancy":
            float(np.mean(history_discrepancies)),
        "median_history_discrepancy":
            float(np.median(history_discrepancies)),

        # Residual discrepancies
        "max_primal_residual_discrepancy":
            float(np.max(primal_residual_discrepancies)),
        "max_dual_residual_discrepancy":
            float(np.max(dual_residual_discrepancies)),

        # Spectral validation outcomes
        "spectral_passed_count":
            int(spectral_passed_count),
        "spectral_failed_count":
            int(spectral_failed_count),

        # Recurrence validation outcomes
        "recurrence_passed_count":
            int(recurrence_passed_count),
        "recurrence_failed_count":
            int(recurrence_failed_count),

        # ADMM convergence information
        "admm_converged_count":
            int(admm_converged_count),

        # Failed configuration IDs
        "failed_spectral_ids": failed_spectral_ids,
        "failed_recurrence_ids": failed_recurrence_ids,

        # Overall validation status
        "all_passed": bool(all_passed)
    }

    return summary


# ============================================================
# Experimental data serialization
# ============================================================

def _json_converter(obj):
    """
    Recursively convert experimental data into
    JSON-compatible Python objects.

    Convert NumPy arrays into lists and NumPy scalar
    values into native Python scalars.

    Represent nonfinite floating-point values as None
    to preserve valid JSON during numerical failures.
    """
    # Recursively convert dictionary values
    if isinstance(obj, dict):
        return {
            key: _json_converter(value)
            for key, value in obj.items()
        }

    # Recursively convert lists and tuples
    if isinstance(obj, (list, tuple)):
        return [
            _json_converter(value)
            for value in obj
        ]

    # Convert NumPy arrays to Python lists
    if isinstance(obj, np.ndarray):
        return _json_converter(obj.tolist())

    # Convert NumPy scalars to native Python objects
    if isinstance(obj, np.generic):
        return _json_converter(obj.item())

    # Convert nonfinite floats to JSON-compatible null values
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None

    # Return ordinary JSON-compatible objects unchanged
    if obj is None or isinstance(obj, (str, int, bool)):
        return obj

    # Reject unsupported object types
    raise TypeError(
        f"Object of type {type(obj).__name__} "
        "is not JSON serializable"
    )


def save_results(metadata, instances, spectral_results,
                 recurrence_results, summary):
    """
    Save experimental inputs, numerical diagnostics,
    and aggregate validation results to JSON files.
    """
    # Create the experimental output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Associate output filenames with experimental data
    output_files = {
        "metadata.json": metadata,
        "instances.json": instances,
        "spectral_results.json": spectral_results,
        "recurrence_results.json": recurrence_results,
        "summary.json": summary
    }

    # Serialize each collection independently
    for filename, data in output_files.items():

        # Construct the complete output file path
        filepath = OUTPUT_DIR / filename

        # Convert NumPy objects and nonfinite values
        serializable_data = _json_converter(data)

        # Save formatted, standards-compliant JSON
        with filepath.open("w", encoding="utf-8") as file:
            json.dump(
                serializable_data,
                file,
                indent=4,
                allow_nan=False
            )

            # Include a final newline
            file.write("\n")


# ============================================================
# Terminal reporting
# ============================================================

def print_summary(summary):
    """
    Print aggregate Stage 0 computational validation results.

    Report spectral equivalence discrepancies, ADMM
    recurrence discrepancies, residual consistency,
    validation success rates, and the overall status.

    Parameters
    ----------
    summary : dict
        Aggregate computational validation statistics.
    """
    separator = "=" * 64
    subsection = "-" * 64

    # --------------------------------------------------
    # Experiment heading
    # --------------------------------------------------

    print()
    print(separator)
    print("STAGE 0: COMPUTATIONAL VALIDATION")
    print(separator)

    print(f"Random seed:                     {SEED}")
    print(
        f"Random SPD configurations:       "
        f"{summary['n_instances']}"
    )
    print(
        f"Direct ADMM configurations:      "
        f"{summary['n_admm_cases']}"
    )
    print(f"Maximum ADMM iterations:         {ADMM_MAX_ITER}")
    print(
        f"Total validated ADMM iterations: "
        f"{summary['n_admm_iterations']}"
    )

    print(f"Absolute comparison tolerance:   {ATOL:.2e}")
    print(f"Relative comparison tolerance:   {RTOL:.2e}")

    # --------------------------------------------------
    # Spectral equivalence diagnostics
    # --------------------------------------------------

    print()
    print("SPECTRAL EQUIVALENCE")
    print(subsection)

    print(
        f"Minimum spectral radius:         "
        f"{summary['min_spectral_radius']:.8f}"
    )
    print(
        f"Maximum spectral radius:         "
        f"{summary['max_spectral_radius']:.8f}"
    )
    print(
        f"Median spectral radius:          "
        f"{summary['median_spectral_radius']:.8f}"
    )

    print()
    print(
        f"Maximum absolute discrepancy:    "
        f"{summary['max_spectral_discrepancy']:.6e}"
    )
    print(
        f"Mean absolute discrepancy:       "
        f"{summary['mean_spectral_discrepancy']:.6e}"
    )
    print(
        f"Median absolute discrepancy:     "
        f"{summary['median_spectral_discrepancy']:.6e}"
    )

    print(
        f"Successful configurations:       "
        f"{summary['spectral_passed_count']}"
        f" / {summary['n_instances']}"
    )

    # --------------------------------------------------
    # Full ADMM error recurrence diagnostics
    # --------------------------------------------------

    print()
    print("ADMM ERROR RECURRENCE")
    print(subsection)

    print(
        f"Maximum state discrepancy:       "
        f"{summary['max_state_discrepancy']:.6e}"
    )
    print(
        f"Mean state discrepancy:          "
        f"{summary['mean_state_discrepancy']:.6e}"
    )
    print(
        f"Median state discrepancy:        "
        f"{summary['median_state_discrepancy']:.6e}"
    )

    print()
    print(
        f"Maximum history discrepancy:     "
        f"{summary['max_history_discrepancy']:.6e}"
    )
    print(
        f"Mean history discrepancy:        "
        f"{summary['mean_history_discrepancy']:.6e}"
    )
    print(
        f"Median history discrepancy:      "
        f"{summary['median_history_discrepancy']:.6e}"
    )

    print(
        f"Successful configurations:       "
        f"{summary['recurrence_passed_count']}"
        f" / {summary['n_admm_cases']}"
    )

    # --------------------------------------------------
    # Residual consistency diagnostics
    # --------------------------------------------------

    print()
    print("RESIDUAL CONSISTENCY")
    print(subsection)

    print(
        f"Maximum primal residual error:   "
        f"{summary['max_primal_residual_discrepancy']:.6e}"
    )
    print(
        f"Maximum dual residual error:     "
        f"{summary['max_dual_residual_discrepancy']:.6e}"
    )

    print(
        f"ADMM stopping criterion reached: "
        f"{summary['admm_converged_count']}"
        f" / {summary['n_admm_cases']}"
    )

    # --------------------------------------------------
    # Overall validation status
    # --------------------------------------------------

    print()
    print("OVERALL VALIDATION")
    print(subsection)

    print(
        f"Failed spectral configurations:  "
        f"{summary['spectral_failed_count']}"
    )
    print(
        f"Failed recurrence configurations:"
        f" {summary['recurrence_failed_count']}"
    )

    if summary["failed_spectral_ids"]:
        print(
            "Failed spectral instance IDs:    "
            f"{summary['failed_spectral_ids']}"
        )

    if summary["failed_recurrence_ids"]:
        print(
            "Failed recurrence instance IDs:  "
            f"{summary['failed_recurrence_ids']}"
        )

    status = (
        "PASSED"
        if summary["all_passed"]
        else "FAILED"
    )

    print(f"Validation status:               {status}")

    print()
    print(f"Results saved to: {OUTPUT_DIR}")
    print(separator)
    print()


# ============================================================
# Main experimental workflow
# ============================================================

def main():
    """
    Execute Stage 0 of the ADMM experimental study.

    Generate randomized SPD problem configurations,
    validate full and reduced spectral equivalence,
    and compare actual ADMM error trajectories with
    theoretical predictions.

    Save all experimental inputs and diagnostics before
    reporting the overall validation status.
    """
    # --------------------------------------------------
    # 1. Initialize reproducible random sampling
    # --------------------------------------------------

    rng = np.random.default_rng(SEED)

    # --------------------------------------------------
    # 2. Generate randomized problem configurations
    # --------------------------------------------------

    instances = generate_validation_instances(
        rng,
        N_INSTANCES
    )

    # --------------------------------------------------
    # 3. Preselect configurations for ADMM validation
    # --------------------------------------------------

    # Select configurations before examining numerical
    # results to avoid selection based on observed behavior
    selected_ids = rng.choice(
        N_INSTANCES,
        size=N_ADMM_CASES,
        replace=False
    )

    # Sort instance IDs for consistent reporting
    selected_ids = np.sort(selected_ids)

    # --------------------------------------------------
    # 4. Construct experimental metadata
    # --------------------------------------------------

    metadata = {
        # Experiment identification
        "experiment": "00_validation",
        "description":
            "Computational validation of ADMM spectral theory",

        # Random sampling information
        "seed": SEED,
        "sampling_strategy": "A",
        "random_bit_generator":
            type(rng.bit_generator).__name__,

        # Experimental population
        "n_instances": N_INSTANCES,
        "min_dim": MIN_DIM,
        "max_dim": MAX_DIM,

        # Spectrum sampling bounds
        "log_eig_low": LOG_EIG_LOW,
        "log_eig_high": LOG_EIG_HIGH,

        # Penalty sampling bounds
        "log_rho_low": LOG_RHO_LOW,
        "log_rho_high": LOG_RHO_HIGH,

        # Validation tolerances
        "atol": ATOL,
        "rtol": RTOL,

        # Direct ADMM settings
        "n_admm_cases": N_ADMM_CASES,
        "admm_max_iter": ADMM_MAX_ITER,
        "admm_tol": ADMM_TOL,
        "selected_instance_ids": selected_ids,

        # Target and initialization distributions
        "target_distribution": "standard_normal",
        "initialization_distribution": "standard_normal",

        # Software versions
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__
    }

    # --------------------------------------------------
    # 5. Validate spectral equivalence
    # --------------------------------------------------

    print("Running Stage 0 computational validation...")

    spectral_results = []

    for instance in instances:

        result = validate_spectral_equivalence(instance)

        spectral_results.append(result)

    # --------------------------------------------------
    # 6. Validate actual ADMM error trajectories
    # --------------------------------------------------

    recurrence_results = []

    for instance_id in selected_ids:

        instance = instances[int(instance_id)]

        result = validate_admm_recurrence(
            instance,
            rng,
            max_iter=ADMM_MAX_ITER
        )

        recurrence_results.append(result)

    # --------------------------------------------------
    # 7. Aggregate numerical diagnostics
    # --------------------------------------------------

    summary = summarize_results(
        spectral_results,
        recurrence_results
    )

    # --------------------------------------------------
    # 8. Save experimental inputs and results
    # --------------------------------------------------

    save_results(
        metadata,
        instances,
        spectral_results,
        recurrence_results,
        summary
    )

    # --------------------------------------------------
    # 9. Print aggregate validation results
    # --------------------------------------------------

    print_summary(summary)

    # --------------------------------------------------
    # 10. Enforce successful computational validation
    # --------------------------------------------------

    if not summary["all_passed"]:
        raise RuntimeError(
            "Stage 0 computational validation failed. "
            f"Inspect the diagnostics in {OUTPUT_DIR}."
        )


if __name__ == "__main__":
    main()