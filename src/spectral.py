"""
Spectral analysis of scaled ADMM for quadratic consensus problems.

This module provides functionality for constructing full and
reduced ADMM error iteration operators, computing spectral
convergence factors, determining optimal penalty parameters
for commuting Hessians, and generating two-dimensional
rotation matrices for controlled spectral experiments.
"""

import numpy as np
from scipy.linalg import solve

def _compute_AB(Q, R, rho):
    """
    Compute the matrices A and B used in the full and
    reduced ADMM iteration operators.

    Assume Q and R are symmetric positive definite
    Hessians. Use linear solves rather than explicitly
    computing matrix inverses.
    """
    # Validate the penalty parameter
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be a finite positive number")

    # Standardize and define the inputs
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)

    # Validate matrix dimensions
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix")
    if Q.shape != R.shape:
        raise ValueError("Q and R must have identical dimensions")
    if Q.shape[0] == 0:
        raise ValueError("Hessians must be nonempty")

    # Construct the identity matrix of appropriate size
    ident = np.eye(Q.shape[0])

    # Precompute the RHS for the linear solves
    rhs = rho * ident

    # Compute A and B using linear solves
    A = solve(Q + rhs, rhs, assume_a='pos')
    B = solve(R + rhs, rhs, assume_a='pos')

    return A, B

def _validate_spectra(a, b):
    """
    Convert and validate jointly paired positive
    eigenvalue arrays for commuting SPD Hessians.

    Preserve the original eigenvalue pairing.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    # Validate array dimensions
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Eigenvalue arrays must be one-dimensional")

    if a.size == 0 or b.size == 0:
        raise ValueError("Eigenvalue arrays must be nonempty")

    if a.shape != b.shape:
        raise ValueError("Eigenvalue arrays must have equal length")

    # Validate finiteness
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Eigenvalues must be finite")

    # Validate positivity
    if not np.all(a > 0) or not np.all(b > 0):
        raise ValueError("Eigenvalues must be positive")

    return a, b

def reduced_operator(Q, R, rho):
    """
    Construct the n-by-n reduced ADMM error iteration
    operator T = I - A - B + 2AB.
    """
    # Compute A and B using the shared helper function
    A, B = _compute_AB(Q, R, rho)

    # Construct the identity matrix
    ident = np.eye(A.shape[0])

    # Construct and return the reduced operator
    return ident - A - B + 2.0 * (A @ B)

def full_operator(Q, R, rho):
    """
    Construct the full ADMM error iteration operator.
    """
    # Compute A and B using the shared helper function
    A, B = _compute_AB(Q, R, rho)

    # Construct the n-dimensional identity matrix
    ident = np.eye(A.shape[0])

    # Precompute I - A and I - B
    I_minus_A = ident - A
    I_minus_B = ident - B

    # Construct the four blocks of the full operator:
    #   Upper left:  BA
    #   Upper right: B(I - A)
    #   Lower left:  (I - B)A
    #   Lower right: (I - B)(I - A)
    upper_left = B @ A
    upper_right = B @ I_minus_A
    lower_left = I_minus_B @ A
    lower_right = I_minus_B @ I_minus_A

    # Assemble the full block matrix using np.block
    M = np.block([[upper_left, upper_right],
                  [lower_left, lower_right]])

    # Return the full operator
    return M

def convergence_factor(Q, R, rho):
    """
    Return the spectral radius of the reduced
    ADMM error iteration operator.
    """
    # Compute reduced iteration operator
    T = reduced_operator(Q, R, rho)

    # Compute eigenvlaues of the operator
    eigenvalues = np.linalg.eigvals(T)

    # Return the spectral radius
    return float(np.max(np.abs(eigenvalues)))

def commuting_convergence_factor(a, b, rho):
    """
    Compute the ADMM convergence factor analytically
    for commuting SPD Hessians with jointly paired
    eigenvalue arrays a and b.
    """
    # Validate and standardize the spectra
    a, b = _validate_spectra(a, b)

    # Validate the penalty parameter
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be a finite positive number")

    # Compute coordinate-wise convergence factors
    numerator = rho**2 + a * b
    denominator = (rho + a) * (rho + b)

    factors = numerator / denominator

    # Return the worst coordinate-wise factor
    return float(np.max(factors))

def optimal_penalty_commuting(a, b):
    """
    Determine the optimal scalar ADMM penalty for
    commuting symmetric positive definite Hessians.

    Minimize the maximum coordinate-wise convergence
    factor by evaluating a finite set of analytical
    candidates consisting of individual stationary
    points and positive pairwise intersections.
    """
    # Validate and standardize the jointly paired spectra
    a, b = _validate_spectra(a, b)

    n = a.size

    # Precompute coordinate-wise eigenvalue products and sums
    p = a * b
    h = a + b

    # Initialize candidates with individual stationary points:
    # rho_i = sqrt(a_i * b_i)
    candidates = list(np.sqrt(p))

    # Examine all distinct coordinate pairs for intersections
    for i in range(n):
        for j in range(i + 1, n):

            # Compute the numerator and denominator of the
            # squared intersection penalty
            numerator = h[i] * p[j] - h[j] * p[i]
            denominator = h[j] - h[i]

            # Skip curves that have no positive intersection
            # or are identical
            if denominator == 0:
                continue

            rho_squared = numerator / denominator

            # Retain only finite, strictly positive intersections
            if np.isfinite(rho_squared) and rho_squared > 0:
                candidates.append(np.sqrt(rho_squared))

    # Convert candidate penalties to a NumPy array
    candidates = np.asarray(candidates, dtype=float)

    # Introduce a second axis to broadcast over all coordinates
    # Shape: (number of candidates, 1)
    rho = candidates[:, None]
    rho_squared = rho**2

    # Evaluate every coordinate-wise convergence factor
    # for every candidate penalty simultaneously
    numerator = rho_squared + p
    denominator = rho_squared + rho * h + p

    # Shape: (number of candidates, n)
    coordinate_factors = numerator / denominator

    # Compute the maximum coordinate-wise convergence factor
    # for each candidate penalty
    factors = np.max(coordinate_factors, axis=1)

    # Select the globally optimal analytical candidate
    min_index = np.argmin(factors)

    # Return the optimal penalty and convergence factor
    return float(candidates[min_index]), float(factors[min_index])

def rotation_matrix(theta):
    """
    Return a 2D counterclockwise rotation matrix.
    """
    c = np.cos(theta)
    s = np.sin(theta)

    return np.array([
        [c, -s],
        [s,  c]
    ])


# ============================================================
# TWO-DIMENSIONAL RELATIVE EIGENVECTOR ORIENTATION
# ============================================================


def rotation_invariants(a, b, rho):
    """
    Compute orientation-independent invariants for two-dimensional SPD Hessians.

    T = (I + H_Q @ H_R)/2, where H_Q and H_R are Cayley-transformed
    Hessians. The transformed product has trace
    xi(theta) = xi_0 - Gamma*sin(theta)**2 and constant determinant d.
    """
    # --------------------------------------------------
    # 1. Standardize and validate the inputs
    # --------------------------------------------------
    # Convert a and b to floating-point NumPy arrays.
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    # Require one-dimensional spectra containing exactly two eigenvalues.
    if a.shape != (2,) or b.shape != (2,):
        raise ValueError("a and b must each have shape (2,)")

    # Validate that all eigenvalues are finite and positive.
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("Eigenvalues must be finite")
    if np.any(a <= 0) or np.any(b <= 0):
        raise ValueError("Eigenvalues must be positive")

    # Require ascending order, allowing equality for isotropic controls.
    if a[0] > a[1] or b[0] > b[1]:
        raise ValueError("Eigenvalues must be in ascending order")

    # Validate that rho is a finite positive scalar.
    if np.ndim(rho) != 0 or not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be a finite positive scalar")
    rho = float(rho)

    # --------------------------------------------------
    # 2. Compute the transformed eigenvalues
    # --------------------------------------------------
    # Compute (a-rho)/(a+rho) and (b-rho)/(b+rho).
    # Normalize each ratio to avoid overflow in the denominator.
    scale_a = np.maximum(a, rho)
    scale_b = np.maximum(b, rho)
    alpha = (a / scale_a - rho / scale_a) / (a / scale_a + rho / scale_a)
    beta = (b / scale_b - rho / scale_b) / (b / scale_b + rho / scale_b)

    # --------------------------------------------------
    # 3. Compute the endpoint traces
    # --------------------------------------------------
    # Aligned and reversed endpoint traces, respectively.
    xi_0 = alpha[0] * beta[0] + alpha[1] * beta[1]
    xi_90 = alpha[0] * beta[1] + alpha[1] * beta[0]

    # --------------------------------------------------
    # 4. Compute the transformed spectral spread
    # --------------------------------------------------
    # Multiply the differences of the transformed eigenvalues.
    # Gamma is nonnegative and vanishes for isotropic Hessians.
    Gamma = (alpha[1] - alpha[0]) * (beta[1] - beta[0])

    # --------------------------------------------------
    # 5. Compute the invariant determinant
    # --------------------------------------------------
    # Multiply all four transformed eigenvalues.
    d = alpha[0] * alpha[1] * beta[0] * beta[1]

    # --------------------------------------------------
    # 6. Assemble and return the invariants
    # --------------------------------------------------
    # Preserve arrays and convert scalar quantities to Python floats.
    return {"alpha": alpha, "beta": beta, "xi_0": float(xi_0),
            "xi_90": float(xi_90), "Gamma": float(Gamma), "d": float(d)}


def rotation_convergence_factor(a, b, rho, theta):
    """
    Compute the analytical ADMM convergence factor at a prescribed angle.

    For the transformed product P, D = xi**2 - 4*d.

    Its shifted and scaled eigenvalues are
    lambda_+/- = (2 + xi +/- sqrt(D))/4.

    In the complex regime their common modulus is sqrt(1+xi+d)/2.
    """
    # --------------------------------------------------
    # 1. Compute orientation-independent invariants
    # --------------------------------------------------
    inv = rotation_invariants(a, b, rho)
    xi_0, d = inv["xi_0"], inv["d"]

    # --------------------------------------------------
    # 2. Validate the rotation angle
    # --------------------------------------------------
    if np.ndim(theta) != 0 or not np.isfinite(theta):
        raise ValueError("theta must be a finite scalar")
    theta = float(theta)
    if not 0 <= theta <= np.pi / 2:
        raise ValueError("theta must belong to [0, pi/2]")

    # --------------------------------------------------
    # 3. Compute the orientation-dependent trace
    # --------------------------------------------------
    # Use the coordinate factors directly at commuting endpoints.
    # This avoids subtractive cancellation at repeated endpoint roots.
    if theta == 0.0 or theta == np.pi / 2:
        beta = inv["beta"] if theta == 0.0 else inv["beta"][::-1]
        return float(0.5 * (1 + np.max(inv["alpha"] * beta)))

    # The theoretical trace expression is:
    #   xi = xi_0 - Gamma * sin(theta)**2
    #
    # Since Gamma = xi_0 - xi_90, this is equivalent to:
    #   xi = xi_0 * cos(theta)**2
    #        + xi_90 * sin(theta)**2
    #
    # Use the equivalent endpoint interpolation formula
    # to reduce unnecessary floating-point cancellation
    # near the reversed orientation.
    sine_squared = np.sin(theta)**2
    xi = xi_0 * np.cos(theta)**2 + inv["xi_90"] * sine_squared

    # Compute the discriminant
    D = xi**2 - 4 * d

    # --------------------------------------------------
    # 4. Evaluate the appropriate spectral formula
    # --------------------------------------------------
    if D >= 0:
        # Real, possibly repeated eigenvalues: use the larger one.
        factor = (2 + xi + np.sqrt(D)) / 4
    else:
        # Complex conjugate eigenvalues: use their common modulus.
        # The radicand is positive in exact arithmetic. Guard only
        # against cancellation to zero at extreme curvature ratios.
        factor = 0.5 * np.sqrt(max(0.0, 1 + xi + d))

    # --------------------------------------------------
    # 5. Return the convergence factor
    # --------------------------------------------------
    return float(factor)


def classify_rotation_regime(a, b, rho):
    """
    Classify the qualitative orientation-dependent spectral behavior.

    Complex eigenvalues are possible exactly when both transformed
    Hessians are indefinite. The classification works at arbitrary
    positive penalties, not only the reference penalty.
    """
    # --------------------------------------------------
    # 1. Compute orientation-independent invariants
    # --------------------------------------------------
    inv = rotation_invariants(a, b, rho)
    alpha, beta = inv["alpha"], inv["beta"]
    xi_0, xi_90 = inv["xi_0"], inv["xi_90"]
    Gamma = inv["Gamma"]

    # --------------------------------------------------
    # 2. Classify the transformed Hessians H_Q, H_R
    # --------------------------------------------------
    # Use strict signs, not a tolerance that could erase indefiniteness.
    if np.all(alpha > 0):
        Q_type = "positive_definite"
    elif np.all(alpha < 0):
        Q_type = "negative_definite"
    elif alpha[0] < 0 < alpha[1]:
        Q_type = "indefinite"
    else:
        Q_type = "singular"

    if np.all(beta > 0):
        R_type = "positive_definite"
    elif np.all(beta < 0):
        R_type = "negative_definite"
    elif beta[0] < 0 < beta[1]:
        R_type = "indefinite"
    else:
        R_type = "singular"

    # --------------------------------------------------
    # 3. Determine whether complex eigenvalues are possible
    # --------------------------------------------------
    complex_possible = Q_type == R_type == "indefinite"

    # --------------------------------------------------
    # 4. Handle orientation-independent configurations
    # --------------------------------------------------
    if Gamma == 0:
        regime = "isotropic"
        profile = "constant"

    # --------------------------------------------------
    # 5. Handle singular transformed Hessians
    # --------------------------------------------------
    elif "singular" in (Q_type, R_type):
        regime = "singular"
        # For d=0, q = 0.5 + 0.5*max(xi, 0).
        if xi_0 <= 0:
            profile = "constant"
        elif xi_90 >= 0:
            profile = "decreasing"
        else:
            profile = "decreasing_then_constant"

    # --------------------------------------------------
    # 6. Handle two indefinite transformed Hessians
    # --------------------------------------------------
    elif complex_possible:
        regime = "both_indefinite"
        # The negative repeated-root threshold is -2*sqrt(d).
        # Equivalently, reversal is optimal if the two negative
        # endpoint products coincide. Compare products directly to
        # avoid cancellation in xi_90 + 2*sqrt(d).
        p = alpha[0] * beta[1]
        r = alpha[1] * beta[0]
        eps = np.finfo(float).eps
        if np.isclose(p, r, rtol=32*eps, atol=0.0):
            profile = "decreasing"
        else:
            profile = "interior_minimum"

    # --------------------------------------------------
    # 7. Handle exactly one indefinite transformed Hessian
    # --------------------------------------------------
    elif "indefinite" in (Q_type, R_type):
        # The determinant is negative, all eigenvalues remain real.
        regime = "one_indefinite"
        profile = "decreasing"

    # --------------------------------------------------
    # 8. Handle definite transformed Hessians
    # --------------------------------------------------
    elif Q_type == R_type:
        # Same definiteness gives positive transformed-product roots.
        regime = "same_definiteness"
        profile = "decreasing"
    else:
        # Opposite definiteness gives negative transformed-product roots.
        regime = "opposite_definiteness"
        profile = "increasing"

    # --------------------------------------------------
    # 9. Assemble the classification
    # --------------------------------------------------
    return {"Q_type": Q_type, "R_type": R_type, "regime": regime,
            "profile": profile, "complex_possible": complex_possible}


def rotation_critical_angles(a, b, rho):
    """
    Compute critical spectral angles and angular fractions.

    In the both-indefinite regime, sin(theta_plus)**2 =
    (xi_0-2*sqrt(d))/Gamma, sin(theta_half)**2 = (xi_0+d)/Gamma,
    and sin(theta_minus)**2 = (xi_0+2*sqrt(d))/Gamma.
    The complex region is the open interval (theta_plus, theta_minus).
    The fast region q < 0.5 lies strictly above theta_half.
    Fractions refer to angular length divided by pi/2, not grid counts.
    """
    # --------------------------------------------------
    # 1. Compute the invariants and structural regime
    # --------------------------------------------------
    inv = rotation_invariants(a, b, rho)
    xi_0, Gamma, d = (inv[k] for k in ("xi_0", "Gamma", "d"))
    classification = classify_rotation_regime(a, b, rho)

    # --------------------------------------------------
    # 2. Initialize the critical-angle outputs
    # --------------------------------------------------
    result = {"theta_plus": None, "theta_half": None, "theta_minus": None,
              "complex_width": 0.0, "complex_fraction": 0.0,
              "fast_fraction": 0.0}

    # --------------------------------------------------
    # 3. Handle configurations without complex spectra
    # --------------------------------------------------
    if not classification["complex_possible"]:
        # Without a complex region, q<0.5 holds everywhere exactly
        # for two transformed Hessians of opposite strict definiteness.
        # This also covers isotropic Hessians of opposite definiteness.
        types = {classification["Q_type"], classification["R_type"]}
        if types == {"positive_definite", "negative_definite"}:
            result["fast_fraction"] = 1.0
        return result

    # --------------------------------------------------
    # 4. Compute the squared sine of each critical angle
    # --------------------------------------------------
    # Use equivalent squared-difference expressions at the entry
    # and exit to avoid cancellation near the commuting endpoints.
    alpha, beta = inv["alpha"], inv["beta"]
    p0, r0 = alpha[0]*beta[0], alpha[1]*beta[1]
    p90, r90 = -alpha[0]*beta[1], -alpha[1]*beta[0]
    s_plus = (np.sqrt(p0) - np.sqrt(r0))**2 / Gamma
    s_half = (xi_0 + d) / Gamma
    # cos(theta_minus)**2 = (-xi_90-2*sqrt(d))/Gamma.
    # Compute this directly so a near-endpoint angle remains resolvable.
    c_minus = (np.sqrt(p90) - np.sqrt(r90))**2 / Gamma
    s_minus = 1.0 - c_minus

    # --------------------------------------------------
    # 5. Handle floating-point roundoff
    # --------------------------------------------------
    # The arguments belong to [0,1] mathematically. Reject substantial
    # violations, then clip only floating-point deviations.
    args = np.array([s_plus, s_half, s_minus, c_minus])
    tol = 64 * np.finfo(float).eps
    if not np.all(np.isfinite(args)) or np.any(args < -tol) or np.any(args > 1+tol):
        raise FloatingPointError("Invalid critical-angle argument")
    s_plus, s_half, s_minus, c_minus = np.clip(args, 0.0, 1.0)

    # --------------------------------------------------
    # 6. Compute the critical angles
    # --------------------------------------------------
    theta_plus = np.arcsin(np.sqrt(s_plus))
    theta_half = np.arcsin(np.sqrt(s_half))
    # atan2 with both sine and cosine is stable near either endpoint.
    theta_minus = np.arctan2(np.sqrt(s_minus), np.sqrt(c_minus))

    # --------------------------------------------------
    # 7. Compute the angular proportions
    # --------------------------------------------------
    complex_width = theta_minus - theta_plus
    complex_fraction = complex_width / (np.pi / 2)
    fast_fraction = (np.pi / 2 - theta_half) / (np.pi / 2)

    # --------------------------------------------------
    # 8. Assemble and return the results
    # --------------------------------------------------
    result.update(theta_plus=float(theta_plus), theta_half=float(theta_half),
                  theta_minus=float(theta_minus), complex_width=float(complex_width),
                  complex_fraction=float(complex_fraction), fast_fraction=float(fast_fraction))
    return result


def optimal_orientation_2d(a, b, rho):
    """
    Determine a globally optimal orientation at a fixed scalar penalty.

    A minimum occurs at a commuting endpoint or the negative repeated
    eigenvalue boundary. In the both-indefinite regime, the minimum is
    (1-sqrt(d))/2 at theta_minus. Constant profiles return angle zero;
    singular profiles may admit nonunique minimizers. No grid search
    or iterative numerical optimization is needed.
    """
    # --------------------------------------------------
    # 1. Compute the invariants and structural regime
    # --------------------------------------------------
    inv = rotation_invariants(a, b, rho)
    d = inv["d"]
    classification = classify_rotation_regime(a, b, rho)
    regime, profile = classification["regime"], classification["profile"]

    # --------------------------------------------------
    # 2. Handle orientation-independent configurations
    # --------------------------------------------------
    if profile == "constant":
        theta_opt = 0.0
        factor_opt = rotation_convergence_factor(a, b, rho, theta_opt)
        return float(theta_opt), float(factor_opt)

    # --------------------------------------------------
    # 3. Handle two indefinite transformed Hessians
    # --------------------------------------------------
    if regime == "both_indefinite":
        angles = rotation_critical_angles(a, b, rho)
        theta_opt = angles["theta_minus"]
        # Use the exact minimum formula rather than reevaluating the
        # discriminant at a floating-point approximation to theta_minus.
        factor_opt = (1 - np.sqrt(d)) / 2
        return float(theta_opt), float(factor_opt)

    # --------------------------------------------------
    # 4. Handle all remaining configurations
    # --------------------------------------------------
    # Evaluate the two commuting endpoints and compare them.
    q_aligned = rotation_convergence_factor(a, b, rho, 0.0)
    q_reversed = rotation_convergence_factor(a, b, rho, np.pi / 2)
    if q_aligned <= q_reversed:
        theta_opt, factor_opt = 0.0, q_aligned
    else:
        theta_opt, factor_opt = np.pi / 2, q_reversed
    # Endpoint comparison also covers singular profiles with plateaus.

    # --------------------------------------------------
    # 5. Return the optimal orientation and factor
    # --------------------------------------------------
    return float(theta_opt), float(factor_opt)
