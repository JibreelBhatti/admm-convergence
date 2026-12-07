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