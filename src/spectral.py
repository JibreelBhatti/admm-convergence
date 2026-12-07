import numpy as np
from scipy.linalg import solve

def reduced_operator(Q, R, rho):
    """
    Return reduced ADMM iteration operator
    """
    # Validate parameters
    if rho <= 0:
        raise ValueError("rho must be positive")

    # Standardize and define the inputs
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)

    ident = np.eye(Q.shape[0])

    # Compute A and B using linear solves
    A = solve(Q + rho * ident, rho * ident, assume_a='pos')
    B = solve(R + rho * ident, rho * ident, assume_a='pos')

    # Reduced ADMM iteration operator
    return ident - A - B + 2*(A @ B)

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