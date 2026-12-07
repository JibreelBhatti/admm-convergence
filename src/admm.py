from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

def admm_quadratic(Q, R, s, t, rho, z0, u0,
                   max_iter=1000, tol=1e-8):
    """
    Solve a quadratic consensus problem using scaled ADMM.

    Return:
      - Final x, z, u
      - Primal residual history
      - Dual residual history
      - True solution-error history
      - Number of iterations
    """

    # Validate parameters
    if rho <= 0:
        raise ValueError("rho must be positive")

    if max_iter < 1:
        raise ValueError("max_iter must be a positive integer")

    # Standardize and define the initial inputs
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)
    s = np.asarray(s, dtype=float)
    t = np.asarray(t, dtype=float)
    z = np.asarray(z0, dtype=float, copy=True).reshape(-1)
    u = np.asarray(u0, dtype=float, copy=True).reshape(-1)
    
    ident = np.eye(len(s))

    # Precompute the relevant products and factorizations
    Qs = Q @ s
    Rt = R @ t

    Q_factorization = cho_factor(Q + rho * ident)
    R_factorization = cho_factor(R + rho * ident)

    # Compute exact optimizer as a reference point
    y_star = np.linalg.solve(Q + R, Qs + Rt)

    # Initialize lists to store residual histories
    primal_resids = []
    dual_resids = []
    solution_errors = []

    # ADMM iteration sequence
    for k in range(max_iter):
        # Temporary copy of z for dual residual
        z_temp = z.copy()

        # x update
        rhs_x = Qs + rho * (z - u)
        x = cho_solve(Q_factorization, rhs_x)

        # z update
        rhs_z = Rt + rho * (x + u)
        z = cho_solve(R_factorization, rhs_z)

        # u update
        u = u + (x - z)

        # Compute residuals
        r = x - z
        d = rho * (z - z_temp)

        # Compute residual norms and real error
        primal_resid = np.linalg.norm(r, 2)
        dual_resid = np.linalg.norm(d, 2)
        solution_error = np.linalg.norm(z - y_star, 2)

        # Record histories
        primal_resids.append(primal_resid)
        dual_resids.append(dual_resid)
        solution_errors.append(solution_error)

        # Stop only when both residuals are below the tolerance
        if primal_resid < tol and dual_resid < tol:
            break

    return (
        x, 
        z, 
        u, 
        np.array(primal_resids), 
        np.array(dual_resids), 
        np.array(solution_errors), 
        k + 1
    )