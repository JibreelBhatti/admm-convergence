from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

def admm_quadratic(Q, R, s, t, rho, z0, u0,
                   max_iter=1000, tol=1e-8,
                   return_iterates=False):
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
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be a finite positive number")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tol must be a finite nonnegative number")

    # Standardize and define the initial inputs
    Q = np.asarray(Q, dtype=float)
    R = np.asarray(R, dtype=float)
    s = np.asarray(s, dtype=float).reshape(-1)
    t = np.asarray(t, dtype=float).reshape(-1)
    z = np.asarray(z0, dtype=float, copy=True).reshape(-1)
    u = np.asarray(u0, dtype=float, copy=True).reshape(-1)

    # Validate Hessian and vector dimensions
    n = len(s)
    if Q.shape != (n, n) or R.shape != (n, n):
        raise ValueError("Hessian dimensions must match problem dimension")
    if t.shape != (n,) or z.shape != (n,) or u.shape != (n,):
        raise ValueError("All vectors must have the same dimension")
    
    ident = np.eye(n)

    # Precompute the relevant products and factorizations
    Qs = Q @ s
    Rt = R @ t

    Q_factorization = cho_factor(Q + rho * ident)
    R_factorization = cho_factor(R + rho * ident)

    # Compute exact optimizer as a reference point
    y_star = np.linalg.solve(Q + R, Qs + Rt)

    # Initialize lists to store residual histories and iterate histories
    primal_resids = []
    dual_resids = []
    solution_errors = []
    if return_iterates:
        z_history = []
        u_history = []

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

        # Compute primal residual
        r = x - z

        # u update
        u = u + (x - z)

        # Compute dual residual
        d = rho * (z - z_temp)

        # Compute residual norms and real error
        primal_resid = np.linalg.norm(r, 2)
        dual_resid = np.linalg.norm(d, 2)
        solution_error = np.linalg.norm(z - y_star, 2)

        # Record histories
        primal_resids.append(primal_resid)
        dual_resids.append(dual_resid)
        solution_errors.append(solution_error)

        # Optionally record complete vector iterates
        if return_iterates:
            z_history.append(z.copy())
            u_history.append(u.copy())

        # Stop only when both residuals are below the tolerance
        if primal_resid < tol and dual_resid < tol:
            break

    results = (
        x,
        z,
        u,
        np.asarray(primal_resids),
        np.asarray(dual_resids),
        np.asarray(solution_errors),
        k + 1
    )

    # Append vector histories only when explicitly requested
    if return_iterates:
        return results + (
            np.asarray(z_history),
            np.asarray(u_history)
        )

    return results