"""
Tests for scaled ADMM updates, convergence, and exact error dynamics.
"""

import numpy as np
import pytest

from src.admm import admm_quadratic
from src.spectral import full_operator

# Setup test values
Q = np.diag([4.0, 9.0])
R = np.diag([100.0, 16.0])

s = np.zeros(2)
t = np.zeros(2)

rho = 20.0

z0 = np.array([1.0, -1.0])
u0 = np.zeros(2)

max_iter = 200
tol = 1e-20


def test_admm_2d_correctness():
    """
    Verify the correctness of a single scaled ADMM iteration
    on a two-dimensional diagonal quadratic consensus problem.

    Compare the computed primal variables x and z and the
    scaled multiplier u against their analytically derived
    values after the first iteration.
    """
    x, z, u, primal_resids, dual_resids, solution_errors, n_iter \
        = admm_quadratic(Q, R, s, t, rho, z0, u0, 1, tol)

    assert np.allclose(x, np.array([5.0/6.0, -20.0/29.0])), \
        "X does not match expected value"

    assert np.allclose(z, np.array([5.0/36.0, -100.0/261.0])), \
        "Z does not match expected value"

    assert np.allclose(u, np.array([25.0/36.0, -80.0/261.0])), \
        "U does not match expected value"


def test_admm_theoretical_convergence():
    """
    Verify that scaled ADMM exhibits the theoretically
    predicted asymptotic linear convergence rate for a
    diagonal quadratic consensus problem.

    Compute the theoretical convergence factor from the
    eigenvalues of the ADMM iteration matrix and compare
    it against the empirical ratio of successive solution
    errors after the initial transient phase.
    """
    x, z, u, primal_resids, dual_resids, solution_errors, n_iter \
        = admm_quadratic(
            Q, R, s, t, rho, z0, u0, max_iter, tol
        )

    # Compute theoretical convergence factors
    q = np.diag(Q)
    r = np.diag(R)

    tau = (rho**2 + q * r) / ((rho + q) * (rho + r))

    theoretical_rate = np.max(tau)

    # Verify convergence to the exact optimizer
    y_star = np.linalg.solve(Q + R, Q @ s + R @ t)

    assert np.allclose(x, y_star, atol=1e-10), \
        "X did not converge to the exact optimizer"

    assert np.allclose(z, y_star, atol=1e-10), \
        "Z did not converge to the exact optimizer"

    # Compute empirical convergence factors
    window = np.asarray(solution_errors)[19:30]

    # Use iterations 20 through 30 to avoid the initial
    # transient and extremely small numerical errors
    assert window.size == 11
    assert np.all(window[:-1] > 0)
    asymptotic_ratios = window[1:] / window[:-1]

    assert len(asymptotic_ratios) == 10, \
        "Insufficient iterations to estimate convergence rate"

    empirical_rate = np.mean(asymptotic_ratios)

    # Compare empirical and theoretical convergence rates
    assert np.isclose(
        empirical_rate,
        theoretical_rate,
        rtol=1e-6,
        atol=1e-10
    ), (
        f"Empirical convergence rate {empirical_rate} "
        f"does not match theoretical rate {theoretical_rate}"
    )

    # Analytically derived first z iterate
    z1 = np.array([5.0/36.0, -100.0/261.0])

    # Predict the entire solution-error history
    iterations = np.arange(n_iter)

    theoretical_errors = np.linalg.norm(
        (z1 - y_star) * tau**iterations[:, None],
        axis=1
    )

    # Compare the full empirical and theoretical trajectories
    np.testing.assert_allclose(
        solution_errors,
        theoretical_errors,
        rtol=1e-8,
        atol=1e-14,
        err_msg="Solution-error trajectory differs from theory"
    )

def test_admm_nonzero_targets_correctness():
    """
    Verify the correctness of a single scaled ADMM iteration
    for a diagonal quadratic consensus problem with nonzero
    target vectors.

    Compare the computed primal variables and scaled multiplier
    against analytically derived first-iteration values.
    """
    s_test = np.array([1.0, 2.0])
    t_test = np.array([3.0, -1.0])

    x, z, u, primal_resids, dual_resids, solution_errors, n_iter \
        = admm_quadratic(
            Q, R, s_test, t_test, rho, z0, u0, 1, tol
        )

    expected_x = np.array([1.0, -2.0/29.0])
    expected_z = np.array([8.0/3.0, -14.0/29.0])
    expected_u = np.array([-5.0/3.0, 12.0/29.0])

    np.testing.assert_allclose(x, expected_x, atol=1e-12)
    np.testing.assert_allclose(z, expected_z, atol=1e-12)
    np.testing.assert_allclose(u, expected_u, atol=1e-12)

    assert n_iter == 1

def test_admm_nonzero_targets_convergence():
    """
    Verify that scaled ADMM converges to the exact optimizer
    of a quadratic consensus problem with nonzero targets.

    Check convergence of both primal variables, the scaled
    multiplier, the primal and dual residuals, and the true
    solution error.
    """
    s_test = np.array([1.0, 2.0])
    t_test = np.array([3.0, -1.0])

    test_tol = 1e-12

    x, z, u, primal_resids, dual_resids, solution_errors, n_iter \
        = admm_quadratic(
            Q, R, s_test, t_test, rho, z0, u0,
            max_iter, test_tol
        )

    # Analytical optimal solution
    y_star = np.array([38.0/13.0, 2.0/25.0])
    u_star = R @ (y_star - t_test) / rho

    # Verify primal and dual solutions
    np.testing.assert_allclose(x, y_star, atol=1e-10, rtol=0)
    np.testing.assert_allclose(z, y_star, atol=1e-10, rtol=0)
    np.testing.assert_allclose(u, u_star, atol=1e-10, rtol=0)

    # Verify convergence metrics
    assert primal_resids[-1] <= test_tol, \
        "Primal residual did not converge"

    assert dual_resids[-1] <= test_tol, \
        "Dual residual did not converge"

    assert solution_errors[-1] <= 1e-10, \
        "Solution error did not converge"

    assert n_iter < max_iter, \
        "ADMM did not terminate before the iteration limit"

def test_admm_noncommuting_hessians_convergence():
    """
    Verify that scaled ADMM converges to the exact optimizer
    for symmetric positive definite, noncommuting Hessians.

    Check that the test Hessians are positive definite and
    do not commute. Verify convergence of the primal variables,
    scaled multiplier, residuals, and true solution error
    without imposing a theoretical convergence rate.
    """
    Q_test = np.diag([4.0, 9.0])

    R_test = np.array([
        [58.0, 42.0],
        [42.0, 58.0]
    ])

    s_test = np.array([1.0, 2.0])
    t_test = np.array([3.0, -1.0])

    test_tol = 1e-12

    # Verify that both Hessians are symmetric positive definite
    assert np.allclose(Q_test, Q_test.T)
    assert np.allclose(R_test, R_test.T)

    assert np.all(np.linalg.eigvalsh(Q_test) > 0)
    assert np.all(np.linalg.eigvalsh(R_test) > 0)

    # Verify that the Hessians do not commute
    assert not np.allclose(
        Q_test @ R_test,
        R_test @ Q_test
    ), "Test Hessians must not commute"

    # Compute exact primal and dual solutions independently
    y_star = np.linalg.solve(
        Q_test + R_test,
        Q_test @ s_test + R_test @ t_test
    )

    u_star = R_test @ (y_star - t_test) / rho

    # Run ADMM
    x, z, u, primal_resids, dual_resids, solution_errors, n_iter \
        = admm_quadratic(
            Q_test, R_test, s_test, t_test,
            rho, z0, u0, max_iter, test_tol
        )

    # Verify primal and dual solutions
    np.testing.assert_allclose(x, y_star, atol=1e-10, rtol=0)
    np.testing.assert_allclose(z, y_star, atol=1e-10, rtol=0)
    np.testing.assert_allclose(u, u_star, atol=1e-10, rtol=0)

    # Verify convergence metrics
    assert primal_resids[-1] <= test_tol, \
        "Primal residual did not converge"

    assert dual_resids[-1] <= test_tol, \
        "Dual residual did not converge"

    assert solution_errors[-1] <= 1e-10, \
        "Solution error did not converge"

    assert n_iter < max_iter, \
        "ADMM did not terminate before the iteration limit"


# Tolerances for comparisons with independently computed error dynamics.
ATOL = 1e-12
RTOL = 1e-10


def _check_error_recurrence(Q_test, R_test, s_test, t_test,
                            rho_test, z_init, u_init, steps):
    """Compare final ADMM errors and all recorded z errors with theory.

    The state is ordered as [z - y_star, u - u_star]. Use the actual
    completed iteration count when evaluating the matrix power.
    """
    n = len(z_init)
    # Compute the fixed point independently of the ADMM solver.
    y_star = np.linalg.solve(Q_test + R_test,
                             Q_test @ s_test + R_test @ t_test)
    u_star = R_test @ (y_star - t_test) / rho_test
    w0 = np.concatenate((z_init - y_star, u_init - u_star))
    M = full_operator(Q_test, R_test, rho_test)

    # Run the iterative solver independently of the matrix recurrence.
    x, z, u, primal, dual, errors, n_iter = admm_quadratic(
        Q_test, R_test, s_test, t_test, rho_test,
        z_init.copy(), u_init.copy(), max_iter=steps, tol=1e-20
    )

    # These short, nonstationary runs should exhaust their budgets.
    assert n_iter == steps
    assert len(primal) == len(dual) == len(errors) == n_iter

    # Verify the complete final primal/dual error state.
    w_actual = np.concatenate((z - y_star, u - u_star))
    w_expected = np.linalg.matrix_power(M, n_iter) @ w0
    np.testing.assert_allclose(w_actual, w_expected, atol=ATOL, rtol=RTOL)

    # Predict the recorded solution errors after each completed iteration.
    w = w0.copy()
    predicted_errors = []
    for _ in range(n_iter):
        w = M @ w
        predicted_errors.append(np.linalg.norm(w[:n]))
    np.testing.assert_allclose(errors, predicted_errors, atol=ATOL, rtol=RTOL)


def test_admm_single_step_recurrence():
    """Verify w^1 = M w^0 with nonzero initial primal and dual errors."""
    # A nonzero multiplier exercises the right-hand blocks of M.
    _check_error_recurrence(Q, R, s, t, rho, z0,
                            np.array([0.3, -0.7]), steps=1)


@pytest.mark.parametrize("steps", [2, 5, 10, 20])
def test_admm_multistep_recurrence(steps):
    """Verify w^k = M^k w^0 for several iteration budgets."""
    _check_error_recurrence(Q, R, s, t, rho, z0,
                            np.array([0.3, -0.7]), steps=steps)


@pytest.mark.parametrize("steps", [1, 5, 10])
def test_admm_nonzero_target_recurrence(steps):
    """Verify the shifted error recurrence for a nonzero fixed point."""
    s_test = np.array([1.0, 2.0])
    t_test = np.array([3.0, -1.0])
    _check_error_recurrence(Q, R, s_test, t_test, rho, z0,
                            np.array([0.3, -0.7]), steps=steps)


@pytest.mark.parametrize("steps", [1, 5, 10, 20])
def test_admm_noncommuting_recurrence(steps):
    """Verify coupled error dynamics without assuming simultaneous diagonality."""
    Q_test = np.array([[4.0, 1.0], [1.0, 9.0]])
    R_test = np.array([[58.0, 42.0], [42.0, 58.0]])
    # Ensure the test really exercises noncommuting SPD Hessians.
    assert np.all(np.linalg.eigvalsh(Q_test) > 0)
    assert np.all(np.linalg.eigvalsh(R_test) > 0)
    assert not np.allclose(Q_test @ R_test, R_test @ Q_test)
    _check_error_recurrence(Q_test, R_test, np.array([1.0, 2.0]),
                            np.array([3.0, -1.0]), rho, z0,
                            np.array([0.3, -0.7]), steps=steps)


def test_admm_error_history_recurrence():
    """Verify every recorded solution error for a three-dimensional SPD pair."""
    # Use dense Hessians and nonzero targets and initial multipliers.
    Q_test = np.array([[4., 1., 0.], [1., 5., 1.], [0., 1., 3.]])
    R_test = np.array([[8., 0., 2.], [0., 2., 0.], [2., 0., 6.]])
    _check_error_recurrence(Q_test, R_test, np.array([1., -2., 3.]),
                            np.array([-1., 0.5, 2.]), 3.0,
                            np.array([2., 1., -1.]),
                            np.array([0.2, -0.4, 0.6]), steps=25)