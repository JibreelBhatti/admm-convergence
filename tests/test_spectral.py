"""
Tests for spectral analysis of quadratic consensus ADMM.
"""

import numpy as np
import pytest

from src.spectral import (
    reduced_operator,
    full_operator,
    convergence_factor,
    commuting_convergence_factor,
    optimal_penalty_commuting,
    rotation_matrix,
)


ATOL = 1e-12
RTOL = 1e-10


def test_convergence_factor_diagonal():
    """
    Verify that the spectral radius of the reduced ADMM
    error iteration operator matches the analytically
    derived convergence factor for diagonal Hessians.
    """
    Q = np.diag([4.0, 9.0])
    R = np.diag([100.0, 16.0])
    rho = 20.0

    # Analytically derived convergence factor
    expected_factor = 136.0 / 261.0

    # Compute spectral convergence factor
    actual_factor = convergence_factor(Q, R, rho)

    assert np.isclose(
        actual_factor, expected_factor, rtol=0, atol=1e-12
    ), (
        f"Expected convergence factor {expected_factor}, "
        f"but got {actual_factor}"
    )


def test_rotation_matrix():
    """
    Verify that rotation_matrix returns the correct 2D
    counterclockwise rotation matrix for known angles.

    Check that the resulting matrices are orthogonal
    and have determinant one.
    """
    test_cases = [
        (0.0, np.eye(2)),
        (np.pi / 2, np.array([[0.0, -1.0],
                              [1.0,  0.0]])),
        (np.pi / 4, np.sqrt(2) / 2 * np.array([[1.0, -1.0],
                                               [1.0,  1.0]])),
        (np.pi, -np.eye(2))
    ]

    for theta, expected in test_cases:
        U = rotation_matrix(theta)

        # Verify matrix dimensions
        assert U.shape == (2, 2)

        # Verify analytically known rotation matrix
        np.testing.assert_allclose(
            U, expected, atol=1e-12, rtol=0
        )

        # Verify orthogonality
        np.testing.assert_allclose(
            U.T @ U, np.eye(2), atol=1e-12, rtol=0
        )

        # Verify determinant is one
        assert np.isclose(
            np.linalg.det(U), 1.0, atol=1e-12, rtol=0
        )


def test_rotated_hessian():
    """
    Verify that orthogonal rotation preserves the eigenvalues,
    symmetry, and positive definiteness of a Hessian while
    producing a matrix that does not commute with Q.
    """
    Q = np.diag([4.0, 9.0])
    R_diag = np.diag([100.0, 16.0])

    U = rotation_matrix(np.pi / 4)
    R = U @ R_diag @ U.T

    expected_R = np.array([
        [58.0, 42.0],
        [42.0, 58.0]
    ])

    # Verify analytically known rotated Hessian
    np.testing.assert_allclose(
        R, expected_R, atol=1e-12, rtol=0
    )

    # Verify symmetry
    np.testing.assert_allclose(
        R, R.T, atol=1e-12, rtol=0
    )

    # Verify eigenvalue preservation
    np.testing.assert_allclose(
        np.linalg.eigvalsh(R),
        np.linalg.eigvalsh(R_diag),
        atol=1e-12,
        rtol=0
    )

    # Verify positive definiteness
    assert np.all(np.linalg.eigvalsh(R) > 0)

    # Verify noncommutativity
    assert not np.allclose(Q @ R, R @ Q)


def test_reduced_operator_diagonal():
    """Check every entry of the reduced operator against exact fractions."""
    Q = np.diag([4.0, 9.0])
    R = np.diag([100.0, 16.0])
    T = reduced_operator(Q, R, 20.0)

    # Each common eigendirection evolves independently.
    expected = np.diag([5.0 / 18.0, 136.0 / 261.0])
    assert T.shape == (2, 2)
    np.testing.assert_allclose(T, expected, atol=ATOL, rtol=0)


def test_full_operator_diagonal():
    """Check all four blocks of the full error operator analytically."""
    Q = np.diag([4.0, 9.0])
    R = np.diag([100.0, 16.0])
    M = full_operator(Q, R, 20.0)

    # State ordering is [z_error_1, z_error_2, u_error_1, u_error_2].
    expected = np.array([
        [5.0 / 36, 0.0, 1.0 / 36, 0.0],
        [0.0, 100.0 / 261, 0.0, 45.0 / 261],
        [25.0 / 36, 0.0, 5.0 / 36, 0.0],
        [0.0, 80.0 / 261, 0.0, 36.0 / 261],
    ])
    assert M.shape == (4, 4)
    np.testing.assert_allclose(M, expected, atol=ATOL, rtol=0)


def test_noncommuting_reduced_operator_complex_eigenvalues():
    """Check multiplication order and the modulus of complex eigenvalues."""
    Q = np.diag([1.0, 9.0])
    R = np.array([[5.0, -4.0], [-4.0, 5.0]])
    rho = 3.0
    assert not np.allclose(Q @ R, R @ Q)

    # A = diag(3/4, 1/4), B = [[1/2, 1/4], [1/4, 1/2]].
    # T has eigenvalues 1/2 +/- i/8, not real eigenvalues.
    expected_T = np.array([[0.5, 0.125], [-0.125, 0.5]])
    T = reduced_operator(Q, R, rho)
    np.testing.assert_allclose(T, expected_T, atol=ATOL, rtol=0)
    assert not np.allclose(T, T.T)

    expected_factor = np.sqrt(17.0) / 8.0
    np.testing.assert_allclose(
        convergence_factor(Q, R, rho), expected_factor, atol=ATOL, rtol=0
    )


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("rho", [0.1, 1.0, 20.0, 100.0])
def test_operator_spectral_equivalence(n, rho):
    """Verify equality of full and reduced spectral radii for seeded SPD pairs."""
    rng = np.random.default_rng(42 + n)

    # Construct SPD Hessians independently of the sampling module.
    X = rng.standard_normal((n, n))
    Y = rng.standard_normal((n, n))
    Q = X.T @ X + 0.1 * np.eye(n)
    R = Y.T @ Y + 0.1 * np.eye(n)

    M = full_operator(Q, R, rho)
    T = reduced_operator(Q, R, rho)
    assert M.shape == (2 * n, 2 * n)
    assert T.shape == (n, n)

    # The reduced spectrum is the full spectrum with n extra zeros removed.
    radius_M = np.max(np.abs(np.linalg.eigvals(M)))
    radius_T = np.max(np.abs(np.linalg.eigvals(T)))
    np.testing.assert_allclose(radius_M, radius_T, atol=ATOL, rtol=RTOL)
    assert 0.0 < radius_T < 1.0


@pytest.mark.parametrize("rho", [0.01, 1.0, 12.0, 20.0, 1000.0])
@pytest.mark.parametrize("b", [[100.0, 16.0], [16.0, 100.0]])
def test_commuting_convergence_factor(b, rho):
    """Compare the scalar formula with the general solver for both pairings."""
    a = np.array([4.0, 9.0])
    b = np.asarray(b)

    # A common non-axis-aligned eigenbasis still gives commuting Hessians.
    U = rotation_matrix(0.37)
    Q = U @ np.diag(a) @ U.T
    R = U @ np.diag(b) @ U.T
    np.testing.assert_allclose(Q @ R, R @ Q, atol=ATOL, rtol=RTOL)

    expected = convergence_factor(Q, R, rho)
    actual = commuting_convergence_factor(a, b, rho)
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("a,b", [(4.0, 100.0), (1.0, 1.0), (0.01, 10.0)])
def test_optimal_penalty_scalar(a, b):
    """Verify the exact scalar optimum rho = sqrt(a*b)."""
    rho_opt, factor_opt = optimal_penalty_commuting([a], [b])
    expected_rho = np.sqrt(a * b)
    expected_factor = 2 * expected_rho / (a + b + 2 * expected_rho)
    np.testing.assert_allclose(rho_opt, expected_rho, atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(factor_opt, expected_factor, atol=ATOL, rtol=RTOL)


def test_optimal_penalty_stationary_point():
    """Verify the optimum of the original diagonal example."""
    a = np.array([4.0, 9.0])
    b = np.array([100.0, 16.0])
    rho_opt, factor_opt = optimal_penalty_commuting(a, b)

    # The second coordinate reaches its minimum and dominates the first.
    np.testing.assert_allclose(rho_opt, 12.0, atol=ATOL, rtol=0)
    np.testing.assert_allclose(factor_opt, 24.0 / 49.0, atol=ATOL, rtol=0)


def test_optimal_penalty_intersection():
    """Verify a minimax optimum at an intersection, not a stationary point."""
    a = np.array([1.0, 20.0])
    b = a.copy()
    rho_opt, factor_opt = optimal_penalty_commuting(a, b)

    expected_rho = np.sqrt(20.0)
    expected_factor = 21.0 / (21.0 + 2.0 * expected_rho)
    np.testing.assert_allclose(rho_opt, expected_rho, atol=ATOL, rtol=0)
    np.testing.assert_allclose(factor_opt, expected_factor, atol=ATOL, rtol=0)

    # Neither individual stationary point achieves the minimax optimum.
    assert factor_opt < commuting_convergence_factor(a, b, 1.0)
    assert factor_opt < commuting_convergence_factor(a, b, 20.0)


@pytest.mark.parametrize("a,b,expected_rho,expected_factor", [
    ([2.0, 2.0], [8.0, 8.0], 4.0, 4.0 / 9.0),
    ([1.0, 2.0], [3.0, 2.0], 2.0, 0.5),
])
def test_optimal_penalty_equal_sums(a, b, expected_rho, expected_factor):
    """Handle equal-sum curves, including identical curves, without division by zero."""
    rho_opt, factor_opt = optimal_penalty_commuting(a, b)
    np.testing.assert_allclose(rho_opt, expected_rho, atol=ATOL, rtol=0)
    np.testing.assert_allclose(factor_opt, expected_factor, atol=ATOL, rtol=0)


@pytest.mark.parametrize("theta,reverse", [(0.0, False), (np.pi / 2, True)])
@pytest.mark.parametrize("rho", [0.1, 12.0, 100.0])
def test_rotation_endpoint_equivalence(theta, reverse, rho):
    """Verify that rotation endpoints reproduce the two commuting pairings."""
    a = np.array([4.0, 9.0])
    b = np.array([16.0, 100.0])
    U = rotation_matrix(theta)
    Q = np.diag(a)
    R = U @ np.diag(b) @ U.T

    paired_b = b[::-1] if reverse else b
    np.testing.assert_allclose(R, np.diag(paired_b), atol=ATOL, rtol=0)
    np.testing.assert_allclose(
        convergence_factor(Q, R, rho),
        commuting_convergence_factor(a, paired_b, rho),
        atol=ATOL, rtol=RTOL,
    )


@pytest.mark.parametrize("scale", [0.01, 10.0, 100.0])
def test_spectral_scale_invariance(scale):
    """Verify invariance under common positive scaling of Hessians and penalty."""
    Q = np.diag([4.0, 9.0])
    R = np.array([[58.0, 42.0], [42.0, 58.0]])
    rho = 20.0

    np.testing.assert_allclose(
        reduced_operator(scale * Q, scale * R, scale * rho),
        reduced_operator(Q, R, rho), atol=ATOL, rtol=RTOL,
    )
    np.testing.assert_allclose(
        convergence_factor(scale * Q, scale * R, scale * rho),
        convergence_factor(Q, R, rho), atol=ATOL, rtol=RTOL,
    )


@pytest.mark.parametrize("rho", [0.0, -1.0, -20.0, np.nan, np.inf])
def test_convergence_factor_invalid_rho(rho):
    """Reject nonpositive or nonfinite penalty parameters."""
    Q = np.diag([4.0, 9.0])
    R = np.diag([100.0, 16.0])
    with pytest.raises(ValueError):
        convergence_factor(Q, R, rho)
    with pytest.raises(ValueError):
        commuting_convergence_factor([4.0, 9.0], [100.0, 16.0], rho)


@pytest.mark.parametrize("a,b", [
    ([], []),
    ([1.0], [1.0, 2.0]),
    ([[1.0, 2.0]], [[1.0, 2.0]]),
    ([0.0, 1.0], [1.0, 2.0]),
    ([1.0, 2.0], [-1.0, 2.0]),
    ([np.nan, 1.0], [1.0, 2.0]),
    ([1.0, 2.0], [np.inf, 1.0]),
])
def test_commuting_invalid_inputs(a, b):
    """Reject empty, mismatched, non-vector, or invalid paired spectra."""
    with pytest.raises(ValueError):
        commuting_convergence_factor(a, b, 1.0)
    with pytest.raises(ValueError):
        optimal_penalty_commuting(a, b)