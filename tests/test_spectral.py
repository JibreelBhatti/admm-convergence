import numpy as np

from src.spectral import convergence_factor, rotation_matrix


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