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
    rotation_invariants,
    rotation_convergence_factor,
    classify_rotation_regime,
    rotation_critical_angles,
    optimal_orientation_2d,
)

from src.sampling import make_spd

# ============================================================
# GENERAL SPECTRAL TEST CONFIGURATION
# ============================================================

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


# ============================================================
# TWO-DIMENSIONAL ROTATION TEST CONFIGURATION
# ============================================================
ROTATION_ATOL = 1e-12  # Ordinary analytical identities
ROTATION_RTOL = 1e-10  # Ordinary spectral comparisons
ROTATION_DEGENERATE_ATOL = 1e-7  # Near repeated eigenvalues only
ROTATION_TEST_SEED = 20520  # Independent of Experiment 2A seed
ROTATION_TEST_N_INSTANCES = 50
ROTATION_TEST_N_ANGLES = 31


@pytest.fixture
def rotation_cases():
    """Deterministic analytical controls, not experimental observations."""
    raw = {
        "both_indefinite": ([1, 16], [.25, 4], 2),
        "one_indefinite": ([1, 4], [3, 8], 2),
        "both_positive_definite": ([2, 8], [3, 12], 1),
        "both_negative_definite": ([1, 4], [2, 6], 10),
        "opposite_definiteness": ([1, 4], [8, 16], 6),
        "isotropic": ([3, 3], [1, 9], 2),
        "singular": ([1, 4], [2, 8], 1),  # Both beta values positive: no plateau.
        "equal_scales": ([.25, 4], [.5, 2], 1),
        "singular_plateau": ([1, 4], [.5, 8], 4),
        "singular_constant": ([1, 4], [5, 8], 4),
        # Additional control with both critical angles strictly interior.
        "two_interior_boundaries": ([.2, 4], [.4, 8], 1),
        "isotropic_fast": ([1, 1], [4, 8], 2),
    }
    return {k: dict(a=np.array(a, dtype=float), b=np.array(b, dtype=float),
                    rho=float(rho)) for k, (a, b, rho) in raw.items()}


# Shared test helpers: keep the matrix reference independent of scalar formulas.
def _rotation_inputs(cases, name):
    c = cases[name]
    return c['a'], c['b'], c['rho']


def _rotation_grid(n=ROTATION_TEST_N_ANGLES):
    return np.linspace(0, np.pi / 2, n)


def _rotation_close(actual, expected, *, degenerate=False, message=''):
    np.testing.assert_allclose(actual, expected,
        atol=ROTATION_DEGENERATE_ATOL if degenerate else ROTATION_ATOL,
        rtol=0 if degenerate else ROTATION_RTOL, err_msg=message)


def _rotation_matrices(a, b, theta):
    return np.diag(a), make_spd(b, rotation_matrix(theta))


def _rotation_product(a, b, rho, theta):
    # Independently form H_Q and H_R by solving linear systems.
    Q, R = _rotation_matrices(a, b, theta)
    ident = np.eye(2)
    return (ident - 2*rho*np.linalg.solve(Q + rho*ident, ident)) @ (
        ident - 2*rho*np.linalg.solve(R + rho*ident, ident))


def _rotation_trace(inv, theta):
    return inv['xi_0'] - inv['Gamma'] * np.sin(theta)**2


def _rotation_near_coalescence(inv, theta):
    xi = _rotation_trace(inv, theta)
    return abs(xi*xi - 4*inv['d']) <= 1e-10


def _rotation_matrix_factor(a, b, rho, theta):
    Q, R = _rotation_matrices(a, b, theta)
    return convergence_factor(Q, R, rho)


def _rotation_factors(a, b, rho, n=ROTATION_TEST_N_ANGLES):
    return np.array([rotation_convergence_factor(a,b,rho,t) for t in _rotation_grid(n)])


def _rotation_random_cases(seed):
    rng = np.random.default_rng(seed)
    for _ in range(ROTATION_TEST_N_INSTANCES):
        # Independent log-uniform spectra and penalty, not Strategy B.
        yield (np.sort(10**rng.uniform(-2,2,2)),
               np.sort(10**rng.uniform(-2,2,2)), float(10**rng.uniform(-2,2)))


# ============================================================
# TESTS FOR rotation_invariants()
# ============================================================
def test_rotation_invariants_known_example(rotation_cases):
    """Check transformed spectra and all four exact scalar invariants."""
    # 1. Extract the worked example from the research notes.
    a,b,rho = _rotation_inputs(rotation_cases, 'both_indefinite')
    # 2. Compute the analytical invariants.
    inv = rotation_invariants(a,b,rho)
    # 3. Define independently derived exact rational values.
    expected = dict(alpha=[-1/3,7/9], beta=[-7/9,1/3], xi_0=14/27,
                    xi_90=-58/81, Gamma=100/81, d=49/729)
    # 4. Validate the dictionary and all returned quantities.
    assert expected.keys() <= inv.keys()
    for key,value in expected.items():
        _rotation_close(inv[key],value,message=key)


def test_rotation_invariants_trace_identity(rotation_cases):
    """Verify xi(theta) = xi_0 - Gamma*sin(theta)**2 against matrix traces."""
    # 1. Define the rotation grid.
    angles = _rotation_grid()
    # 2. Loop over deterministic configurations and validate trace spread.
    for a,b,rho in ( _rotation_inputs(rotation_cases,k) for k in rotation_cases):
        inv = rotation_invariants(a,b,rho)
        assert inv['Gamma'] >= 0
        _rotation_close(inv['Gamma'],inv['xi_0']-inv['xi_90'])
        # 3. Independently construct transformed matrices at every orientation.
        for theta in angles:
            xi_matrix = np.trace(_rotation_product(a,b,rho,theta))
            xi_analytical = _rotation_trace(inv,theta)
            xi_interpolated = inv['xi_0']*np.cos(theta)**2 + inv['xi_90']*np.sin(theta)**2
            _rotation_close(xi_analytical,xi_matrix)
            _rotation_close(xi_interpolated,xi_analytical)


def test_rotation_invariants_determinant(rotation_cases):
    """Verify det(H_Q H_R) is constant across relative orientations."""
    # 1. Define the angular grid.
    angles = _rotation_grid()
    # 2. Loop over deterministic configurations.
    for k in rotation_cases:
        a,b,rho = _rotation_inputs(rotation_cases,k)
        d = rotation_invariants(a,b,rho)['d']
        # 3. Independently compute the matrix determinants and their spread.
        determinants = [np.linalg.det(_rotation_product(a,b,rho,t)) for t in angles]
        _rotation_close(determinants,d)
        assert np.ptp(determinants) <= ROTATION_ATOL


def test_rotation_invariants_scaling_invariance(rotation_cases):
    """Common positive scaling of a, b and rho preserves all invariants."""
    # 1. Define positive common scaling factors.
    scales = [1e-6,1e-3,.1,1.,10.,1e3,1e6]
    # 2. Compute the reference invariants for each control.
    for k in rotation_cases:
        a,b,rho = _rotation_inputs(rotation_cases,k)
        original = rotation_invariants(a,b,rho)
        # 3. Apply common scaling and compare every returned invariant.
        for c in scales:
            scaled = rotation_invariants(c*a,c*b,c*rho)
            for key in ('alpha','beta','xi_0','xi_90','Gamma','d'):
                _rotation_close(scaled[key],original[key],message=f'{k}, {c}, {key}')


@pytest.mark.parametrize('a,b,rho', [
    ([1],[1,2],1), ([1,2],[1,2,3],1), ([[1,2]],[1,2],1),
    ([0,2],[1,2],1), ([-1,2],[1,2],1), ([1,2],[0,2],1),
    ([1,np.inf],[1,2],1), ([1,2],[1,np.nan],1),
    ([2,1],[1,2],1), ([1,2],[2,1],1),
    ([1,2],[1,2],0), ([1,2],[1,2],-1), ([1,2],[1,2],np.inf),
    ([1,2],[1,2],np.nan), ([1,2],[1,2],[1,2]),
])
def test_rotation_invariants_invalid_inputs(a,b,rho):
    """Reject malformed, unsorted, nonpositive or nonfinite inputs."""
    # Repeated eigenvalues and eigenvalues equal to rho remain valid.
    with pytest.raises(ValueError):
        rotation_invariants(a,b,rho)


# ============================================================
# TESTS FOR rotation_convergence_factor()
# ============================================================
def test_rotation_factor_commuting_endpoints(rotation_cases):
    """Recover the aligned and reversed commuting formulas at the endpoints."""
    # 1. Loop over deterministic configurations.
    for k in rotation_cases:
        a,b,rho = _rotation_inputs(rotation_cases,k)
        inv = rotation_invariants(a,b,rho)
        # 2. Validate aligned endpoint; 3. validate reversed endpoint.
        for theta, paired_b in [(0.,b),(np.pi/2,b[::-1])]:
            actual = rotation_convergence_factor(a,b,rho,theta)
            expected = commuting_convergence_factor(a,paired_b,rho)
            _rotation_close(actual,expected,degenerate=_rotation_near_coalescence(inv,theta))


def test_rotation_factor_against_general_operator():
    """Compare the scalar formula to independent matrix eigendecompositions."""
    # 1. Initialize reproducible angular sweep.
    angles = _rotation_grid()
    # 2. Generate independent sorted log-uniform spectra and penalties.
    for a,b,rho in _rotation_random_cases(ROTATION_TEST_SEED):
        inv = rotation_invariants(a,b,rho)
        # 3. Compare both methods, relaxing tolerance only near coalescence.
        for theta in angles:
            actual = rotation_convergence_factor(a,b,rho,theta)
            expected = _rotation_matrix_factor(a,b,rho,theta)
            D = _rotation_trace(inv,theta)**2 - 4*inv['d']
            msg = f'a={a}, b={b}, rho={rho}, theta={theta}, D={D}'
            _rotation_close(actual,expected,degenerate=_rotation_near_coalescence(inv,theta),message=msg)
            assert np.isfinite(actual) and 0 < actual < 1, msg
            assert np.isfinite(expected) and 0 < expected < 1, msg


def test_rotation_factor_isotropic(rotation_cases):
    """Either isotropic Hessian makes the spectral factor independent of angle."""
    # 1. Extract the isotropic control.
    a,b,rho = _rotation_inputs(rotation_cases,'isotropic')
    # 2. Isotropic Q; 3. isotropic R; 4. both isotropic.
    for x,y in [(a,b),(b,a),(np.array([3.,3.]),np.array([5.,5.]))]:
        reference = rotation_convergence_factor(x,y,rho,0.)
        inv = rotation_invariants(x,y,rho)
        for theta in _rotation_grid():
            _rotation_close(rotation_convergence_factor(x,y,rho,theta),reference,
                            degenerate=_rotation_near_coalescence(inv,theta))


def test_rotation_factor_equal_curvature_scales(rotation_cases):
    """Validate q = sqrt(1+2*p*r*cos(2*theta)+p**2*r**2)/2."""
    # 1. Extract equal-scale configuration and condition numbers.
    a,b,rho = _rotation_inputs(rotation_cases,'equal_scales')
    # 2. Independently derive p and r from condition numbers.
    p,r = [(np.sqrt(x[1]/x[0])-1)/(np.sqrt(x[1]/x[0])+1) for x in (a,b)]
    # 3. Compare expressions across the angle grid.
    inv = rotation_invariants(a,b,rho)
    for theta in _rotation_grid():
        expected = .5*np.sqrt(1+2*p*r*np.cos(2*theta)+(p*r)**2)
        _rotation_close(rotation_convergence_factor(a,b,rho,theta),expected,
                        degenerate=_rotation_near_coalescence(inv,theta))
    # 4. Check exact endpoint factors (repeated eigenvalues).
    _rotation_close(rotation_convergence_factor(a,b,rho,0),(1+p*r)/2,degenerate=True)
    _rotation_close(rotation_convergence_factor(a,b,rho,np.pi/2),(1-p*r)/2,degenerate=True)


def test_rotation_factor_singular(rotation_cases):
    """When d=0, q=0.5+0.5*max(xi,0) and the spectrum is real."""
    # 1. Select all singular controls.
    # 2. Confirm their determinant is zero.
    for k in ('singular','singular_plateau','singular_constant'):
        a,b,rho = _rotation_inputs(rotation_cases,k)
        inv = rotation_invariants(a,b,rho)
        assert inv['d'] == 0
        # 3. Validate simplified formula and independent matrix spectrum.
        for theta in _rotation_grid():
            Q,R = _rotation_matrices(a,b,theta)
            q = rotation_convergence_factor(a,b,rho,theta)
            expected = .5+.5*max(_rotation_trace(inv,theta),0.)
            near = _rotation_near_coalescence(inv,theta)
            _rotation_close(q,expected)
            _rotation_close(q,convergence_factor(Q,R,rho),degenerate=near)
            assert q >= .5-ROTATION_ATOL
            _rotation_close(np.linalg.eigvals(reduced_operator(Q,R,rho)).imag,0.,degenerate=near)


@pytest.mark.parametrize('theta',[-.1,-np.pi/2,np.pi/2+.1,np.pi,np.nan,np.inf,-np.inf,[0,np.pi/4]])
def test_rotation_factor_invalid_angle(theta):
    """Reject nonfinite, nonscalar and out-of-range angles."""
    # Define valid spectra and penalty; only the angle is invalid.
    with pytest.raises(ValueError):
        rotation_convergence_factor([1,4],[2,8],2.,theta)


# ============================================================
# TESTS FOR classify_rotation_regime()
# ============================================================
def _rotation_assert_classification(a,b,rho,Q_type,R_type,regime,profile,complex_possible):
    actual = classify_rotation_regime(a,b,rho)
    expected = dict(Q_type=Q_type,R_type=R_type,regime=regime,profile=profile,complex_possible=complex_possible)
    for key,value in expected.items():
        assert actual[key] == value, (key,actual,expected)


def test_rotation_regime_both_indefinite(rotation_cases):
    """Both indefinite transforms admit complex spectra and an interior optimum here."""
    # Extract worked example; validate all labels and endpoint thresholds.
    a,b,rho = _rotation_inputs(rotation_cases,'both_indefinite')
    _rotation_assert_classification(a,b,rho,'indefinite','indefinite','both_indefinite','interior_minimum',True)
    assert rotation_convergence_factor(a,b,rho,0) > .5
    assert rotation_convergence_factor(a,b,rho,np.pi/2) < .5


def test_rotation_regime_one_indefinite(rotation_cases):
    """Exactly one indefinite transform gives decreasing factors above one half."""
    # Classify both orders to verify the individual labels exchange.
    a,b,rho = _rotation_inputs(rotation_cases,'one_indefinite')
    _rotation_assert_classification(a,b,rho,'indefinite','positive_definite','one_indefinite','decreasing',False)
    _rotation_assert_classification(b,a,rho,'positive_definite','indefinite','one_indefinite','decreasing',False)
    # Verify predicted monotonicity and threshold across the grid.
    q = _rotation_factors(a,b,rho)
    assert np.all(np.diff(q)<0) and np.all(q>.5)


def test_rotation_regime_both_positive_definite(rotation_cases):
    """Same positive definiteness implies decreasing factors above one half."""
    a,b,rho = _rotation_inputs(rotation_cases,'both_positive_definite')
    _rotation_assert_classification(a,b,rho,'positive_definite','positive_definite','same_definiteness','decreasing',False)
    # Evaluate the orientation profile independently of the labels.
    q = _rotation_factors(a,b,rho)
    assert np.all(np.diff(q)<0) and np.all(q>.5)


def test_rotation_regime_both_negative_definite(rotation_cases):
    """Same negative definiteness implies decreasing factors above one half."""
    a,b,rho = _rotation_inputs(rotation_cases,'both_negative_definite')
    _rotation_assert_classification(a,b,rho,'negative_definite','negative_definite','same_definiteness','decreasing',False)
    # Evaluate the predicted decreasing profile.
    q = _rotation_factors(a,b,rho)
    assert np.all(np.diff(q)<0) and np.all(q>.5)


def test_rotation_regime_opposite_definiteness(rotation_cases):
    """Opposite definiteness implies increasing factors below one half."""
    a,b,rho = _rotation_inputs(rotation_cases,'opposite_definiteness')
    _rotation_assert_classification(a,b,rho,'negative_definite','positive_definite','opposite_definiteness','increasing',False)
    # Check the increasing profile and threshold.
    q = _rotation_factors(a,b,rho)
    assert np.all(np.diff(q)>0) and np.all(q<.5)
    # Exchange spectra and verify label symmetry.
    _rotation_assert_classification(b,a,rho,'positive_definite','negative_definite','opposite_definiteness','increasing',False)


def test_rotation_regime_isotropic(rotation_cases):
    """Isotropy implies constant orientation profile in both orders."""
    a,b,rho = _rotation_inputs(rotation_cases,'isotropic')
    _rotation_assert_classification(a,b,rho,'positive_definite','indefinite','isotropic','constant',False)
    _rotation_assert_classification(b,a,rho,'indefinite','positive_definite','isotropic','constant',False)


@pytest.mark.parametrize('case_name,expected_profile', [('singular','decreasing'),('singular_plateau','decreasing_then_constant'),('singular_constant','constant')])
def test_rotation_regime_singular(rotation_cases,case_name,expected_profile):
    """Validate all three nonincreasing profiles for d=0."""
    # 1. Extract singular control; 2. check structural classification.
    a,b,rho = _rotation_inputs(rotation_cases,case_name)
    c = classify_rotation_regime(a,b,rho)
    assert 'singular' in (c['Q_type'],c['R_type'])
    assert c['regime']=='singular' and c['profile']==expected_profile
    assert not c['complex_possible']
    # 3. Check monotonicity, and plateau or constant behavior when appropriate.
    q = _rotation_factors(a,b,rho,101)
    assert np.all(np.diff(q)<=ROTATION_ATOL)
    if expected_profile=='decreasing':
        assert np.all(np.diff(q)<0)
    elif expected_profile=='constant':
        _rotation_close(q,q[0])
    else:
        assert np.any(np.diff(q)<-ROTATION_ATOL)
        _rotation_close(q[-3:],.5)


def test_rotation_regime_equal_curvature_scales(rotation_cases):
    """Equal scales: both indefinite, complex interior, reversed optimum."""
    a,b,rho = _rotation_inputs(rotation_cases,'equal_scales')
    _rotation_assert_classification(a,b,rho,'indefinite','indefinite','both_indefinite','decreasing',True)
    # Verify decreasing factors, allowing numerical error at repeated endpoints.
    assert np.all(np.diff(_rotation_factors(a,b,rho))<=ROTATION_DEGENERATE_ATOL)


# ============================================================
# TESTS FOR rotation_critical_angles()
# ============================================================
def test_rotation_critical_angles_known_example(rotation_cases):
    """Check theta_plus=0, theta_half=asin(sqrt(427/900)), theta_minus=acos(2/5)."""
    # 1. Extract worked example; 2. compute critical angles.
    a,b,rho = _rotation_inputs(rotation_cases,'both_indefinite')
    angles = rotation_critical_angles(a,b,rho)
    # 3. Define exact independent values and angular proportions.
    plus,half,minus = 0.,np.arcsin(np.sqrt(427/900)),np.arccos(2/5)
    expected = dict(theta_plus=plus,theta_half=half,theta_minus=minus,
                    complex_width=minus-plus,complex_fraction=(minus-plus)/(np.pi/2),
                    fast_fraction=(np.pi/2-half)/(np.pi/2))
    # 4. Validate every returned quantity.
    assert expected.keys() <= angles.keys()
    for key,value in expected.items():
        _rotation_close(angles[key],value,message=key)


def test_rotation_critical_angles_ordering():
    """Verify 0 <= theta_plus < theta_half < theta_minus <= pi/2."""
    # 1. Initialize independent seeded generator.
    rng = np.random.default_rng(ROTATION_TEST_SEED+1)
    # 2. Sample both spectra with one eigenvalue on either side of rho=1.
    for _ in range(ROTATION_TEST_N_INSTANCES):
        a,b = [10**rng.uniform([-2,1],[-1,2]) for _ in range(2)]
        # 3. Validate ordering, finiteness, widths and fractions.
        c = rotation_critical_angles(a,b,1.)
        plus,half,minus = (c[k] for k in ('theta_plus','theta_half','theta_minus'))
        assert all(t is not None and np.isfinite(t) for t in (plus,half,minus))
        assert 0<=plus<half<minus<=np.pi/2
        assert c['complex_width']>0
        assert 0<=c['complex_fraction']<=1 and 0<=c['fast_fraction']<=1
        _rotation_close(c['complex_width'],minus-plus)
        _rotation_close(c['complex_fraction'],(minus-plus)/(np.pi/2))
        _rotation_close(c['fast_fraction'],1-half/(np.pi/2))


def test_rotation_critical_angles_discriminant(rotation_cases):
    """At entry and exit, D=0 and xi=+/-2*sqrt(d)."""
    # 1. Select both-indefinite controls; 2. compute invariants and angles.
    for k in ('both_indefinite','equal_scales','two_interior_boundaries'):
        a,b,rho = _rotation_inputs(rotation_cases,k)
        inv = rotation_invariants(a,b,rho)
        c = rotation_critical_angles(a,b,rho)
        # 3. Entry boundary; 4. exit boundary. Form P independently.
        for key,sign in [('theta_plus',1),('theta_minus',-1)]:
            P = _rotation_product(a,b,rho,c[key])
            xi,d = np.trace(P),np.linalg.det(P)
            _rotation_close(xi*xi-4*d,0.)
            _rotation_close(xi,sign*2*np.sqrt(inv['d']))


def test_rotation_critical_angles_threshold(rotation_cases):
    """Validate q(theta_half)=0.5 and the inequalities on either side."""
    # 1. Select controls; 2. extract critical angles.
    for k in ('both_indefinite','equal_scales','two_interior_boundaries'):
        a,b,rho = _rotation_inputs(rotation_cases,k)
        c = rotation_critical_angles(a,b,rho)
        plus,half,minus = (c[key] for key in ('theta_plus','theta_half','theta_minus'))
        # 3. Verify the crossing using both analytical and matrix methods.
        _rotation_close(rotation_convergence_factor(a,b,rho,half),.5)
        _rotation_close(_rotation_matrix_factor(a,b,rho,half),.5)
        # 4. Before the threshold; 5. after the threshold.
        assert rotation_convergence_factor(a,b,rho,(plus+half)/2)>.5
        assert rotation_convergence_factor(a,b,rho,(half+minus)/2)<.5


def test_rotation_critical_angles_complex_interval(rotation_cases):
    """Independently verify real, complex and repeated spectral regions."""
    # 1. Include a case with nonempty real regions on both sides.
    for k in ('both_indefinite','equal_scales','two_interior_boundaries'):
        # 2. Compute the analytical interval.
        a,b,rho = _rotation_inputs(rotation_cases,k)
        c = rotation_critical_angles(a,b,rho)
        plus,minus = c['theta_plus'],c['theta_minus']
        if k=='two_interior_boundaries':
            assert 0<plus<minus<np.pi/2
        # 3. Check nonreal conjugate eigenvalues at several interior angles.
        for theta in np.linspace(plus,minus,7)[1:-1]:
            Q,R = _rotation_matrices(a,b,theta)
            eig = np.linalg.eigvals(reduced_operator(Q,R,rho))
            assert np.all(np.abs(eig.imag)>ROTATION_ATOL)
            _rotation_close(eig[0],np.conj(eig[1]))
            _rotation_close(abs(eig[0]),abs(eig[1]))
        # 4. Check real region before entry; 5. after exit, if nonempty.
        for left,right in [(0.,plus),(minus,np.pi/2)]:
            if right-left>ROTATION_ATOL:
                Q,R = _rotation_matrices(a,b,(left+right)/2)
                _rotation_close(np.linalg.eigvals(reduced_operator(Q,R,rho)).imag,0.)
        # 6. Verify repeated eigenvalues at the two boundaries.
        for theta in (plus,minus):
            Q,R = _rotation_matrices(a,b,theta)
            eig = np.linalg.eigvals(reduced_operator(Q,R,rho))
            _rotation_close(eig[0],eig[1],degenerate=True)


@pytest.mark.parametrize('case_name,expected_fast_fraction', [
    ('one_indefinite',0.),('both_positive_definite',0.),('both_negative_definite',0.),
    ('opposite_definiteness',1.),('isotropic',0.),('isotropic_fast',1.),
    ('singular',0.),('singular_plateau',0.),('singular_constant',0.),
])
def test_rotation_critical_angles_no_complex_regime(rotation_cases,case_name,expected_fast_fraction):
    """No complex interval means None transition angles and zero complex width."""
    # Extract case and verify the complete return contract.
    a,b,rho = _rotation_inputs(rotation_cases,case_name)
    c = rotation_critical_angles(a,b,rho)
    assert all(c[key] is None for key in ('theta_plus','theta_half','theta_minus'))
    assert c['complex_width']==c['complex_fraction']==0.
    assert c['fast_fraction']==expected_fast_fraction
    # Independently check the fast fraction using matrix-based factors.
    q = np.array([_rotation_matrix_factor(a,b,rho,t) for t in _rotation_grid()])
    if expected_fast_fraction==1.:
        assert np.all(q<.5)
    else:
        assert np.all(q>=.5-ROTATION_DEGENERATE_ATOL)


def test_rotation_critical_angles_equal_scales(rotation_cases):
    """The entire open interval is complex for nonisotropic equal-scale controls."""
    # 1. Extract case; 2. compute angles.
    a,b,rho = _rotation_inputs(rotation_cases,'equal_scales')
    c = rotation_critical_angles(a,b,rho)
    # 3. Check entry, exit, width and fraction.
    for key,expected in [('theta_plus',0.),('theta_minus',np.pi/2),('complex_width',np.pi/2),('complex_fraction',1.)]:
        _rotation_close(c[key],expected)
    # 4. Validate threshold crossing.
    assert 0<c['theta_half']<np.pi/2
    _rotation_close(rotation_convergence_factor(a,b,rho,c['theta_half']),.5)


# ============================================================
# TESTS FOR optimal_orientation_2d()
# ============================================================
def test_optimal_orientation_known_example(rotation_cases):
    """Exact optimum theta=acos(2/5), q=10/27, strictly better than endpoints."""
    # 1. Extract worked example; 2. compute analytical optimum.
    a,b,rho = _rotation_inputs(rotation_cases,'both_indefinite')
    theta,q = optimal_orientation_2d(a,b,rho)
    # 3. Validate exact solution and interior location.
    _rotation_close(theta,np.arccos(2/5))
    _rotation_close(q,10/27)
    assert 0<theta<np.pi/2
    # 4. Verify attainment with independent matrix and scalar calculations.
    _rotation_close(_rotation_matrix_factor(a,b,rho,theta),10/27,degenerate=True)
    _rotation_close(rotation_convergence_factor(a,b,rho,theta),q,degenerate=True)
    # 5. Verify strict advantage over both exact commuting factors.
    aligned,reversed_q = [rotation_convergence_factor(a,b,rho,t) for t in (0.,np.pi/2)]
    _rotation_close(aligned,17/27,degenerate=True)
    _rotation_close(reversed_q,4/9)
    assert q<min(aligned,reversed_q)


@pytest.mark.parametrize('case_name,expected_theta', [('one_indefinite',np.pi/2),('both_positive_definite',np.pi/2),('both_negative_definite',np.pi/2),('opposite_definiteness',0.)])
def test_optimal_orientation_monotone_regimes(rotation_cases,case_name,expected_theta):
    """Monotonic regimes attain the minimum at the correct commuting endpoint."""
    # 1. Extract control; 2. compute optimum.
    a,b,rho = _rotation_inputs(rotation_cases,case_name)
    theta,q = optimal_orientation_2d(a,b,rho)
    _rotation_close(theta,expected_theta)
    # 3. Validate attainment independently.
    _rotation_close(q,_rotation_matrix_factor(a,b,rho,expected_theta))
    # 4. Check that the smaller endpoint factor was selected.
    _rotation_close(q,min(_rotation_matrix_factor(a,b,rho,t) for t in (0.,np.pi/2)))


def test_optimal_orientation_isotropic(rotation_cases):
    """Constant profiles return zero as deterministic representative minimizer."""
    # 1. Extract isotropic control; repeat with spectra exchanged.
    a,b,rho = _rotation_inputs(rotation_cases,'isotropic')
    for x,y in [(a,b),(b,a)]:
        # 2. Compute optimizer; 3. verify all orientations attain its value.
        theta,q = optimal_orientation_2d(x,y,rho)
        assert theta==0.
        _rotation_close(_rotation_factors(x,y,rho),q)


@pytest.mark.parametrize('case_name',['singular','singular_plateau','singular_constant'])
def test_optimal_orientation_singular(rotation_cases,case_name):
    """Validate attainment without assuming a unique minimizer when d=0."""
    # 1. Extract control; 2. compute optimum and check feasibility.
    a,b,rho = _rotation_inputs(rotation_cases,case_name)
    theta,q = optimal_orientation_2d(a,b,rho)
    assert 0<=theta<=np.pi/2
    # 3. Independently verify endpoint minimum and attainment.
    inv = rotation_invariants(a,b,rho)
    _rotation_close(q,min(rotation_convergence_factor(a,b,rho,t) for t in (0.,np.pi/2)))
    _rotation_close(q,_rotation_matrix_factor(a,b,rho,theta),degenerate=_rotation_near_coalescence(inv,theta))
    # 4. Verify global optimality on the sampled grid.
    assert np.min(_rotation_factors(a,b,rho))>=q-ROTATION_ATOL
    # 5. Validate special nonunique cases.
    if case_name=='singular_constant':
        assert theta==0.
        _rotation_close(q,.5)
    elif case_name=='singular_plateau':
        _rotation_close(q,.5)


def test_optimal_orientation_equal_scales(rotation_cases):
    """Equal-scale control has optimum at reversal despite complex interior."""
    # 1. Extract case; 2. compute analytical optimum.
    a,b,rho = _rotation_inputs(rotation_cases,'equal_scales')
    theta,q = optimal_orientation_2d(a,b,rho)
    _rotation_close(theta,np.pi/2)
    # 3. Independently derive p and r and the exact minimum.
    p,r = [(np.sqrt(x[1]/x[0])-1)/(np.sqrt(x[1]/x[0])+1) for x in (a,b)]
    expected = (1-p*r)/2
    _rotation_close(q,expected)
    # 4. Validate with general matrix method at repeated eigenvalue.
    _rotation_close(_rotation_matrix_factor(a,b,rho,np.pi/2),expected,degenerate=True)


def test_optimal_orientation_against_grid():
    """Analytical minimum is attained and no worse than dense matrix grid minimum."""
    # 1. Seeded independent configurations and dense angular grid.
    angles = _rotation_grid(361)
    # 2. Generate sorted log-uniform spectra and independent penalty.
    for a,b,rho in _rotation_random_cases(ROTATION_TEST_SEED+2):
        # 3. Compute analytical optimum and check feasible finite outputs.
        theta,q = optimal_orientation_2d(a,b,rho)
        msg = f'a={a}, b={b}, rho={rho}, theta_opt={theta}'
        assert 0<=theta<=np.pi/2 and np.isfinite(q) and 0<q<1, msg
        # 4. Verify attainment using the general matrix method.
        inv = rotation_invariants(a,b,rho)
        _rotation_close(q,_rotation_matrix_factor(a,b,rho,theta),degenerate=_rotation_near_coalescence(inv,theta),message=msg)
        # 5. Independently sweep the dense grid.
        factors = [_rotation_matrix_factor(a,b,rho,t) for t in angles]
        # 6. Compare minima without requiring grid to contain exact optimum.
        assert q<=min(factors)+ROTATION_ATOL+ROTATION_RTOL*abs(q),msg


def test_rotation_endpoint_maximality():
    """Numerically check that neither endpoint is exceeded by an interior angle."""
    # 1. Reproducible randomized testing; 2. independent spectral configurations.
    for a,b,rho in _rotation_random_cases(ROTATION_TEST_SEED+3):
        # 3. Compute exact commuting orientations as diagonal matrices.
        Q=np.diag(a)
        maximum=max(convergence_factor(Q,np.diag(b),rho),convergence_factor(Q,np.diag(b[::-1]),rho))
        inv=rotation_invariants(a,b,rho)
        factors=[]
        # 4. Check every sampled orientation against the endpoint maximum.
        for theta in _rotation_grid():
            q=_rotation_matrix_factor(a,b,rho,theta)
            tol=ROTATION_DEGENERATE_ATOL if _rotation_near_coalescence(inv,theta) else ROTATION_ATOL+ROTATION_RTOL*maximum
            assert q<=maximum+tol,(a,b,rho,theta,q,maximum)
            factors.append(q)
        # 5. The grid contains both endpoints, so its maximum must agree.
        _rotation_close(max(factors),maximum,degenerate=_rotation_near_coalescence(inv,_rotation_grid()[np.argmax(factors)]))


# ============================================================
# MATHEMATICAL CONSISTENCY AND INTEGRATION TESTS
# ============================================================
def test_rotation_gap_decomposition(rotation_cases):
    """Check total_gap = endpoint_gap + interior_advantage (bookkeeping identity)."""
    # 1. Loop over controls and compute analytical minimum.
    for k in rotation_cases:
        a,b,rho = _rotation_inputs(rotation_cases,k)
        _,q=optimal_orientation_2d(a,b,rho)
        # 2. Independently compute commuting endpoint factors.
        aligned=convergence_factor(np.diag(a),np.diag(b),rho)
        reversed_q=convergence_factor(np.diag(a),np.diag(b[::-1]),rho)
        # 3. Compute the gap decomposition.
        total=max(aligned,reversed_q)-q
        endpoint=abs(aligned-reversed_q)
        interior=min(aligned,reversed_q)-q
        # 4. Verify nonnegativity, identity and worked-example advantage.
        assert total>=-ROTATION_ATOL and endpoint>=0 and interior>=-ROTATION_ATOL
        _rotation_close(total,endpoint+interior)
        if k=='both_indefinite':
            assert interior>0
            _rotation_close(interior,2/27)


def test_rotation_half_threshold_characterization(rotation_cases):
    """Check q<0.5 iff d>0 and xi<-d, allowing for numerical boundaries."""
    # 1. Construct fixed angular grid; 2. loop over all controls.
    for k in rotation_cases:
        a,b,rho=_rotation_inputs(rotation_cases,k)
        inv=rotation_invariants(a,b,rho)
        d=inv['d']
        # 3. Validate the threshold with independent matrix-based factors.
        for theta in _rotation_grid(101):
            xi=_rotation_trace(inv,theta)
            q=_rotation_matrix_factor(a,b,rho,theta)
            if d==0:
                tol=ROTATION_DEGENERATE_ATOL if _rotation_near_coalescence(inv,theta) else ROTATION_ATOL
                assert q>=.5-tol
            elif d<0:
                assert q>.5
            elif xi+d < -ROTATION_ATOL:
                assert q<.5
            elif xi+d > ROTATION_ATOL:
                assert q>.5
            else:
                _rotation_close(q,.5)


def test_rotation_complex_spectrum_characterization():
    """Complex spectra are possible iff both original spectra straddle rho."""
    # 1. Seed reproducibly; 2. generate random spectra and penalties.
    for a,b,rho in _rotation_random_cases(ROTATION_TEST_SEED+4):
        # 3. Determine the independent sign criterion directly from spectra.
        expected=bool(a[0]<rho<a[1] and b[0]<rho<b[1])
        # 4. Compare classification against that independent criterion.
        assert classify_rotation_regime(a,b,rho)['complex_possible']==expected
        # 5. Verify eigenvalues using general reduced operator.
        if expected:
            # Use interval midpoint, since a regular grid can miss narrow intervals.
            c=rotation_critical_angles(a,b,rho)
            theta=(c['theta_plus']+c['theta_minus'])/2
            Q,R=_rotation_matrices(a,b,theta)
            eig=np.linalg.eigvals(reduced_operator(Q,R,rho))
            assert np.all(np.abs(eig.imag)>ROTATION_ATOL)
            _rotation_close(eig[0],np.conj(eig[1]))
        else:
            inv=rotation_invariants(a,b,rho)
            for theta in _rotation_grid():
                Q,R=_rotation_matrices(a,b,theta)
                eig=np.linalg.eigvals(reduced_operator(Q,R,rho))
                _rotation_close(eig.imag,0.,degenerate=_rotation_near_coalescence(inv,theta))