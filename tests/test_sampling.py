import numpy as np
import pytest

from src.sampling import (
    sample_log_spectrum,
    sample_2d_spectra,
    random_orthogonal,
    make_spd
)


# Numerical tolerance for floating-point comparisons
ATOL = 1e-12
RTOL = 1e-10

# Fixed seed for reproducible unit tests
SEED = 205


def test_sample_log_spectrum():
    """
    Verify that log-uniform spectral sampling produces
    a one-dimensional array of positive eigenvalues
    within the prescribed sampling bounds.
    """
    rng = np.random.default_rng(SEED)

    n = 4
    low = -2.0
    high = 2.0

    eigenvalues = sample_log_spectrum(n, rng, low, high)

    # Verify output dimensions
    assert eigenvalues.shape == (n,)

    # Verify positivity and finiteness
    assert np.all(eigenvalues > 0)
    assert np.all(np.isfinite(eigenvalues))

    # Verify sampling bounds
    assert np.all(eigenvalues >= 10.0 ** low)
    assert np.all(eigenvalues <= 10.0 ** high)


def test_sample_log_spectrum_batch():
    """
    Verify that batched log-uniform spectral sampling
    produces the requested number of spectra, with all
    eigenvalues satisfying the prescribed bounds.
    """
    rng = np.random.default_rng(SEED)

    n = 4
    batch_size = 300
    low = -2.0
    high = 2.0

    spectra = sample_log_spectrum(
        n, rng, low, high, batch_size=batch_size
    )

    # Verify batch dimensions
    assert spectra.shape == (batch_size, n)

    # Verify positivity and finiteness
    assert np.all(spectra > 0)
    assert np.all(np.isfinite(spectra))

    # Verify sampling bounds across the entire batch
    assert np.all(spectra >= 10.0 ** low)
    assert np.all(spectra <= 10.0 ** high)


def test_sample_2d_spectra():
    """
    Verify that Strategy B constructs two-dimensional
    spectra with the prescribed condition numbers and
    relative geometric curvature scales.

    Check that the returned spectra are positive, ordered,
    and consistent with the sampled logarithmic metadata.
    """
    rng = np.random.default_rng(SEED)

    a, b, log_kQ, log_kR, log_ratio = sample_2d_spectra(rng)

    # Verify output dimensions
    assert a.shape == (2,)
    assert b.shape == (2,)

    # Verify positivity and finiteness
    assert np.all(a > 0)
    assert np.all(b > 0)
    assert np.all(np.isfinite(a))
    assert np.all(np.isfinite(b))

    # Verify ascending eigenvalue ordering
    assert a[0] <= a[1]
    assert b[0] <= b[1]

    # Verify logarithmic sampling bounds
    assert 0.0 <= log_kQ <= 2.0
    assert 0.0 <= log_kR <= 2.0
    assert -2.0 <= log_ratio <= 2.0

    # Recover condition numbers from the sampled spectra
    kappa_Q = a[1] / a[0]
    kappa_R = b[1] / b[0]

    # Recover geometric curvature scales
    c_Q = np.sqrt(a[0] * a[1])
    c_R = np.sqrt(b[0] * b[1])

    # Verify prescribed condition numbers
    np.testing.assert_allclose(
        kappa_Q, 10.0 ** log_kQ, atol=ATOL, rtol=RTOL
    )

    np.testing.assert_allclose(
        kappa_R, 10.0 ** log_kR, atol=ATOL, rtol=RTOL
    )

    # Verify curvature normalization and relative scale
    np.testing.assert_allclose(
        c_R, 1.0, atol=ATOL, rtol=RTOL
    )

    np.testing.assert_allclose(
        c_Q / c_R, 10.0 ** log_ratio,
        atol=ATOL, rtol=RTOL
    )


def test_sample_2d_spectra_batch():
    """
    Verify that batched Strategy B sampling produces
    correctly shaped spectra and metadata arrays.

    Check that every sampled spectral pair reproduces
    its prescribed condition numbers and relative
    geometric curvature scale.
    """
    rng = np.random.default_rng(SEED)

    batch_size = 300

    A, B, log_kQ, log_kR, log_ratio = sample_2d_spectra(
        rng, batch_size=batch_size
    )

    # Verify spectrum array dimensions
    assert A.shape == (batch_size, 2)
    assert B.shape == (batch_size, 2)

    # Verify metadata array dimensions
    assert log_kQ.shape == (batch_size,)
    assert log_kR.shape == (batch_size,)
    assert log_ratio.shape == (batch_size,)

    # Verify positivity and finiteness
    assert np.all(A > 0)
    assert np.all(B > 0)
    assert np.all(np.isfinite(A))
    assert np.all(np.isfinite(B))

    # Verify ascending eigenvalue ordering
    assert np.all(A[:, 0] <= A[:, 1])
    assert np.all(B[:, 0] <= B[:, 1])

    # Verify logarithmic sampling bounds
    assert np.all((log_kQ >= 0.0) & (log_kQ <= 2.0))
    assert np.all((log_kR >= 0.0) & (log_kR <= 2.0))
    assert np.all((log_ratio >= -2.0) & (log_ratio <= 2.0))

    # Recover condition numbers for every spectral pair
    kappa_Q = A[:, 1] / A[:, 0]
    kappa_R = B[:, 1] / B[:, 0]

    # Recover geometric curvature scales
    c_Q = np.sqrt(A[:, 0] * A[:, 1])
    c_R = np.sqrt(B[:, 0] * B[:, 1])

    # Verify condition numbers across the entire batch
    np.testing.assert_allclose(
        kappa_Q, 10.0 ** log_kQ, atol=ATOL, rtol=RTOL
    )

    np.testing.assert_allclose(
        kappa_R, 10.0 ** log_kR, atol=ATOL, rtol=RTOL
    )

    # Verify curvature normalization
    np.testing.assert_allclose(
        c_R, np.ones(batch_size), atol=ATOL, rtol=RTOL
    )

    # Verify relative curvature scales
    np.testing.assert_allclose(
        c_Q / c_R, 10.0 ** log_ratio,
        atol=ATOL, rtol=RTOL
    )


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_random_orthogonal(n):
    """
    Verify that Gaussian QR sampling produces an
    orthogonal matrix of the requested dimension.

    Check that the transpose is the matrix inverse
    and that the determinant has unit magnitude.
    """
    rng = np.random.default_rng(SEED)

    U = random_orthogonal(n, rng)

    # Verify matrix dimensions and finiteness
    assert U.shape == (n, n)
    assert np.all(np.isfinite(U))

    # Verify orthogonality
    np.testing.assert_allclose(
        U.T @ U, np.eye(n), atol=ATOL, rtol=0
    )

    np.testing.assert_allclose(
        U @ U.T, np.eye(n), atol=ATOL, rtol=0
    )

    # Orthogonal matrices may have determinant +1 or -1
    np.testing.assert_allclose(
        abs(np.linalg.det(U)), 1.0, atol=ATOL, rtol=0
    )


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_make_spd(n):
    """
    Verify that constructing a matrix from positive
    eigenvalues and an orthogonal eigenbasis produces
    a symmetric positive definite matrix.

    Check that the constructed matrix preserves the
    prescribed eigenvalues and eigenvectors.
    """
    rng = np.random.default_rng(SEED)

    eigenvalues = sample_log_spectrum(n, rng)
    U = random_orthogonal(n, rng)

    H = make_spd(eigenvalues, U)

    # Verify matrix dimensions and finiteness
    assert H.shape == (n, n)
    assert np.all(np.isfinite(H))

    # Verify symmetry
    np.testing.assert_allclose(
        H, H.T, atol=ATOL, rtol=RTOL
    )

    # Compute eigenvalues using a symmetric eigensolver
    actual_eigenvalues = np.linalg.eigvalsh(H)

    # Verify positive definiteness
    assert np.all(actual_eigenvalues > 0)

    # Verify preservation of the prescribed eigenvalues
    np.testing.assert_allclose(
        actual_eigenvalues,
        np.sort(eigenvalues),
        atol=ATOL,
        rtol=RTOL
    )

    # Verify the prescribed eigenvectors through H U = U D
    np.testing.assert_allclose(
        H @ U,
        U * eigenvalues,
        atol=ATOL,
        rtol=RTOL
    )


def test_make_spd_known_example():
    """
    Verify SPD construction against an independently
    calculated two-dimensional example with a known
    orthogonal eigenbasis and eigenvalues.
    """
    eigenvalues = np.array([100.0, 16.0])

    # Orthogonal eigenbasis corresponding to a 45-degree rotation
    U = np.array([
        [1.0, -1.0],
        [1.0,  1.0]
    ]) / np.sqrt(2.0)

    expected_H = np.array([
        [58.0, 42.0],
        [42.0, 58.0]
    ])

    H = make_spd(eigenvalues, U)

    # Compare against the analytically constructed matrix
    np.testing.assert_allclose(
        H, expected_H, atol=ATOL, rtol=RTOL
    )


@pytest.mark.parametrize("eigenvalues", [
    np.array([0.0, 1.0]),
    np.array([-1.0, 2.0]),
    np.array([np.nan, 1.0]),
    np.array([np.inf, 1.0])
])
def test_make_spd_invalid_eigenvalues(eigenvalues):
    """
    Verify that SPD construction rejects eigenvalues
    that are nonpositive or nonfinite.
    """
    U = np.eye(2)

    with pytest.raises(ValueError):
        make_spd(eigenvalues, U)


def test_make_spd_nonorthogonal_basis():
    """
    Verify that SPD construction rejects a basis
    that is not orthogonal.
    """
    eigenvalues = np.array([1.0, 2.0])

    U = np.array([
        [1.0, 1.0],
        [0.0, 1.0]
    ])

    with pytest.raises(ValueError):
        make_spd(eigenvalues, U)


def test_make_spd_incompatible_dimensions():
    """
    Verify that SPD construction rejects an eigenbasis
    whose dimensions do not match the number of
    prescribed eigenvalues.
    """
    eigenvalues = np.array([1.0, 2.0, 3.0])
    U = np.eye(2)

    with pytest.raises(ValueError):
        make_spd(eigenvalues, U)


def test_make_spd_unchecked():
    """
    Verify that disabling input validation does not
    change the constructed matrix for valid inputs.
    """
    rng = np.random.default_rng(SEED)

    eigenvalues = sample_log_spectrum(4, rng)
    U = random_orthogonal(4, rng)

    # Construct matrices with and without validation
    H_checked = make_spd(eigenvalues, U, check=True)
    H_unchecked = make_spd(eigenvalues, U, check=False)

    np.testing.assert_array_equal(H_checked, H_unchecked)


def test_sampling_reproducibility():
    """
    Verify that independent random generators initialized
    with the same seed produce identical spectra,
    sampling metadata, and orthogonal matrices.
    """
    rng1 = np.random.default_rng(SEED)
    rng2 = np.random.default_rng(SEED)

    # Verify Strategy A reproducibility
    spectrum1 = sample_log_spectrum(4, rng1, batch_size=300)
    spectrum2 = sample_log_spectrum(4, rng2, batch_size=300)

    np.testing.assert_array_equal(spectrum1, spectrum2)

    # Verify Strategy B reproducibility
    result1 = sample_2d_spectra(rng1, batch_size=300)
    result2 = sample_2d_spectra(rng2, batch_size=300)

    for value1, value2 in zip(result1, result2):
        np.testing.assert_array_equal(value1, value2)

    # Verify orthogonal matrix reproducibility
    U1 = random_orthogonal(4, rng1)
    U2 = random_orthogonal(4, rng2)

    np.testing.assert_array_equal(U1, U2)


def test_sampling_batch_consistency():
    """
    Verify that batch sampling is consistent with
    repeated single-instance sampling when both
    generators begin from the same random seed.

    This checks that vectorization preserves the
    assignment of random draws to spectral instances.
    """
    batch_size = 20
    n = 4

    # Check Strategy A batch consistency
    rng1 = np.random.default_rng(SEED)
    rng2 = np.random.default_rng(SEED)

    batched_spectra = sample_log_spectrum(
        n, rng1, batch_size=batch_size
    )

    sequential_spectra = np.array([
        sample_log_spectrum(n, rng2)
        for _ in range(batch_size)
    ])

    np.testing.assert_allclose(
        batched_spectra, sequential_spectra,
        atol=ATOL, rtol=RTOL
    )

    # Check Strategy B batch consistency
    rng1 = np.random.default_rng(SEED)
    rng2 = np.random.default_rng(SEED)

    batched_results = sample_2d_spectra(
        rng1, batch_size=batch_size
    )

    sequential_results = [
        sample_2d_spectra(rng2)
        for _ in range(batch_size)
    ]

    # Compare each of the five returned quantities
    for i, batched_values in enumerate(batched_results):
        sequential_values = np.array([
            result[i] for result in sequential_results
        ])

        np.testing.assert_allclose(
            batched_values, sequential_values,
            atol=ATOL, rtol=RTOL
        )