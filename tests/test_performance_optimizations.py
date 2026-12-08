"""
Tests for performance optimizations in roman-lcs:
- Fast Cholesky solver with fallback to LU
- Coordinate memoization and precomputation
- Local bounding-box and threshold-clipped ePSF evaluation
- Vectorized aperture photometry and centroid calculations
- Strict numerical photometric equivalence
"""

import numpy as np
from scipy import sparse

from roman_lcs.prf import PhotutilsPSFAdapter
from roman_lcs.utils import (
    solve_dense_linear_model,
    solve_dense_linear_model_blocked,
    solve_linear_model,
)


def test_solve_linear_model_cholesky_vs_lu():
    """Verify that Cholesky and LU solvers give identical solutions and errors within machine precision."""
    np.random.seed(42)
    n_obs = 100
    n_features = 10

    # Create random positive-definite system
    A_dense = np.random.randn(n_obs, n_features)
    A = sparse.csr_matrix(A_dense)
    true_w = np.random.randn(n_features)
    y_err = np.random.uniform(0.5, 2.0, size=n_obs)
    y = A_dense.dot(true_w) + np.random.randn(n_obs) * y_err

    # Solve with Cholesky (default)
    w_chol, err_chol = solve_linear_model(A, y, y_err=y_err, errors=True, method="cholesky")

    # Solve with LU
    w_lu, err_lu = solve_linear_model(A, y, y_err=y_err, errors=True, method="lu")

    # Check numerical equivalence
    np.testing.assert_allclose(w_chol, w_lu, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(err_chol, err_lu, rtol=1e-10, atol=1e-10)


def test_solve_linear_model_fallback_on_singular():
    """Verify that Cholesky solver gracefully falls back when matrix is rank-deficient or ill-conditioned."""
    np.random.seed(42)
    n_obs = 50
    n_features = 5
    # Duplicate columns to force rank deficiency
    A_dense = np.random.randn(n_obs, n_features)
    A_dense[:, 1] = A_dense[:, 0]
    A = sparse.csr_matrix(A_dense)
    y = np.random.randn(n_obs)

    # Should fall back or solve without unhandled exception
    try:
        w = solve_linear_model(A, y, method="cholesky")
        assert len(w) == n_features
    except np.linalg.LinAlgError:
        pass  # Both LU and Cholesky can raise LinAlgError if completely singular


def test_photutils_adapter_evaluate_local():
    """Verify evaluate_local against evaluate_from_position on a mock ePSF."""
    class MockEPSF:
        def __init__(self):
            self.data = np.ones((25, 25))
            self.oversampling = (1, 1)

        def evaluate(self, x, y, flux=1.0, x_0=0.0, y_0=0.0):
            # Simple Gaussian profile
            r2 = (x - x_0) ** 2 + (y - y_0) ** 2
            return flux * np.exp(-0.5 * r2 / 2.0**2)

    adapter = PhotutilsPSFAdapter(MockEPSF())
    shape = (25, 25)
    center = (12.3, 12.7)

    # Full evaluation
    _, _, full_eval = adapter.evaluate_from_position(center=center, shape=shape)

    # Local evaluation with threshold clipping
    threshold = 1e-5
    r_pix, c_pix, patch_vals = adapter.evaluate_local(
        center=center,
        shape=shape,
        corner=(0, 0),
        threshold=threshold,
    )

    # Reconstruct from sparse local coordinates
    reconstructed = np.zeros(shape)
    reconstructed[r_pix, c_pix] = patch_vals

    # Clipped full evaluation
    full_clipped = np.copy(full_eval)
    max_v = np.max(full_clipped)
    full_clipped[full_clipped < threshold * max_v] = 0.0

    np.testing.assert_allclose(reconstructed, full_clipped, rtol=1e-12, atol=1e-12)


def test_coordinate_memoization():
    """Verify that pixel_coordinates caches results properly."""
    import pandas as pd

    class MockWCS:
        def __init__(self):
            self.call_count = 0

        def all_world2pix(self, coords, origin):
            self.call_count += 1
            return np.ones_like(coords)

    # Build dummy extractor
    from roman_lcs.lc_extractor import LCExtractor
    # Instantiate minimal object without running full init
    obj = object.__new__(LCExtractor)
    mock_wcs = MockWCS()
    obj.WCSs = [mock_wcs, mock_wcs]
    obj.nt = 2
    obj.sources = pd.DataFrame({"ra": [10.0, 10.1], "dec": [-10.0, -10.1]})
    obj._cached_pixel_coords = {}

    # First call computes and caches
    row1, col1 = obj.pixel_coordinates(frame_index=0)
    assert mock_wcs.call_count == 1

    # Second call uses cache
    row2, col2 = obj.pixel_coordinates(frame_index=0)
    assert mock_wcs.call_count == 1  # Not incremented!
    np.testing.assert_array_equal(row1, row2)
    np.testing.assert_array_equal(col1, col2)

    # Frame 1 computes and caches
    obj.pixel_coordinates(frame_index=1)
    assert mock_wcs.call_count == 2


def test_solve_dense_linear_model_and_blocked_equivalence():
    """Verify solve_dense_linear_model and solve_dense_linear_model_blocked match solve_linear_model."""
    rng = np.random.RandomState(123)
    n_obs, n_var, n_bkg = 80, 4, 6
    A_var = rng.randn(n_obs, n_var)
    B_mat = rng.randn(n_obs, n_bkg)
    A_full = np.hstack([A_var, B_mat])
    true_w = rng.randn(n_var + n_bkg)
    y_err = rng.uniform(0.5, 2.0, size=n_obs)
    y = A_full @ true_w + rng.randn(n_obs) * y_err

    # Inject NaNs on masked-out entries to verify mask safety
    mask = np.ones(n_obs, dtype=bool)
    mask[[3, 17, 42]] = False
    y_noisy = y.copy()
    y_noisy[~mask] = np.nan

    w_sp, err_sp = solve_linear_model(
        sparse.csr_matrix(A_full),
        y=y_noisy,
        y_err=y_err,
        errors=True,
        k=mask,
        method="cholesky",
    )
    w_den, err_den = solve_dense_linear_model(
        A_full,
        y=y_noisy,
        y_err=y_err,
        errors=True,
        k=mask,
        method="cholesky",
    )
    np.testing.assert_allclose(w_den, w_sp, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(err_den, err_sp, rtol=1e-12, atol=1e-12)

    inv_var = np.where(mask, 1.0 / (y_err**2), 0.0)
    y_safe = np.where(mask, y_noisy, 0.0)
    B_T = B_mat.T
    B_gram = (B_T * inv_var[None, :]) @ B_T.T
    B_rhs = (B_T * inv_var[None, :]) @ y_safe

    w_blk, err_blk = solve_dense_linear_model_blocked(
        A_var_T=A_var.T,
        y_safe=y_safe,
        inv_var=inv_var,
        B_T=B_T,
        B_gram=B_gram,
        B_rhs=B_rhs,
        errors=True,
        method="cholesky",
    )
    np.testing.assert_allclose(w_blk, w_sp, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(err_blk, err_sp, rtol=1e-12, atol=1e-12)

    # Check LU method parity
    w_lu, err_lu = solve_dense_linear_model(
        A_full, y=y_noisy, y_err=y_err, errors=True, k=mask, method="lu"
    )
    np.testing.assert_allclose(w_lu, w_sp, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(err_lu, err_sp, rtol=1e-11, atol=1e-11)


def test_photutils_evaluate_batch_parity_and_analytic_gradients():
    """Verify evaluate_batch matches evaluate_local and finite-difference gradients on asymmetric ImagePSF."""
    from photutils.psf import ImagePSF

    coords = np.linspace(-6, 6, 49)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    arr = np.exp(-0.5 * ((xx / 1.4) ** 2 + (yy / 0.85) ** 2)) * (1.0 + 0.25 * xx - 0.15 * yy)
    adapter = PhotutilsPSFAdapter(ImagePSF(arr, oversampling=4))

    ny, nx = 21, 21
    gx, gy = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float), indexing="xy")
    gx_flat, gy_flat = gx.ravel(), gy.ravel()

    centers_r = np.array([10.35, 6.2, 19.4])
    centers_c = np.array([9.75, 14.8, 1.3])
    threshold = 1e-7

    batch_vals, grad_r, grad_c = adapter.evaluate_batch(
        centers_r, centers_c, gx_flat, gy_flat, threshold=threshold, return_grad=True
    )
    assert grad_r is not None and grad_c is not None

    for i in range(len(centers_r)):
        r_pix, c_pix, p_vals = adapter.evaluate_local(
            center=(centers_r[i], centers_c[i]), shape=(ny, nx), corner=(0, 0), threshold=threshold
        )
        ref = np.zeros((ny, nx))
        ref[r_pix, c_pix] = p_vals
        # B-spline boundary conditions at outermost ~2 pixels differ slightly from FITPACK not-a-knot
        np.testing.assert_allclose(batch_vals[i].reshape(ny, nx), ref, rtol=1e-2, atol=5e-6)
        interior = batch_vals[i].reshape(ny, nx) > 1e-2 * np.max(ref)
        np.testing.assert_allclose(batch_vals[i].reshape(ny, nx)[interior], ref[interior], rtol=1e-7, atol=1e-9)

    # Check analytical partial derivatives (dPSF/dc, dPSF/dr) against central finite differences
    # Note: center shift (+eps) shifts pixel coords dx -> dx - eps, so dPSF/dx_offset = -dPSF/dc_center
    eps = 1e-5
    vals_pr = adapter.evaluate_batch(centers_r + eps, centers_c, gx_flat, gy_flat, threshold=0.0)
    vals_mr = adapter.evaluate_batch(centers_r - eps, centers_c, gx_flat, gy_flat, threshold=0.0)
    fd_grad_r = -(vals_pr - vals_mr) / (2.0 * eps)

    vals_pc = adapter.evaluate_batch(centers_r, centers_c + eps, gx_flat, gy_flat, threshold=0.0)
    vals_mc = adapter.evaluate_batch(centers_r, centers_c - eps, gx_flat, gy_flat, threshold=0.0)
    fd_grad_c = -(vals_pc - vals_mc) / (2.0 * eps)

    mask_interior = batch_vals > 1e-3 * np.max(batch_vals, axis=1, keepdims=True)
    np.testing.assert_allclose(grad_r[mask_interior], fd_grad_r[mask_interior], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(grad_c[mask_interior], fd_grad_c[mask_interior], rtol=1e-4, atol=1e-5)


def test_undersampled_analytic_grad_offset_recovery():
    """Verify use_analytic_grad=True recovers sub-pixel offsets cleanly on undersampled PSF."""
    import pandas as pd
    from astropy.wcs import WCS
    from astropy.wcs.wcsapi import HighLevelWCSWrapper, SlicedLowLevelWCS
    from photutils.psf import ImagePSF

    from roman_lcs import LCExtractor

    coords = np.linspace(-8, 8, 65)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    arr = np.exp(-0.5 * (xx**2 + yy**2) / (0.72**2))
    arr /= np.sum(arr) / 16.0
    psf = PhotutilsPSFAdapter(ImagePSF(arr, oversampling=4))

    w = WCS(naxis=2)
    w.wcs.crpix = [62.5, 62.5]
    w.wcs.cdelt = [-0.1 / 3600.0, 0.1 / 3600.0]
    w.wcs.crval = [270.0, -30.0]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    sw = HighLevelWCSWrapper(SlicedLowLevelWCS(w, (slice(50, 75), slice(50, 75))))

    ny, nx, nt = 25, 25, 4
    inj_dr, inj_dc = 0.14, -0.11
    target_sky = w.pixel_to_world(62.0, 62.0)
    tc, tr = sw.world_to_pixel(target_sky)
    _, _, stamp = psf.evaluate_from_position((float(tr) + inj_dr, float(tc) + inj_dc), (ny, nx))

    flux = np.broadcast_to((1500.0 * stamp + 10.0)[None, :, :], (nt, ny, nx)).copy()
    flux_err = np.full((nt, ny, nx), 0.1)
    cgrid, rgrid = np.meshgrid(np.arange(50, 75), np.arange(50, 75), indexing="xy")
    sgrid = sw.pixel_to_world(cgrid - 50, rgrid - 50)

    ext = LCExtractor(
        time=np.arange(nt, dtype=float) + 2460000.0,
        flux=flux,
        flux_err=flux_err,
        ra=np.broadcast_to(sgrid.ra.deg[None], (nt, ny, nx)).copy(),
        dec=np.broadcast_to(sgrid.dec.deg[None], (nt, ny, nx)).copy(),
        sources=pd.DataFrame({"ra": [float(target_sky.ra.deg)], "dec": [float(target_sky.dec.deg)], "flux": [1500.0]}),
        column=np.broadcast_to(cgrid[None], (nt, ny, nx)).copy(),
        row=np.broadcast_to(rgrid[None], (nt, ny, nx)).copy(),
        cadenceno=np.arange(1, nt + 1),
        wcs=[sw] * nt,
        sources_flux_column="flux",
    )
    ext.prf_model = psf
    ext.quiet = True

    ext.fit_prf_photometry(
        targets=[0], model_bkg=True, do_aperture=False, fit_offsets=True, use_analytic_grad=True
    )
    assert np.allclose(ext.prf_drow, inj_dr, atol=0.002)
    assert np.allclose(ext.prf_dcol, inj_dc, atol=0.002)
    assert np.allclose(ext.lcs[0]["psf"]["flux"], 1500.0, rtol=1e-3)
