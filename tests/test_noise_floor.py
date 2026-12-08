import numpy as np
import pytest

from roman_lcs.utils import ROMAN_WFI_F146_GBTDS_DEFAULTS, compute_wfi_noise_floor


def test_wfi_noise_floor_scalar_and_array_shapes():
    # Scalar input returns Python float
    val_scalar = compute_wfi_noise_floor(21.2)
    assert isinstance(val_scalar, float)
    assert val_scalar > 0.0

    # Array input preserves shape
    mags = np.linspace(14.0, 25.0, 23)
    vals = compute_wfi_noise_floor(mags)
    assert isinstance(vals, np.ndarray)
    assert vals.shape == mags.shape

    # 2D array input preserves shape
    mags_2d = np.array([[15.0, 18.0], [21.2, 24.0]])
    vals_2d = compute_wfi_noise_floor(mags_2d)
    assert vals_2d.shape == (2, 2)


def test_wfi_noise_floor_monotonic_and_asymptotic_regimes():
    mags = np.linspace(13.0, 26.0, 50)
    noise_ppt = compute_wfi_noise_floor(mags)

    # Strictly increases toward fainter magnitudes
    assert np.all(np.diff(noise_ppt) > 0)

    # Bright limit converges to systematic_floor_ppm (1000 ppm == 1.0 ppt by default)
    bright_noise_ppt = compute_wfi_noise_floor(12.0, systematic_floor_ppm=1000.0)
    assert np.isclose(bright_noise_ppt, 1.0, rtol=1e-2)

    bright_noise_ppm = compute_wfi_noise_floor(12.0, systematic_floor_ppm=1000.0, unit="ppm")
    assert np.isclose(bright_noise_ppm, 1000.0, rtol=1e-2)

    # With systematic_floor_ppm=0, bright limit scales purely with Poisson shot noise (1/sqrt(F))
    # Delta mag = 2.5 => Flux ratio = 10 => Shot noise ratio = sqrt(10)
    n_bright_1 = compute_wfi_noise_floor(12.0, systematic_floor_ppm=0.0)
    n_bright_2 = compute_wfi_noise_floor(14.5, systematic_floor_ppm=0.0)
    assert np.isclose(n_bright_2 / n_bright_1, np.sqrt(10.0), rtol=0.03)

    # Faint limit scales inversely with flux (detector/sky limited => 1/F)
    # Delta mag = 2.5 => Flux ratio = 10 => Noise ratio -> 10
    n_faint_1 = compute_wfi_noise_floor(29.0)
    n_faint_2 = compute_wfi_noise_floor(31.5)
    assert np.isclose(n_faint_2 / n_faint_1, 10.0, rtol=0.01)


def test_gbtds_f146_66s_benchmark():
    # GBTDS benchmark: F146 = 21.2 mag_AB in ~66.4s should give SNR ~ 100-150
    snr_21_2 = compute_wfi_noise_floor(21.2, unit="snr")
    assert 90.0 < snr_21_2 < 180.0

    # Verify default dictionary consistency
    assert ROMAN_WFI_F146_GBTDS_DEFAULTS["exposure_time"] == pytest.approx(66.41188)
    assert ROMAN_WFI_F146_GBTDS_DEFAULTS["correlated_noise_floor"] == pytest.approx(5.0)
    assert ROMAN_WFI_F146_GBTDS_DEFAULTS["n_eff_pixels"] == pytest.approx(12.18)


def test_correlated_noise_increases_faint_floor():
    mags = np.array([21.2, 24.0])
    no_corr = compute_wfi_noise_floor(
        mags, correlated_noise_floor=0.0, spatial_corr_rho=0.0, systematic_floor_ppm=0.0
    )
    with_temporal_corr = compute_wfi_noise_floor(
        mags, correlated_noise_floor=5.0, spatial_corr_rho=0.0, systematic_floor_ppm=0.0
    )
    with_both_corr = compute_wfi_noise_floor(
        mags, correlated_noise_floor=5.0, spatial_corr_rho=0.15, systematic_floor_ppm=0.0
    )

    assert np.all(with_temporal_corr > no_corr)
    assert np.all(with_both_corr > with_temporal_corr)


def test_components_quadrature_and_units():
    comp = compute_wfi_noise_floor(21.2, unit="ppm", return_components=True)
    expected_keys = {
        "total",
        "photon",
        "background",
        "dark",
        "read_noise",
        "correlated_noise",
        "systematic",
        "flux_e",
        "snr",
    }
    assert expected_keys.issubset(comp.keys())

    # Quadrature sum must match total to machine precision
    quad = np.sqrt(
        comp["photon"] ** 2
        + comp["background"] ** 2
        + comp["dark"] ** 2
        + comp["read_noise"] ** 2
        + comp["correlated_noise"] ** 2
        + comp["systematic"] ** 2
    )
    assert np.isclose(comp["total"], quad, rtol=1e-12)

    # Unit conversions consistency
    ppm_val = compute_wfi_noise_floor(20.0, unit="ppm")
    ppt_val = compute_wfi_noise_floor(20.0, unit="ppt")
    rel_val = compute_wfi_noise_floor(20.0, unit="rel")
    frac_val = compute_wfi_noise_floor(20.0, unit="fraction")
    mmag_val = compute_wfi_noise_floor(20.0, unit="mmag")
    snr_val = compute_wfi_noise_floor(20.0, unit="snr")

    assert np.isclose(ppm_val, rel_val * 1e6)
    assert np.isclose(ppt_val, rel_val * 1e3)
    assert np.isclose(rel_val, frac_val)
    assert np.isclose(mmag_val, (2.5 / np.log(10.0)) * 1e3 * rel_val)
    assert np.isclose(snr_val, 1.0 / rel_val)


def test_meta_and_n_exposures_scaling():
    meta = {
        "photometry": {
            "conversion_megajanskys": 0.20976277,
            "pixelarea_steradians": 2.7199976e-13,
        }
    }
    noise_from_meta = compute_wfi_noise_floor(21.2, meta=meta, gain=1.80)
    noise_from_zp = compute_wfi_noise_floor(21.2, zeropoint_ab=27.647)
    assert np.isclose(noise_from_meta, noise_from_zp, rtol=0.01)

    # Multi-exposure stochastic scaling with systematic_floor_ppm=0
    n1 = compute_wfi_noise_floor(21.2, n_exposures=1, systematic_floor_ppm=0.0)
    n4 = compute_wfi_noise_floor(21.2, n_exposures=4, systematic_floor_ppm=0.0)
    assert np.isclose(n1 / n4, 2.0, rtol=1e-12)


def test_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError, match="exposure_time"):
        compute_wfi_noise_floor(20.0, exposure_time=0.0)
    with pytest.raises(ValueError, match="n_resultants"):
        compute_wfi_noise_floor(20.0, n_resultants=1)
    with pytest.raises(ValueError, match="spatial_corr_rho"):
        compute_wfi_noise_floor(20.0, spatial_corr_rho=1.5)
    with pytest.raises(ValueError, match="Unsupported unit"):
        compute_wfi_noise_floor(20.0, unit="invalid")
