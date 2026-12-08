import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.wcsapi import HighLevelWCSWrapper, SlicedLowLevelWCS
from photutils.psf import ImagePSF

from roman_lcs import LCExtractor
from roman_lcs.io import read_lightcurve_fits, write_lightcurve_fits
from roman_lcs.prf import PhotutilsPSFAdapter
from roman_lcs.scripts.extract_batch_lightcurves import parse_args as parse_batch_args
from roman_lcs.scripts.extract_lightcurve import parse_args as parse_single_args


def _make_gaussian_psf_adapter(sigma: float = 1.15, oversampling: int = 4) -> PhotutilsPSFAdapter:
    """Create a normalized PhotutilsPSFAdapter backed by an oversampled 2D Gaussian ImagePSF."""
    half = 12
    n = 2 * half * oversampling + 1
    coords = np.linspace(-half, half, n)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    psf_arr = np.exp(-0.5 * (xx**2 + yy**2) / (sigma**2))
    psf_arr /= np.sum(psf_arr) / (oversampling**2)
    epsf = ImagePSF(psf_arr, oversampling=oversampling)
    return PhotutilsPSFAdapter(epsf)


def _build_dithered_dia_extractor(
    nt: int = 48,
    ny: int = 25,
    nx: int = 25,
    transit_slice: slice = slice(20, 26),
    transit_depth: float = -300.0,
    inject_bad_err_pixel: bool = False,
) -> LCExtractor:
    """Build a synthetic dithered, crowded cutout cube for DIA photometry tests."""
    rng = np.random.RandomState(42)
    psf_model = _make_gaussian_psf_adapter(sigma=1.15, oversampling=4)

    w_base = WCS(naxis=2)
    w_base.wcs.crpix = [62.5, 62.5]
    w_base.wcs.cdelt = [-0.1 / 3600.0, 0.1 / 3600.0]
    w_base.wcs.crval = [270.0, -30.0]
    w_base.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    target_sky = w_base.pixel_to_world(62.0, 62.0)
    neighbor_sky = w_base.pixel_to_world(64.0, 63.0)

    target_flux_base = 2000.0
    neighbor_flux_const = 4000.0

    dither_dx = rng.uniform(-0.45, 0.45, nt)
    dither_dy = rng.uniform(-0.45, 0.45, nt)
    phase = np.linspace(0.0, 4.0 * np.pi, nt, endpoint=False)
    sky_bkg = 20.0 + 3.0 * np.sin(phase)

    wcs_list = []
    flux = np.zeros((nt, ny, nx), dtype=np.float64)
    flux_err = np.zeros((nt, ny, nx), dtype=np.float64)
    col_3d = np.zeros((nt, ny, nx), dtype=np.float64)
    row_3d = np.zeros((nt, ny, nx), dtype=np.float64)
    ra_3d = np.zeros((nt, ny, nx), dtype=np.float64)
    dec_3d = np.zeros((nt, ny, nx), dtype=np.float64)

    target_flux_t = np.full(nt, target_flux_base, dtype=np.float64)
    target_flux_t[transit_slice] += transit_depth

    local_cols, local_rows = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")

    for t in range(nt):
        wt = WCS(naxis=2)
        wt.wcs.crpix = [62.5 + dither_dx[t], 62.5 + dither_dy[t]]
        wt.wcs.cdelt = [-0.1 / 3600.0, 0.1 / 3600.0]
        wt.wcs.crval = [270.0, -30.0]
        wt.wcs.ctype = ["RA---TAN", "DEC--TAN"]

        sliced_low = SlicedLowLevelWCS(wt, (slice(50, 50 + ny), slice(50, 50 + nx)))
        sliced_wcs = HighLevelWCSWrapper(sliced_low)
        wcs_list.append(sliced_wcs)

        col_3d[t] = 50.0 + local_cols
        row_3d[t] = 50.0 + local_rows

        sky_grid = sliced_wcs.pixel_to_world(local_cols, local_rows)
        ra_3d[t] = sky_grid.ra.deg
        dec_3d[t] = sky_grid.dec.deg

        t_col, t_row = sliced_wcs.world_to_pixel(target_sky)
        n_col, n_row = sliced_wcs.world_to_pixel(neighbor_sky)

        _, _, prf_target = psf_model.evaluate_from_position((float(t_row), float(t_col)), (ny, nx))
        _, _, prf_neighbor = psf_model.evaluate_from_position(
            (float(n_row), float(n_col)), (ny, nx)
        )

        model = sky_bkg[t] + target_flux_t[t] * prf_target + neighbor_flux_const * prf_neighbor
        err = np.sqrt(np.maximum(model, 4.0)) * 0.25
        flux[t] = model + rng.normal(0.0, err)
        flux_err[t] = err

    if inject_bad_err_pixel:
        flux[2, 3, 3] = np.nan
        flux_err[2, 3, 3] = 0.0
        flux_err[4, 21, 21] = -0.5

    time = 2460000.0 + np.linspace(0.0, 1.0, nt)
    cadenceno = np.arange(1, nt + 1)

    sources = pd.DataFrame({
        "ra": [float(target_sky.ra.deg), float(neighbor_sky.ra.deg)],
        "dec": [float(target_sky.dec.deg), float(neighbor_sky.dec.deg)],
        "flux": [target_flux_base, neighbor_flux_const],
        "F146": [17.0, 16.25],
    })

    ext = LCExtractor(
        time=time,
        flux=flux,
        flux_err=flux_err,
        ra=ra_3d,
        dec=dec_3d,
        sources=sources,
        column=col_3d,
        row=row_3d,
        cadenceno=cadenceno,
        wcs=wcs_list,
        meta={"SCA": 2, "FILTER": "F146", "OBJECT": "TEST_DIA_STAR"},
        sources_flux_column="flux",
        sources_mag_column="F146",
    )
    ext.prf_model = psf_model
    return ext


def test_dia_photometry_recovers_transit_and_reference_metrics():
    transit_slice = slice(20, 26)
    oot_mask = np.ones(48, dtype=bool)
    oot_mask[transit_slice] = False

    ext = _build_dithered_dia_extractor(nt=48, transit_slice=transit_slice, transit_depth=-300.0)
    ext.fit_prf_photometry(
        targets=[0],
        model_bkg=True,
        do_aperture=True,
        aperture_radius=3,
        fit_offsets=True,
        do_dia=True,
        dia_oversampling=3,
        dia_lambda_smooth=0.1,
        dia_oot_mask=oot_mask,
    )

    assert ext.diff_flux is not None
    assert ext.diff_flux_err is not None
    assert ext.diff_flux_3d.shape == (48, 25, 25)
    assert ext.diff_flux_err_3d.shape == (48, 25, 25)

    lc = ext.lcs[0]
    for key in ("psf", "psf_dia", "aperture_snr_dia", "aperture_3pix_dia"):
        assert key in lc, f"Missing expected key {key}"
    # Isophote photometry is opt-in (disabled by default)
    assert "aperture_iso" not in lc
    assert "aperture_iso_dia" not in lc
    assert "aperture_iso" not in ext.dia_reference[0]["apertures"]

    psf_dia = lc["psf_dia"]
    ref_psf = float(psf_dia["ref_flux"])
    assert 1950.0 < ref_psf < 2050.0
    assert psf_dia["ref_flux_err"] > 0
    assert psf_dia["oversampling"] == 3
    assert np.all(psf_dia["flux_err"] > 0)
    assert abs(np.nanmedian(psf_dia["flux"][oot_mask]) - ref_psf) < 8.0
    assert -315.0 < (np.nanmedian(psf_dia["flux"][transit_slice]) - ref_psf) < -285.0

    for ap_name in ("aperture_snr", "aperture_3pix"):
        direct = lc[ap_name]
        dia = lc[f"{ap_name}_dia"]

        assert np.array_equal(dia["aperture_mask"], direct["aperture_mask"])
        assert np.allclose(dia["crowdsap"], 1.0)
        assert np.allclose(
            dia["flux_corr"],
            ((dia["flux"] - dia["ref_flux"]) / dia["flfrcsap"]) + dia["ref_flux_corr"],
            equal_nan=True,
        )

        ap_oot_med = float(np.nanmedian(dia["flux_corr"][oot_mask]))
        ap_tr_med = float(np.nanmedian(dia["flux_corr"][transit_slice]))
        ap_step = ap_tr_med - ap_oot_med
        assert abs(ap_oot_med - dia["ref_flux_corr"]) < 25.0
        assert abs(np.nanmedian(dia["flux"][oot_mask]) - dia["ref_flux"]) < 25.0
        assert -320.0 < ap_step < -280.0

        assert 0.0 < dia["ref_flfrcsap"] <= 1.0
        assert 0.0 < dia["ref_crowdsap"] < 0.90
        assert 1900.0 < dia["ref_flux_corr"] < 2100.0
        assert dia["ref_flux_err"] > 0.0
        assert np.isclose(
            dia["ref_flux_corr"],
            dia["ref_flux"] * dia["ref_crowdsap"] / dia["ref_flfrcsap"],
        )
        assert dia["oversampling"] == 3

    assert 0 in ext.dia_reference
    assert ext.dia_reference[0]["oversampling"] == 3


def test_dia_fits_roundtrip(tmp_path):
    transit_slice = slice(18, 24)
    oot_mask = np.ones(40, dtype=bool)
    oot_mask[transit_slice] = False

    ext = _build_dithered_dia_extractor(nt=40, transit_slice=transit_slice, transit_depth=-250.0)
    ext.fit_prf_photometry(
        targets=[0],
        model_bkg=True,
        do_aperture=True,
        do_isophote=True,
        aperture_radius=3,
        fit_offsets=True,
        do_dia=True,
        dia_oversampling=3,
        dia_lambda_smooth=0.1,
        dia_oot_mask=oot_mask,
    )

    fits_path = tmp_path / "dia_roundtrip_lc.fits"
    lc_orig = ext.lcs[0]

    write_lightcurve_fits(
        lcs=lc_orig,
        output_path=str(fits_path),
        meta=ext.meta,
        cadenceno=ext.cadenceno,
        overwrite=True,
    )

    with fits.open(fits_path) as hdul:
        lc_hdr = hdul["LIGHTCURVE"].header
        lc_cols = set(hdul["LIGHTCURVE"].columns.names)
        ap_data = hdul["APERTURE"].data

        # Ensure DIA apertures do not duplicate APERTURE ImageHDU masks (3 base apertures x nt x npix)
        assert ap_data.shape == (3, 40, 625)

        for expected_col in (
            "PSF_DIA_FLUX",
            "PSF_DIA_FLUX_ERR",
            "PSF_DIA_CHI2",
            "PSF_DIA_QUALITY",
            "PSF_DIA_DROW",
            "PSF_DIA_DCOL",
            "AP_SNR_DIA_FLUX",
            "AP_SNR_DIA_FLUX_CORR",
            "AP_ISO_DIA_FLUX",
            "AP_3PIX_DIA_FLUX",
        ):
            assert expected_col in lc_cols

        for expected_card in (
            "REF_PSF",
            "REFE_PSF",
            "DIA_OSMP",
            "CDPP_PSD",
            "RMS_PSD",
            "P2P_PSD",
            "MAD_PSD",
            "REF_SND",
            "REFE_SND",
            "REFC_SND",
            "RFLF_SND",
            "RCRW_SND",
            "REF_3D",
        ):
            assert expected_card in lc_hdr

        from roman_lcs.utils import compute_lightcurve_metrics

        expected_psd = compute_lightcurve_metrics(
            lc_orig["psf_dia"]["flux"], time=lc_orig["psf_dia"]["time"]
        )
        assert "[ppt]" in lc_hdr.comments["CDPP_PSD"]
        assert np.isclose(lc_hdr["CDPP_PSD"], expected_psd["cdpp"], rtol=1e-5)

    loaded, loaded_hdr = read_lightcurve_fits(str(fits_path))
    assert "psf_dia" in loaded
    assert np.isclose(loaded_hdr["REF_PSF"], lc_orig["psf_dia"]["ref_flux"], rtol=1e-5)
    assert np.allclose(loaded["psf_dia"]["flux"], lc_orig["psf_dia"]["flux"], equal_nan=True)
    assert np.allclose(loaded["psf_dia"]["flux_err"], lc_orig["psf_dia"]["flux_err"], equal_nan=True)
    assert np.isclose(loaded["psf_dia"]["ref_flux"], lc_orig["psf_dia"]["ref_flux"])
    assert np.isclose(loaded["psf_dia"]["ref_flux_err"], lc_orig["psf_dia"]["ref_flux_err"])
    assert loaded["psf_dia"]["oversampling"] == 3

    for ap_key in ("aperture_snr_dia", "aperture_iso_dia", "aperture_3pix_dia"):
        assert ap_key in loaded
        assert np.allclose(loaded[ap_key]["flux"], lc_orig[ap_key]["flux"], equal_nan=True)
        assert np.allclose(loaded[ap_key]["flux_corr"], lc_orig[ap_key]["flux_corr"], equal_nan=True)
        assert np.array_equal(loaded[ap_key]["aperture_mask"], lc_orig[ap_key]["aperture_mask"])
        assert np.isclose(loaded[ap_key]["ref_flux"], lc_orig[ap_key]["ref_flux"])
        assert np.isclose(loaded[ap_key]["ref_flux_corr"], lc_orig[ap_key]["ref_flux_corr"])
        assert np.isclose(loaded[ap_key]["ref_flfrcsap"], lc_orig[ap_key]["ref_flfrcsap"])
        assert np.isclose(loaded[ap_key]["ref_crowdsap"], lc_orig[ap_key]["ref_crowdsap"])


def test_dia_without_oot_mask_and_edge_cases():
    # Default do_dia=False should not add DIA keys or populate diff_flux
    ext_off = _build_dithered_dia_extractor(nt=20, transit_slice=slice(6, 9), transit_depth=-300.0)
    ext_off.fit_prf_photometry(targets=[0], model_bkg=True, do_aperture=True, fit_offsets=False)
    assert ext_off.diff_flux is None
    assert "psf_dia" not in ext_off.lcs[0]
    assert not any(k.endswith("_dia") for k in ext_off.lcs[0])

    # fit_offsets=False with do_dia=True (no dia_oot_mask) + zero/negative flux_err + NaN pixel
    transit_slice = slice(20, 26)
    oot_mask = np.ones(48, dtype=bool)
    oot_mask[transit_slice] = False

    ext_edge = _build_dithered_dia_extractor(
        nt=48,
        transit_slice=transit_slice,
        transit_depth=-300.0,
        inject_bad_err_pixel=True,
    )
    ext_edge.fit_prf_photometry(
        targets=[0],
        model_bkg=True,
        do_aperture=True,
        fit_offsets=False,
        do_dia=True,
        dia_oversampling=3,
        dia_lambda_smooth=0.1,
        use_fitted_offsets_for_dia=True,
    )
    assert "psf_dia" in ext_edge.lcs[0]
    psf_flux = ext_edge.lcs[0]["psf_dia"]["flux"]
    step = float(np.nanmedian(psf_flux[transit_slice]) - np.nanmedian(psf_flux[oot_mask]))
    assert -320.0 < step < -280.0
    assert ext_edge.lcs[0]["psf_dia"]["ref_flux"] > 1800.0


def test_cli_do_dia_flags(monkeypatch):
    base_single = [
        "extract_lightcurve.py",
        "--ra", "270.0",
        "--dec", "-30.0",
        "--pid", "1055",
        "--filter", "F146",
        "--detector", "2",
    ]
    monkeypatch.setattr(sys, "argv", base_single)
    assert parse_single_args().do_dia is False

    monkeypatch.setattr(sys, "argv", base_single + ["--do-dia"])
    assert parse_single_args().do_dia is True

    base_batch = [
        "extract_batch_lightcurves.py",
        "-f", "targets.txt",
        "--pid", "1055",
        "--filter", "F146",
        "--detector", "2",
    ]
    monkeypatch.setattr(sys, "argv", base_batch)
    assert parse_batch_args().do_dia is False

    monkeypatch.setattr(sys, "argv", base_batch + ["--do-dia"])
    assert parse_batch_args().do_dia is True


def test_vectorized_matches_single_frame_aperture_and_dia_psf():
    """Verify vectorized direct aperture and closed-form DIA PSF match per-frame solvers."""
    from scipy import sparse

    from roman_lcs.utils import solve_linear_model

    transit_slice = slice(6, 10)
    oot_mask = np.ones(16, dtype=bool)
    oot_mask[transit_slice] = False

    ext = _build_dithered_dia_extractor(nt=16, transit_slice=transit_slice, transit_depth=-250.0)
    ext.fit_prf_photometry(
        targets=[0],
        model_bkg=True,
        do_aperture=True,
        do_isophote=True,
        aperture_radius=[2, 3],
        fit_offsets=True,
        do_dia=True,
        dia_oversampling=3,
        dia_lambda_smooth=0.1,
        dia_oot_mask=oot_mask,
        fit_dia_bkg=True,
    )

    # 1. Compare vectorized direct apertures vs frame-by-frame _single_frame_aperture_photometry
    for tdx in range(ext.nt):
        ext.draw_scene(frame_index=tdx, offset=(ext.prf_drow[tdx], ext.prf_dcol[tdx]))
        for ap_key, ap_type, rad in [
            ("aperture_snr", "snr", 3.0),
            ("aperture_iso", "iso", 3.0),
            ("aperture_2pix", "circular", 2.0),
            ("aperture_3pix", "circular", 3.0),
        ]:
            ref_vals, ref_mask = ext._single_frame_aperture_photometry(
                frame_index=tdx,
                targets=[0],
                aperture_type=ap_type,
                radius=rad,
            )
            vec_ap = ext.lcs[0][ap_key]
            assert np.array_equal(vec_ap["aperture_mask"][tdx], ref_mask[0])
            assert np.isclose(vec_ap["flux"][tdx], ref_vals[0, 0], rtol=1e-12, atol=1e-10)
            assert np.isclose(vec_ap["flux_err"][tdx], ref_vals[0, 1], rtol=1e-12, atol=1e-10)
            assert np.isclose(vec_ap["flfrcsap"][tdx], ref_vals[0, 2], rtol=1e-12, atol=1e-12)
            assert np.isclose(vec_ap["crowdsap"][tdx], ref_vals[0, 3], rtol=1e-12, atol=1e-12)
            assert np.isclose(vec_ap["bkg_flux"][tdx], ref_vals[0, 6], rtol=1e-12, atol=1e-10)
            assert np.isclose(vec_ap["bkg_flux_err"][tdx], ref_vals[0, 7], rtol=1e-12, atol=1e-10)
            assert np.isclose(vec_ap["quality"][tdx], ref_vals[0, 8], atol=1e-12)

    # 2. Compare vectorized closed-form 2x2 DIA PSF vs per-frame solve_linear_model
    npix = ext.npixels
    ones_row = sparse.csr_matrix(np.ones((1, npix), dtype=np.float64))
    psf_dia = ext.lcs[0]["psf_dia"]
    for tdx in range(ext.nt):
        ext.draw_scene(frame_index=tdx, offset=(ext.prf_drow[tdx], ext.prf_dcol[tdx]))
        mean_mod = getattr(ext, "scene_model_sparse", sparse.csr_matrix(ext.scene_model))
        t_vec = mean_mod[[0]]
        dia_mod = sparse.vstack([t_vec, ones_row]).tocsr()
        valid_k = (
            ext.pixel_mask[tdx]
            & np.isfinite(ext.diff_flux[tdx])
            & np.isfinite(ext.flux_err[tdx])
            & (ext.flux_err[tdx] > 0)
        )
        w_ref, werr_ref = solve_linear_model(
            dia_mod.T,
            y=ext.diff_flux[tdx],
            y_err=ext.flux_err[tdx],
            errors=True,
            k=valid_k,
            method="cholesky",
        )
        assert np.isclose(psf_dia["flux"][tdx], w_ref[0] + psf_dia["ref_flux"], rtol=1e-10, atol=1e-10)
        assert np.isclose(psf_dia["flux_err"][tdx], werr_ref[0], rtol=1e-10, atol=1e-10)

    # 3. Also test fit_dia_bkg=False (1x1 analytical branch) vs solve_linear_model
    ext.fit_prf_photometry(
        targets=[0],
        model_bkg=True,
        do_aperture=False,
        fit_offsets=True,
        do_dia=True,
        dia_oversampling=3,
        dia_lambda_smooth=0.1,
        dia_oot_mask=oot_mask,
        fit_dia_bkg=False,
    )
    psf_dia_nobkg = ext.lcs[0]["psf_dia"]
    for tdx in range(ext.nt):
        ext.draw_scene(frame_index=tdx, offset=(ext.prf_drow[tdx], ext.prf_dcol[tdx]))
        mean_mod = getattr(ext, "scene_model_sparse", sparse.csr_matrix(ext.scene_model))
        t_vec = mean_mod[[0]]
        valid_k = (
            ext.pixel_mask[tdx]
            & np.isfinite(ext.diff_flux[tdx])
            & np.isfinite(ext.flux_err[tdx])
            & (ext.flux_err[tdx] > 0)
        )
        w_ref, werr_ref = solve_linear_model(
            t_vec.T,
            y=ext.diff_flux[tdx],
            y_err=ext.flux_err[tdx],
            errors=True,
            k=valid_k,
            method="cholesky",
        )
        assert np.isclose(psf_dia_nobkg["flux"][tdx], w_ref[0] + psf_dia_nobkg["ref_flux"], rtol=1e-10, atol=1e-10)
        assert np.isclose(psf_dia_nobkg["flux_err"][tdx], werr_ref[0], rtol=1e-10, atol=1e-10)


def test_plot_diagnostics_5x3_layout_direct_and_dia(tmp_path):
    """Verify plot_diagnostics creates a valid 5x3 PNG with DQ bitmask, DIA panels, and relative time."""
    from roman_lcs.scripts.extract_lightcurve import plot_diagnostics

    ext = _build_dithered_dia_extractor(nt=16, transit_slice=slice(6, 10), transit_depth=-200.0)
    # Add catalog magnitudes F087 and flux fallback F213 to verify metadata formatting
    ext.sources["f087_mag"] = [18.5, 17.8]
    ext.sources["f213_flux"] = [650.0, 1200.0]

    # Case 1: With DIA + explicit bitmask dq_3d
    ext.fit_prf_photometry(
        targets=[0],
        model_bkg=True,
        do_aperture=True,
        aperture_radius=3,
        fit_offsets=True,
        do_dia=True,
        dia_oversampling=3,
        dia_lambda_smooth=0.1,
    )
    assert hasattr(ext, "dia_model_cube")
    assert ext.dia_model_cube.shape == (16, 25, 25)

    from unittest.mock import patch

    from roman_lcs.scripts import extract_lightcurve as el_mod

    dq_cube = np.zeros((16, 25, 25), dtype=np.int32)
    dq_cube[:, 4, 4] = 513  # non-zero bitmask
    png_dia = tmp_path / "diag_dia.png"
    with patch.object(el_mod, "plot_img_aperture", wraps=el_mod.plot_img_aperture) as mock_pia:
        plot_diagnostics(
            extractor=ext,
            target_idx=0,
            epsf_model=ext.prf_model.epsf,
            output_png=str(png_dia),
            dq_3d=dq_cube,
            random_seed=7,
        )
        assert mock_pia.call_count == 1
        call_kw = mock_pia.call_args.kwargs
        assert call_kw["aperture_mask"] is not None
        assert call_kw["aperture_mask"].shape == (25, 25)
    assert png_dia.is_file() and png_dia.stat().st_size > 10_000

    # Case 2: Direct-only (do_dia=False) without explicit dq_3d
    ext_nodia = _build_dithered_dia_extractor(nt=12, transit_slice=slice(4, 7), transit_depth=-150.0)
    ext_nodia.fit_prf_photometry(
        targets=[0],
        model_bkg=True,
        do_aperture=True,
        aperture_radius=3,
        fit_offsets=False,
        do_dia=False,
    )
    png_nodia = tmp_path / "diag_direct_only.png"
    plot_diagnostics(
        extractor=ext_nodia,
        target_idx=0,
        epsf_model=ext_nodia.prf_model.epsf,
        output_png=str(png_nodia),
        random_seed=3,
    )
    assert png_nodia.is_file() and png_nodia.stat().st_size > 10_000


def test_coerce_mid_time_to_jd_handles_mixed_types_and_nans():
    """Mixed Time objects, NaNs from failed cutouts, floats, and strings coerce to float64 JD."""
    import pytest
    from astropy.time import Time

    from roman_lcs.utils import coerce_mid_time_to_jd

    t0 = Time("2027-01-15T12:00:00", format="isot", scale="utc")
    t1 = Time(2461421.25, format="jd")

    mixed_series = pd.Series([t0, np.nan, None, float(t1.jd), "2027-01-16T00:00:00"], dtype=object)
    jds = coerce_mid_time_to_jd(mixed_series)
    assert jds.dtype == np.float64
    assert jds.shape == (5,)
    assert np.isclose(jds[0], t0.jd)
    assert np.isnan(jds[1])
    assert np.isnan(jds[2])
    assert np.isclose(jds[3], t1.jd)
    assert np.isclose(jds[4], Time("2027-01-16T00:00:00").jd)

    # Vector Time and numeric fast paths
    vec_jds = coerce_mid_time_to_jd(Time([t0.jd, t1.jd], format="jd"))
    assert vec_jds.dtype == np.float64
    assert np.allclose(vec_jds, [t0.jd, t1.jd])

    float_jds = coerce_mid_time_to_jd(np.array([2461000.0, np.nan, 2461001.0]))
    assert float_jds.dtype == np.float64
    assert np.isnan(float_jds[1])

    with pytest.raises(TypeError):
        coerce_mid_time_to_jd([True, False])


def test_dia_photometry_accepts_astropy_time_object_array():
    """Passing an object array of astropy Time instances to LCExtractor works in DIA mode."""
    from astropy.time import Time

    ext = _build_dithered_dia_extractor(nt=12, transit_slice=slice(4, 7), transit_depth=-200.0)
    time_objs = np.array([Time(t, format="jd") for t in ext.time], dtype=object)
    ext_with_time_objs = LCExtractor(
        time=time_objs,
        flux=ext.flux_3d,
        flux_err=ext.flux_err_3d,
        ra=ext.ra_3d,
        dec=ext.dec_3d,
        sources=ext.sources.copy(),
        column=ext.column_3d,
        row=ext.row_3d,
        cadenceno=ext.cadenceno,
        wcs=ext.WCSs,
        meta=ext.meta,
        sources_flux_column="flux",
        sources_mag_column="F146",
    )
    ext_with_time_objs.prf_model = ext.prf_model
    assert ext_with_time_objs.time.dtype == np.float64

    # Simulate direct post-init assignment of Time objects to self.time as well
    ext_with_time_objs.time = time_objs
    ext_with_time_objs.fit_prf_photometry(
        targets=[0],
        model_bkg=True,
        fit_offsets=True,
        do_dia=True,
        dia_oversampling=3,
        dia_lambda_smooth=0.1,
    )
    assert hasattr(ext_with_time_objs, "dia_model_cube")

