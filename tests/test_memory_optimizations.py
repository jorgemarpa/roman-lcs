import numpy as np
import pandas as pd
from astropy.wcs import WCS
from photutils.psf import ImagePSF

from roman_lcs.scripts.extract_batch_lightcurves import (
    _init_batch_worker,
    _process_single_target_worker,
    _slice_catalog_for_target,
)


def test_slice_catalog_for_target_ra_wrap():
    """Pre-slicing selects sources in sky box around target, handling RA 0/360 wrap."""
    cat_df = pd.DataFrame(
        {
            "ra": [359.9995, 0.0005, 180.0, 0.0002],
            "dec": [10.0, 10.0005, 10.0, 10.0],
            "f146_flux": [100.0, 200.0, 300.0, -5.0],
        }
    )
    cat_ra = cat_df["ra"].to_numpy(dtype=np.float64)
    cat_dec = cat_df["dec"].to_numpy(dtype=np.float64)
    cat_valid = np.isfinite(cat_df["f146_flux"].to_numpy()) & (cat_df["f146_flux"].to_numpy() > 0)

    sliced = _slice_catalog_for_target(
        cat_df, cat_ra, cat_dec, cat_valid, ra=0.0, dec=10.0, cutout_size=25
    )
    assert list(sliced["ra"]) == [359.9995, 0.0005]


def test_worker_native_dtypes_and_shared_epsf(tmp_path):
    """Worker accepts 4-tuple (f32, f16, u32, f16) cube, shared ePSF initializer, and DIA."""
    nt, ny, nx = 8, 15, 15
    yy, xx = np.mgrid[0:15, 0:15]
    psf_2d = np.exp(-0.5 * (((xx - 7.0) ** 2 + (yy - 7.0) ** 2) / 1.5 ** 2))
    psf_2d /= psf_2d.sum()
    epsf_model = ImagePSF(psf_2d, oversampling=1)

    _init_batch_worker(epsf_model)

    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [8.0, 8.0]
    wcs.wcs.cdelt = [-0.11 / 3600.0, 0.11 / 3600.0]
    wcs.wcs.crval = [250.35, 36.49]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    class FakeGWCS:
        def world_to_pixel(self, coords):
            return wcs.world_to_pixel(coords)

        def pixel_to_world(self, x, y):
            return wcs.pixel_to_world(x, y)

    flx = np.broadcast_to((1000.0 * psf_2d + 5.0).astype(np.float32), (nt, ny, nx)).copy()
    err = np.full((nt, ny, nx), 2.0, dtype=np.float16)
    dq = np.zeros((nt, ny, nx), dtype=np.uint32)
    dumo = np.full((nt, ny, nx), 0.1, dtype=np.float16)
    cube = (flx, err, dq, dumo)

    meta_df = pd.DataFrame(
        {
            "in_bounds": [True] * nt,
            "mid_time": np.linspace(2461315.0, 2461315.1, nt),
            "input_position_original": [(50.0, 50.0)] * nt,
            "input_position_cutout": [(7.0, 7.0)] * nt,
        }
    )
    cat_df = pd.DataFrame(
        {
            "source_id": ["ROMAN_J164124.00+362924.0"],
            "ra": [250.35],
            "dec": [36.49],
            "f146_flux": [1000.0],
            "f146_ab_mag": [19.0],
        }
    )

    out_fits = str(tmp_path / "test_lc.fits")
    out_log = str(tmp_path / "test_lc.log")
    out_fig = str(tmp_path / "test_lc.png")

    bundle = {
        "target_id": "ROMAN_J164124.00+362924.0",
        "ra": 250.35,
        "dec": 36.49,
        "cutout_size": 15,
        "plot_flag": 0,
        "cube": cube,
        "meta_df": meta_df,
        "gwcs_list": [FakeGWCS() for _ in range(nt)],
        "cat_df": cat_df,
        "flux_col": "f146_flux",
        "mag_col": "f146_ab_mag",
        "model_bkg": True,
        "fit_offsets": False,
        "do_dia": True,
        "aperture_radii": [3.0],
        "meta_base": {"MISSION": "Roman", "PID": 1055, "SCA": 2, "FILTER": "F146"},
        "output_fits_path": out_fits,
        "log_file_path": out_log,
        "figure_path": out_fig,
    }

    try:
        res = _process_single_target_worker(bundle)
    finally:
        _init_batch_worker(None)

    assert res["status"] == "success"
    assert res["nt"] == nt
