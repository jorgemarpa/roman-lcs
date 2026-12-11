import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from photutils.psf import ImagePSF
from roman_epsf import ROMAN_DQ_FLAGS

from roman_lcs import LCExtractor, PhotutilsPSFAdapter
from roman_lcs.io import read_lightcurve_fits, write_lightcurve_fits
from roman_lcs.scripts import extract_batch_lightcurves as batch_mod
from roman_lcs.scripts import extract_lightcurve as single_mod


def _make_dumo_extractor(dq_mask="soft"):
    nt, ny, nx = 8, 15, 15
    yy, xx = np.mgrid[0:15, 0:15]
    psf_2d = np.exp(-0.5 * (((xx - 7.0) ** 2 + (yy - 7.0) ** 2) / 1.5 ** 2))
    psf_2d /= psf_2d.sum()

    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [8.0, 8.0]
    wcs.wcs.cdelt = [-0.11 / 3600.0, 0.11 / 3600.0]
    wcs.wcs.crval = [250.35, 36.49]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    col_grid = np.broadcast_to(np.arange(nx, dtype=np.float64)[None, :], (nt, ny, nx)).copy()
    row_grid = np.broadcast_to(np.arange(ny, dtype=np.float64)[:, None], (nt, ny, nx)).copy()
    sky = wcs.pixel_to_world(col_grid, row_grid)

    # Optimal data has -200 DN/s bias; dumo restores +200 DN/s to recover 1000 DN/s uniform flux
    data_3d = np.broadcast_to((800.0 * psf_2d + 5.0).astype(np.float32), (nt, ny, nx)).copy()
    dumo_3d = np.broadcast_to((200.0 * psf_2d).astype(np.float16), (nt, ny, nx)).copy()
    err_3d = np.full((nt, ny, nx), 2.0, dtype=np.float16)
    dq_3d = np.zeros((nt, ny, nx), dtype=np.uint32)

    # Inject a cosmic-ray jump at pixel (7, 7) on frame 2 flagged with JUMP_DET
    dq_3d[2, 7, 7] = ROMAN_DQ_FLAGS["JUMP_DET"]
    data_3d[2, 7, 7] = 50000.0
    dumo_3d[2, 7, 7] = 10000.0

    # Inject a PERSISTENCE pixel at (7, 8) on frame 3 (flagged only by "hard", not "soft")
    dq_3d[3, 7, 8] = ROMAN_DQ_FLAGS["PERSISTENCE"]

    sources = pd.DataFrame(
        {
            "roman_source_id": ["ROMAN_J164124.00+362924.0"],
            "ra": [250.35],
            "dec": [36.49],
            "f146_flux": [1000.0],
            "f146_ab_mag": [19.0],
        }
    )

    ext = LCExtractor(
        time=np.linspace(2461315.0, 2461315.1, nt),
        flux=data_3d,
        flux_err=err_3d,
        ra=sky.ra.deg,
        dec=sky.dec.deg,
        sources=sources,
        column=col_grid,
        row=row_grid,
        wcs=[wcs for _ in range(nt)],
        meta={"MISSION": "Roman", "PID": 1055, "SCA": 2, "FILTER": "F146"},
        sources_flux_column="f146_flux",
        sources_mag_column="f146_ab_mag",
        dithered=True,
        dq=dq_3d,
        dumo=dumo_3d,
        dq_mask=dq_mask,
    )
    ext.prf_model = PhotutilsPSFAdapter(ImagePSF(psf_2d, oversampling=1))
    return ext


def test_dq_mask_modes_in_lcextractor():
    ext_soft = _make_dumo_extractor(dq_mask="soft")
    pm_soft = ext_soft.pixel_mask.reshape((8, 15, 15))
    assert not pm_soft[2, 7, 7]  # JUMP_DET masked in soft
    assert pm_soft[3, 7, 8]      # PERSISTENCE not masked in soft

    ext_hard = _make_dumo_extractor(dq_mask="hard")
    pm_hard = ext_hard.pixel_mask.reshape((8, 15, 15))
    assert not pm_hard[2, 7, 7]
    assert not pm_hard[3, 7, 8]  # PERSISTENCE masked in hard


def test_use_dumo_dual_extraction_and_fits_roundtrip(tmp_path):
    ext = _make_dumo_extractor(dq_mask="soft")
    ext.fit_prf_photometry(
        targets=[0],
        model_bkg=True,
        do_aperture=True,
        aperture_radius=[3.0],
        fit_offsets=False,
        do_dia=True,
        dia_oversampling=2,
        use_dumo=True,
    )

    lcs = ext.lcs[0]
    for key in ("psf", "psf_dia", "aperture_3pix", "aperture_3pix_dia", "dumo_psf", "dumo_psf_dia", "dumo_aperture_3pix", "dumo_aperture_3pix_dia"):
        assert key in lcs

    # Standard flux ~ 800 DN/s, DUMO flux ~ 1000 DN/s (with CR jump masked cleanly)
    assert np.isclose(np.nanmedian(lcs["psf"]["flux"]), 800.0, rtol=0.05)
    assert np.isclose(np.nanmedian(lcs["dumo_psf"]["flux"]), 1000.0, rtol=0.05)

    fits_path = tmp_path / "dumo_lc.fits"
    write_lightcurve_fits(lcs, str(fits_path), meta=ext.meta, cadenceno=ext.cadenceno)

    with fits.open(fits_path) as hdul:
        hdr = hdul[0].header
        assert hdr["USE_DUMO"] is True
        assert hdr["DQ_MODE"] == "soft"
        assert "CDPP_DPF" in hdr and "RMS_DPF" in hdr
        assert "CDPP_DPD" in hdr and "RMS_DPD" in hdr

    lcs_read, _ = read_lightcurve_fits(str(fits_path))
    assert "dumo_psf" in lcs_read
    assert "dumo_psf_dia" in lcs_read
    assert "dumo_aperture_3pix" in lcs_read
    assert np.allclose(lcs_read["dumo_psf"]["flux"], lcs["dumo_psf"]["flux"], rtol=1e-5)


def test_cli_use_dumo_flag_only(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["roman-lc-extract", "--ra", "250.35", "--dec", "36.49", "--pid", "1055", "--filter", "F146", "--detector", "2", "--use-dumo"],
    )
    assert single_mod.parse_args().use_dumo is True

    monkeypatch.setattr(
        sys,
        "argv",
        ["roman-lc-extract-batch", "-f", "targets.txt", "--pid", "1055", "--filter", "F146", "--detector", "2", "--use-dumo"],
    )
    assert batch_mod.parse_args().use_dumo is True
