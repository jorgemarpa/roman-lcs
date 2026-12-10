import sys
from types import SimpleNamespace

import numpy as np
from roman_epsf import load_crds_epsf

from roman_lcs import PhotutilsPSFAdapter
from roman_lcs.scripts import extract_batch_lightcurves as batch_mod
from roman_lcs.scripts import extract_lightcurve as single_mod


def test_cli_epsf_crds_flag_parsing(monkeypatch):
    """Both CLIs accept --epsf crds without extra CRDS flags."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "roman-lc-extract",
            "--ra", "250.35",
            "--dec", "36.49",
            "--pid", "1055",
            "--filter", "F146",
            "--detector", "2",
            "--epsf", "crds",
        ],
    )
    args_single = single_mod.parse_args()
    assert args_single.epsf == "crds"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "roman-lc-extract-batch",
            "-f", "targets.txt",
            "--pid", "1055",
            "--filter", "F146",
            "--detector", "2",
            "--epsf", "crds",
        ],
    )
    args_batch = batch_mod.parse_args()
    assert args_batch.epsf == "crds"


def test_crds_epsf_loads_into_photutils_psf_adapter():
    """Interpolated CRDS ImagePSF adapts cleanly into PhotutilsPSFAdapter fast spline path."""
    yy, xx = np.mgrid[0:15, 0:15]
    base = np.exp(-0.5 * (((xx - 7.0) ** 2 + (yy - 7.0) ** 2) / 2.0 ** 2))
    base /= base.sum()
    psf_5d = np.broadcast_to(base, (1, 1, 4, 15, 15)).copy()
    fake_ref = SimpleNamespace(
        psf=psf_5d,
        meta=SimpleNamespace(
            oversample=3,
            pixel_x=[0.0, 4088.0, 0.0, 4088.0],
            pixel_y=[0.0, 0.0, 4088.0, 4088.0],
            defocus=[0],
            spectral_type=["G2V"],
        ),
    )

    epsf_model, info = load_crds_epsf(fake_ref, position=(1200.0, 2400.0), gridded=False)
    adapter = PhotutilsPSFAdapter(epsf_model)
    assert info["source"] == "CRDS"
    assert adapter._has_fast_spline is True
    assert np.isfinite(adapter.prf_sum) and adapter.prf_sum > 0

    # Also verify parent pre-slice (GriddedPSFModel) -> worker 2D ImagePSF interpolation
    gridded_model, _ = load_crds_epsf(fake_ref, gridded=True)
    worker_epsf, _ = load_crds_epsf(gridded_model, position=(1200.0, 2400.0), gridded=False)
    worker_adapter = PhotutilsPSFAdapter(worker_epsf)
    assert worker_adapter._has_fast_spline is True
    assert np.allclose(worker_epsf.data, epsf_model.data)
