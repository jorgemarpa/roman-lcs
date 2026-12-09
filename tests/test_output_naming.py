"""Tests for standardized TRExS Roman WFI output naming, metadata headers, and discovery."""

import os
import sys
from unittest.mock import patch

import astropy.io.fits as fits
import numpy as np
import pandas as pd
import pytest

from roman_lcs.io import write_lightcurve_fits
from roman_lcs.scripts import extract_batch_lightcurves as ebl
from roman_lcs.scripts.extract_lightcurve import (
    build_output_filename,
    extract_exec_plan_from_asdf_names,
    format_coord_id,
    format_source_id_tag,
    resolve_catalog_target_id,
)


def test_format_coord_id_and_source_id_tag():
    assert format_coord_id(250.2756319, 36.4609558) == "J164106.15+362739.4"
    assert format_coord_id(10.0, -0.5) == "J004000.00-003000.0"

    assert format_source_id_tag("ROMAN J164106.15+362739.4", 250.2756319, 36.4609558) == "J164106.15+362739.4"
    assert format_source_id_tag("ROMAN_J164123.02+363041.0a", 250.345925, 36.511393) == "J164123.02+363041.0a"
    assert format_source_id_tag("J164106.15+362739.4", 250.2756319, 36.4609558) == "J164106.15+362739.4"
    assert format_source_id_tag(None, 250.2756319, 36.4609558) == "J164106.15+362739.4"
    assert format_source_id_tag("SOURCE_000001", 250.2756319, 36.4609558) == "J164106.15+362739.4"


def test_build_output_filename_formats():
    lc = build_output_filename(
        pid=1055,
        detector=2,
        filter_name="f146",
        ra=250.2756319,
        dec=36.4609558,
        source_id="ROMAN J164106.15+362739.4",
        file_type="lc",
    )
    fig = build_output_filename(
        pid="01055",
        detector="SCA02",
        filter_name="F146",
        ra=250.2756319,
        dec=36.4609558,
        source_id="ROMAN_J164106.15+362739.4",
        file_type="fig",
    )
    log = build_output_filename(
        pid=1055,
        detector="WFI02",
        filter_name="f146",
        ra=250.2756319,
        dec=36.4609558,
        source_id=None,
        file_type="log",
    )

    assert lc == "trexs_roman_wfi_pid1055_wfi02_F146_J164106.15+362739.4_lc.fits"
    assert fig == "trexs_roman_wfi_pid1055_wfi02_F146_J164106.15+362739.4_fig.png"
    assert log == "trexs_roman_wfi_pid1055_wfi02_F146_J164106.15+362739.4_log.log"

    with pytest.raises(ValueError, match="Unsupported file_type"):
        build_output_filename(1055, 2, "F146", 250.0, 36.0, file_type="txt")


def test_extract_exec_plan_and_catalog_target_id():
    assert (
        extract_exec_plan_from_asdf_names(
            [
                "/data/l2/r0105501001001004001_0001_wfi02_f146_cal.asdf",
                "s3://bucket/r0105501001001004002_0002_wfi02_f146_cal.asdf",
            ]
        )
        == 1
    )
    assert (
        extract_exec_plan_from_asdf_names(
            [
                "r0105501001001004001_0001_wfi02_f146_cal.asdf",
                "r0105502001001004001_0001_wfi02_f146_cal.asdf",
            ]
        )
        == "1,2"
    )
    assert extract_exec_plan_from_asdf_names(["custom_image.asdf"]) is None

    df = pd.DataFrame(
        {
            "roman_source_id": ["ROMAN J164106.15+362739.4", np.nan],
            "source_id": ["ALT_1", "ALT_2"],
        }
    )
    assert resolve_catalog_target_id(df, 0) == "ROMAN J164106.15+362739.4"
    assert resolve_catalog_target_id(df, 1) == "ALT_2"
    assert resolve_catalog_target_id(pd.DataFrame({"ra": [250.0]}), 0) is None


def test_primary_header_metadata_propagation(tmp_path):
    t = np.linspace(60000.0, 60001.0, 5)
    lcs = {
        "psf": {
            "time": t,
            "flux": np.full(5, 100.0),
            "flux_err": np.full(5, 1.0),
            "chi2": np.ones(5),
            "quality": np.zeros(5, dtype=np.int32),
            "drow": np.zeros(5),
            "dcol": np.zeros(5),
            "fit_flag": np.zeros(5, dtype=np.int32),
        }
    }
    out_fits = tmp_path / "hdr_test_lc.fits"
    meta = {
        "MISSION": "Roman",
        "INSTRUME": "WFI",
        "PID": 1055,
        "EXECPLAN": 1,
        "DETECTOR": "WFI02",
        "FILTER": "F146",
        "TARGETID": "ROMAN J164106.15+362739.4",
        "RA_OBJ": 250.2756319,
        "DEC_OBJ": 36.4609558,
        "CATPATH": "/some/dir/01055_sca02_clean_export.csv",
    }
    write_lightcurve_fits(lcs, output_path=str(out_fits), meta=meta)
    with fits.open(out_fits) as hdul:
        hdr = hdul[0].header
        assert hdr["MISSION"] == "Roman"
        assert hdr["INSTRUME"] == "WFI"
        assert hdr["PID"] == 1055
        assert hdr["EXECPLAN"] == 1
        assert hdr["SCA"] == 2
        assert hdr["DETECTOR"] == "WFI02"
        assert hdr["FILTER"] == "F146"
        assert hdr["TARGETID"] == "ROMAN J164106.15+362739.4"
        assert np.isclose(hdr["RA_OBJ"], 250.2756319)
        assert np.isclose(hdr["DEC_OBJ"], 36.4609558)
        assert hdr["CATFILE"] == "01055_sca02_clean_export.csv"


def test_batch_skip_check_uses_new_pattern_only(tmp_path):
    """Existing files are only skipped under the new TRExS source_id pattern."""
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "out"
    log_dir = tmp_path / "logs"
    fig_dir = tmp_path / "figs"
    out_dir.mkdir()

    targets_file = tmp_path / "targets_batch0001.txt"
    targets_file.write_text(
        "250.100000 36.200000 25 0 ROMAN_J164024.00+361200.0\n"
        "250.300000 36.400000 25 0 ROMAN_J164112.00+362400.0\n"
        "250.500000 36.600000 25 0 ROMAN_J164200.00+363600.0\n"
    )

    # Legacy filenames that must NOT be skipped
    (out_dir / "ROMAN_J164024.00+361200.0_lc.fits").write_bytes(b"legacy1")
    (out_dir / "roman_wfi_pid1055_wfi02_F146_ra250.30000_dec36.40000_lc.fits").write_bytes(b"legacy2")
    (out_dir / "trexs_roman_wfi_pid1055_wfi02_F146_ra250.30000_dec36.40000_lc.fits").write_bytes(b"legacy3")

    # New TRExS file that MUST be skipped
    new_name = build_output_filename(
        1055, 2, "F146", 250.500000, 36.600000, source_id="ROMAN_J164200.00+363600.0", file_type="lc"
    )
    (out_dir / new_name).write_bytes(b"new_trexs")

    with patch.object(ebl, "find_l2_files", side_effect=RuntimeError("REACHED_EXTRACTION")) as mock_l2:
        with pytest.raises(RuntimeError, match="REACHED_EXTRACTION"):
            ebl.extract_batch_lightcurves(
                targets_file=str(targets_file),
                pid=1055,
                filter_name="F146",
                detector=2,
                data_dir=str(data_dir),
                output_dir=str(out_dir),
                log_dir=str(log_dir),
                figure_dir=str(fig_dir),
            )
        mock_l2.assert_called_once()

    # Now create new-pattern files for all remaining targets -> skips cleanly
    (
        out_dir
        / build_output_filename(
            1055, 2, "F146", 250.100000, 36.200000, source_id="ROMAN_J164024.00+361200.0", file_type="lc"
        )
    ).write_bytes(b"new1")
    (
        out_dir
        / build_output_filename(
            1055, 2, "F146", 250.300000, 36.400000, source_id="ROMAN_J164112.00+362400.0", file_type="lc"
        )
    ).write_bytes(b"new2")
    with patch.object(ebl, "find_l2_files", side_effect=AssertionError("Should have skipped all")) as mock_l2:
        ebl.extract_batch_lightcurves(
            targets_file=str(targets_file),
            pid=1055,
            filter_name="F146",
            detector=2,
            data_dir=str(data_dir),
            output_dir=str(out_dir),
            log_dir=str(log_dir),
            figure_dir=str(fig_dir),
        )
        mock_l2.assert_not_called()


def _write_minimal_lc_fits(path, target_id, ra, dec):
    pri = fits.PrimaryHDU()
    pri.header["MISSION"] = "Roman"
    pri.header["INSTRUME"] = "WFI"
    pri.header["EXECPLAN"] = 1
    pri.header["SCA"] = 2
    pri.header["FILTER"] = "F146"
    pri.header["CATFILE"] = "cat.csv"
    pri.header["TARGETID"] = target_id
    pri.header["RA_OBJ"] = ra
    pri.header["DEC_OBJ"] = dec
    pri.header["NTIMES"] = 2

    cols = fits.ColDefs([
        fits.Column(name="TIME", format="D", array=np.array([60000.0, 60001.0])),
        fits.Column(name="CADENCENO", format="K", array=np.array([1, 2])),
        fits.Column(name="PSF_FLUX", format="D", array=np.array([100.0, 101.0])),
        fits.Column(name="PSF_CHI2", format="D", array=np.array([1.0, 1.1])),
        fits.Column(name="PSF_FIT_FLAG", format="J", array=np.array([0, 0])),
        fits.Column(name="PSF_QUALITY", format="J", array=np.array([0, 0])),
        fits.Column(name="PSF_DROW", format="D", array=np.array([0.01, -0.01])),
        fits.Column(name="PSF_DCOL", format="D", array=np.array([0.02, -0.02])),
        fits.Column(name="AP_SNR_FLUX", format="D", array=np.array([98.0, 99.0])),
        fits.Column(name="AP_SNR_CROWDSAP", format="D", array=np.array([0.95, 0.95])),
        fits.Column(name="AP_SNR_FLFRCSAP", format="D", array=np.array([0.85, 0.85])),
        fits.Column(name="AP_SNR_QUALITY", format="J", array=np.array([0, 0])),
        fits.Column(name="AP_ISO_FLUX", format="D", array=np.array([97.0, 98.0])),
        fits.Column(name="AP_ISO_CROWDSAP", format="D", array=np.array([0.94, 0.94])),
        fits.Column(name="AP_ISO_FLFRCSAP", format="D", array=np.array([0.84, 0.84])),
        fits.Column(name="AP_ISO_QUALITY", format="J", array=np.array([0, 0])),
        fits.Column(name="AP_3PIX_FLUX", format="D", array=np.array([99.0, 100.0])),
        fits.Column(name="AP_3PIX_CROWDSAP", format="D", array=np.array([0.96, 0.96])),
        fits.Column(name="AP_3PIX_FLFRCSAP", format="D", array=np.array([0.90, 0.90])),
        fits.Column(name="AP_3PIX_QUALITY", format="J", array=np.array([0, 0])),
    ])
    tbl = fits.BinTableHDU.from_columns(cols)
    fits.HDUList([pri, tbl]).writeto(path, overwrite=True)


def test_summary_script_adopts_trexs_source_id_naming_only(tmp_path):
    """process_lightcurve_summary ingests new source_id filenames and skips old ra/dec/tid filenames."""
    pipeline_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "pipeline"))
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    import process_lightcurve_summary as pls

    lc_dir = tmp_path / "lcs" / "batch0001"
    lc_dir.mkdir(parents=True)
    out_dir = tmp_path / "summary_out"
    cat_path = tmp_path / "cat.csv"

    pd.DataFrame(
        {
            "roman_source_id": [
                "ROMAN J164024.00+361200.0",
                "ROMAN J164048.00+361200.0",
                "ROMAN J164112.00+361800.0",
                "ROMAN J164106.15+362739.4",
            ],
            "ra": [250.1, 250.2, 250.3, 250.2756319],
            "dec": [36.2, 36.2, 36.3, 36.4609558],
            "f146_mag": [18.0, 18.2, 18.5, 19.0],
            "f146_mag_err": [0.01, 0.01, 0.01, 0.01],
            "clean": [1, 1, 1, 1],
            "gaia_g": [18.0, 18.2, 18.5, 19.0],
            "gaia_bp": [18.2, 18.4, 18.7, 19.2],
            "gaia_rp": [17.8, 18.0, 18.3, 18.8],
        }
    ).to_csv(cat_path, index=False)

    # Legacy filenames (must all be ignored)
    _write_minimal_lc_fits(lc_dir / "ROMAN_J164024.00+361200.0_lc.fits", "ROMAN J164024.00+361200.0", 250.1, 36.2)
    _write_minimal_lc_fits(
        lc_dir / "roman_wfi_pid1055_wfi02_F146_ra250.20000_dec36.20000_lc.fits",
        "ROMAN J164048.00+361200.0",
        250.2,
        36.2,
    )
    _write_minimal_lc_fits(
        lc_dir / "trexs_roman_wfi_pid1055_wfi02_F146_ra250.30000_dec36.30000_lc.fits",
        "ROMAN J164112.00+361800.0",
        250.3,
        36.3,
    )

    # New source_id filename (must be ingested)
    new_fname = build_output_filename(
        1055,
        2,
        "F146",
        250.2756319,
        36.4609558,
        source_id="ROMAN J164106.15+362739.4",
        file_type="lc",
    )
    _write_minimal_lc_fits(lc_dir / new_fname, "ROMAN J164106.15+362739.4", 250.2756319, 36.4609558)

    with patch.object(
        sys,
        "argv",
        [
            "process_lightcurve_summary.py",
            "--pid",
            "1055",
            "--sca",
            "2",
            "--lc-dir",
            str(tmp_path / "lcs"),
            "--catalog",
            str(cat_path),
            "--output-dir",
            str(out_dir),
            "--workers",
            "1",
        ],
    ):
        pls.main()

    summary_df = pd.read_parquet(out_dir / "romcom_pid01055_sca02_lcs_summary.parquet")
    assert list(summary_df["filename"]) == [new_fname]
    assert list(summary_df["target_id"]) == ["ROMAN J164106.15+362739.4"]
    assert list(summary_df["exec_plan"]) == [1]
    assert list(summary_df["sca"]) == [2]
    assert list(summary_df["catfile"]) == ["cat.csv"]


def test_extract_lightcurve_defines_pid_dir_for_plot(tmp_path):
    from contextlib import contextmanager
    from unittest.mock import MagicMock, patch

    from astropy.time import Time

    from roman_lcs.scripts import extract_lightcurve as el

    class _DummyWCS:
        def world_to_pixel(self, coords):
            n = len(coords)
            return np.full(n, 5.0), np.full(n, 5.0)

        def pixel_to_world(self, x, y):
            class _C:
                ra = type("_V", (), {"deg": np.full_like(x, 250.35, dtype=float)})()
                dec = type("_V", (), {"deg": np.full_like(x, 36.49, dtype=float)})()
            return _C()

    cat_df = pd.DataFrame({
        "source_id": ["ROMAN J164125.56+362932.9"],
        "ra": [250.3565],
        "dec": [36.4925],
        "f146_ab_mag": [20.9],
        "f146_flux": [232.0],
    })
    cat_df.attrs["catalog_path"] = str(tmp_path / "cat.csv")

    cube = np.ones((3, 2, 11, 11), dtype=np.float64)
    meta_df = pd.DataFrame({
        "mid_time": [Time(2461315.5, format="jd"), Time(2461315.6, format="jd")],
        "in_bounds": [True, True],
        "input_position_original": [(10.0, 10.0), (10.0, 10.0)],
        "input_position_cutout": [(5.0, 5.0), (5.0, 5.0)],
    })
    gwcs_list = [_DummyWCS(), _DummyWCS()]

    @contextmanager
    def _fake_open_asdf(path, mission=None):
        yield {"roman": {"meta": {"photometry": {"conversion_megajanskys": 0.21, "pixel_area": 2.72e-13}}}}

    mock_extractor = MagicMock()
    out_lc_dir = tmp_path / "out_lc"
    pid_root = tmp_path / "pid01055"
    pid_root.mkdir(parents=True)

    with (
        patch.object(el, "find_l2_files", return_value=["r0105501001001004001_0001_wfi02_f146_cal.asdf"]),
        patch.object(el, "_get_default_mission", return_value=MagicMock()),
        patch.object(el, "_open_asdf", side_effect=_fake_open_asdf),
        patch.object(el, "load_catalog", return_value=cat_df),
        patch.object(el, "make_cutout", return_value=([cube], [meta_df], [gwcs_list])),
        patch.object(el, "find_epsf_path", return_value=str(tmp_path / "epsf.fits")),
        patch.object(el, "load_epsf", return_value=(MagicMock(), None)),
        patch.object(el, "LCExtractor", return_value=mock_extractor),
        patch.object(el, "plot_diagnostics") as mock_plot,
    ):
        out_path = el.extract_lightcurve(
            ra=250.3565,
            dec=36.4925,
            pid=1055,
            filter_name="F146",
            detector=2,
            cutout_size=11,
            output_dir=str(out_lc_dir),
            plot=True,
            data_dir=str(tmp_path),
        )

    assert out_path.startswith(str(out_lc_dir))
    mock_plot.assert_called_once()
    assert mock_plot.call_args.kwargs["output_png"].startswith(str(pid_root / "figures" / "sca02"))


def test_find_l2_files_loads_precomputed_l2_prodlists_and_filters_plan(tmp_path):
    """find_l2_files loads l2_prodlists CSV/Parquet and filters by execution_plan without querying MAST."""
    from unittest.mock import patch

    import pandas as pd

    from roman_lcs.scripts import extract_lightcurve as el

    prod_dir = tmp_path / "pid01055" / "l2_prodlists"
    prod_dir.mkdir(parents=True)
    csv_path = prod_dir / "products_l2_pid01055_wfi02_f146.csv"
    pd.DataFrame(
        {
            "filename": [
                "r0105501001001004001_0001_wfi02_f146_cal.asdf",
                "r0105502001001007001_0001_wfi02_f146_cal.asdf",
            ],
            "execution_plan": [1, 2],
        }
    ).to_csv(csv_path, index=False)

    with patch.object(el, "query_mast_files", side_effect=AssertionError("Should not query MAST")):
        files_ep1 = el.find_l2_files(
            pid=1055, detector_int=2, filter_name="F146", data_dir=str(tmp_path), execution_plan=1, force_mast=True
        )
        files_ep2 = el.find_l2_files(
            pid=1055, detector_int=2, filter_name="F146", data_dir=str(tmp_path), execution_plan=2, force_mast=False
        )

    assert files_ep1 == ["r0105501001001004001_0001_wfi02_f146_cal.asdf"]
    assert files_ep2 == ["r0105502001001007001_0001_wfi02_f146_cal.asdf"]
