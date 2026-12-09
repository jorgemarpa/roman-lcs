"""Tests for the modular roman_lcs.catalog discovery, loading, and normalization layer."""

from pathlib import Path
from unittest.mock import patch

import astropy.table
import numpy as np
import pandas as pd
import pytest

from roman_lcs import (
    LCExtractor,
    convert_instmag_to_l2_flux,
    load_catalog,
    register_catalog_format,
)
from roman_lcs.catalog import parse_asdf_filename


def test_parse_asdf_filename():
    info = parse_asdf_filename("/data/r0105501001001004001_0001_wfi02_f146_cal.asdf")
    assert info["program_id"] == 1055
    assert info["execution_plan"] == 1
    assert info["pass_num"] == 1
    assert info["segment"] == 1
    assert info["observation"] == 4
    assert info["visit"] == 1
    assert info["detector_int"] == 2
    assert info["detector"] == "WFI02"
    assert info["filter_name"] == "F146"
    assert info["prefix"] == "r0105501001001004001_0001_wfi02_f146"


def test_load_csv_catalog_standard_columns(tmp_path):
    csv_path = tmp_path / "01055_sca02_clean_export.csv"
    pd.DataFrame(
        {
            "roman_source_id": ["ROMAN J164106.15+362739.4", "ROMAN J164123.00+363100.6"],
            "ra": [250.2756319, 250.345854],
            "dec": [36.4609558, 36.516857],
            "f087_mag": [23.715, 21.1],
            "f087_mag_err": [0.022, 0.011],
            "f146_mag": [23.340, 20.5],
            "f146_mag_err": [0.013, 0.008],
            "f213_mag": [23.435, np.nan],
            "f213_mag_err": [0.042, np.nan],
            "clean": [True, False],
        }
    ).to_csv(csv_path, index=False)

    phot_meta = {"conversion_megajanskys": 0.20976277, "pixel_area": 2.7199976e-13}
    df = load_catalog(csv_path, phot_meta=phot_meta)

    assert list(df.columns[:3]) == ["source_id", "ra", "dec"]
    assert "f146_ab_mag" in df.columns
    assert "f146_flux" in df.columns
    assert "f087_ab_mag" in df.columns
    assert "f087_flux" in df.columns
    assert "f213_ab_mag" in df.columns
    assert "clean" not in df.columns
    assert df["source_id"].tolist() == ["ROMAN J164106.15+362739.4", "ROMAN J164123.00+363100.6"]
    assert np.all(df["f146_flux"] > 0)
    assert df.attrs["catalog_file"] == "01055_sca02_clean_export.csv"
    assert df.attrs["catalog_format"] == "csv"

    df_extra = load_catalog(csv_path, keep_extra=True)
    assert "clean" in df_extra.columns


def test_load_l4_parquet_catalog_standard_columns(tmp_path):
    pq_path = tmp_path / "r0105501001001004001_0001_wfi02_f146_cat.parquet"
    pd.DataFrame(
        {
            "label": [1, 2],
            "ra": [250.2756319, 250.345854],
            "dec": [36.4609558, 36.516857],
            "psf_flux": [6750.9, 675.09],
            "psf_flux_err": [67.5, 13.5],
            "kron_abmag": [19.0, 21.5],
            "kron_abmag_err": [0.01, 0.03],
        }
    ).to_parquet(pq_path, index=False)

    phot_meta = {"conversion_megajanskys": 0.24039, "pixelarea_steradians": 2.808e-13}
    df = load_catalog(pq_path, phot_meta=phot_meta)

    assert df["source_id"].iloc[0] == "J164106.15+362739.4"
    assert np.allclose(df["f146_ab_mag"], [19.0, 21.5])
    assert "f146_flux" in df.columns
    assert np.all(df["f146_flux"] > 0)
    assert df["f146_flux"].iloc[0] > df["f146_flux"].iloc[1]


def test_load_xym_catalog_and_sentinel_masking(tmp_path):
    xym_path = tmp_path / "MATCHUP.MASTER.XYM"
    xym_path.write_text(
        "#  ref_xbar   xsig    ref_ybar   ysig    f146_mag  f146_sig  f213_mag  f213_sig  f087_mag  f087_sig  RA           Dec\n"
        "   189.0334   0.0464  51.6682    0.0376  -7.5443   0.0159    0.0000    9.0000    0.0000    9.0000    250.2756319  36.4609558\n"
        "   361.8796   0.0089  54.0367    0.0206  -6.9395   0.0216   -6.9525    0.0165   -6.9553    0.0291    250.3593050  36.5201238\n"
    )

    df = load_catalog(xym_path)
    assert df["source_id"].iloc[0] == "J164106.15+362739.4"
    assert np.isclose(df["ra"].iloc[0], 250.2756319)
    assert np.isclose(df["dec"].iloc[0], 36.4609558)
    assert np.isclose(df["f146_inst_mag"].iloc[0], -7.5443)
    assert np.isnan(df["f213_inst_mag"].iloc[0])
    assert np.isnan(df["f087_inst_mag"].iloc[0])
    assert np.isclose(df["f213_inst_mag"].iloc[1], -6.9525)
    assert np.isclose(df["f087_inst_mag"].iloc[1], -6.9553)
    from roman_lcs.utils import convert_instmag_to_abmag

    expected_ab0, expected_ab_err0 = convert_instmag_to_abmag(-7.5443, inst_mag_err=0.0159)
    assert "f146_ab_mag" in df.columns
    assert "f146_ab_mag_err" in df.columns
    assert np.isclose(df["f146_ab_mag"].iloc[0], expected_ab0)
    assert np.isclose(df["f146_ab_mag_err"].iloc[0], expected_ab_err0)
    assert np.isnan(df["f213_ab_mag"].iloc[0])
    assert np.isnan(df["f087_ab_mag"].iloc[0])
    assert "f146_flux" in df.columns
    assert "f146_flux_err" in df.columns
    assert np.isclose(df["f146_flux"].iloc[0], 10.0 ** (-0.4 * (-7.5443)))
    assert np.isclose(df["f146_flux_err"].iloc[0], df["f146_flux"].iloc[0] * (np.log(10.0) / 2.5) * 0.0159)
    assert np.isnan(df["f213_flux"].iloc[0])
    assert np.isnan(df["f087_flux"].iloc[0])
    assert np.isclose(df["f213_flux"].iloc[1], 10.0 ** (-0.4 * (-6.9525)))
    assert np.isclose(df["f087_flux"].iloc[1], 10.0 ** (-0.4 * (-6.9553)))


def test_convert_instmag_to_l2_flux_variants():
    f_scalar = convert_instmag_to_l2_flux(-7.5)
    assert isinstance(f_scalar, float)
    assert np.isclose(f_scalar, 1000.0)

    f_arr, err_arr = convert_instmag_to_l2_flux(
        np.array([-7.5, -5.0]),
        inst_mag_err=np.array([0.01, 0.02]),
    )
    assert np.allclose(f_arr, [1000.0, 100.0])
    assert np.allclose(err_arr, f_arr * (np.log(10.0) / 2.5) * np.array([0.01, 0.02]))

    # With AB zeropoint offset -> matches convert_abmag_to_l2_flux(inst_mag + zeropoint_ab)
    phot_meta = {"conversion_megajanskys": 0.20976277, "pixel_area": 2.7199976e-13}
    f_zp = convert_instmag_to_l2_flux(-7.5, zeropoint_ab=27.0, meta=phot_meta)
    from roman_lcs.utils import convert_abmag_to_l2_flux
    assert np.isclose(f_zp, convert_abmag_to_l2_flux(19.5, meta=phot_meta))


def test_convert_l2_flux_and_instmag_to_abmag():
    from roman_lcs import (
        convert_abmag_to_l2_flux,
        convert_instmag_to_abmag,
        convert_l2_flux_to_abmag,
    )

    phot_meta = {"conversion_megajanskys": 0.20976277, "pixel_area": 2.7199976e-13}

    # Exact round-trip: AB mag -> L2 flux (DN/s) -> AB mag
    ab_in = np.array([18.5, 21.25, 24.0])
    ab_err_in = np.array([0.01, 0.03, 0.10])
    flx, flx_err = convert_abmag_to_l2_flux(ab_in, ab_mag_err=ab_err_in, meta=phot_meta)
    ab_out, ab_err_out = convert_l2_flux_to_abmag(flx, flux_err_dn_s=flx_err, meta=phot_meta)
    assert np.allclose(ab_out, ab_in)
    assert np.allclose(ab_err_out, ab_err_in)

    # Non-positive flux yields NaN
    nan_mag = convert_l2_flux_to_abmag(0.0, meta=phot_meta)
    assert isinstance(nan_mag, float) and np.isnan(nan_mag)

    # Instrumental mag -> AB mag via L2 photometry metadata
    inst_in = -2.5 * np.log10(flx)
    ab_from_inst, err_from_inst = convert_instmag_to_abmag(
        inst_in, inst_mag_err=ab_err_in, meta=phot_meta
    )
    assert np.allclose(ab_from_inst, ab_in)
    assert np.allclose(err_from_inst, ab_err_in)

    # Instrumental mag -> AB mag via explicit zeropoint_ab (scalar + error)
    ab_zp, err_zp = convert_instmag_to_abmag(-7.5, inst_mag_err=0.02, zeropoint_ab=27.0)
    assert isinstance(ab_zp, float) and np.isclose(ab_zp, 19.5)
    assert isinstance(err_zp, float) and np.isclose(err_zp, 0.02)


def test_load_mast_l4_catalog_via_asdf_pattern():
    raw_l4 = pd.DataFrame(
        {
            "label": [10, 20],
            "ra": [250.2756319, 250.28],
            "dec": [36.4609558, 36.47],
            "psf_flux": [1000.0, 2000.0],
            "psf_flux_err": [10.0, 20.0],
            "kron_abmag": [21.4, 20.6],
        }
    )
    mock_products = astropy.table.Table(
        {
            "filename": [
                "roman/other_obs_wfi02_f146_cat.parquet",
                "roman/r0105501001001004001_0001_wfi02_f146_cat.parquet",
            ],
            "dataset": ["a", "b"],
        }
    )

    with (
        patch("roman_cuts.com.query.query_mast_files", return_value=(mock_products, None)) as mock_q,
        patch("roman_cuts.com.io.open_parquet", return_value=raw_l4) as mock_open,
    ):
        df = load_catalog(
            "mast",
            l2_files=["/local/r0105501001001004001_0001_wfi02_f146_cal.asdf"],
            mast_token="dummy-token",
            phot_meta={"conversion_megajanskys": 0.21, "pixel_area": 2.72e-13},
        )

    mock_q.assert_called_once()
    assert mock_q.call_args.kwargs["file_type"] == "l4"
    assert mock_q.call_args.kwargs["execution_plan"] == 1
    mock_open.assert_called_once_with(
        "roman/r0105501001001004001_0001_wfi02_f146_cat.parquet",
        token="dummy-token",
    )
    assert df.attrs["catalog_file"] == "r0105501001001004001_0001_wfi02_f146_cat.parquet"
    assert "f146_ab_mag" in df.columns
    assert "f146_flux" in df.columns


def test_register_custom_catalog_format(tmp_path):
    @register_catalog_format("custom_tsv_test")
    def _read_custom(source, **kwargs):
        raw = pd.DataFrame(
            {
                "source_id": ["CUSTOM_1"],
                "ra": [250.0],
                "dec": [36.0],
                "f146_flux": [1234.5],
            }
        )
        return raw, {"catalog_path": str(source), "catalog_file": "custom.tsv"}

    dummy = tmp_path / "custom.tsv"
    dummy.write_text("unused\n")
    df = load_catalog(dummy, format="custom_tsv_test")
    assert df["source_id"].tolist() == ["CUSTOM_1"]
    assert np.isclose(df["f146_flux"].iloc[0], 1234.5)


def test_generate_target_list_catalog_modes(tmp_path):
    import os
    import sys

    pipeline_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "pipeline"))
    if pipeline_dir not in sys.path:
        sys.path.insert(0, pipeline_dir)
    import generate_target_list as gtl

    with patch.object(sys, "argv", ["generate_target_list.py"]):
        args_def = gtl.parse_args()
    assert args_def.catalog is None
    assert args_def.l4 is False
    assert args_def.catalog_type is None

    with patch.object(sys, "argv", ["generate_target_list.py", "--catalog", "MATCHUP.MASTER.XYM", "--batch"]):
        args_xym = gtl.parse_args()
    assert args_xym.catalog == "MATCHUP.MASTER.XYM"
    assert args_xym.l4 is False
    assert args_xym.batch is True

    with patch.object(sys, "argv", ["generate_target_list.py", "--l4", "--batch"]):
        args_l4 = gtl.parse_args()
    assert args_l4.l4 is True
    assert args_l4.batch is True

    # Verify --l4 + --catalog raises cleanly
    with patch.object(sys, "argv", ["generate_target_list.py", "--l4", "--catalog", "foo.csv"]):
        with pytest.raises(ValueError, match="Cannot combine --l4 with --catalog"):
            gtl.main()

    # Verify default CSV selection when neither --catalog nor --l4 is given
    cat_dir = tmp_path / "pid01055" / "catalogs"
    cat_dir.mkdir(parents=True)
    csv_f = cat_dir / "01055_sca02_clean_export.csv"
    pd.DataFrame(
        {
            "roman_source_id": ["ROMAN J164106.15+362739.4"],
            "ra": [250.2756319],
            "dec": [36.4609558],
            "f146_mag": [17.5],
        }
    ).to_csv(csv_f, index=False)
    xym_f = cat_dir / "MATCHUP.MASTER.XYM"
    xym_f.write_text(
        "# f146_mag f146_sig RA Dec\n"
        "-9.5 0.01 250.2756319 36.4609558\n"
    )
    df_csv = load_catalog(None, pid=1055, detector=2, data_dir=str(tmp_path), format="csv")
    assert df_csv.attrs["catalog_format"] == "csv"
    df_xym = load_catalog(None, pid=1055, detector=2, data_dir=str(tmp_path), format="xym")
    assert df_xym.attrs["catalog_format"] == "xym"
    assert "f146_flux" in df_xym.columns


def test_lcextractor_handles_missing_ab_mag_column():
    from astropy.wcs import WCS

    nt, ny, nx = 2, 11, 11
    w = WCS(naxis=2)
    w.wcs.crpix = [5.0, 5.0]
    w.wcs.cdelt = [-0.1 / 3600.0, 0.1 / 3600.0]
    w.wcs.crval = [250.2756319, 36.4609558]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]

    col_g, row_g = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    sources = pd.DataFrame(
        {
            "source_id": ["J164106.15+362739.4"],
            "ra": [250.2756319],
            "dec": [36.4609558],
            "f146_inst_mag": [-7.5],
            "f146_flux": [1000.0],
        }
    )
    ext = LCExtractor(
        time=np.array([60000.0, 60001.0]),
        flux=np.ones((nt, ny, nx)),
        flux_err=np.ones((nt, ny, nx)) * 0.1,
        ra=np.full((nt, ny, nx), 250.2756319),
        dec=np.full((nt, ny, nx), 36.4609558),
        sources=sources,
        column=np.broadcast_to(col_g, (nt, ny, nx)),
        row=np.broadcast_to(row_g, (nt, ny, nx)),
        wcs=[w, w],
        meta={"SCA": 2, "FILTER": "F146"},
        sources_flux_column="f146_flux",
        sources_mag_column="f146_ab_mag",
        dithered=True,
    )
    mask = ext._bright_sources_mask()
    assert mask.shape == (ny * nx,)
    assert not np.any(mask)
    ax = ext.plot_image(coords="pixel", sources=True, frame_index=0)
    assert ax is not None
    import matplotlib.pyplot as plt
    plt.close("all")


def test_batch_smdc_flags_and_remote_mast_l2_wiring(tmp_path):
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from roman_lcs.scripts import extract_batch_lightcurves as ebl

    args = ebl.parse_args(
        [
            "-f", "batch0001.txt",
            "--pid", "1055",
            "--filter", "F146",
            "--detector", "2",
            "--smdc",
            "--mast-l2",
            "--output-data-dir", str(tmp_path / "out_root"),
            "--env-file", "romcom_config.env",
        ]
    )
    assert args.smdc is True
    assert args.mast_l2 is True
    assert args.output_data_dir == str(tmp_path / "out_root")
    assert args.env_file == "romcom_config.env"

    in_dir = tmp_path / "in_root"
    epsf_dir = in_dir / "pid01055" / "epsf"
    cat_dir = in_dir / "pid01055" / "catalogs"
    epsf_dir.mkdir(parents=True)
    cat_dir.mkdir(parents=True)
    epsf_file = epsf_dir / "roman_epsf_pid1055_wfi02_f146_global.fits"
    epsf_file.write_bytes(b"stub")
    cat_file = cat_dir / "01055_sca02_clean_export.csv"
    pd.DataFrame(
        {
            "roman_source_id": ["ROMAN J164106.15+362739.4"],
            "ra": [250.2756319],
            "dec": [36.4609558],
            "f146_mag": [18.5],
        }
    ).to_csv(cat_file, index=False)

    targets_file = tmp_path / "targets_pid01055_sca02_batch0001.txt"
    targets_file.write_text("250.2756319 36.4609558 25 0 ROMAN_J164106.15+362739.4\n")
    env_file = tmp_path / "romcom_config.env"
    env_file.write_text("MAST_API_TOKEN=test_tok_123\n")

    out_root = tmp_path / "out_root"
    mock_mission = MagicMock(name="mock_mission")

    @contextmanager
    def _fake_open_asdf(path, mission=None):
        assert mission is mock_mission
        yield {"roman": {"meta": {"photometry": {"conversion_megajanskys": 0.21, "pixel_area": 2.72e-13}}}}

    with (
        patch.object(ebl, "find_l2_files", return_value=["r0105501001001004001_0001_wfi02_f146_cal.asdf"]) as mock_l2,
        patch.object(ebl, "_get_default_mission", return_value=mock_mission),
        patch.object(ebl, "load_epsf", return_value=(MagicMock(), None)),
        patch.object(ebl, "_open_asdf", side_effect=_fake_open_asdf),
        patch.object(ebl, "make_cutout", side_effect=RuntimeError("STOP_AT_CUTOUT")) as mock_mc,
    ):
        with pytest.raises(RuntimeError, match="STOP_AT_CUTOUT"):
            ebl.extract_batch_lightcurves(
                targets_file=str(targets_file),
                pid=1055,
                filter_name="F146",
                detector=2,
                data_dir=str(in_dir),
                output_data_dir=str(out_root),
                mast_l2=True,
                env_file=str(env_file),
            )

    assert mock_l2.call_args.kwargs["force_mast"] is True
    assert mock_mc.call_args.kwargs["mission"] is mock_mission
    assert (out_root / "pid01055" / "lightcurves" / "sca02" / "batch0001").is_dir()
    assert (out_root / "pid01055" / "logs" / "sca02" / "batch0001").is_dir()
    assert (out_root / "pid01055" / "figures" / "sca02" / "batch0001").is_dir()


def test_run_batch_local_s3_packaging_and_cleanup(tmp_path: Path):
    import subprocess
    import tarfile

    script_path = Path(__file__).resolve().parents[2] / "pipeline" / "run_batch_local.sh"
    assert script_path.is_file()

    targets_file = tmp_path / "targets_pid01055_sca02_batch0001.txt"
    targets_file.write_text("# ra dec cutout_size plot_flag target_id\n250.3 36.5 25 1 J1\n")

    out_base = tmp_path / "out_data"
    s3_base = tmp_path / "s3_mount" / "jimartin"
    lc_dir = out_base / "pid01055" / "lightcurves" / "sca02" / "batch0001"
    fig_dir = out_base / "pid01055" / "figures" / "sca02" / "batch0001"
    log_dir = out_base / "pid01055" / "logs" / "sca02" / "batch0001"
    for d in (lc_dir, fig_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)

    lc_file = lc_dir / "trexs_roman_wfi_pid1055_wfi02_F146_J1_lc.fits"
    fig_file = fig_dir / "trexs_roman_wfi_pid1055_wfi02_F146_J1_fig.png"
    log_file = log_dir / "trexs_roman_wfi_pid1055_wfi02_F146_J1_log.log"
    txt_file = log_dir / "summary_notes.txt"
    lc_file.write_bytes(b"FITS_DATA_BYTES")
    fig_file.write_bytes(b"PNG_DATA_BYTES")
    log_file.write_text("Extraction completed.\n")
    txt_file.write_text("Extra log text.\n")

    res = subprocess.run(
        [
            "bash",
            str(script_path),
            "--smdc",
            "--push-only",
            "-f",
            str(targets_file),
            "-p",
            "1055",
            "-d",
            "2",
            "-b",
            "F146",
            "--output-base-dir",
            str(out_base),
            "--s3-dest-dir",
            str(s3_base),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"

    s3_sca_dir = s3_base / "pid01055" / "sca02"
    tar_names = {
        "lightcurves": ("pid01055_sca02_f146_batch0001_lightcurves.tar.gz", ["batch0001/trexs_roman_wfi_pid1055_wfi02_F146_J1_lc.fits"]),
        "figures": ("pid01055_sca02_f146_batch0001_figures.tar.gz", ["batch0001/trexs_roman_wfi_pid1055_wfi02_F146_J1_fig.png"]),
        "logs": (
            "pid01055_sca02_f146_batch0001_logs.tar.gz",
            ["batch0001/trexs_roman_wfi_pid1055_wfi02_F146_J1_log.log", "batch0001/summary_notes.txt"],
        ),
    }

    for _, (tar_name, expected_members) in tar_names.items():
        tar_path = s3_sca_dir / tar_name
        assert tar_path.is_file(), f"Missing S3 tarball: {tar_path}"
        with tarfile.open(tar_path, "r:gz") as tf:
            names = tf.getnames()
            for member in expected_members:
                assert member in names
        # Staging tarball removed after verified push
        assert not (out_base / "pid01055" / "archives" / "sca02" / tar_name).exists()

    # Individual FITS, PNG, and log/txt files removed after verified archival
    assert not lc_file.exists()
    assert not fig_file.exists()
    assert not log_file.exists()
    assert not txt_file.exists()
    # Batch target list itself untouched
    assert targets_file.is_file()

    # Guard against writing to unmounted /mnt/<nonexistent>
    lc_file.write_bytes(b"RETRY")
    bad_res = subprocess.run(
        [
            "bash",
            str(script_path),
            "--smdc",
            "--push-only",
            "-f",
            str(targets_file),
            "--output-base-dir",
            str(out_base),
            "--s3-dest-dir",
            "/mnt/unmounted_smdc_test_bucket/rrn-ops/jimartin",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_res.returncode != 0
    assert lc_file.is_file()  # Source file must remain intact if push fails


def test_execution_plan_propagation(tmp_path: Path):
    import pandas as pd

    from roman_lcs.scripts import extract_batch_lightcurves as ebl
    from roman_lcs.scripts import extract_lightcurve as el

    # 1. Local filtering respects execution_plan
    l2_dir = tmp_path / "pid01055" / "l2"
    l2_dir.mkdir(parents=True)
    f_plan1 = l2_dir / "r0105501001001004001_0001_wfi02_f146_cal.asdf"
    f_plan2 = l2_dir / "r0105502001001004001_0001_wfi02_f146_cal.asdf"
    f_plan1.write_text("1")
    f_plan2.write_text("2")

    assert el.find_l2_files(1055, 2, "F146", data_dir=str(tmp_path)) == [str(f_plan1)]
    assert el.find_l2_files(1055, 2, "F146", data_dir=str(tmp_path), execution_plan=2) == [str(f_plan2)]

    # 2. MAST query receives explicit execution_plan (default 1 and custom)
    mock_df = pd.DataFrame({"filename": ["r0105503001001004001_0001_wfi02_f146_cal.asdf"]})
    with patch.object(el, "query_mast_files", return_value=mock_df) as mock_qm:
        res = el.find_l2_files(1055, 2, "F146", data_dir=str(tmp_path), force_mast=True, execution_plan=3)
    assert res == ["r0105503001001004001_0001_wfi02_f146_cal.asdf"]
    assert mock_qm.call_args.kwargs["execution_plan"] == 3

    # 3. CLI parsers default to 1 and accept --execution-plan
    assert el.parse_args(["--ra", "1", "--dec", "2", "--pid", "1055", "--filter", "F146", "--detector", "2"]).execution_plan == 1
    assert el.parse_args(["--ra", "1", "--dec", "2", "--pid", "1055", "--filter", "F146", "--detector", "2", "--execution-plan", "5"]).execution_plan == 5
    assert ebl.parse_args(["-f", "t.txt", "--pid", "1055", "--filter", "F146", "--detector", "2"]).execution_plan == 1
    assert ebl.parse_args(["-f", "t.txt", "--pid", "1055", "--filter", "F146", "--detector", "2", "--execution-plan", "4"]).execution_plan == 4

    # 4. Batch extraction forwards execution_plan to find_l2_files
    targets_file = tmp_path / "targets_pid01055_sca02_batch0001.txt"
    targets_file.write_text("# ra dec cutout_size plot_flag target_id\n250.3 36.5 25 0 J1\n")
    with patch.object(ebl, "find_l2_files", side_effect=RuntimeError("STOP_EP")) as mock_l2:
        with pytest.raises(RuntimeError, match="STOP_EP"):
            ebl.extract_batch_lightcurves(
                targets_file=str(targets_file),
                pid=1055,
                filter_name="F146",
                detector=2,
                data_dir=str(tmp_path),
                execution_plan=7,
            )
    assert mock_l2.call_args.kwargs["execution_plan"] == 7


def test_slurm_conda_pack_staging_and_cleanup(tmp_path: Path):
    import os
    import subprocess
    import sys
    import tarfile

    slurm_script = Path(__file__).resolve().parents[2] / "pipeline" / "run_pipeline_slurm.sh"
    assert slurm_script.is_file()

    # Build a minimal mock conda-pack archive
    src_env = tmp_path / "src_env"
    bin_dir = src_env / "bin"
    bin_dir.mkdir(parents=True)
    marker_file = tmp_path / "markers.txt"

    activate_sh = bin_dir / "activate"
    activate_sh.write_text(f'echo "ACTIVATED:$PWD" >> "{marker_file}"\n')

    conda_unpack_sh = bin_dir / "conda-unpack"
    conda_unpack_sh.write_text(f'#!/usr/bin/env bash\necho "UNPACKED:$0" >> "{marker_file}"\n')
    conda_unpack_sh.chmod(0o755)

    py_wrapper = bin_dir / "python"
    py_wrapper.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "$@"\n')
    py_wrapper.chmod(0o755)

    tar_path = tmp_path / "conda_env_roman-trexs-uv.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(bin_dir, arcname="bin")

    node_tmpdir = tmp_path / "node_tmpdir"
    node_tmpdir.mkdir()
    targets_file = tmp_path / "targets_pid01055_sca02_batch0001.txt"
    targets_file.write_text("# ra dec cutout_size plot_flag target_id\n250.3 36.5 25 0 J1\n")

    # Point --s3-dest-dir and --output-base-dir into tmp_path and use --push-only?
    # Better: use --dry-run-s3 / --push-only or fake non-existent env-file so batch fails cleanly AFTER conda staging
    # Actually let's use --push-only is skipped python? Instead create a fake outputs dir & pass --push-only?
    # Wait: even better, test real python check via --no-mast-l2 with missing data dir -> fails after resolve_python_bin validates staged python!
    env = os.environ.copy()
    env.update({
        "TMPDIR": str(node_tmpdir),
        "USER": "testuser",
        "SLURM_JOB_ID": "77777",
        "CONDA_PACK_TAR": str(tar_path),
    })

    res = subprocess.run(
        [
            "bash",
            str(slurm_script),
            str(targets_file),
            "--env-file",
            str(tmp_path / "nonexistent.env"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    # Even though missing env-file causes exit 1 inside run_batch_local.sh, staging & cleanup trap MUST run
    assert res.returncode != 0
    markers = marker_file.read_text()
    assert "ACTIVATED:" in markers
    assert "UNPACKED:" in markers
    staged_dir = node_tmpdir / "testuser" / "roman-trexs-uv_77777"
    assert str(staged_dir) in res.stdout
    assert not staged_dir.exists(), "Node-local staged env must be cleaned up on exit!"
