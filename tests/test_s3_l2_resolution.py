"""Tests for S3 L2 resolution in roman_lcs.scripts.extract_lightcurve.find_l2_files."""

import pandas as pd

from roman_lcs.scripts.extract_lightcurve import find_l2_files


def _write_mock_prodlist(tmp_path, with_s3_col=False):
    pid_dir = tmp_path / "pid01055"
    prod_dir = pid_dir / "l2_prodlists"
    prod_dir.mkdir(parents=True)
    df = pd.DataFrame(
        {
            "filename": [
                "r0105501001001003001_0001_wfi02_f146_cal.asdf",
                "r0105501001001003002_0001_wfi02_f146_cal.asdf",
            ],
            "access": ["PUBLIC", "RESTRICTED"],
            "execution_plan": [1, 1],
        }
    )
    if with_s3_col:
        df["s3_uri"] = [
            "s3://stpubdata/roman/public/1055/L2/r0105501001001003001_0001_wfi02_f146_cal.asdf",
            "",
        ]
    csv_path = prod_dir / "products_l2_pid01055_wfi02_f146.csv"
    df.to_csv(csv_path, index=False)
    return tmp_path


def test_find_l2_files_use_s3_constructs_public_uris(tmp_path):
    data_dir = _write_mock_prodlist(tmp_path, with_s3_col=False)
    res = find_l2_files(
        pid=1055,
        detector_int=2,
        filter_name="F146",
        data_dir=str(data_dir),
        execution_plan=1,
        use_s3=True,
    )
    assert res == sorted(
        [
            "s3://stpubdata/roman/public/1055/L2/r0105501001001003001_0001_wfi02_f146_cal.asdf",
            "r0105501001001003002_0001_wfi02_f146_cal.asdf",
        ]
    )


def test_find_l2_files_use_s3_false_keeps_filenames(tmp_path):
    data_dir = _write_mock_prodlist(tmp_path, with_s3_col=True)
    res = find_l2_files(
        pid=1055,
        detector_int=2,
        filter_name="F146",
        data_dir=str(data_dir),
        execution_plan=1,
        use_s3=False,
    )
    assert res == [
        "r0105501001001003001_0001_wfi02_f146_cal.asdf",
        "r0105501001001003002_0001_wfi02_f146_cal.asdf",
    ]
