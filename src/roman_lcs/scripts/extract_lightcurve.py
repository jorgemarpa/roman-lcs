"""
Command-line script and extraction pipeline for Roman WFI stellar light curves.
Extracts multi-epoch cutouts, models PRF scenes, performs PRF and aperture
photometry, and saves standardized FITS light curves.
"""

import argparse
import glob
import logging
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy.visualization import simple_norm
from astropy.wcs import WCS
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from roman_cuts.com import make_cutout, query_mast_files
from roman_cuts.com.io import _get_default_mission, _open_asdf
from roman_epsf import fetch_crds_epsf, load_crds_epsf, load_epsf

from roman_lcs import LCExtractor, PhotutilsPSFAdapter
from roman_lcs.catalog import (
    format_coord_id,
    load_catalog,
)
from roman_lcs.utils import (
    coerce_mid_time_to_jd,
    plot_img_aperture,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("roman_lc_extract")


class GWCSAdapter:
    """Adapts a GWCS object to provide .all_world2pix(coords, origin=0.0) -> (row, col)."""

    def __init__(self, gwcs):
        self._gwcs = gwcs

    def all_world2pix(self, coords, origin=0.0):
        coords = np.asarray(coords)
        if coords.ndim == 1:
            coords = coords.reshape(1, -1)
        ra_arr, dec_arr = coords[:, 0], coords[:, 1]
        _coords = SkyCoord(ra=ra_arr * u.deg, dec=dec_arr * u.deg, frame="icrs")
        col_vals, row_vals = self._gwcs.world_to_pixel(_coords)
        return np.column_stack([row_vals, col_vals])

    def to_astropy_wcs(self):
        return WCS(self._gwcs.to_fits())


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for Roman light curve extraction."""
    parser = argparse.ArgumentParser(
        description="Extract PRF and aperture light curves for a target from Roman WFI observations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required arguments
    parser.add_argument("--ra", type=float, required=True, help="Target Right Ascension in degrees (ICRS).")
    parser.add_argument("--dec", type=float, required=True, help="Target Declination in degrees (ICRS).")
    parser.add_argument("--pid", type=int, required=True, help="Roman Program/Observation identification number (e.g. 1055).")
    parser.add_argument("--filter", type=str, required=True, help="Filter name (e.g. 'F146', case-insensitive).")
    parser.add_argument("--detector", type=str, required=True, help="Detector number or identifier (e.g. 2, '2', 'WFI02', 'SCA02').")

    # Optional extraction parameters
    parser.add_argument("--cutout-size", type=int, default=25, help="Cutout box size in native detector pixels.")
    parser.add_argument(
        "--aperture-radii",
        type=float,
        nargs="+",
        default=[3.0],
        help="One or more circular aperture radii in pixels.",
    )
    parser.add_argument(
        "--model-bkg",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to model the spatial background signal.",
    )
    parser.add_argument(
        "--fit-offsets",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to iteratively fit sub-pixel centroid offsets using scene gradients.",
    )
    parser.add_argument(
        "--do-dia",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to also run Difference Image Analysis (DIA) photometry via blotblob.",
    )
    parser.add_argument(
        "--use-dumo",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to also run data + dumo extraction (appended with dumo_ prefix).",
    )
    parser.add_argument(
        "--s3",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Stream public L2 ASDFs directly from AWS S3 (auto-enabled in SMDC; disabled locally).",
    )
    parser.add_argument(
        "--catalog",
        type=str,
        default=None,
        help="Dedicated path to source catalog file (CSV or Parquet).",
    )
    parser.add_argument(
        "--epsf",
        type=str,
        default=None,
        help="Dedicated path to photutils ePSF model FITS file, or 'crds' to fetch from Roman CRDS.",
    )
    parser.add_argument(
        "--image-list",
        type=str,
        default=None,
        help="Path to text file containing paths of calibrated L2 ASDF images (one per line).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Explicit path or filename for output FITS light curve file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Target folder where output light curves and figures will be saved.",
    )
    parser.add_argument("--max-files", type=int, default=None, help="Maximum number of exposures to process (useful for tests).")
    parser.add_argument("--execution-plan", type=int, default=1, help="Roman execution plan number (default: 1).")
    parser.add_argument("--n-workers", type=int, default=8, help="Number of worker processes for cutout extraction.")
    parser.add_argument("--plot", action="store_true", help="Generate and save diagnostic multi-panel figure.")

    ns = parser.parse_args(args)

    if not (0.0 <= ns.ra < 360.0):
        parser.error(f"--ra {ns.ra} is out of range [0, 360). Did you drop the decimal point?")
    if not (-90.0 <= ns.dec <= 90.0):
        parser.error(f"--dec {ns.dec} is out of range [-90, 90]. Did you drop the decimal point?")

    return ns


def normalize_detector(detector_arg: Union[str, int]) -> Tuple[int, str]:
    """Normalize detector argument to integer index and string formatted names."""
    det_str = str(detector_arg).strip().upper()
    if det_str.startswith("WFI") or det_str.startswith("SCA"):
        det_int = int(det_str[-2:])
    else:
        det_int = int(det_str)
    return det_int, f"wfi{det_int:02d}"


def format_source_id_tag(
    source_id: Optional[Any] = None,
    ra: Optional[float] = None,
    dec: Optional[float] = None,
) -> str:
    """Normalize catalog source_id for filenames (strip leading ROMAN) or fall back to J-coord ID."""
    if source_id is not None:
        try:
            is_na = bool(pd.isna(source_id))
        except Exception:
            is_na = False
        if not is_na:
            sid_str = str(source_id).strip()
            if sid_str and not re.match(r"^(?:SOURCE_\d+|TARGET_[+-]?\d)", sid_str):
                stripped = re.sub(r"^roman[\s_-]*", "", sid_str, flags=re.IGNORECASE).strip()
                if stripped:
                    return re.sub(r"\s+", "_", stripped)
    if ra is None or dec is None:
        raise ValueError("ra and dec are required when source_id is absent.")
    return format_coord_id(float(ra), float(dec))


def resolve_catalog_target_id(sources_df: pd.DataFrame, target_idx: int) -> Optional[str]:
    """Return target identifier string from catalog columns if present and non-empty."""
    for col in ("roman_source_id", "source_id", "target_id"):
        if col in sources_df.columns:
            val = sources_df.loc[target_idx, col]
            try:
                is_na = bool(pd.isna(val))
            except Exception:
                is_na = False
            if not is_na:
                sval = str(val).strip()
                if sval:
                    return sval
    return None


def extract_exec_plan_from_asdf_names(l2_files: List[str]) -> Optional[Union[int, str]]:
    """Extract Execution Plan number from Roman L2 ASDF filenames (rPPPPPEE...)."""
    plans: List[int] = []
    for path in l2_files:
        bname = os.path.basename(str(path))
        m = re.match(r"^r\d{5}(\d{2})\d+", bname)
        if m:
            plan_num = int(m.group(1))
            if plan_num not in plans:
                plans.append(plan_num)
    if not plans:
        return None
    if len(plans) == 1:
        return plans[0]
    return ",".join(str(p) for p in plans)


def build_output_filename(
    pid: int,
    detector: Union[str, int],
    filter_name: str,
    ra: Optional[float] = None,
    dec: Optional[float] = None,
    source_id: Optional[Any] = None,
    file_type: str = "lc",
) -> str:
    """Build standardized TRExS Roman WFI output filename for lc, fig, or log files."""
    ext_map = {
        "lc": "fits",
        "fig": "png",
        "log": "log",
    }
    if file_type not in ext_map:
        raise ValueError(f"Unsupported file_type '{file_type}'. Expected one of {tuple(ext_map)}.")
    det_int, _ = normalize_detector(detector)
    filter_upper = filter_name.strip().upper()
    pid_val = int(pid) if str(pid).isdigit() else pid
    target_tag = format_source_id_tag(source_id=source_id, ra=ra, dec=dec)
    return (
        f"trexs_roman_wfi_pid{pid_val}_wfi{det_int:02d}_{filter_upper}"
        f"_{target_tag}_{file_type}.{ext_map[file_type]}"
    )


def resolve_pid_dir(pid: int, data_dir: Optional[str] = None) -> str:
    """Resolve the project directory for a given PID from data_dir or environment defaults."""
    pid_int = int(pid)
    pid_5 = f"pid{pid_int:05d}"
    pid_short = f"pid{pid_int}"

    if data_dir:
        norm = os.path.normpath(os.path.expanduser(data_dir))
        base_low = os.path.basename(norm).lower()
        if base_low in (pid_5, pid_short):
            return norm
        explicit_candidates = [
            os.path.join(norm, pid_5),
            os.path.join(norm, pid_short),
        ]
        for c in explicit_candidates:
            if os.path.isdir(c):
                return c
        if any(os.path.isdir(os.path.join(norm, d)) for d in ("catalogs", "epsf", "l2", "lightcurves")):
            return norm
        return explicit_candidates[0]

    candidates = []

    for env_var in ["ROMAN_DATA", "ROMAN_DATA_DIR"]:
        if os.environ.get(env_var):
            env_root = os.path.normpath(os.path.expanduser(os.environ[env_var]))
            base_low = os.path.basename(env_root).lower()
            if base_low in (pid_5, pid_short):
                candidates.append(env_root)
            else:
                candidates.append(os.path.join(env_root, pid_5))
                candidates.append(os.path.join(env_root, pid_short))
                candidates.append(env_root)

    candidates.extend([
        os.path.expanduser(f"~/Work/ROMAN/data/romcom/{pid_5}"),
        os.path.expanduser(f"~/Work/ROMAN/data/romcom/{pid_short}"),
        os.path.expanduser("~/Work/ROMAN/data/romcom"),
        os.path.expanduser(f"~/data/romcom/{pid_5}"),
        os.path.expanduser(f"~/data/romcom/{pid_short}"),
        os.path.expanduser("~/data/romcom"),
        f"./{pid_5}",
        f"./{pid_short}",
        ".",
    ])

    for c in candidates:
        if os.path.isdir(c):
            return c
    return candidates[0]


def find_l2_files(
    pid: int,
    detector_int: int,
    filter_name: str,
    data_dir: Optional[str] = None,
    max_files: Optional[int] = None,
    force_mast: bool = False,
    mission: Optional[Any] = None,
    execution_plan: int = 1,
    use_s3: Optional[bool] = None,
) -> List[str]:
    """Find local L2 calibrated ASDF images matching observation parameters or query MAST."""
    filter_clean = filter_name.strip().lower()
    if use_s3 is None:
        use_s3 = os.environ.get("ROMAN_ENV", "").strip().lower() == "smdc"

    def _rows_to_l2_paths(df_rows: pd.DataFrame) -> List[str]:
        if len(df_rows) == 0 or "filename" not in df_rows.columns:
            return []
        filenames = [str(f) for f in df_rows["filename"].tolist()]
        if not use_s3:
            return sorted(list(dict.fromkeys(filenames)))
        s3_col = df_rows["s3_uri"].tolist() if "s3_uri" in df_rows.columns else [None] * len(filenames)
        acc_col = (
            df_rows["access"].astype(str).str.strip().str.upper().tolist()
            if "access" in df_rows.columns
            else ["PUBLIC"] * len(filenames)
        )
        resolved: List[str] = []
        for fn, s3_val, acc in zip(filenames, s3_col, acc_col):
            if s3_val is not None and str(s3_val).startswith("s3://"):
                resolved.append(str(s3_val))
            elif acc == "PUBLIC":
                resolved.append(f"s3://stpubdata/roman/public/{int(pid)}/L2/{os.path.basename(fn)}")
            else:
                resolved.append(fn)
        return sorted(list(dict.fromkeys(resolved)))

    candidates = []

    pid_dir = resolve_pid_dir(pid, data_dir=data_dir)
    if not force_mast:
        search_dirs = [
            os.path.join(pid_dir, "l2"),
            pid_dir,
        ]
        if data_dir and os.path.isdir(data_dir) and data_dir not in search_dirs:
            search_dirs.append(data_dir)

        ep_tag = f"{int(execution_plan):02d}" if execution_plan is not None else ""
        patterns = []
        if ep_tag:
            patterns.extend([
                f"r{pid:05}{ep_tag}*_wfi{detector_int:02d}_{filter_clean}_cal.asdf",
                f"r{pid:05}{ep_tag}*_sca{detector_int:02d}_{filter_clean}_cal.asdf",
                f"r{pid}{ep_tag}*_wfi{detector_int:02d}_{filter_clean}_cal.asdf",
                f"r{pid}{ep_tag}*_sca{detector_int:02d}_{filter_clean}_cal.asdf",
            ])
        fallback_patterns = [
            f"r{pid:05}*_wfi{detector_int:02d}_{filter_clean}_cal.asdf",
            f"r{pid:05}*_sca{detector_int:02d}_{filter_clean}_cal.asdf",
            f"r{pid}*_wfi{detector_int:02d}_{filter_clean}_cal.asdf",
            f"r{pid}*_sca{detector_int:02d}_{filter_clean}_cal.asdf",
            f"*_wfi{detector_int:02d}_{filter_clean}_cal.asdf",
            f"*_sca{detector_int:02d}_{filter_clean}_cal.asdf",
        ]

        for pat_group in ([patterns, fallback_patterns] if patterns else [fallback_patterns]):
            for root in search_dirs:
                if root and os.path.isdir(root):
                    for pat in pat_group:
                        matches = glob.glob(os.path.join(root, pat))
                        if matches:
                            candidates.extend(matches)
                        matches_rec = glob.glob(os.path.join(root, "**", pat), recursive=True)
                        if matches_rec:
                            candidates.extend(matches_rec)
            if candidates:
                break

        if execution_plan is not None and candidates:
            # Exclude local exposures belonging to a different Roman execution plan
            ep_re = re.compile(rf"^r0*{int(pid):d}(\d{{2}})\d+")
            filtered = []
            for path in candidates:
                m = ep_re.match(os.path.basename(path))
                if m is None or int(m.group(1)) == int(execution_plan):
                    filtered.append(path)
            candidates = filtered

        candidates = sorted(list(set(candidates)))

    if not candidates:
        prodlist_dir = os.path.join(pid_dir, "l2_prodlists")
        prod_candidates = [
            os.path.join(prodlist_dir, f"products_l2_pid{int(pid):05d}_wfi{detector_int:02d}_{filter_clean}.csv"),
            os.path.join(prodlist_dir, f"products_l2_pid{int(pid):05d}_wfi{detector_int:02d}_{filter_clean}.parquet"),
        ]
        for prod_path in prod_candidates:
            if os.path.isfile(prod_path):
                df_prod = pd.read_csv(prod_path) if prod_path.endswith(".csv") else pd.read_parquet(prod_path)
                if "filename" in df_prod.columns and len(df_prod) > 0:
                    if execution_plan is not None:
                        ep_target = int(execution_plan)
                        if "execution_plan" in df_prod.columns and df_prod["execution_plan"].notna().any():
                            df_prod = df_prod[
                                pd.to_numeric(df_prod["execution_plan"], errors="coerce") == ep_target
                            ]
                        else:
                            ep_re = re.compile(rf"^r0*{int(pid):d}(\d{{2}})\d+")
                            mask = [
                                (m is None or int(m.group(1)) == ep_target)
                                for m in (ep_re.match(os.path.basename(str(fn))) for fn in df_prod["filename"])
                            ]
                            df_prod = df_prod[mask]
                    candidates = _rows_to_l2_paths(df_prod)
                    if candidates:
                        log.info(
                            f"Loaded {len(candidates)} precomputed L2 products (plan {execution_plan}) from {prod_path}"
                        )
                        break

    if not candidates:
        if force_mast:
            log.info(
                f"Querying MAST for L2 files (PID {pid}, plan {execution_plan}, "
                f"SCA {detector_int:02d}, filter {filter_name})..."
            )
        else:
            log.info(
                f"No local L2 files found for PID {pid}, plan {execution_plan}, "
                f"SCA {detector_int:02d}, filter {filter_name}. Querying MAST..."
            )
        query_res = query_mast_files(
            program_id=pid,
            detector=detector_int,
            filter_name=filter_name.upper(),
            file_type="l2",
            execution_plan=execution_plan,
            mission=mission,
        )
        products_l2 = query_res[0] if isinstance(query_res, tuple) else query_res
        if products_l2 is not None and len(products_l2) > 0:
            df_mast = products_l2.to_pandas() if hasattr(products_l2, "to_pandas") else pd.DataFrame(products_l2)
            candidates = _rows_to_l2_paths(df_mast)

    if not candidates:
        raise FileNotFoundError(
            f"No L2 calibrated ASDF exposures found for PID {pid}, SCA {detector_int:02d}, filter {filter_name} in {pid_dir}."
        )

    if max_files is not None and max_files > 0:
        candidates = candidates[:max_files]

    log.info(f"Found {len(candidates)} L2 exposures to process.")
    return candidates


def find_epsf_path(
    pid: int,
    detector_int: int,
    filter_name: str,
    data_dir: Optional[str] = None,
) -> str:
    """Resolve path to photutils ePSF model FITS file within project directory."""
    filter_clean = filter_name.strip().lower()
    expected_fname = f"roman_epsf_pid{pid}_wfi{detector_int:02d}_{filter_clean}_global.fits"

    pid_dir = resolve_pid_dir(pid, data_dir=data_dir)
    search_dirs = [
        os.path.join(pid_dir, "epsf"),
        pid_dir,
    ]
    if data_dir and os.path.isdir(data_dir) and data_dir not in search_dirs:
        search_dirs.append(data_dir)

    # 1. Exact filename match
    for root in search_dirs:
        if root and os.path.isdir(root):
            p = os.path.join(root, expected_fname)
            if os.path.isfile(p):
                log.info(f"Found ePSF model at {p}")
                return p
            p_rec = glob.glob(os.path.join(root, "**", expected_fname), recursive=True)
            if p_rec:
                log.info(f"Found ePSF model at {p_rec[0]}")
                return p_rec[0]

    # 2. Relaxed glob matching
    patterns = [
        f"roman_epsf_pid{pid}_*wfi{detector_int:02d}*_{filter_clean}*.fits",
        f"roman_epsf_pid{pid}_*sca{detector_int:02d}*_{filter_clean}*.fits",
        f"*wfi{detector_int:02d}*_{filter_clean}*.fits",
        f"*sca{detector_int:02d}*_{filter_clean}*.fits",
        f"*wfi{detector_int:02d}*.fits",
        f"*sca{detector_int:02d}*.fits",
    ]
    for root in search_dirs:
        if root and os.path.isdir(root):
            for pat in patterns:
                matches = glob.glob(os.path.join(root, pat)) or glob.glob(os.path.join(root, "**", pat), recursive=True)
                if matches:
                    matches.sort()
                    log.info(f"Found ePSF model at {matches[0]}")
                    return matches[0]

    raise FileNotFoundError(
        f"Could not locate ePSF model '{expected_fname}' for PID {pid}, SCA {detector_int:02d}, filter {filter_name} in {pid_dir}."
    )


def find_catalog(
    pid: int,
    detector_int: int,
    data_dir: Optional[str] = None,
    phot_meta: Optional[Dict[str, Any]] = None,
    l2_files: Optional[List[str]] = None,
    filter_name: Optional[str] = None,
) -> Tuple[pd.DataFrame, str]:
    """Load and standardize source catalog matching PID and detector."""
    df = load_catalog(
        source=None,
        pid=pid,
        detector=detector_int,
        filter_name=filter_name,
        data_dir=data_dir,
        l2_files=l2_files,
        phot_meta=phot_meta,
    )
    return df, str(df.attrs.get("catalog_path", ""))


def _lookup_catalog_photometry(
    source_row: pd.Series, filter_code: str, fallback_flux_col: Optional[str] = None
) -> str:
    """Format catalog magnitude (preferred) or flux fallback for a Roman filter."""
    f_low = filter_code.lower()
    f_up = filter_code.upper()
    col_map = {str(c).lower(): c for c in source_row.index}

    mag_candidates = [f"{f_low}_ab_mag", f"{f_low}_mag", f"mag_{f_low}", f_low, f"{f_up.lower()}_abmag"]
    for key in mag_candidates:
        if key in col_map:
            val = source_row[col_map[key]]
            if val is not None and np.isfinite(val):
                return f"{float(val):.2f} mag"

    inst_key = f"{f_low}_inst_mag"
    if inst_key in col_map:
        val = source_row[col_map[inst_key]]
        if val is not None and np.isfinite(val):
            return f"{float(val):.2f} mag (inst)"

    flux_candidates = [f"{f_low}_flux", f"flux_{f_low}"]
    if fallback_flux_col is not None and fallback_flux_col.lower().startswith(f_low):
        flux_candidates.insert(0, fallback_flux_col.lower())
    for key in flux_candidates:
        if key in col_map:
            val = source_row[col_map[key]]
            if val is not None and np.isfinite(val):
                return f"{float(val):.1f} DN/s"

    return "N/A"


def _pkg_version(name: str) -> str:
    """Return installed version string for *name*, or 'N/A' if not found."""
    try:
        import importlib.metadata as _im
        return _im.version(name)
    except Exception:
        return "N/A"


def _format_metadata_summary(
    extractor: LCExtractor,
    target_idx: int,
    meta_df: Optional[Any] = None,
) -> tuple:
    """Build three-column metadata text for the header card.

    Returns (obs_text, sw_text, target_text).
    """
    import datetime

    meta = getattr(extractor, "meta", {}) or {}
    pid_val = meta.get("PID", meta.get("PROGRAM", "N/A"))
    sca_val = meta.get("SCA", meta.get("DETECTOR", "N/A"))
    filt_val = str(meta.get("FILTER", "N/A"))
    tid_val = meta.get("TARGETID", str(target_idx))
    exec_plan = meta.get("EXECPLAN", "N/A")

    times = np.asarray(extractor.time, dtype=np.float64)
    finite_t = times[np.isfinite(times)]
    if len(finite_t) > 0:
        t0, t1 = float(np.min(finite_t)), float(np.max(finite_t))
        t_fmt = "mjd" if t0 < 2_400_000.0 else "jd"
        start_str = Time(t0, format=t_fmt).isot[:19]
        end_str = Time(t1, format=t_fmt).isot[:19]
        elapsed_d = t1 - t0
        elapsed_str = (
            f"{elapsed_d * 24.0:.2f} hr ({len(finite_t)} cad)"
            if elapsed_d < 2.0
            else f"{elapsed_d:.2f} d ({len(finite_t)} cad)"
        )
    else:
        start_str, end_str, elapsed_str = "N/A", "N/A", "N/A"

    src_row = extractor.sources.iloc[target_idx]
    ra_val = float(src_row.get("ra", meta.get("RA_OBJ", np.nan)))
    dec_val = float(src_row.get("dec", meta.get("DEC_OBJ", np.nan)))

    flux_col = getattr(extractor, "sources_flux_column", None)
    filt_str = str(filt_val).upper()
    phot1 = _lookup_catalog_photometry(src_row, filt_str, flux_col)
    f087_str = _lookup_catalog_photometry(src_row, "F087", flux_col)
    f213_str = _lookup_catalog_photometry(src_row, "F213", flux_col)

    psf_dict = extractor.lcs.get(target_idx, {}).get("psf", {})
    if "column" in psf_dict and "row" in psf_dict:
        mean_col = float(np.nanmean(psf_dict["column"]))
        mean_row = float(np.nanmean(psf_dict["row"]))
        pos_str = f"({mean_col:.2f}, {mean_row:.2f})"
    else:
        pos_str = "N/A"

    # Pipeline version from cutout metadata, then extractor meta, then N/A
    romancal_ver = "N/A"
    if meta_df is not None and hasattr(meta_df, "columns"):
        if "calibration_software_version" in meta_df.columns:
            vals = meta_df["calibration_software_version"].dropna().unique()
            if len(vals):
                romancal_ver = str(vals[0])
    if romancal_ver == "N/A":
        romancal_ver = str(meta.get("ROMANCAL_VERSION", meta.get("CAL_VER", "N/A")))

    cat_file = str(meta.get("CATFILE", "N/A"))
    epsf_file = str(meta.get("EPSFFILE", "N/A"))
    epsf_src = "CRDS" if "crds" in epsf_file.lower() else "roman-epsf"
    run_date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    obs_text = "\n".join([
        "─── OBSERVATIONS ──────────────────────",
        f"  PID / SCA     : {pid_val} / {sca_val}",
        f"  Filter        : {filt_val}",
        f"  Exec Plan     : {exec_plan}",
        f"  Start         : {start_str}",
        f"  End           : {end_str}",
        f"  Elapsed       : {elapsed_str}",
    ])

    sw_text = "\n".join([
        "─── SOFTWARE ──────────────────────────",
        f"  romancal      : {romancal_ver}",
        f"  roman-lcs     : {_pkg_version('roman-lcs')}",
        f"  roman-cuts    : {_pkg_version('roman-cuts')}",
        f"  roman-epsf    : {_pkg_version('roman-epsf')}",
        f"  ePSF source   : {epsf_src}",
        f"  ePSF file     : {epsf_file}",
        f"  Catalog       : {cat_file}",
        f"  Run date      : {run_date}",
    ])

    phot_lbl = f"  {filt_str:14s}:"
    target_text = "\n".join([
        "─── TARGET ────────────────────────────",
        f"  ID            : {tid_val}",
        f"  RA, Dec       : {ra_val:.5f}, {dec_val:.5f}",
        f"{phot_lbl} {phot1}",
        f"  F087          : {f087_str}",
        f"  F213          : {f213_str}",
        f"  Avg pix (X,Y) : {pos_str}",
    ])

    return obs_text, sw_text, target_text


def _symmetric_div_norm(arr: np.ndarray) -> mcolors.TwoSlopeNorm:
    """Create a finite, zero-centered symmetric normalization for residual/difference maps."""
    finite_vals = arr[np.isfinite(arr)]
    if len(finite_vals) == 0:
        return mcolors.TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    lo, hi = np.nanpercentile(finite_vals, [1.0, 99.0])
    v_lim = max(abs(float(lo)), abs(float(hi)), 1e-6)
    return mcolors.TwoSlopeNorm(vcenter=0.0, vmin=-v_lim, vmax=v_lim)


def _safe_asinh_norm(arr: np.ndarray):
    """Build an asinh normalization that handles uniform or NaN-containing cutouts."""
    finite_vals = arr[np.isfinite(arr)]
    if len(finite_vals) == 0 or np.nanmin(finite_vals) == np.nanmax(finite_vals):
        vmin = float(np.nanmin(finite_vals)) if len(finite_vals) > 0 else 0.0
        return mcolors.Normalize(vmin=vmin - 0.5, vmax=vmin + 0.5)
    return simple_norm(finite_vals, "asinh", percent=99.0)


def _plot_lc_panel(
    ax: plt.Axes,
    t_lcs: Dict[str, Dict[str, Any]],
    t0: float,
    psf_key: str,
    psf_label: str,
    ap_suffix: str,
    title: str,
) -> None:
    """Plot direct or DIA PSF and corrected aperture light curves on relative time."""
    has_any = False
    if psf_key in t_lcs:
        psf = t_lcs[psf_key]
        t_rel = np.asarray(psf["time"], dtype=np.float64) - t0
        y_vals = np.asarray(psf["flux"], dtype=np.float64)
        y_err = np.where(
            np.isfinite(psf.get("flux_err", np.nan)) & (psf.get("flux_err", 0) > 0),
            psf["flux_err"],
            0.0,
        )
        ax.errorbar(
            t_rel, y_vals, yerr=y_err, fmt="o", ms=3.0, color="tab:blue", alpha=0.85, label=psf_label
        )
        has_any = True

    colors = ["tab:orange", "tab:green", "tab:purple", "tab:red", "tab:brown"]
    c_idx = 0
    for k in sorted(t_lcs.keys()):
        is_dia_ap = k.endswith("_dia")
        if not k.startswith("aperture_"):
            continue
        if ap_suffix == "_dia" and not is_dia_ap:
            continue
        if ap_suffix == "" and is_dia_ap:
            continue

        ap = t_lcs[k]
        base_k = k[:-4] if is_dia_ap else k
        if base_k == "aperture_snr":
            ap_name = "SNR Optimal (corr)"
        elif base_k == "aperture_iso":
            ap_name = "Isophote (corr)"
        else:
            ap_name = base_k.replace("aperture_", "Ap ") + " (corr)"
        if is_dia_ap:
            ap_name = f"DIA {ap_name}"

        t_rel = np.asarray(ap["time"], dtype=np.float64) - t0
        y_key = "flux_corr" if "flux_corr" in ap else "flux"
        e_key = "flux_err_corr" if "flux_err_corr" in ap else "flux_err"
        y_vals = np.asarray(ap[y_key], dtype=np.float64)
        e_raw = np.asarray(ap.get(e_key, np.zeros_like(y_vals)), dtype=np.float64)
        y_err = np.where(np.isfinite(e_raw) & (e_raw > 0), e_raw, 0.0)
        ax.errorbar(
            t_rel,
            y_vals,
            yerr=y_err,
            fmt="s",
            ms=2.3,
            color=colors[c_idx % len(colors)],
            alpha=0.65,
            label=ap_name,
        )
        c_idx += 1
        has_any = True

    ax.set_ylabel("Flux [DN/s]")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if has_any:
        ax.legend(loc="best", fontsize=10, ncol=2)
    else:
        ax.text(
            0.5,
            0.5,
            "DIA Photometry Not Run (enable --do-dia)",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
            color="0.45",
        )


def plot_diagnostics(
    extractor: LCExtractor,
    target_idx: int,
    epsf_model: Any,
    output_png: str,
    dq_3d: Optional[np.ndarray] = None,
    random_seed: Optional[int] = None,
    meta_df: Optional[Any] = None,
) -> None:
    """
    Generate and save a 6-row multi-panel diagnostic figure:

    Row 0 (full width): Two-column metadata summary (observation + software | target + photometry)
    Row 1: Cutout image (random epoch) | DQ pixel mask (binary, mask used) | ePSF model
    Row 2: ePSF model scene (random epoch) | Time-averaged PSF residual | dx vs dy centroid offsets
    Row 3: DIA reference image | DIA time-averaged difference | PSF & PSF_DIA residual histogram
    Row 4: Direct PSF & corrected aperture light curves (full width)
    Row 5: DIA PSF & corrected aperture light curves (full width, shared time axis)
    """
    nt = extractor.nt
    ny, nx = extractor.image_shape
    rng = np.random.default_rng(random_seed)
    t_rand = int(rng.integers(0, nt)) if nt > 0 else 0

    fig = plt.figure(figsize=(17, 24), layout="constrained")
    gs = fig.add_gridspec(
        6,
        3,
        height_ratios=[0.75, 1.0, 1.0, 1.0, 0.95, 0.95],
    )

    t_lcs = extractor.lcs[target_idx]
    scene_3d = extractor.scene_model_cube.reshape((nt, ny, nx))

    # ── Row 0: Full-width metadata card (three equal columns) ──────────────────
    ax_meta = fig.add_subplot(gs[0, :])
    ax_meta.axis("off")
    obs_text, sw_text, target_text = _format_metadata_summary(extractor, target_idx, meta_df=meta_df)
    _meta_kw = dict(va="top", ha="left", transform=ax_meta.transAxes, family="monospace", fontsize=10.5)
    ax_meta.text(0.01,       0.98, obs_text,    **_meta_kw)
    ax_meta.text(1 / 3 + 0.01, 0.98, sw_text,  **_meta_kw)
    ax_meta.text(2 / 3 + 0.01, 0.98, target_text, **_meta_kw)
    ax_meta.patch.set(linewidth=1.2, edgecolor="#cbd5e1", facecolor="#f6f8fa", visible=True, zorder=-1)
    ax_meta.axvline(1 / 3, color="#cbd5e1", lw=1.0)
    ax_meta.axvline(2 / 3, color="#cbd5e1", lw=1.0)

    # ── Row 1 ──────────────────────────────────────────────────────────────────

    # Row 1, Col 0: Cutout image at random epoch
    ax_cut = fig.add_subplot(gs[1, 0])
    img_rand = extractor.flux_3d[t_rand]
    norm_cut = _safe_asinh_norm(img_rand)

    srow, scol = extractor.pixel_coordinates(frame_index=t_rand)
    col_min = extractor.column[t_rand].min()
    row_min = extractor.row[t_rand].min()
    scol_plot = scol - col_min if np.nanmean(scol) >= col_min else scol
    srow_plot = srow - row_min if np.nanmean(srow) >= row_min else srow

    snr_mask_2d = None
    if "aperture_snr" in t_lcs and "aperture_mask" in t_lcs["aperture_snr"]:
        snr_mask_2d = np.asarray(t_lcs["aperture_snr"]["aperture_mask"][t_rand], dtype=bool).reshape(ny, nx)

    plot_img_aperture(
        img=img_rand,
        aperture_mask=snr_mask_2d,
        cbar=True,
        ax=ax_cut,
        corner=(0, 0),
        marker=(float(srow_plot[target_idx]), float(scol_plot[target_idx])),
        title=f"Cutout Image (Epoch {t_rand})",
        cnorm=norm_cut,
        cmap="viridis",
    )
    other_mask = np.arange(len(scol_plot)) != target_idx
    if np.any(other_mask):
        ax_cut.scatter(scol_plot[other_mask], srow_plot[other_mask], marker=".", s=22, color="cyan", zorder=2)
    cut_legend = [Line2D([0], [0], marker="x", color="deeppink", lw=0, ms=8, mew=1.8, label="Target")]
    if np.any(other_mask):
        cut_legend.append(
            Line2D([0], [0], marker=".", color="none", markerfacecolor="cyan", markeredgecolor="cyan", ms=7, label="Sources")
        )
    if snr_mask_2d is not None:
        cut_legend.append(Patch(edgecolor="deeppink", facecolor="none", lw=1.4, label="SNR Aperture"))
    ax_cut.legend(handles=cut_legend, loc="upper right", fontsize=9)

    # Row 1, Col 1: Binary DQ pixel mask (masked = 1, good = 0)
    ax_dq = fig.add_subplot(gs[1, 1])
    if hasattr(extractor, "pixel_mask") and extractor.pixel_mask is not None:
        pm = extractor.pixel_mask
        # pixel_mask is True where pixels are GOOD; masked pixels are False
        good_frame = np.asarray(pm[t_rand], dtype=bool).reshape(ny, nx)
        masked_frame = (~good_frame).astype(np.float32)
    elif dq_3d is not None:
        dq_frame = np.asarray(dq_3d[t_rand], dtype=np.uint32)
        # get the dq_mask used by the extractor
        dq_mask_obj = getattr(extractor, "dq_mask", None)
        if dq_mask_obj is not None and hasattr(dq_mask_obj, "good_mask"):
            good_frame = dq_mask_obj.good_mask(dq_frame)
            masked_frame = (~np.asarray(good_frame, dtype=bool)).astype(np.float32)
        else:
            masked_frame = (dq_frame > 0).astype(np.float32)
    else:
        masked_frame = np.zeros((ny, nx), dtype=np.float32)

    n_flagged = int(np.sum(masked_frame > 0))
    n_total = ny * nx
    frac_str = f"{100.0 * n_flagged / max(n_total, 1):.1f}%"

    # Determine mask mode label for the title
    dq_mask_obj = getattr(extractor, "dq_mask", None)
    if dq_mask_obj is not None:
        dq_mode = getattr(dq_mask_obj, "mode", None) or getattr(dq_mask_obj, "name", None)
        if dq_mode is None:
            # fall back to repr
            dq_mode = repr(dq_mask_obj).split("(")[0]
    else:
        dq_mode = "unknown"
    dq_title = f"DQ Mask ('{dq_mode}') — Epoch {t_rand}\n{n_flagged}/{n_total} px flagged ({frac_str})"

    ax_dq.imshow(masked_frame, origin="lower", cmap="Reds", vmin=0.0, vmax=1.0)
    ax_dq.set_title(dq_title, fontsize=9)
    ax_dq.set_xlabel("Pixel Column")
    ax_dq.set_ylabel("Pixel Row")

    # Row 1, Col 2: Oversampled ePSF model
    ax_epsf = fig.add_subplot(gs[1, 2])
    epsf_data = np.asarray(epsf_model.data, dtype=np.float64)
    osamp = getattr(epsf_model, "oversampling", (1, 1))
    os_val = osamp[0] if hasattr(osamp, "__len__") else osamp
    pos_epsf = epsf_data[np.isfinite(epsf_data) & (epsf_data > 0)]
    norm_epsf = (
        simple_norm(pos_epsf, "log", percent=99.5)
        if len(pos_epsf) > 0 and np.min(pos_epsf) < np.max(pos_epsf)
        else _safe_asinh_norm(epsf_data)
    )
    im_ep = ax_epsf.imshow(epsf_data, origin="lower", cmap="magma", norm=norm_epsf)
    plt.colorbar(im_ep, ax=ax_epsf, fraction=0.046, pad=0.04, label="ePSF Intensity")
    ax_epsf.set_title(f"ePSF Model ({os_val}x Oversampled)")
    ax_epsf.set_xlabel("Subpixel X")
    ax_epsf.set_ylabel("Subpixel Y")

    # ── Row 2 ──────────────────────────────────────────────────────────────────

    # Row 2, Col 0: ePSF model scene at random epoch
    ax_scene = fig.add_subplot(gs[2, 0])
    scene_rand = scene_3d[t_rand]
    im_sc = ax_scene.imshow(scene_rand, origin="lower", cmap="viridis", norm=norm_cut)
    plt.colorbar(im_sc, ax=ax_scene, fraction=0.046, pad=0.04, label="Flux [DN/s]")
    ax_scene.set_title(f"ePSF Model Scene Flux (Epoch {t_rand})")
    ax_scene.set_xlabel("Pixel Column")
    ax_scene.set_ylabel("Pixel Row")

    # Row 2, Col 1: Time-averaged PSF residual
    ax_avgres = fig.add_subplot(gs[2, 1])
    res_psf_3d = extractor.flux_3d - scene_3d
    mean_res = np.nanmean(res_psf_3d, axis=0)
    im_ar = ax_avgres.imshow(
        mean_res, origin="lower", cmap="RdBu_r", norm=_symmetric_div_norm(mean_res)
    )
    plt.colorbar(im_ar, ax=ax_avgres, fraction=0.046, pad=0.04, label="Mean(Data - Model) [DN/s]")
    ax_avgres.set_title("Time-Averaged ePSF Residual")
    ax_avgres.set_xlabel("Pixel Column")
    ax_avgres.set_ylabel("Pixel Row")

    # Row 2, Col 2: dx vs dy centroid offsets from PSF fitting
    # lc_extractor stores offsets as "dcol" (column = x) and "drow" (row = y)
    ax_offsets = fig.add_subplot(gs[2, 2])
    psf_lc = t_lcs.get("psf", {})
    dx_arr = np.asarray(psf_lc.get("dcol", []), dtype=np.float64)
    dy_arr = np.asarray(psf_lc.get("drow", []), dtype=np.float64)
    t_arr = np.asarray(extractor.time, dtype=np.float64)
    if len(dx_arr) > 0 and len(dy_arr) > 0 and len(dx_arr) == len(dy_arr):
        finite_off = np.isfinite(dx_arr) & np.isfinite(dy_arr)
        if np.any(finite_off):
            sc = ax_offsets.scatter(
                dx_arr[finite_off], dy_arr[finite_off],
                c=t_arr[finite_off] if len(t_arr) == len(dx_arr) else np.arange(np.sum(finite_off)),
                cmap="plasma", s=14, alpha=0.75, zorder=3,
            )
            plt.colorbar(sc, ax=ax_offsets, fraction=0.046, pad=0.04,
                         label="Time [JD/MJD]" if t_arr[0] < 2_400_000.0 else "Time [JD]")
            ax_offsets.axhline(0, color="0.5", lw=0.8, ls="--")
            ax_offsets.axvline(0, color="0.5", lw=0.8, ls="--")
            ax_offsets.set_xlabel("dx [pix]")
            ax_offsets.set_ylabel("dy [pix]")
            ax_offsets.set_title("PSF Centroid Offsets (dx vs dy)")
            ax_offsets.grid(True, alpha=0.25)
        else:
            ax_offsets.axis("off")
            ax_offsets.text(0.5, 0.5, "No finite centroid offsets", ha="center", va="center", color="0.45")
    else:
        ax_offsets.axis("off")
        ax_offsets.text(0.5, 0.5, "Centroid Offsets\nNot Available\n(enable fit_offsets)", ha="center", va="center", color="0.45", fontsize=11)

    # ── Row 3 ──────────────────────────────────────────────────────────────────

    # Row 3, Col 0: DIA Reference Image
    ax_ref = fig.add_subplot(gs[3, 0])
    dia_ref = getattr(extractor, "dia_reference", {}).get(target_idx)
    if dia_ref is not None and "ref_img" in dia_ref:
        ref_img = np.asarray(dia_ref["ref_img"], dtype=np.float64)
        im_ref = ax_ref.imshow(ref_img, origin="lower", cmap="viridis", norm=_safe_asinh_norm(ref_img))
        plt.colorbar(im_ref, ax=ax_ref, fraction=0.046, pad=0.04, label="Flux [DN/s]")
        ax_ref.set_title(f"DIA Reference Image ({dia_ref.get('oversampling', '?')}x)")
    else:
        ax_ref.axis("off")
        ax_ref.text(0.5, 0.5, "DIA Reference\nNot Available", ha="center", va="center", color="0.45")
    ax_ref.set_xlabel("Pixel Column")
    ax_ref.set_ylabel("Pixel Row")

    # Row 3, Col 1: Time-averaged DIA difference image
    ax_diff = fig.add_subplot(gs[3, 1])
    diff_3d = extractor.diff_flux_3d if hasattr(extractor, "diff_flux_3d") else None
    if diff_3d is not None:
        mean_diff = np.nanmean(diff_3d, axis=0)
        im_df = ax_diff.imshow(
            mean_diff, origin="lower", cmap="RdBu_r", norm=_symmetric_div_norm(mean_diff)
        )
        plt.colorbar(im_df, ax=ax_diff, fraction=0.046, pad=0.04, label="Mean Diff Flux [DN/s]")
        ax_diff.set_title("DIA Time-Averaged Difference Image")
    else:
        ax_diff.axis("off")
        ax_diff.text(0.5, 0.5, "DIA Difference Cube\nNot Available", ha="center", va="center", color="0.45")
    ax_diff.set_xlabel("Pixel Column")
    ax_diff.set_ylabel("Pixel Row")

    # Row 3, Col 2: Histogram of all-pixel, all-epoch residuals (PSF vs PSF_DIA)
    ax_hist = fig.add_subplot(gs[3, 2])
    valid_3d = (
        np.asarray(extractor.pixel_mask, dtype=bool).reshape((nt, ny, nx))
        if hasattr(extractor, "pixel_mask") and extractor.pixel_mask is not None
        else np.ones((nt, ny, nx), dtype=bool)
    )
    psf_res_flat = res_psf_3d[valid_3d & np.isfinite(res_psf_3d)]

    dia_model_3d = getattr(extractor, "dia_model_cube", None)
    if diff_3d is not None and dia_model_3d is not None:
        res_dia_3d = diff_3d - dia_model_3d
        dia_res_flat = res_dia_3d[valid_3d & np.isfinite(res_dia_3d)]
    else:
        dia_res_flat = np.empty(0, dtype=np.float64)

    all_res = (
        np.concatenate([psf_res_flat, dia_res_flat])
        if len(dia_res_flat) > 0
        else psf_res_flat
    )
    if len(all_res) > 0:
        q_lo, q_hi = np.nanpercentile(all_res, [0.2, 99.8])
        h_lim = max(abs(float(q_lo)), abs(float(q_hi)), 1e-3)
        bins = np.linspace(-h_lim, h_lim, 60)
        if len(psf_res_flat) > 0:
            rms_p = float(np.sqrt(np.mean(psf_res_flat ** 2)))
            ax_hist.hist(
                psf_res_flat, bins=bins, density=True, histtype="step", lw=1.8,
                color="tab:blue", label=f"PSF (RMS={rms_p:.3f})",
            )
        if len(dia_res_flat) > 0:
            rms_d = float(np.sqrt(np.mean(dia_res_flat ** 2)))
            ax_hist.hist(
                dia_res_flat, bins=bins, density=True, histtype="step", lw=1.8,
                color="tab:red", label=f"PSF_DIA (RMS={rms_d:.3f})",
            )
        ax_hist.set_yscale("log")
        ax_hist.legend(loc="upper right", fontsize=10)
    ax_hist.set_title("All-Pixel / All-Epoch Residuals")
    ax_hist.set_xlabel("Residual Flux [DN/s]")
    ax_hist.set_ylabel("Normalized Density")
    ax_hist.grid(True, alpha=0.25)

    # ── Rows 4 & 5: Light Curves ───────────────────────────────────────────────
    times = np.asarray(extractor.time, dtype=np.float64)
    finite_t = times[np.isfinite(times)]
    t0 = float(finite_t[0]) if len(finite_t) > 0 else 0.0
    t_unit_tag = "MJD" if t0 < 2_400_000.0 else "JD"

    ax_lc_dir = fig.add_subplot(gs[4, :])
    _plot_lc_panel(
        ax=ax_lc_dir, t_lcs=t_lcs, t0=t0,
        psf_key="psf", psf_label="Direct PSF", ap_suffix="",
        title="Direct Photometry (PSF & Corrected Apertures)",
    )

    ax_lc_dia = fig.add_subplot(gs[5, :], sharex=ax_lc_dir)
    _plot_lc_panel(
        ax=ax_lc_dia, t_lcs=t_lcs, t0=t0,
        psf_key="psf_dia", psf_label="DIA PSF (+Ref)", ap_suffix="_dia",
        title="DIA Photometry (PSF & Corrected Apertures + Reference Flux)",
    )
    plt.setp(ax_lc_dir.get_xticklabels(), visible=False)
    ax_lc_dia.set_xlabel(f"Time − {t0:.4f} [{t_unit_tag} days]")

    os.makedirs(os.path.dirname(os.path.abspath(output_png)), exist_ok=True)
    plt.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Saved diagnostic figure to {output_png}")


def extract_lightcurve(
    ra: float,
    dec: float,
    pid: int,
    filter_name: str,
    detector: Union[str, int],
    cutout_size: int = 25,
    aperture_radii: Union[float, List[float]] = 3.0,
    model_bkg: bool = True,
    fit_offsets: bool = True,
    catalog: Optional[str] = None,
    epsf: Optional[str] = None,
    image_list: Optional[str] = None,
    output_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    max_files: Optional[int] = None,
    n_workers: int = 8,
    plot: bool = False,
    to_s3: bool = False,
    do_dia: bool = False,
    use_dumo: bool = False,
    execution_plan: int = 1,
    use_s3: Optional[bool] = None,
    **kwargs: Any,
) -> str:
    """
    Execute full light curve extraction for given target coordinates and observation metadata.
    """
    det_int, det_str = normalize_detector(detector)
    filter_upper = filter_name.strip().upper()
    filter_lower = filter_name.strip().lower()
    data_dir = kwargs.pop("data_dir", None)
    pid_dir = resolve_pid_dir(pid, data_dir=data_dir)

    if isinstance(aperture_radii, (int, float)):
        aperture_radii = [float(aperture_radii)]

    log.info("=" * 60)
    log.info("Starting Roman Light Curve Extraction")
    log.info(f"Target Coordinates : RA={ra:.6f} deg, Dec={dec:.6f} deg")
    log.info(f"Observation Params : PID={pid}, Filter={filter_upper}, SCA={det_int:02d}")
    log.info(f"Cutout Dimension   : {cutout_size}x{cutout_size} pixels")
    log.info(f"Aperture Radii     : {aperture_radii} pixels")
    log.info(f"Fit Offsets        : {fit_offsets}")
    log.info(f"Model Background   : {model_bkg}")
    log.info(f"Run DIA (blotblob) : {do_dia}")
    log.info("=" * 60)

    # 1. Locate L2 ASDF files
    if image_list is not None:
        if not os.path.isfile(image_list):
            raise FileNotFoundError(f"Image list file not found: {image_list}")
        with open(image_list, "r") as f:
            l2_files = [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
        if not l2_files:
            raise ValueError(f"No valid image file paths found in {image_list}")
        if max_files is not None and max_files > 0:
            l2_files = l2_files[:max_files]
        log.info(f"Loaded {len(l2_files)} L2 exposures from image list file: {image_list}")
    else:
        l2_files = find_l2_files(
            pid=pid,
            detector_int=det_int,
            filter_name=filter_upper,
            max_files=max_files,
            execution_plan=execution_plan,
            use_s3=use_s3,
        )

    # 2. Extract photometric calibration metadata and execution plan from L2 exposures
    is_remote_mast = bool(l2_files) and not os.path.isfile(l2_files[0]) and not str(l2_files[0]).startswith("s3://")
    mission_obj = _get_default_mission() if is_remote_mast else None
    exec_plan = extract_exec_plan_from_asdf_names(l2_files)
    log.info(f"Reading photometric metadata from {os.path.basename(l2_files[0])}...")
    with _open_asdf(l2_files[0], mission=mission_obj) as af:
        phot_dict = af["roman"]["meta"]["photometry"].copy()

    # 3. Load standardized catalog and ensure filter flux column exists
    cat_df = load_catalog(
        source=catalog,
        pid=pid,
        detector=det_int,
        filter_name=filter_upper,
        l2_files=l2_files,
        phot_meta=phot_dict,
    )
    resolved_cat_path = str(cat_df.attrs.get("catalog_path", catalog or ""))

    mag_col = f"{filter_lower}_ab_mag"
    flux_col = f"{filter_lower}_flux"

    # 4. Extract cutouts using roman-cuts
    log.info(f"Extracting {cutout_size}x{cutout_size} cutouts across {len(l2_files)} exposures...")
    cutout_cubes, metadatas, gwcsss = make_cutout(
        l2_files,
        ra=ra,
        dec=dec,
        size=(cutout_size, cutout_size),
        mission=mission_obj,
        lite=False,
        n_workers=n_workers,
    )

    cube = cutout_cubes[0]
    meta_df = metadatas[0]
    gwcs_list = gwcsss[0]

    # Convert mid_time to numerical JD (preserving NaN for failed frames)
    meta_df["mid_time"] = coerce_mid_time_to_jd(meta_df["mid_time"])

    # Filter empty / out-of-bounds epochs
    keep = meta_df["in_bounds"].values
    cube = tuple(p[keep] for p in cube)
    meta_df = meta_df[keep]
    gwcs_list = [item for item, kp in zip(gwcs_list, keep) if kp]

    nt = cube[0].shape[0]
    log.info(f"Retained {nt} valid in-bounds exposures.")
    if nt == 0:
        raise ValueError("Target coordinate is outside detector bounds for all provided exposures.")

    # 5. Load and adapt ePSF model
    if epsf is not None and epsf.strip().lower() == "crds":
        start_time = None
        if "start_time" in meta_df.columns and len(meta_df) > 0:
            st_val = meta_df["start_time"].iloc[0]
            if st_val is not None and str(st_val).strip():
                start_time = str(st_val)
        pos_xy = None
        if "input_position_original" in meta_df.columns and len(meta_df) > 0:
            pts = [p for p in meta_df["input_position_original"] if p is not None and np.all(np.isfinite(p))]
            if pts:
                pos_xy = (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))
        resolved_epsf_path = str(fetch_crds_epsf(det_int, filter_upper, start_time=start_time))
        log.info(f"Loading CRDS ePSF model from {resolved_epsf_path} at position={pos_xy}")
        epsf_model, _ = load_crds_epsf(resolved_epsf_path, position=pos_xy, gridded=False)
    else:
        if epsf is not None:
            if not os.path.isfile(epsf):
                raise FileNotFoundError(f"ePSF model file not found: {epsf}")
            resolved_epsf_path = os.path.abspath(epsf)
            log.info(f"Loading ePSF model from {resolved_epsf_path}")
        else:
            resolved_epsf_path = find_epsf_path(
                pid=pid,
                detector_int=det_int,
                filter_name=filter_upper,
            )
        epsf_model, _ = load_epsf(resolved_epsf_path)
    psf_adapter = PhotutilsPSFAdapter(epsf_model)

    # 6. Filter local catalog sources within cutout footprint
    ref_gwcs = gwcs_list[0]
    src_coords = SkyCoord(
        ra=cat_df["ra"].to_numpy() * u.deg,
        dec=cat_df["dec"].to_numpy() * u.deg,
        frame="icrs",
    )
    col_src, row_src = ref_gwcs.world_to_pixel(src_coords)
    margin = 2.0
    in_cutout = (
        (col_src >= -margin)
        & (col_src < cutout_size + margin)
        & (row_src >= -margin)
        & (row_src < cutout_size + margin)
    )
    if flux_col in cat_df.columns:
        in_cutout &= np.isfinite(cat_df[flux_col].to_numpy()) & (cat_df[flux_col].to_numpy() > 0)

    cutout_sources = cat_df[in_cutout].copy().reset_index(drop=True)
    if len(cutout_sources) == 0:
        raise ValueError("No catalog sources found within the cutout footprint.")

    # Locate target star index in cutout catalog
    target_dist = np.hypot(cutout_sources["ra"] - ra, cutout_sources["dec"] - dec)
    target_idx = int(np.argmin(target_dist))
    log.info(
        f"Located target star at index {target_idx} (separation: {np.degrees(target_dist[target_idx])*3600:.2f} arcsec)."
    )

    # 7. Assemble 3D arrays for LCExtractor
    flux_3d = cube[0].copy()
    flux_err_3d = cube[1].copy()

    col_3d = np.zeros((nt, cutout_size, cutout_size), dtype=np.float64)
    row_3d = np.zeros((nt, cutout_size, cutout_size), dtype=np.float64)
    ra_3d = np.zeros((nt, cutout_size, cutout_size), dtype=np.float64)
    dec_3d = np.zeros((nt, cutout_size, cutout_size), dtype=np.float64)

    cutout_col_grid, cutout_row_grid = np.meshgrid(
        np.arange(cutout_size, dtype=np.float64),
        np.arange(cutout_size, dtype=np.float64),
        indexing="xy",
    )

    for t in range(nt):
        row_t = meta_df.iloc[t]
        orig_y = row_t["input_position_original"][0] - row_t["input_position_cutout"][0]
        orig_x = row_t["input_position_original"][1] - row_t["input_position_cutout"][1]
        col_3d[t] = orig_x + cutout_col_grid
        row_3d[t] = orig_y + cutout_row_grid

        grid = gwcs_list[t].pixel_to_world(cutout_col_grid, cutout_row_grid)
        ra_3d[t], dec_3d[t] = grid.ra.deg, grid.dec.deg

    target_source_id = resolve_catalog_target_id(cutout_sources, target_idx)

    adapted_wcss = [GWCSAdapter(g) for g in gwcs_list]
    metadata: Dict[str, Any] = {
        "MISSION": "Roman",
        "TELESCOP": "Roman",
        "INSTRUME": "WFI",
        "PID": int(pid),
        "PROGRAM": int(pid),
        "SCA": det_int,
        "DETECTOR": f"WFI{det_int:02d}",
        "FILTER": filter_upper,
        "CUTSIZE": cutout_size,
        "RA_OBJ": float(ra),
        "DEC_OBJ": float(dec),
        "TARGETID": target_source_id if target_source_id is not None else format_coord_id(ra, dec),
        "CATFILE": os.path.basename(resolved_cat_path),
        "CATPATH": resolved_cat_path,
        "EPSFFILE": os.path.basename(resolved_epsf_path),
        "EPSFPATH": resolved_epsf_path,
    }
    if exec_plan is not None:
        metadata["EXECPLAN"] = exec_plan

    # Romancal pipeline version from the cutout metadata dataframe
    if "calibration_software_version" in meta_df.columns:
        cal_vers = meta_df["calibration_software_version"].dropna().unique()
        if len(cal_vers):
            metadata["ROMANCAL_VERSION"] = str(cal_vers[0])
    if "calibration_software_name" in meta_df.columns:
        cal_names = meta_df["calibration_software_name"].dropna().unique()
        if len(cal_names):
            metadata["CAL_SOFTWARE"] = str(cal_names[0])

    # 8. Instantiate LCExtractor
    extractor = LCExtractor(
        time=meta_df["mid_time"].to_numpy(),
        flux=flux_3d,
        flux_err=flux_err_3d,
        ra=ra_3d,
        dec=dec_3d,
        sources=cutout_sources,
        column=col_3d,
        row=row_3d,
        wcs=adapted_wcss,
        meta=metadata,
        sources_flux_column=flux_col if flux_col in cutout_sources.columns else "flux",
        sources_mag_column=mag_col if mag_col in cutout_sources.columns else "mag",
        dithered=True,
        dq=cube[2] if len(cube) > 2 else None,
        dumo=cube[3] if len(cube) > 3 else None,
    )
    extractor.prf_model = psf_adapter

    # 9. Perform Photometry
    log.info("Fitting PRF and aperture photometry...")
    extractor.fit_prf_photometry(
        targets=[target_idx],
        model_bkg=model_bkg,
        bkg_nknots=3,
        fit_offsets=fit_offsets,
        do_aperture=True,
        aperture_radius=aperture_radii,
        do_dia=do_dia,
        use_dumo=use_dumo,
    )

    pid_dir = resolve_pid_dir(pid, data_dir=data_dir)

    # 10. Save light curve to FITS file using LCExtractor.to_fits
    sca_tag = f"sca{det_int:02d}"
    if output_dir is not None:
        target_folder = output_dir
    else:
        target_folder = os.path.join(pid_dir, "lightcurves", sca_tag)
    os.makedirs(target_folder, exist_ok=True)

    if output_path is None:
        fname = build_output_filename(
            pid=pid,
            detector=det_int,
            filter_name=filter_upper,
            ra=ra,
            dec=dec,
            source_id=target_source_id,
            file_type="lc",
        )
        output_path = os.path.join(target_folder, fname)
    elif not os.path.isabs(output_path) and os.path.dirname(output_path) == "":
        output_path = os.path.join(target_folder, output_path)

    extra_meta: Dict[str, Any] = {
        "EPSFFILE": os.path.basename(resolved_epsf_path),
        "EPSFPATH": resolved_epsf_path,
        "CATFILE": os.path.basename(resolved_cat_path),
        "CATPATH": resolved_cat_path,
    }

    extractor.to_fits(
        target=target_idx,
        path=output_path,
        overwrite=True,
        extra_meta=extra_meta,
        to_s3=to_s3,
        **kwargs,
    )
    log.info(f"Successfully saved light curve FITS to {output_path}")

    # 11. Diagnostic plot
    if plot:
        fname_base = os.path.splitext(os.path.basename(output_path))[0]
        fig_stem = fname_base[:-3] if fname_base.endswith("_lc") else fname_base
        figures_folder = os.path.join(pid_dir, "figures", sca_tag)
        os.makedirs(figures_folder, exist_ok=True)
        plot_path = os.path.join(figures_folder, f"{fig_stem}_fig.png")
        plot_diagnostics(
            extractor=extractor,
            target_idx=target_idx,
            epsf_model=epsf_model,
            output_png=plot_path,
            dq_3d=cube[2] if len(cube) > 2 else None,
            meta_df=meta_df,
        )

    return output_path


def main() -> None:
    """Entry point for CLI execution."""
    args = parse_args()
    try:
        extract_lightcurve(
            ra=args.ra,
            dec=args.dec,
            pid=args.pid,
            filter_name=args.filter,
            detector=args.detector,
            cutout_size=args.cutout_size,
            aperture_radii=args.aperture_radii,
            model_bkg=args.model_bkg,
            fit_offsets=args.fit_offsets,
            catalog=args.catalog,
            epsf=args.epsf,
            image_list=args.image_list,
            output_path=args.output,
            output_dir=args.output_dir,
            max_files=args.max_files,
            n_workers=args.n_workers,
            plot=args.plot,
            do_dia=args.do_dia,
            use_dumo=args.use_dumo,
            execution_plan=args.execution_plan,
            use_s3=args.s3,
        )
    except Exception as e:
        log.error(f"Extraction failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
