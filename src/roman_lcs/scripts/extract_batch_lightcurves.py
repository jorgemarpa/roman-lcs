"""
Command-line script and parallel batch extraction pipeline for Roman WFI stellar light curves.

Processes a batch of targets simultaneously:
1. Skips targets whose light curve FITS file already exists (unless --overwrite is set).
2. Performs multi-target cutout slicing in one go using roman_cuts.com.make_cutout,
   reading each L2 ASDF exposure only once across all targets.
3. Loads the global ePSF model once in the parent process.
4. Distributes individual target PRF & aperture light curve extractions across a configurable
   number of single-threaded CPU worker processes.
5. Saves per-target FITS light curves, per-target execution logs, and selective diagnostic plots.
"""

import argparse
import logging
import os
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from typing import Any, Dict, List, Optional, Union

# Enforce strict single-threaded execution per worker before importing numpy/scipy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from roman_cuts.com import make_cutout
from roman_cuts.com.io import _get_default_mission, _open_asdf
from roman_epsf import fetch_crds_epsf, load_crds_epsf, load_epsf
from tqdm.auto import tqdm

from roman_lcs import LCExtractor, PhotutilsPSFAdapter
from roman_lcs.catalog import format_coord_id, load_catalog
from roman_lcs.scripts.extract_lightcurve import (
    GWCSAdapter,
    build_output_filename,
    extract_exec_plan_from_asdf_names,
    find_epsf_path,
    find_l2_files,
    normalize_detector,
    plot_diagnostics,
    resolve_catalog_target_id,
    resolve_pid_dir,
)
from roman_lcs.utils import coerce_mid_time_to_jd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("roman_lc_extract_batch")


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments for Roman batch light curve extraction."""
    parser = argparse.ArgumentParser(
        description="Extract PRF and aperture light curves for a batch of targets from Roman WFI observations.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Batch target file & observation identity
    parser.add_argument(
        "-f",
        "--targets-file",
        type=str,
        required=True,
        help="Path to target list text file (format: ra dec cutout_size plot_flag target_id).",
    )
    parser.add_argument("--pid", type=int, required=True, help="Roman Program/Observation identification number (e.g. 1055).")
    parser.add_argument("--filter", type=str, required=True, help="Filter name (e.g. 'F146', case-insensitive).")
    parser.add_argument("--detector", type=str, required=True, help="Detector number or identifier (e.g. 2, '2', 'WFI02', 'SCA02').")

    # Worker allocation
    parser.add_argument(
        "-j",
        "--n-extract-workers",
        type=int,
        default=8,
        help="Number of parallel single-CPU worker processes for LCExtractor fitting.",
    )
    parser.add_argument(
        "--n-cutout-workers",
        type=int,
        default=8,
        help="Number of concurrent I/O threads/workers for make_cutout.",
    )

    # Optional extraction parameters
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
        help="Stream public L2 ASDFs directly from AWS S3 (auto-enabled in --smdc; disabled locally).",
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
        help="Text file containing list of L2 ASDF paths, one per line.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Input data directory containing catalogs, epsf, and optional L2 files.",
    )
    parser.add_argument(
        "--output-data-dir",
        type=str,
        default=None,
        help="Base output directory for pid<PID>/{lightcurves,logs,figures} hierarchy (defaults to --data-dir).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Explicit target folder where light curve FITS files will be saved.",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help="Output directory for per-target logs.",
    )
    parser.add_argument(
        "--figure-dir",
        type=str,
        default=None,
        help="Output directory for diagnostic plots.",
    )
    parser.add_argument(
        "--mast-l2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Query MAST directly for L2 exposures instead of searching --data-dir locally.",
    )
    parser.add_argument(
        "--env-file",
        type=str,
        default=None,
        help="Path to env/config file setting MAST_API_TOKEN (e.g. /home/jimartin/trexs/env_config/romcom_config.env).",
    )
    parser.add_argument(
        "--smdc",
        action="store_true",
        default=False,
        help="Use SMDC compute-node defaults (ROMAN_ENV=smdc, inputs under /home/jimartin/romcom, outputs under /data/jimartin/romcom).",
    )
    parser.add_argument(
        "--execution-plan",
        type=int,
        default=1,
        help="Roman execution plan number used when querying/filtering L2 exposures (default: 1).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Limit number of L2 exposures to process (useful for quick verification).",
    )
    parser.add_argument(
        "--max-targets",
        type=int,
        default=None,
        help="Limit number of targets to extract from the batch file.",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Overwrite existing light curve FITS files. By default, existing targets are skipped.",
    )

    return parser.parse_args(args)


def load_targets_file(targets_path: str, max_targets: Optional[int] = None) -> pd.DataFrame:
    """Read space-separated target list text file."""
    rows = []
    with open(targets_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            ra = float(parts[0])
            dec = float(parts[1])
            cutout_size = int(parts[2]) if len(parts) >= 3 else 25
            plot_flag = int(parts[3]) if len(parts) >= 4 else 0
            target_id = parts[4] if len(parts) >= 5 else format_coord_id(ra, dec)
            rows.append({
                "ra": ra,
                "dec": dec,
                "cutout_size": cutout_size,
                "plot_flag": plot_flag,
                "target_id": target_id,
            })
            if max_targets is not None and len(rows) >= max_targets:
                break
    return pd.DataFrame(rows)


_WORKER_EPSF_MODEL = None


def _init_batch_worker(epsf_model: Any) -> None:
    """Store shared ePSF model (ImagePSF or pre-sliced GriddedPSFModel) once per worker."""
    global _WORKER_EPSF_MODEL
    _WORKER_EPSF_MODEL = epsf_model


def _slice_catalog_for_target(
    cat_df: pd.DataFrame,
    cat_ra: np.ndarray,
    cat_dec: np.ndarray,
    cat_valid_flux: np.ndarray,
    ra: float,
    dec: float,
    cutout_size: int,
) -> pd.DataFrame:
    """Pre-slice catalog rows to a conservative sky box around (ra, dec)."""
    half_arcsec = float(cutout_size) * 0.12 + 4.0
    d_dec = half_arcsec / 3600.0
    d_ra = d_dec / max(float(np.cos(np.deg2rad(dec))), 0.1)
    delta_ra = np.abs((cat_ra - ra + 180.0) % 360.0 - 180.0)
    mask = (delta_ra <= d_ra) & (np.abs(cat_dec - dec) <= d_dec) & cat_valid_flux
    return cat_df.loc[mask].copy().reset_index(drop=True)


def _process_single_target_worker(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """
    Worker function executed in an isolated process on a single CPU core.
    Configures a per-target log file, runs LCExtractor, and outputs results.
    """
    t_start = time.time()
    target_id = bundle["target_id"]
    ra = bundle["ra"]
    dec = bundle["dec"]
    cutout_size = bundle["cutout_size"]
    plot_flag = bundle["plot_flag"]
    output_fits_path = bundle["output_fits_path"]
    log_file_path = bundle["log_file_path"]
    figure_path = bundle["figure_path"]

    # 1. Setup isolated file logging for this target
    os.makedirs(os.path.dirname(os.path.abspath(log_file_path)), exist_ok=True)
    target_logger = logging.getLogger(f"target_{target_id}")
    target_logger.setLevel(logging.INFO)
    target_logger.handlers.clear()
    fh = logging.FileHandler(log_file_path, mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    target_logger.addHandler(fh)

    try:
        target_logger.info(f"Starting extraction for target {target_id} (RA={ra:.6f}, Dec={dec:.6f})")
        
        cube = bundle["cube"]
        meta_df = bundle["meta_df"]
        gwcs_list = bundle["gwcs_list"]
        cat_df = bundle["cat_df"]
        epsf_model = bundle.get("epsf_model")
        if epsf_model is None:
            epsf_model = _WORKER_EPSF_MODEL
        flux_col = bundle["flux_col"]
        mag_col = bundle["mag_col"]
        model_bkg = bundle["model_bkg"]
        fit_offsets = bundle["fit_offsets"]
        do_dia = bundle.get("do_dia", False)
        use_dumo = bundle.get("use_dumo", False)
        aperture_radii = bundle["aperture_radii"]
        meta_base = bundle["meta_base"]

        # Filter empty / out-of-bounds exposures
        keep = meta_df["in_bounds"].values
        cube = tuple(p[keep] for p in cube)
        meta_df = meta_df[keep].reset_index(drop=True)
        gwcs_list = [item for item, kp in zip(gwcs_list, keep) if kp]

        nt = cube[0].shape[0]
        target_logger.info(f"Retained {nt} valid in-bounds exposures.")
        if nt == 0:
            target_logger.warning("Target is out of bounds for all provided exposures. Skipping.")
            fh.close()
            return {"target_id": target_id, "status": "skipped_out_of_bounds", "nt": 0, "elapsed": time.time() - t_start}

        # Adapt ePSF model (interpolate 2D ImagePSF at target position if given a GriddedPSFModel)
        from photutils.psf import GriddedPSFModel

        if isinstance(epsf_model, GriddedPSFModel):
            pos_xy = None
            if "input_position_original" in meta_df.columns and len(meta_df) > 0:
                pts = [p for p in meta_df["input_position_original"] if p is not None and np.all(np.isfinite(p))]
                if pts:
                    pos_xy = (float(np.mean([p[0] for p in pts])), float(np.mean([p[1] for p in pts])))
            epsf_model, _ = load_crds_epsf(epsf_model, position=pos_xy, gridded=False)
        psf_adapter = PhotutilsPSFAdapter(epsf_model)

        # Filter catalog sources within cutout footprint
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
            target_logger.error("No catalog sources found within cutout footprint.")
            fh.close()
            return {"target_id": target_id, "status": "failed_no_sources", "nt": nt, "elapsed": time.time() - t_start}

        # Locate target star index in cutout catalog
        target_dist = np.hypot(cutout_sources["ra"] - ra, cutout_sources["dec"] - dec)
        target_idx = int(np.argmin(target_dist))
        target_logger.info(
            f"Target star index {target_idx} (separation: {np.degrees(target_dist[target_idx])*3600:.3f} arcsec), "
            f"{len(cutout_sources)} total catalog sources in cutout."
        )

        # Assemble 3D arrays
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

        for t_idx in range(nt):
            row_t = meta_df.iloc[t_idx]
            orig_y = row_t["input_position_original"][0] - row_t["input_position_cutout"][0]
            orig_x = row_t["input_position_original"][1] - row_t["input_position_cutout"][1]
            col_3d[t_idx] = orig_x + cutout_col_grid
            row_3d[t_idx] = orig_y + cutout_row_grid

            grid = gwcs_list[t_idx].pixel_to_world(cutout_col_grid, cutout_row_grid)
            ra_3d[t_idx], dec_3d[t_idx] = grid.ra.deg, grid.dec.deg

        adapted_wcss = [GWCSAdapter(g) for g in gwcs_list]
        cat_target_id = resolve_catalog_target_id(cutout_sources, target_idx)
        metadata = dict(meta_base)
        metadata["CUTSIZE"] = cutout_size
        metadata["RA_OBJ"] = float(ra)
        metadata["DEC_OBJ"] = float(dec)
        metadata["TARGETID"] = cat_target_id if cat_target_id is not None else target_id

        # Initialize LCExtractor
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
        extractor.quiet = True

        # Run photometry
        target_logger.info("Fitting PRF and aperture photometry...")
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

        # Save light curve FITS
        os.makedirs(os.path.dirname(os.path.abspath(output_fits_path)), exist_ok=True)
        extractor.to_fits(
            target=target_idx,
            path=output_fits_path,
            overwrite=True,
        )
        target_logger.info(f"Successfully saved FITS light curve to {output_fits_path}")

        # Optional diagnostic plot
        if plot_flag:
            target_logger.info(f"Generating diagnostic figure at {figure_path}...")
            os.makedirs(os.path.dirname(os.path.abspath(figure_path)), exist_ok=True)
            plot_diagnostics(
                extractor=extractor,
                target_idx=target_idx,
                epsf_model=epsf_model,
                output_png=figure_path,
                dq_3d=cube[2] if len(cube) > 2 else None,
            )
            target_logger.info("Diagnostic figure saved.")

        elapsed = time.time() - t_start
        target_logger.info(f"Completed target {target_id} in {elapsed:.2f}s.")
        fh.close()
        return {
            "target_id": target_id,
            "status": "success",
            "nt": nt,
            "elapsed": elapsed,
            "output_fits": output_fits_path,
        }

    except Exception as e:
        target_logger.exception(f"Error during extraction of {target_id}: {e}")
        fh.close()
        return {
            "target_id": target_id,
            "status": "failed",
            "error": str(e),
            "elapsed": time.time() - t_start,
        }


def _load_env_file(env_file: Optional[str]) -> None:
    """Populate environment variables (e.g. MAST_API_TOKEN) from a config/token file."""
    if not env_file:
        return
    path = os.path.abspath(os.path.expanduser(env_file))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Environment/token file not found: {path}")
    loaded = False
    try:
        from dotenv import load_dotenv

        load_dotenv(path, override=True)
        loaded = True
    except Exception:
        pass
    if not loaded or not os.environ.get("MAST_API_TOKEN"):
        with open(path, "r") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if s.startswith("export "):
                    s = s[len("export "):].strip()
                if "=" in s:
                    k, v = s.split("=", 1)
                    os.environ[k.strip()] = v.strip().strip("\"'")
                elif not os.environ.get("MAST_API_TOKEN"):
                    os.environ["MAST_API_TOKEN"] = s
    log.info(f"Loaded environment configuration from {path}")


def _resolve_output_pid_dir(pid: int, output_data_dir: str) -> str:
    """Resolve explicit output PID directory without falling back to unrelated local dirs."""
    pid_int = int(pid)
    pid_5 = f"pid{pid_int:05d}"
    pid_short = f"pid{pid_int}"
    norm = os.path.normpath(os.path.expanduser(output_data_dir))
    base_low = os.path.basename(norm).lower()
    if base_low in (pid_5, pid_short):
        return norm
    if os.path.isdir(os.path.join(norm, pid_short)) and not os.path.isdir(os.path.join(norm, pid_5)):
        return os.path.join(norm, pid_short)
    return os.path.join(norm, pid_5)


def extract_batch_lightcurves(
    targets_file: str,
    pid: int,
    filter_name: str,
    detector: Union[str, int],
    n_extract_workers: int = 8,
    n_cutout_workers: int = 8,
    aperture_radii: Union[float, List[float]] = 3.0,
    model_bkg: bool = True,
    fit_offsets: bool = True,
    catalog: Optional[str] = None,
    epsf: Optional[str] = None,
    image_list: Optional[str] = None,
    output_dir: Optional[str] = None,
    log_dir: Optional[str] = None,
    figure_dir: Optional[str] = None,
    data_dir: Optional[str] = None,
    output_data_dir: Optional[str] = None,
    max_files: Optional[int] = None,
    max_targets: Optional[int] = None,
    overwrite: bool = False,
    do_dia: bool = False,
    use_dumo: bool = False,
    mast_l2: bool = False,
    env_file: Optional[str] = None,
    smdc: bool = False,
    execution_plan: int = 1,
    use_s3: Optional[bool] = None,
) -> None:
    """Execute batch light curve extraction for a list of targets."""
    t0_batch = time.time()
    filter_upper = filter_name.strip().upper()
    det_int, _ = normalize_detector(detector)

    if smdc:
        os.environ["ROMAN_ENV"] = "smdc"
        if data_dir is None:
            data_dir = "/home/jimartin/romcom"
        if output_data_dir is None:
            output_data_dir = "/data/jimartin/romcom"
        if env_file is None and os.path.isfile("/home/jimartin/trexs/env_config/romcom_config.env"):
            env_file = "/home/jimartin/trexs/env_config/romcom_config.env"

    if env_file is not None:
        _load_env_file(env_file)

    pid_dir = resolve_pid_dir(pid, data_dir=data_dir)
    out_pid_dir = _resolve_output_pid_dir(pid, output_data_dir) if output_data_dir else pid_dir

    # 1. Setup Output Directories (canonical sca / batch hierarchy)
    targets_base = os.path.splitext(os.path.basename(targets_file))[0]
    import re
    m = re.search(r"((?:near_border_)?batch)(\d+)", targets_base)
    if m:
        prefix = m.group(1)
        batch_num = int(m.group(2))
        batch_tag = f"{prefix}{batch_num:04d}"
    else:
        batch_tag = targets_base

    sca_tag = f"sca{det_int:02d}"

    if output_dir:
        norm_out = os.path.normpath(output_dir)
        base_name = os.path.basename(norm_out)
        if base_name == "lightcurves":
            base_out = os.path.join(output_dir, sca_tag, batch_tag)
        elif base_name == sca_tag:
            base_out = os.path.join(output_dir, batch_tag)
        else:
            base_out = output_dir
    else:
        base_out = os.path.join(out_pid_dir, "lightcurves", sca_tag, batch_tag)

    base_logs = log_dir if log_dir else os.path.join(out_pid_dir, "logs", sca_tag, batch_tag)
    base_figs = figure_dir if figure_dir else os.path.join(out_pid_dir, "figures", sca_tag, batch_tag)
    os.makedirs(base_out, exist_ok=True)
    os.makedirs(base_logs, exist_ok=True)
    os.makedirs(base_figs, exist_ok=True)

    # 2. Load Targets File
    targets_df = load_targets_file(targets_file, max_targets=max_targets)
    n_total = len(targets_df)
    log.info(f"Loaded {n_total:,} targets from {targets_file}")
    if n_total == 0:
        log.warning("No targets to process in targets file. Exiting.")
        return

    # 3. Check Skip Policy (skip already extracted targets unless overwrite=True)
    pending_targets = []
    skipped_count = 0

    for _, row in targets_df.iterrows():
        expected_fits = os.path.join(
            base_out,
            build_output_filename(
                pid=pid,
                detector=det_int,
                filter_name=filter_upper,
                ra=row["ra"],
                dec=row["dec"],
                source_id=row["target_id"],
                file_type="lc",
            ),
        )
        if not overwrite and os.path.isfile(expected_fits) and os.path.getsize(expected_fits) > 0:
            skipped_count += 1
        else:
            pending_targets.append(row.to_dict())

    log.info(
        f"Skip policy check: {skipped_count:,} targets already extracted, "
        f"{len(pending_targets):,} targets pending extraction."
    )
    if len(pending_targets) == 0:
        log.info("All targets have already been extracted. Nothing to do.")
        return

    # 4. Resolve L2 ASDF Exposures (local, image list, or MAST query)
    mission_obj = None
    if image_list is not None and os.path.isfile(image_list):
        with open(image_list, "r") as f:
            l2_files = [line.strip() for line in f if line.strip() and not line.startswith("#")]
        log.info(f"Loaded {len(l2_files)} exposures from image list: {image_list}")
    else:
        l2_files = find_l2_files(
            pid=pid,
            detector_int=det_int,
            filter_name=filter_upper,
            data_dir=data_dir,
            max_files=max_files,
            force_mast=mast_l2,
            execution_plan=execution_plan,
            use_s3=use_s3,
        )

    if not l2_files:
        raise FileNotFoundError(f"No L2 images found for PID {pid}, SCA {det_int:02d}, filter {filter_upper}.")

    is_remote_mast = not os.path.isfile(l2_files[0]) and not str(l2_files[0]).startswith("s3://")
    if is_remote_mast:
        mission_obj = _get_default_mission()

    exec_plan = extract_exec_plan_from_asdf_names(l2_files)

    # 5. Load Reference Photometry & Global ePSF (or resolve CRDS ePSF ASDF)
    with _open_asdf(l2_files[0], mission=mission_obj) as af:
        exp_meta = af["roman"]["meta"].get("exposure", {})
        phot_dict = dict(af["roman"]["meta"].get("photometry", {}))
        ref_start_time = str(exp_meta["start_time"]) if exp_meta.get("start_time") is not None else None

    if epsf is not None and epsf.strip().lower() == "crds":
        epsf_path = str(fetch_crds_epsf(det_int, filter_upper, start_time=ref_start_time))
        log.info(f"Pre-slicing Roman CRDS ePSF reference in parent: {epsf_path}")
        epsf_model, _ = load_crds_epsf(epsf_path, gridded=True)
    else:
        if epsf is not None and os.path.isfile(epsf):
            epsf_path = os.path.abspath(epsf)
        else:
            epsf_path = find_epsf_path(
                pid=pid,
                detector_int=det_int,
                filter_name=filter_upper,
                data_dir=data_dir,
            )
        log.info(f"Loading global ePSF model from {epsf_path}...")
        epsf_model, _ = load_epsf(epsf_path)

    cat_df = load_catalog(
        source=catalog,
        pid=pid,
        detector=det_int,
        filter_name=filter_upper,
        data_dir=data_dir,
        l2_files=l2_files,
        phot_meta=phot_dict,
        mission=mission_obj,
    )
    cat_path = str(cat_df.attrs.get("catalog_path", catalog or ""))
    log.info(f"Loaded standardized source catalog with {len(cat_df):,} sources from {cat_path}")

    filter_lower = filter_upper.lower()
    mag_col = f"{filter_lower}_ab_mag"
    flux_col = f"{filter_lower}_flux"

    # 7. Batch Cutout Slicing across all pending targets
    target_ras = [t["ra"] for t in pending_targets]
    target_decs = [t["dec"] for t in pending_targets]
    target_sizes = [int(t["cutout_size"]) for t in pending_targets]

    log.info(
        f"Extracting cutouts for {len(pending_targets):,} targets simultaneously "
        f"across {len(l2_files)} exposures using {n_cutout_workers} I/O workers..."
    )
    t0_cutouts = time.time()
    cutout_cubes, metadatas, gwcsss = make_cutout(
        l2_files,
        ra=target_ras,
        dec=target_decs,
        size=target_sizes,
        mission=mission_obj,
        lite=False,
        n_workers=n_cutout_workers,
    )
    log.info(f"Completed batch cutouts in {time.time() - t0_cutouts:.2f}s.")

    # 8. Precompute catalog sky arrays & dispatch via bounded sliding window
    meta_base: Dict[str, Any] = {
        "MISSION": "Roman",
        "TELESCOP": "Roman",
        "INSTRUME": "WFI",
        "PID": int(pid),
        "PROGRAM": int(pid),
        "SCA": det_int,
        "DETECTOR": f"WFI{det_int:02d}",
        "FILTER": filter_upper,
        "CATFILE": os.path.basename(cat_path),
        "CATPATH": os.path.abspath(cat_path),
        "EPSFFILE": os.path.basename(epsf_path),
        "EPSFPATH": os.path.abspath(epsf_path),
    }
    if exec_plan is not None:
        meta_base["EXECPLAN"] = exec_plan

    cat_ra = cat_df["ra"].to_numpy(dtype=np.float64)
    cat_dec = cat_df["dec"].to_numpy(dtype=np.float64)
    if flux_col in cat_df.columns:
        flux_vals = cat_df[flux_col].to_numpy()
        cat_valid_flux = np.isfinite(flux_vals) & (flux_vals > 0)
    else:
        cat_valid_flux = np.ones(len(cat_df), dtype=bool)

    def _build_bundle(idx: int) -> Dict[str, Any]:
        t_info = pending_targets[idx]
        tid = str(t_info["target_id"])
        t_ra = float(t_info["ra"])
        t_dec = float(t_info["dec"])
        csize = int(t_info["cutout_size"])
        out_fits = os.path.join(
            base_out,
            build_output_filename(
                pid=pid,
                detector=det_int,
                filter_name=filter_upper,
                ra=t_ra,
                dec=t_dec,
                source_id=tid,
                file_type="lc",
            ),
        )
        out_log = os.path.join(
            base_logs,
            build_output_filename(
                pid=pid,
                detector=det_int,
                filter_name=filter_upper,
                ra=t_ra,
                dec=t_dec,
                source_id=tid,
                file_type="log",
            ),
        )
        out_fig = os.path.join(
            base_figs,
            build_output_filename(
                pid=pid,
                detector=det_int,
                filter_name=filter_upper,
                ra=t_ra,
                dec=t_dec,
                source_id=tid,
                file_type="fig",
            ),
        )

        meta_df_t = metadatas[idx].copy()
        meta_df_t["mid_time"] = coerce_mid_time_to_jd(meta_df_t["mid_time"])
        cat_slice = _slice_catalog_for_target(
            cat_df, cat_ra, cat_dec, cat_valid_flux, t_ra, t_dec, csize
        )
        cube_t = cutout_cubes[idx]
        gwcs_t = gwcsss[idx]
        # Release parent references immediately so memory drops as targets finish
        cutout_cubes[idx] = None
        metadatas[idx] = None
        gwcsss[idx] = None

        return {
            "target_id": tid,
            "ra": t_ra,
            "dec": t_dec,
            "cutout_size": csize,
            "plot_flag": int(t_info["plot_flag"]),
            "cube": cube_t,
            "meta_df": meta_df_t,
            "gwcs_list": gwcs_t,
            "cat_df": cat_slice,
            "flux_col": flux_col,
            "mag_col": mag_col,
            "model_bkg": model_bkg,
            "fit_offsets": fit_offsets,
            "do_dia": do_dia,
            "use_dumo": use_dumo,
            "aperture_radii": aperture_radii,
            "meta_base": meta_base,
            "output_fits_path": out_fits,
            "log_file_path": out_log,
            "figure_path": out_fig,
        }

    # 9. Parallel Single-CPU Worker Pool Dispatch (bounded sliding window)
    n_pending = len(pending_targets)
    max_in_flight = max(1, 2 * n_extract_workers)
    log.info(
        f"Dispatching {n_pending:,} targets to {n_extract_workers} "
        f"single-CPU worker processes (in-flight window={max_in_flight})..."
    )
    t0_fit = time.time()
    success_count = 0
    fail_count = 0

    pending_iter = iter(range(n_pending))
    in_flight: Dict[Any, str] = {}

    with ProcessPoolExecutor(
        max_workers=n_extract_workers,
        initializer=_init_batch_worker,
        initargs=(epsf_model,),
    ) as executor:
        for _ in range(min(max_in_flight, n_pending)):
            idx = next(pending_iter, None)
            if idx is not None:
                bundle = _build_bundle(idx)
                fut = executor.submit(_process_single_target_worker, bundle)
                in_flight[fut] = bundle["target_id"]
                del bundle

        with tqdm(total=n_pending, desc="Extracting light curves", unit="target") as pbar:
            while in_flight:
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for future in done:
                    tid = in_flight.pop(future)
                    try:
                        res = future.result()
                        if res.get("status") == "success":
                            success_count += 1
                        elif res.get("status", "").startswith("skipped"):
                            log.warning(f"Target {tid}: {res.get('status')}")
                        else:
                            fail_count += 1
                            log.error(f"Target {tid} extraction failed: {res.get('error', 'unknown error')}")
                    except Exception as exc:
                        fail_count += 1
                        log.error(f"Target {tid} generated worker exception: {exc}")
                    pbar.update(1)

                    nxt = next(pending_iter, None)
                    if nxt is not None:
                        bundle = _build_bundle(nxt)
                        nfut = executor.submit(_process_single_target_worker, bundle)
                        in_flight[nfut] = bundle["target_id"]
                        del bundle

    t_fit_elapsed = time.time() - t0_fit
    total_elapsed = time.time() - t0_batch
    log.info("=" * 60)
    log.info("BATCH EXTRACTION COMPLETE")
    log.info(f"Total targets in batch : {n_total:,}")
    log.info(f"Previously completed   : {skipped_count:,}")
    log.info(f"Extracted successfully : {success_count:,}")
    log.info(f"Failed extractions     : {fail_count:,}")
    log.info(f"Fitting stage time     : {t_fit_elapsed:.2f}s")
    log.info(f"Total pipeline time    : {total_elapsed:.2f}s")
    if success_count > 0:
        log.info(f"Throughput             : {success_count / t_fit_elapsed:.2f} targets/sec")
    log.info("=" * 60)


def main() -> None:
    args = parse_args()
    extract_batch_lightcurves(
        targets_file=args.targets_file,
        pid=args.pid,
        filter_name=args.filter,
        detector=args.detector,
        n_extract_workers=args.n_extract_workers,
        n_cutout_workers=args.n_cutout_workers,
        aperture_radii=args.aperture_radii,
        model_bkg=args.model_bkg,
        fit_offsets=args.fit_offsets,
        catalog=args.catalog,
        epsf=args.epsf,
        image_list=args.image_list,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
        figure_dir=args.figure_dir,
        data_dir=args.data_dir,
        output_data_dir=args.output_data_dir,
        max_files=args.max_files,
        max_targets=args.max_targets,
        overwrite=args.overwrite,
        do_dia=args.do_dia,
        use_dumo=args.use_dumo,
        mast_l2=args.mast_l2,
        env_file=args.env_file,
        smdc=args.smdc,
        execution_plan=args.execution_plan,
        use_s3=args.s3,
    )


if __name__ == "__main__":
    main()
