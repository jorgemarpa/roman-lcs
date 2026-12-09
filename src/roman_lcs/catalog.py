"""
Modular catalog discovery, reading, and schema normalization for Roman WFI photometry.

Supports local CSV exports, local/L4 Parquet files, ASCII MATCHUP.MASTER.XYM
catalogs, and remote MAST L4 catalog queries while exposing a single uniform
DataFrame schema with standardized column names:
    - source_id
    - ra, dec
    - {band}_ab_mag, {band}_ab_mag_err (if available)
    - {band}_inst_mag, {band}_inst_mag_err (if available)
    - {band}_flux, {band}_flux_err (in L2 DN/s if available / convertible)
"""

import glob
import logging
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from .utils import (
    convert_abmag_to_l2_flux,
    convert_instmag_to_abmag,
    convert_instmag_to_l2_flux,
    convert_l2_flux_to_abmag,
    convert_l4_flux_to_l2,
)

log = logging.getLogger(__name__)

DEFAULT_BANDS: Tuple[str, ...] = ("f146", "f087", "f213", "f158")
ALL_ROMAN_BANDS: Tuple[str, ...] = (
    "f062",
    "f087",
    "f106",
    "f129",
    "f146",
    "f158",
    "f184",
    "f213",
)

CatalogReader = Callable[..., Tuple[pd.DataFrame, Dict[str, Any]]]
_CATALOG_READERS: Dict[str, CatalogReader] = {}


def register_catalog_format(name: str) -> Callable[[CatalogReader], CatalogReader]:
    """
    Register a catalog format reader function under ``name``.

    A reader accepts ``(source, **kwargs)`` and returns ``(raw_df, context)``,
    where ``context`` may specify hints such as ``mag_kind`` (``"ab"`` or
    ``"inst"``), ``default_band``, ``is_l4``, ``catalog_path``, and ``catalog_file``.
    """
    key = name.strip().lower()

    def decorator(fn: CatalogReader) -> CatalogReader:
        _CATALOG_READERS[key] = fn
        return fn

    return decorator


def registered_catalog_formats() -> Tuple[str, ...]:
    """Return tuple of registered catalog format names."""
    return tuple(sorted(_CATALOG_READERS.keys()))


def format_coord_id(ra: float, dec: float) -> str:
    """Format sky coordinates as an IAU-style 'J{HHMMSS.ss}{signDDMMSS.s}' identifier."""
    coord = SkyCoord(ra=float(ra) * u.deg, dec=float(dec) * u.deg, frame="icrs")
    ra_str = coord.ra.to_string(unit=u.hourangle, sep="", precision=2, pad=True)
    dec_str = coord.dec.to_string(unit=u.deg, sep="", precision=1, pad=True, alwayssign=True)
    return f"J{ra_str}{dec_str}"


def format_coord_ids(ra_vals: Sequence[float], dec_vals: Sequence[float]) -> np.ndarray:
    """Vectorized 'J{HHMMSS.ss}{signDDMMSS.s}' identifier formatting."""
    ra_arr = np.asarray(ra_vals, dtype=np.float64)
    dec_arr = np.asarray(dec_vals, dtype=np.float64)
    if len(ra_arr) == 0:
        return np.array([], dtype=object)
    coords = SkyCoord(ra=ra_arr * u.deg, dec=dec_arr * u.deg, frame="icrs")
    ra_strs = coords.ra.to_string(unit=u.hourangle, sep="", precision=2, pad=True)
    dec_strs = coords.dec.to_string(unit=u.deg, sep="", precision=1, pad=True, alwayssign=True)
    return np.array([f"J{r}{d}" for r, d in zip(ra_strs, dec_strs)], dtype=object)


def _normalize_detector_int(detector: Union[str, int]) -> int:
    det_str = str(detector).strip().upper()
    if det_str.startswith("WFI") or det_str.startswith("SCA"):
        return int(det_str[-2:])
    return int(det_str)


def _resolve_pid_dir(pid: int, data_dir: Optional[str] = None) -> str:
    pid_int = int(pid)
    pid_5 = f"pid{pid_int:05d}"
    pid_short = f"pid{pid_int}"

    candidates: List[str] = []
    if data_dir:
        norm = os.path.normpath(os.path.expanduser(data_dir))
        if os.path.basename(norm).lower() in (pid_5, pid_short):
            candidates.append(norm)
        else:
            candidates.extend([os.path.join(norm, pid_5), os.path.join(norm, pid_short), norm])

    for env_var in ("ROMAN_DATA", "ROMAN_DATA_DIR"):
        if os.environ.get(env_var):
            base = os.path.expanduser(os.environ[env_var])
            candidates.extend([os.path.join(base, pid_5), os.path.join(base, pid_short), base])

    default_root = "/Users/jimartin/Work/ROMAN/data/romcom"
    candidates.extend([os.path.join(default_root, pid_5), os.path.join(default_root, pid_short), os.getcwd()])

    for c in candidates:
        if os.path.isdir(c):
            return c
    return candidates[0]


def parse_asdf_filename(asdf_path: str) -> Dict[str, Any]:
    """
    Parse Roman WFI L2 ASDF filename components.

    Example: ``r0105501001001004001_0001_wfi02_f146_cal.asdf`` ->
    ``program_id=1055``, ``execution_plan=1``, ``detector='WFI02'``,
    ``detector_int=2``, ``filter_name='F146'``, ``prefix='r0105501001001004001_0001_wfi02_f146'``.
    """
    bname = os.path.basename(str(asdf_path))
    prefix = re.sub(r"_(?:cal|uncal)\.asdf$", "", bname, flags=re.IGNORECASE)
    info: Dict[str, Any] = {"basename": bname, "prefix": prefix}

    m = re.match(
        r"^r(?P<pid>\d{5})(?P<exec_plan>\d{2})(?P<pass_num>\d{3})(?P<segment>\d{3})(?P<observation>\d{3})(?P<visit>\d{3})(?:_\d+)?_(?P<det>wfi\d{2}|sca\d{2})_(?P<filt>[a-z0-9]+)",
        bname,
        flags=re.IGNORECASE,
    )
    if m:
        info["program_id"] = int(m.group("pid"))
        info["execution_plan"] = int(m.group("exec_plan"))
        info["pass_num"] = int(m.group("pass_num"))
        info["segment"] = int(m.group("segment"))
        info["observation"] = int(m.group("observation"))
        info["visit"] = int(m.group("visit"))
        det_num = int(m.group("det")[-2:])
        info["detector_int"] = det_num
        info["detector"] = f"WFI{det_num:02d}"
        info["filter_name"] = m.group("filt").upper()
    return info


def _detect_band_from_name(filename: Optional[str], fallback: Optional[str] = None) -> Optional[str]:
    if filename:
        bname = os.path.basename(str(filename)).lower()
        for band in ALL_ROMAN_BANDS:
            if re.search(rf"(?:^|[_\-]){band}(?:$|[_\-\.])", bname):
                return band
    if fallback:
        return fallback.strip().lower()
    return None


def find_catalog_path(
    pid: int,
    detector: Union[str, int],
    data_dir: Optional[str] = None,
    file_format: Optional[str] = None,
) -> str:
    """Locate a local catalog file matching PID and detector within the project tree."""
    det_int = _normalize_detector_int(detector)
    pid_dir = _resolve_pid_dir(pid, data_dir=data_dir)
    search_dirs = [os.path.join(pid_dir, "catalogs"), pid_dir]
    if data_dir and os.path.isdir(data_dir) and data_dir not in search_dirs:
        search_dirs.append(os.path.abspath(data_dir))

    fmt_norm = file_format.strip().lower() if file_format else None

    csv_patterns = [
        f"*{int(pid):05d}*sca{det_int:02d}*.csv",
        f"*{int(pid):05d}*wfi{det_int:02d}*.csv",
        f"*{int(pid)}*sca{det_int:02d}*.csv",
        f"*{int(pid)}*wfi{det_int:02d}*.csv",
        f"*sca{det_int:02d}*.csv",
        f"*wfi{det_int:02d}*.csv",
        "*.csv",
    ]
    parquet_patterns = [
        f"*{int(pid):05d}*sca{det_int:02d}*.parquet",
        f"*{int(pid):05d}*wfi{det_int:02d}*.parquet",
        f"*sca{det_int:02d}*.parquet",
        f"*wfi{det_int:02d}*.parquet",
        "*.parquet",
    ]
    xym_patterns = [
        "MATCHUP.MASTER.XYM",
        "*.xym",
        "*.XYM",
    ]

    if fmt_norm in (None, "csv"):
        expected_name = f"{int(pid):05d}_sca{det_int:02d}_clean_export.csv"
        for root in search_dirs:
            if root and os.path.isdir(root):
                exact = os.path.join(root, expected_name)
                if os.path.isfile(exact):
                    return exact
                rec = glob.glob(os.path.join(root, "**", expected_name), recursive=True)
                if rec:
                    return sorted(rec)[0]

    if fmt_norm == "csv":
        patterns = csv_patterns
    elif fmt_norm == "parquet":
        patterns = parquet_patterns
    elif fmt_norm == "xym":
        patterns = xym_patterns
    else:
        patterns = csv_patterns + parquet_patterns + xym_patterns
    for root in search_dirs:
        if root and os.path.isdir(root):
            for pat in patterns:
                matches = glob.glob(os.path.join(root, pat)) or glob.glob(
                    os.path.join(root, "**", pat), recursive=True
                )
                if matches:
                    return sorted(matches)[0]

    raise FileNotFoundError(
        f"Could not find local catalog file for PID {pid}, SCA {det_int:02d} in {pid_dir}."
    )


@register_catalog_format("csv")
def _read_csv_catalog(source: Union[str, os.PathLike], **kwargs: Any) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    path = os.path.abspath(os.fspath(source))
    df = pd.read_csv(path, low_memory=False)
    return df, {
        "mag_kind": "ab",
        "catalog_path": path,
        "catalog_file": os.path.basename(path),
        "default_band": _detect_band_from_name(path, kwargs.get("filter_name")),
    }


@register_catalog_format("parquet")
def _read_parquet_catalog(source: Union[str, os.PathLike], **kwargs: Any) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    path = os.path.abspath(os.fspath(source))
    df = pd.read_parquet(path)
    default_band = _detect_band_from_name(path, kwargs.get("filter_name"))
    l4_markers = {"psf_flux", "kron_flux", "segment_flux", "aper04_flux", "kron_abmag"}
    is_l4 = bool(l4_markers.intersection(str(c).lower() for c in df.columns))
    return df, {
        "mag_kind": "ab",
        "is_l4": is_l4,
        "default_band": default_band,
        "catalog_path": path,
        "catalog_file": os.path.basename(path),
    }


@register_catalog_format("xym")
def _read_xym_catalog(source: Union[str, os.PathLike], **kwargs: Any) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Read ASCII MATCHUP.MASTER.XYM catalogs.

    Expected columns look like:
        ``# ref_xbar xsig ref_ybar ysig f146_mag f146_sig f213_mag f213_sig f087_mag f087_sig RA Dec``
    Missing magnitudes (``0.0`` or uncertainty ``>= 9.0``) are converted to ``NaN`` and
    treated as instrumental magnitudes (``{band}_inst_mag``).
    """
    path = os.path.abspath(os.fspath(source))
    header_cols: Optional[List[str]] = None
    with open(path, "r") as fh:
        for line in fh:
            sline = line.strip()
            if not sline:
                continue
            if sline.startswith("#"):
                tokens = sline.lstrip("#").split()
                if tokens:
                    header_cols = tokens
            else:
                break

    if header_cols is not None:
        df = pd.read_csv(path, sep=r"\s+", comment="#", names=header_cols)
    else:
        df = pd.read_csv(path, sep=r"\s+", comment="#")

    # Mask XYM sentinel missing values (mag == 0.0 or sig >= 9.0)
    col_lower = {str(c).lower(): c for c in df.columns}
    for band in ALL_ROMAN_BANDS:
        mag_col = col_lower.get(f"{band}_mag")
        sig_col = col_lower.get(f"{band}_sig")
        if mag_col is not None:
            mvals = pd.to_numeric(df[mag_col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
            invalid = ~np.isfinite(mvals) | (mvals == 0.0)
            if sig_col is not None:
                svals = pd.to_numeric(df[sig_col], errors="coerce").to_numpy(dtype=np.float64, copy=True)
                invalid |= ~np.isfinite(svals) | (svals >= 9.0)
                svals[invalid] = np.nan
                df[sig_col] = svals
            mvals[invalid] = np.nan
            df[mag_col] = mvals

    return df, {
        "mag_kind": "inst",
        "catalog_path": path,
        "catalog_file": os.path.basename(path),
    }


@register_catalog_format("mast_l4")
def _read_mast_l4_catalog(
    source: Optional[Any] = None,
    *,
    pid: Optional[int] = None,
    detector: Optional[Union[str, int]] = None,
    filter_name: Optional[str] = None,
    l2_files: Optional[Sequence[str]] = None,
    execution_plan: Optional[int] = None,
    mast_token: Optional[str] = None,
    mission: Optional[Any] = None,
    **kwargs: Any,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Query MAST for the Roman L4 catalog matching the ASDF file pattern and download it."""
    from roman_cuts.com.io import open_parquet
    from roman_cuts.com.query import query_mast_files

    ref_info = parse_asdf_filename(l2_files[0]) if l2_files else {}
    q_pid = pid if pid is not None else ref_info.get("program_id")
    q_det = detector if detector is not None else ref_info.get("detector")
    q_filt = filter_name if filter_name is not None else ref_info.get("filter_name")
    q_plan = execution_plan if execution_plan is not None else ref_info.get("execution_plan", 1)

    if q_pid is None or q_det is None or q_filt is None:
        raise ValueError(
            "MAST L4 catalog lookup requires (pid, detector, filter_name) or l2_files with Roman ASDF names."
        )

    token = mast_token or os.environ.get("MAST_API_TOKEN")
    log.info(
        f"Querying MAST L4 catalog (program_id={q_pid}, detector={q_det}, filter={q_filt}, execution_plan={q_plan})..."
    )
    prev_env_token = os.environ.get("MAST_API_TOKEN")
    if token and not prev_env_token:
        os.environ["MAST_API_TOKEN"] = token
    try:
        query_res = query_mast_files(
            program_id=int(q_pid),
            detector=q_det,
            filter_name=str(q_filt).upper(),
            file_type="l4",
            execution_plan=q_plan,
            pass_num=ref_info.get("pass_num"),
            segment=ref_info.get("segment"),
            observation=ref_info.get("observation"),
            visit=ref_info.get("visit"),
            mission=mission,
        )
    finally:
        if token and not prev_env_token:
            os.environ.pop("MAST_API_TOKEN", None)
    products_l4 = query_res[0] if isinstance(query_res, tuple) else query_res
    if products_l4 is None or len(products_l4) == 0:
        raise FileNotFoundError(
            f"No MAST L4 catalogs found for PID={q_pid}, detector={q_det}, filter={q_filt}."
        )

    filenames = [str(f) for f in products_l4["filename"]]
    prefix = ref_info.get("prefix", "")
    matching = [f for f in filenames if prefix and prefix in f]
    if not matching and prefix:
        # Relax exposure number while matching program/obs/visit + detector/filter
        obs_prefix = prefix.split("_")[0]
        matching = [f for f in filenames if obs_prefix in f]
    parquet_filename = matching[0] if matching else filenames[0]

    token = token or os.environ.get("MAST_API_TOKEN")
    if os.path.isfile(parquet_filename):
        df = pd.read_parquet(parquet_filename)
    else:
        df = open_parquet(parquet_filename, token=token)

    default_band = _detect_band_from_name(parquet_filename, str(q_filt))
    return df, {
        "mag_kind": "ab",
        "is_l4": True,
        "default_band": default_band,
        "catalog_path": parquet_filename,
        "catalog_file": os.path.basename(parquet_filename),
    }


def _infer_catalog_format(
    source: Optional[Union[str, os.PathLike, pd.DataFrame]],
    explicit_format: Optional[str] = None,
) -> str:
    if explicit_format:
        return explicit_format.strip().lower()
    if isinstance(source, pd.DataFrame):
        return "dataframe"
    if source is None or str(source).strip().lower() in ("mast", "mast_l4", "l4"):
        return "mast_l4"
    lower = str(source).strip().lower()
    if lower.endswith(".csv"):
        return "csv"
    if lower.endswith(".parquet") or lower.endswith(".pq"):
        return "parquet"
    if lower.endswith(".xym"):
        return "xym"
    raise ValueError(
        f"Cannot infer catalog format for {source!r}; pass explicit format=... "
        f"(registered: {registered_catalog_formats()})."
    )


def _pick_column(col_map: Dict[str, str], candidates: Iterable[str]) -> Optional[str]:
    for cand in candidates:
        if cand in col_map:
            return col_map[cand]
    return None


def _discover_bands(
    col_map: Dict[str, str],
    base_bands: Sequence[str],
    default_band: Optional[str],
) -> List[str]:
    ordered: List[str] = []
    for b in list(base_bands) + list(ALL_ROMAN_BANDS):
        b_low = b.lower()
        if b_low not in ordered and (
            b_low == (default_band or "").lower()
            or any(
                k in col_map
                for k in (
                    f"{b_low}_mag",
                    f"{b_low}_ab_mag",
                    f"{b_low}_abmag",
                    f"{b_low}_inst_mag",
                    f"{b_low}_flux",
                    f"mag_{b_low}",
                    f"flux_{b_low}",
                    b_low,
                )
            )
        ):
            ordered.append(b_low)
    return ordered


def _assign_flux_columns(
    out: pd.DataFrame,
    band: str,
    conv: Union[
        float,
        np.ndarray,
        Tuple[Union[float, np.ndarray], Union[float, np.ndarray]],
    ],
) -> None:
    """Assign converted L2 flux (and optional flux error) columns onto ``out``."""
    if isinstance(conv, tuple):
        out[f"{band}_flux"], out[f"{band}_flux_err"] = conv
    else:
        out[f"{band}_flux"] = conv


def normalize_catalog(
    raw_df: pd.DataFrame,
    *,
    mag_kind: str = "ab",
    default_band: Optional[str] = None,
    is_l4: Optional[bool] = None,
    phot_meta: Optional[Dict[str, Any]] = None,
    bands: Optional[Sequence[str]] = None,
    include_errors: bool = True,
    keep_extra: bool = False,
) -> pd.DataFrame:
    """
    Normalize a raw catalog DataFrame into the standard TRExS schema.

    Standard output columns (omitting photometric columns when unavailable):
        - ``source_id`` : catalog identifier (falling back to ``J{HHMMSS.ss}{signDDMMSS.s}``)
        - ``ra``, ``dec`` : ICRS coordinates in degrees
        - ``{band}_ab_mag``, ``{band}_ab_mag_err``
        - ``{band}_inst_mag``, ``{band}_inst_mag_err``
        - ``{band}_flux``, ``{band}_flux_err`` (in L2 DN/s)
    """
    col_map = {str(c).lower(): c for c in raw_df.columns}

    # 1. Resolve coordinates
    ra_src = _pick_column(col_map, ("ra", "ra_deg", "ra_psf", "ra_centroid", "ra_obj"))
    dec_src = _pick_column(col_map, ("dec", "dec_deg", "dec_psf", "dec_centroid", "dec_obj"))
    if ra_src is None or dec_src is None:
        raise ValueError(f"Catalog is missing required RA/Dec columns (found: {list(raw_df.columns)}).")

    ra_vals = pd.to_numeric(raw_df[ra_src], errors="coerce").to_numpy(dtype=np.float64)
    dec_vals = pd.to_numeric(raw_df[dec_src], errors="coerce").to_numpy(dtype=np.float64)

    # 2. Resolve source_id (prefer string catalog ID, else IAU J-coord ID)
    out = pd.DataFrame(index=raw_df.index)
    id_src = _pick_column(col_map, ("roman_source_id", "source_id", "target_id"))
    if id_src is not None:
        raw_ids = raw_df[id_src]
        valid_mask = raw_ids.notna() & (raw_ids.astype(str).str.strip() != "") & (raw_ids.astype(str).str.lower() != "nan")
        sid_series = pd.Series(index=raw_df.index, dtype=object)
        sid_series[valid_mask] = raw_ids[valid_mask].astype(str).str.strip()
        if (~valid_mask).any():
            finite_coord = np.isfinite(ra_vals) & np.isfinite(dec_vals) & (~valid_mask.to_numpy())
            if np.any(finite_coord):
                sid_series.iloc[np.where(finite_coord)[0]] = format_coord_ids(
                    ra_vals[finite_coord], dec_vals[finite_coord]
                )
        out["source_id"] = sid_series
    else:
        sid_series = pd.Series(index=raw_df.index, dtype=object)
        finite_coord = np.isfinite(ra_vals) & np.isfinite(dec_vals)
        if np.any(finite_coord):
            sid_series.iloc[np.where(finite_coord)[0]] = format_coord_ids(
                ra_vals[finite_coord], dec_vals[finite_coord]
            )
        out["source_id"] = sid_series

    out["ra"] = ra_vals
    out["dec"] = dec_vals

    # 3. Detect L4 schema if unspecified
    if is_l4 is None:
        l4_markers = {"psf_flux", "kron_flux", "segment_flux", "aper04_flux", "kron_abmag"}
        is_l4 = bool(l4_markers.intersection(col_map.keys()))

    target_bands = _discover_bands(
        col_map,
        base_bands=bands if bands is not None else DEFAULT_BANDS,
        default_band=default_band,
    )

    # Track source columns mapped into standardized schema so keep_extra won't duplicate them
    consumed_cols = {ra_src, dec_src}
    if id_src is not None:
        consumed_cols.add(id_src)

    eff_phot_meta = (
        phot_meta
        if phot_meta is not None
        else {"conversion_megajanskys": 0.24039, "pixelarea_steradians": 2.808e-13}
    )

    # 4. Extract per-band AB mag, instrumental mag, and flux (always populating {band}_flux in L2 DN/s)
    for band in target_bands:
        ab_col = _pick_column(col_map, (f"{band}_ab_mag", f"{band}_abmag"))
        ab_err_col = _pick_column(col_map, (f"{band}_ab_mag_err", f"{band}_abmag_err"))
        inst_col = _pick_column(col_map, (f"{band}_inst_mag",))
        inst_err_col = _pick_column(col_map, (f"{band}_inst_mag_err",))
        flux_col = _pick_column(col_map, (f"{band}_flux", f"flux_{band}"))
        flux_err_col = _pick_column(col_map, (f"{band}_flux_err", f"flux_{band}_err"))

        generic_mag_col = _pick_column(col_map, (f"{band}_mag", f"mag_{band}", band))
        generic_err_col = _pick_column(col_map, (f"{band}_mag_err", f"{band}_sig", f"mag_{band}_err"))

        if mag_kind == "inst":
            if inst_col is None and generic_mag_col is not None:
                inst_col = generic_mag_col
            if inst_err_col is None and generic_err_col is not None:
                inst_err_col = generic_err_col
        else:
            if ab_col is None and generic_mag_col is not None:
                ab_col = generic_mag_col
            if ab_err_col is None and generic_err_col is not None:
                ab_err_col = generic_err_col

        # Handle single-band L4 Parquet columns for default_band
        l4_flux_col: Optional[str] = None
        l4_flux_err_col: Optional[str] = None
        if is_l4 and default_band and band == default_band.lower():
            if ab_col is None:
                ab_col = _pick_column(col_map, ("kron_abmag", "psf_abmag", "aper04_abmag"))
            if ab_err_col is None:
                ab_err_col = _pick_column(col_map, ("kron_abmag_err", "psf_abmag_err", "aper04_abmag_err"))
            if flux_col is None:
                for base_l4 in ("psf_flux", "kron_flux", "segment_flux", "aper04_flux"):
                    if base_l4 in col_map:
                        l4_flux_col = col_map[base_l4]
                        l4_flux_err_col = col_map.get(f"{base_l4}_err")
                        break

        if ab_col is not None:
            consumed_cols.add(ab_col)
            out[f"{band}_ab_mag"] = pd.to_numeric(raw_df[ab_col], errors="coerce").to_numpy(dtype=np.float64)
            if include_errors and ab_err_col is not None:
                consumed_cols.add(ab_err_col)
                out[f"{band}_ab_mag_err"] = pd.to_numeric(raw_df[ab_err_col], errors="coerce").to_numpy(dtype=np.float64)

        if inst_col is not None:
            consumed_cols.add(inst_col)
            out[f"{band}_inst_mag"] = pd.to_numeric(raw_df[inst_col], errors="coerce").to_numpy(dtype=np.float64)
            if include_errors and inst_err_col is not None:
                consumed_cols.add(inst_err_col)
                out[f"{band}_inst_mag_err"] = pd.to_numeric(raw_df[inst_err_col], errors="coerce").to_numpy(dtype=np.float64)

        if flux_col is not None:
            consumed_cols.add(flux_col)
            out[f"{band}_flux"] = pd.to_numeric(raw_df[flux_col], errors="coerce").to_numpy(dtype=np.float64)
            if include_errors and flux_err_col is not None:
                consumed_cols.add(flux_err_col)
                out[f"{band}_flux_err"] = pd.to_numeric(raw_df[flux_err_col], errors="coerce").to_numpy(dtype=np.float64)
        elif l4_flux_col is not None:
            consumed_cols.add(l4_flux_col)
            njy = pd.to_numeric(raw_df[l4_flux_col], errors="coerce").to_numpy(dtype=np.float64)
            njy_err = (
                pd.to_numeric(raw_df[l4_flux_err_col], errors="coerce").to_numpy(dtype=np.float64)
                if (include_errors and l4_flux_err_col is not None)
                else None
            )
            if l4_flux_err_col is not None:
                consumed_cols.add(l4_flux_err_col)
            # If kron_abmag was missing on L4 parquet, populate AB mag directly from nJy
            if f"{band}_ab_mag" not in out.columns:
                pos = np.isfinite(njy) & (njy > 0)
                ab_arr = np.full(len(njy), np.nan, dtype=np.float64)
                ab_arr[pos] = 31.40 - 2.5 * np.log10(njy[pos])
                out[f"{band}_ab_mag"] = ab_arr
                if include_errors and njy_err is not None:
                    ab_err = np.full(len(njy), np.nan, dtype=np.float64)
                    ab_err[pos] = (2.5 / np.log(10.0)) * (njy_err[pos] / njy[pos])
                    out[f"{band}_ab_mag_err"] = ab_err
            conv = convert_l4_flux_to_l2(njy, flux_err_njy=njy_err, meta=eff_phot_meta)
            _assign_flux_columns(out, band, conv)
        elif f"{band}_ab_mag" in out.columns:
            ab_vals = out[f"{band}_ab_mag"].to_numpy(dtype=np.float64)
            err_col_name = f"{band}_ab_mag_err"
            ab_errs = out[err_col_name].to_numpy(dtype=np.float64) if err_col_name in out.columns else None
            conv = convert_abmag_to_l2_flux(ab_vals, ab_mag_err=ab_errs, meta=eff_phot_meta)
            _assign_flux_columns(out, band, conv)
        elif f"{band}_inst_mag" in out.columns:
            inst_vals = out[f"{band}_inst_mag"].to_numpy(dtype=np.float64)
            err_col_name = f"{band}_inst_mag_err"
            inst_errs = out[err_col_name].to_numpy(dtype=np.float64) if err_col_name in out.columns else None
            conv = convert_instmag_to_l2_flux(inst_vals, inst_mag_err=inst_errs, meta=eff_phot_meta)
            _assign_flux_columns(out, band, conv)
            if f"{band}_ab_mag" not in out.columns:
                ab_conv = convert_instmag_to_abmag(inst_vals, inst_mag_err=inst_errs, meta=eff_phot_meta)
                if isinstance(ab_conv, tuple):
                    out[f"{band}_ab_mag"] = ab_conv[0]
                    if include_errors:
                        out[f"{band}_ab_mag_err"] = ab_conv[1]
                else:
                    out[f"{band}_ab_mag"] = ab_conv
        elif f"{band}_flux" in out.columns and f"{band}_ab_mag" not in out.columns:
            flux_vals = out[f"{band}_flux"].to_numpy(dtype=np.float64)
            flux_err_col_name = f"{band}_flux_err"
            flux_errs = out[flux_err_col_name].to_numpy(dtype=np.float64) if flux_err_col_name in out.columns else None
            ab_conv = convert_l2_flux_to_abmag(flux_vals, flux_err_dn_s=flux_errs, meta=eff_phot_meta)
            if isinstance(ab_conv, tuple):
                out[f"{band}_ab_mag"] = ab_conv[0]
                if include_errors:
                    out[f"{band}_ab_mag_err"] = ab_conv[1]
            else:
                out[f"{band}_ab_mag"] = ab_conv

    if keep_extra:
        for col in raw_df.columns:
            if col not in consumed_cols and col not in out.columns:
                out[col] = raw_df[col]

    return out


def load_catalog(
    source: Optional[Union[str, os.PathLike, pd.DataFrame]] = None,
    *,
    pid: Optional[int] = None,
    detector: Optional[Union[str, int]] = None,
    filter_name: Optional[str] = None,
    data_dir: Optional[str] = None,
    l2_files: Optional[Sequence[str]] = None,
    format: Optional[str] = None,
    phot_meta: Optional[Dict[str, Any]] = None,
    mast_token: Optional[str] = None,
    mission: Optional[Any] = None,
    mast_fallback: bool = True,
    bands: Optional[Sequence[str]] = None,
    include_errors: bool = True,
    keep_extra: bool = False,
) -> pd.DataFrame:
    """
    Load and standardize a Roman source catalog from local disk or MAST L4 archive.

    Parameters
    ----------
    source : str, PathLike, DataFrame, or None
        Path to a local catalog (``.csv``, ``.parquet``, ``.XYM``), ``"mast"`` for
        MAST L4 query, an in-memory DataFrame, or ``None`` to auto-discover locally
        (falling back to MAST L4 if ``mast_fallback=True``).
    pid, detector, filter_name, data_dir : optional
        Observation metadata used for catalog auto-discovery and MAST queries.
    l2_files : sequence of str, optional
        L2 ASDF filenames used to match MAST L4 catalog filenames by prefix.
    format : str, optional
        Explicit catalog format overriding auto-detection (``"csv"``, ``"parquet"``,
        ``"xym"``, ``"mast_l4"``, or a custom registered format).
    phot_meta : dict, optional
        Roman photometry calibration dictionary (``conversion_megajanskys``,
        ``pixelarea_steradians``) used to compute ``{band}_flux`` in L2 DN/s.
    mast_token : str, optional
        MAST API token (defaults to ``MAST_API_TOKEN`` env var).
    mast_fallback : bool, default=True
        When ``source is None`` and no local catalog is found, query MAST L4.
    bands : sequence of str, optional
        Priority band list (defaults to ``('f146', 'f087', 'f213', 'f158')`` plus
        any detected Roman bands).
    include_errors : bool, default=True
        Whether to include ``*_err`` columns alongside magnitudes and fluxes.
    keep_extra : bool, default=False
        Whether to retain non-photometric columns from the input table.

    Returns
    -------
    pd.DataFrame
        Standardized catalog with metadata stored in ``df.attrs``
        (``catalog_path``, ``catalog_file``, ``catalog_format``).
    """
    resolved_source = source
    fmt_req = format.strip().lower() if format else None
    if resolved_source is None and pid is not None and detector is not None and fmt_req not in ("mast", "mast_l4", "l4"):
        try:
            resolved_source = find_catalog_path(
                pid=pid,
                detector=detector,
                data_dir=data_dir,
                file_format=fmt_req,
            )
            log.info(f"Found local catalog at {resolved_source}")
        except FileNotFoundError:
            if not mast_fallback or fmt_req is not None:
                raise
            log.info("No local catalog found; falling back to MAST L4 catalog query.")
            resolved_source = "mast_l4"

    fmt = _infer_catalog_format(resolved_source, explicit_format=format)

    if fmt == "dataframe":
        raw_df = resolved_source  # type: ignore[assignment]
        ctx: Dict[str, Any] = {
            "mag_kind": "ab",
            "default_band": filter_name.strip().lower() if filter_name else None,
            "catalog_path": "<dataframe>",
            "catalog_file": "<dataframe>",
        }
    else:
        if fmt not in _CATALOG_READERS:
            raise ValueError(
                f"Unknown catalog format {fmt!r}. Registered formats: {registered_catalog_formats()}"
            )
        if fmt != "mast_l4" and resolved_source is not None and isinstance(resolved_source, (str, os.PathLike)):
            if not os.path.isfile(os.fspath(resolved_source)):
                raise FileNotFoundError(f"Catalog file not found: {resolved_source}")
        raw_df, ctx = _CATALOG_READERS[fmt](
            resolved_source,
            pid=pid,
            detector=detector,
            filter_name=filter_name,
            l2_files=l2_files,
            mast_token=mast_token,
            mission=mission,
        )

    out_df = normalize_catalog(
        raw_df,
        mag_kind=ctx.get("mag_kind", "ab"),
        default_band=ctx.get("default_band") or (filter_name.strip().lower() if filter_name else None),
        is_l4=ctx.get("is_l4"),
        phot_meta=phot_meta,
        bands=bands,
        include_errors=include_errors,
        keep_extra=keep_extra,
    )
    out_df.attrs["catalog_path"] = ctx.get("catalog_path", str(resolved_source))
    out_df.attrs["catalog_file"] = ctx.get("catalog_file", os.path.basename(str(out_df.attrs["catalog_path"])))
    out_df.attrs["catalog_format"] = fmt
    return out_df
