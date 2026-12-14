# Changelog

All notable changes to `roman-lcs` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- **`plot_diagnostics`** (in `extract_lightcurve.py`) — overhauled layout and content:
  - Metadata card moved to a full-width header (Row 0) with two side-by-side columns at larger font size,
    now including: input catalog filename, ePSF source (CRDS vs. roman-epsf), execution plan number,
    and romancal pipeline version (read from the `calibration_software_version` field returned by roman-cuts).
  - Row 1: cutout image (left) · binary DQ pixel mask showing which pixels are flagged by the
    configured mask mode (soft/hard/…) (center) · ePSF model (right).
  - Row 2: ePSF model scene (renamed from "PRF model scene") · time-averaged ePSF residual ·
    **new** PSF centroid offset scatter plot (dx vs. dy, colour-coded by time).
  - Row 3: DIA reference · DIA **time-averaged** difference image (was single-epoch) · residual histogram.
  - Rows 4–5: direct and DIA light curves (unchanged, legend fontsize increased to 10).
- `_format_metadata_summary` now returns a `(left_text, right_text)` tuple; callers must pass `meta_df`
  to populate the romancal version and software name fields.
- `extract_lightcurve` stores `ROMANCAL_VERSION` and `CAL_SOFTWARE` keys in the extractor metadata dict
  when those fields are present in the roman-cuts metadata DataFrame.

### Dependencies
- Requires `roman-cuts >= 1.0.1` (or the unreleased commit that adds `calibration_software_version`
  to the metadata DataFrame).

## [0.5.0] - 2026-11-25

### Added
- Batch light curve extraction CLI command (`extract-batch-lightcurves`) and SLURM array runner.
- Single light curve extraction CLI command (`extract-lightcurve`) with AWS S3 direct upload support.
- Performance optimizations:
  - Vectorized aperture photometry routines with circular, SNR-optimal, and isophotal aperture options.
  - Accelerated Cholesky linear solver for PRF matrix inversion with singular fallback.
  - Coordinate memoization for repeated SCA pixel-to-sky evaluations.
  - Threshold-clipped sparse PRF evaluations.
- Pure NumPy / SciPy implementation of precision metrics (P2P scatter, RMS, MAD, and Savitzky-Golay CDPP).
- Robust background modeling: polynomial surface fitting, median background estimation, and neighbor source masking.
- Crowding (`crowdsap`) and flux fraction (`flfrcsap`) aperture metrics.
- PEP 621 packaging with `uv` and `hatchling` backend.
- MkDocs documentation suite with Material theme covering API reference.
- Standardized GitHub Actions CI workflows (`pytest`, `ruff`, `mypy`, `deploy-mkdocs`, `pypi-publish`).

### Changed
- Migrated dependency management and packaging from Poetry to `uv`.
- Decoupled `lightkurve` dependency; precision metrics and export now operate natively with standard Astropy and NumPy structures.
- Embedded runtime FITS header templates into package data (`src/roman_lcs/templates/`).
- Relocated heavy PRF models, photometry logs, and legacy development notebooks to `pipeline/`.

### Fixed
- Fixed centroid calculation and pixel-coordinate projection in multi-extension FITS outputs.
- Corrected NaN and saturated pixel mask dilation in aperture photometry.

## [0.4.1] - 2025-09-30

### Added
- Added documentation for PRF model visualization (`plot_prf_model`) and diagnostic plotting (#8).

## [0.4.0] - 2025-09-29

### Added
- Initial PyPI release of `roman-lcs`.
- PRF shape model improvements and source masking algorithms (#2).
- Dynamic scene background subtraction for crowded field photometry.
