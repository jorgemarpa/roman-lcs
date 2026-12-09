[![PyPI](https://img.shields.io/pypi/v/roman-lcs.svg)](https://pypi.org/project/roman-lcs)
[![pytest](https://github.com/jorgemarpa/roman-lcs/actions/workflows/pytest.yaml/badge.svg)](https://github.com/jorgemarpa/roman-lcs/actions/workflows/pytest.yaml)
[![mypy](https://github.com/jorgemarpa/roman-lcs/actions/workflows/mypy.yaml/badge.svg)](https://github.com/jorgemarpa/roman-lcs/actions/workflows/mypy.yaml)
[![ruff](https://github.com/jorgemarpa/roman-lcs/actions/workflows/ruff.yaml/badge.svg)](https://github.com/jorgemarpa/roman-lcs/actions/workflows/ruff.yaml)
[![Docs](https://github.com/jorgemarpa/roman-lcs/actions/workflows/deploy-mkdocs.yaml/badge.svg)](https://github.com/jorgemarpa/roman-lcs/actions/workflows/deploy-mkdocs.yaml)

# roman-lcs

`roman-lcs` is a Python package designed for precision Pixel Response Function (PRF) and aperture photometry on time-series observations from the **Nancy Grace Roman Space Telescope Wide Field Instrument (WFI)**. Developed as part of the TRExS (Transiting and Relativistic Exoplanet Search) project, it provides high-throughput photometry pipelines, local background subtraction, crowding metrics, and light curve extraction for both simulated and in-flight Roman observations.

---

## About NASA Roman & the Galactic Bulge Time Domain Survey

The **Nancy Grace Roman Space Telescope** is NASA's new flagship observatory, engineered to explore the infrared universe with unprecedented speed and precision. Its primary imaging camera, the **Wide Field Instrument (WFI)**, combines 18 Sensor Chip Assemblies (SCAs) totaling 300 megapixels to yield a 0.281 deg² field of view—roughly 100 times that of the Hubble Space Telescope at comparable resolution (0.11 arcsec/pixel).

A cornerstone community initiative of Roman is the **Galactic Bulge Time Domain Survey (GBTDS)**. By continuously monitoring ~2 square degrees in the dense, dust-obscured Milky Way bulge with ~12-minute sampling over six 62-day seasons in the near-infrared, the GBTDS will detect tens of thousands of exoplanets via the transiting method, measure stellar variability across millions of light curves, and map Milky Way structure.

### The TRExS Project: Transits in the Roman Galactic EXoplanet Survey

**TRExS** ([Transits in the Roman Galactic EXoplanet Survey](https://www.stsci.edu/contents/events/roman/2023/november/transits-in-the-roman-galactic-exoplanet-survey-trexs)) is a Wide Field Science initiative and a Roman Cycle 1 designed to maximize the transit science return from Roman's GBTDS. While the GBTDS is nominally optimized for gravitational microlensing, its high-cadence time-series imaging of hundreds of millions of stars toward the Galactic Center makes it one of the most powerful transiting exoplanet surveys ever conceived.

Key pillars of TRExS include:
- **Massive Exoplanet Yields:** TRExS is predicted to discover between **~100,000 transiting exoplanets**, expanding the catalog of known exoplanets by orders of magnitude compared to Kepler and TESS.
- **Statistical Demographics of Rare Systems:** The enormous sample size places stringent demographic constraints on intrinsically rare planetary architectures, ultra-short-period planets, planets orbiting evolved or giant stars, and brown dwarf companions.
- **Galactic Depth & Diversity:** Probing deep through the Galactic disk into the inner bulge, TRExS observes stars across diverse stellar populations, metallicities, and Galactic environments, mapping how planet occurrence varies throughout the Milky Way.
- **Near-Infrared Atmospheres:** Leveraging Roman's near-infrared bandpass (WFI F146 and companion filters), TRExS enables direct atmospheric detection and thermal emission measurements (e.g., secondary eclipses and phase curves) for thousands of transiting giant planets at a population level.
- **Survey Synergy:** By pairing transit discoveries with microlensing detections in the same survey footprint, Roman and TRExS will establish a unified census of planetary systems spanning orbital separations from <0.1 AU out to free-floating planets.

Because the Galactic bulge is intensely crowded, precision forward-modeling Pixel Response Function (PRF) photometry and crowd-aware aperture photometry are essential. `roman-lcs` delivers this photometry engine within TRExS, turning target cutouts from `roman-cuts` and ePSF models from `roman-epsf` into calibrated, high-precision light curves.

---

## Installation

`roman-lcs` requires Python ≥ 3.11.

### User Installation with `pip`

Install the latest release from PyPI:

```bash
pip install roman-lcs
```

Or install from a local clone:

```bash
git clone https://github.com/jorgemarpa/roman-lcs.git
cd roman-lcs
pip install -e .
```

### Development Installation with `uv`

We recommend [uv](https://docs.astral.sh/uv/) for development. In development mode, `roman-lcs` links to local editable sibling checkouts of `roman-cuts` and `roman-epsf`:

```bash
# Clone the repository
git clone https://github.com/jorgemarpa/roman-lcs.git
cd roman-lcs

# Install all dependencies including development tools
uv sync --all-extras

# Run test suite
uv run pytest -v

# Run linting and type checking
uv run ruff check .
uv run mypy src/

# Build and preview documentation locally
uv run mkdocs serve
```

---

## Quickstart Guide

`roman-lcs` provides both a Python API centered around `LCExtractor` and command-line tools for batch light curve extraction.

### 1. Simulated Images

Simulated images are produced by the `RImTimSim` package. Cutouts prepared by `roman-cuts` are loaded directly into `LCExtractor` to fit the empirical or semi-analytical PRF model, subtract background, and evaluate multiple aperture radii.

#### Python Quickstart

```python
from roman_lcs import LCExtractor

# Step 1: Load time-series cutouts from an ASDF container created by roman-cuts
extractor = LCExtractor.from_asdf("target_cutout.asdf")

# Step 2: Perform PRF fitting and aperture photometry
extractor.fit_prf_photometry(
    targets=[0],               # Target star index in the catalog
    model_bkg=True,            # Model background scene
    do_aperture=True,          # Extract aperture photometry
    aperture_radius=3,         # Circular aperture radius in pixels
)

# Step 3: Export light curves and quality metrics to multi-extension FITS
extractor.to_fits("target_lightcurve.fits")
```

#### Simulated Image and PRF Model Examples

An example simulated full-frame image from `RImTimSim`:

![sim_img](./figures/roman_wfi_field03_sca2_F146.png)

Light curves are computed by fitting the PRF across every frame and saved into FITS files:

![lc1](./figures/lc_ex_01.png)

---

### 2. Roman Commissioning & Real Science Data (`ROMCOM`)

`roman-lcs` extracts PRF, aperture, and Difference Image Analysis (DIA) light curves from real Roman WFI observations using cutouts from `roman_cuts.com`, ePSF models from `roman-epsf`, and standardized catalogs via `roman_lcs.catalog.load_catalog`.

#### Expected Directory Layout
For local or HPC runs, `roman-lcs` uses a canonical per-program hierarchy under `--data-dir` (e.g. `pid01055/`):
- `l2/` — Calibrated L2 ASDF exposures (`r{PPPPP}{CC}..._wfi{DD}_{filter}_cal.asdf`)
- `catalogs/` — Local `.csv`, `.parquet`, or `MATCHUP.MASTER.XYM` catalogs (falls back to MAST L4 if absent)
- `epsf/` — Global ePSF FITS models (`roman_epsf_pid{PID}_wfi{DD}_{filter}_global.fits`)
- `lightcurves/`, `figures/`, `logs/` — Output FITS light curves, diagnostic plots, and logs

#### Python API for Real Roman Data

```python
import numpy as np
from astroquery.mast import MastMissions, Observations
from roman_cuts.com import make_cutout, query_mast_files
from roman_epsf import load_epsf
from roman_lcs import LCExtractor, PhotutilsPSFAdapter
from roman_lcs.catalog import load_catalog
from roman_lcs.io import write_lightcurve_fits
from roman_lcs.utils import coerce_mid_time_to_jd

mission = MastMissions(mission="roman")
Observations.enable_cloud_dataset()

# 1. Query L2 exposures and extract cutout cube
products_l2, _ = query_mast_files(program_id=1055, detector=2, filter_name="F146", file_type="l2", execution_plan=1, mission=mission)
l2_files = sorted(products_l2["filename"].tolist())
cubes, metadatas, gwcsss = make_cutout(l2_files, ra=250.3565, dec=36.4925, size=(25, 25), mission=mission, lite=False)

cube, meta_df, gwcs_list = cubes[0], metadatas[0], gwcsss[0]
meta_df["mid_time"] = coerce_mid_time_to_jd(meta_df["mid_time"])
keep = meta_df["in_bounds"].values
cube, meta_df = cube[:, keep], meta_df[keep].reset_index(drop=True)
gwcs_list = [g for g, k in zip(gwcs_list, keep) if k]

# 2. Load standardized catalog (local CSV/Parquet/XYM or MAST L4) and ePSF model
cat_df = load_catalog(pid=1055, detector=2, filter_name="F146", l2_files=l2_files, mission=mission)
epsf_model, _ = load_epsf("roman_epsf_pid1055_wfi02_f146_global.fits")

# 3. Initialize LCExtractor and fit PRF + aperture (+ optional DIA) photometry
extractor = LCExtractor(
    time=meta_df["mid_time"].to_numpy(),
    flux=cube[0], flux_err=cube[1],
    ra=..., dec=..., sources=cat_df, column=..., row=..., wcs=gwcs_list,
    sources_flux_column="f146_flux", sources_mag_column="f146_ab_mag",
)
extractor.prf_model = PhotutilsPSFAdapter(epsf_model)
extractor.fit_prf_photometry(targets=[0], model_bkg=True, do_aperture=True, aperture_radius=[3.0], fit_offsets=True, do_dia=True)
write_lightcurve_fits(extractor.lcs[0], output_path="target_lc.fits", meta=extractor.meta, cadenceno=extractor.cadenceno)
```

#### Command-Line Tools

```bash
# Single target extraction (with diagnostic plot and DIA)
roman-lc-extract \
    --ra 250.3565 --dec 36.4925 \
    --pid 1055 --filter F146 --detector 2 \
    --execution-plan 1 --do-dia --plot

# Batch extraction over a target list (local or SMDC cluster)
roman-lc-extract-batch \
    -f targets_pid01055_sca02_batch0001.txt \
    --pid 1055 --filter F146 --detector 2 \
    --execution-plan 1 -j 8 --n-cutout-workers 8 --do-dia
```

#### Diagnostic Light Curve Example

An example diagnostic summary from `ROMCOM` (`PID 1055`, `WFI02`, `F146`, 720 cadences) for an `F146 = 22.16 mag` eclipsing source, showing the cutout and DQ bitmask, PRF scene model and residuals, oversampled ePSF, DIA reference and difference images, and the resulting direct and DIA light curves:

![ROMCOM light curve diagnostic example](./lc_example.png)

---

## Tutorials

- [Real-Data Light Curve Extraction (`tutorial-com-lc.ipynb`)](./tutorial-com-lc.ipynb) — End-to-end walkthrough extracting PRF, aperture, and DIA light curves from Roman WFI exposures using `roman-cuts`, `roman-epsf`, and `LCExtractor`.

---

## Output FITS Data Structure

The generated FITS files contain:
- **`PRIMARY` Header**: Comprehensive metadata including target coordinates (RA, Dec), SCA ID, filter, observing program, cadence count, and pipeline version.
- **`EXT 1` (Binary Table)**: Time-series photometry columns:
  - `TIME`: Barycentric Julian Date / frame epoch
  - `PSF_FLUX`, `PSF_FLUX_ERR`: Optimal PRF-fitted flux and uncertainty
  - `APERTURE_*_FLUX`, `APERTURE_*_FLUX_ERR`: Aperture fluxes across configured radii
  - `CROWDSAP`: Crowding metric (ratio of target flux to total flux in aperture)
  - `FLFRCSAP`: PRF flux fraction enclosed within the aperture mask
  - `CENTROID_X`, `CENTROID_Y`: Fitted sub-pixel centroid coordinates
  - `QUALITY`: Data quality flag bitmask

---

## Changelog

See [CHANGELOG.md](https://github.com/jorgemarpa/roman-lcs/blob/main/CHANGELOG.md) for a complete release history.
