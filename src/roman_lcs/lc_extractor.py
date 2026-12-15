"""Subclass of `Machine` that Specifically work with FFIs"""

import logging
import os
import warnings
from enum import IntFlag
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import astropy.units as u
import matplotlib.axes
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.stats import sigma_clip
from astropy.visualization import simple_norm
from astropy.wcs.wcsapi import HighLevelWCSWrapper
from astropy.wcs.wcsapi.wrappers.base import BaseWCSWrapper
from roman_cuts import RomanCuts
from roman_epsf import RomanDQMask
from scipy import ndimage, sparse
from tqdm import tqdm

from .aperture import (
    compute_CROWDSAP,
    compute_FLFRCSAP,
    correct_aperture_flux,
    make_snr_optimal_aperture,
)
from .machine import Machine
from .prf import RomanSimplePSF
from .utils import (
    _make_A_cartesian,
    coerce_mid_time_to_jd,
    solve_dense_linear_model_blocked,
    solve_linear_model,
)

log = logging.getLogger(__name__)


def _format_aperture_key(radius: Union[int, float]) -> str:
    """
    Format aperture radius into key string, e.g. 3 -> 'aperture_3pix'.
    """
    if isinstance(radius, (int, np.integer)) or (
        isinstance(radius, (float, np.floating)) and float(radius).is_integer()
    ):
        return f"aperture_{int(radius)}pix"
    return f"aperture_{radius}pix"


class PRFFitFlag(IntFlag):
    """
    Bitmask flags tracking PRF scene model fitting quality and convergence.

    Attributes
    ----------
    SUCCESS : int (0)
        Fit succeeded and converged normally.
    NOT_CONVERGED : int (1)
        Iterative centroid shift did not reach convergence threshold within max iterations.
    MAX_ITER_REACHED : int (2)
        Iterative fitting stopped because maximum iterations was reached.
    LINALG_FAILED : int (4)
        Linear solver failed (LinAlgError or singular design matrix).
    NON_FINITE_WEIGHTS : int (8)
        Linear solve produced non-finite (NaN or Inf) weights or flux errors.
    INSUFFICIENT_UNMASKED_PIXELS : int (16)
        Insufficient unmasked pixels in cutout to constrain model.
    DIVERGED_OFFSET : int (32)
        Centroid offset step diverged or exceeded physical bound (> 1.5 pix).
    NEGATIVE_FLUX : int (64)
        Fitted flux for one or more target stars is negative.
    HIGH_CHI2 : int (128)
        Model reduced chi-squared is unusually high (> 10.0).
    """
    SUCCESS = 0
    NOT_CONVERGED = 1 << 0
    MAX_ITER_REACHED = 1 << 1
    LINALG_FAILED = 1 << 2
    NON_FINITE_WEIGHTS = 1 << 3
    INSUFFICIENT_UNMASKED_PIXELS = 1 << 4
    DIVERGED_OFFSET = 1 << 5
    NEGATIVE_FLUX = 1 << 6
    HIGH_CHI2 = 1 << 7


class _SafeWCSWrapper(BaseWCSWrapper):
    """
    Wraps a LowLevelWCS to ensure longitude coordinates are normalized to [0, 360)
    during world_to_pixel transformations. This prevents GWCS from returning NaNs
    when Astropy's find_coordinate_range normalizes celestial RA coordinates into [-180, 180).
    """

    def pixel_to_world_values(self, *pixel_arrays):
        return self._wcs.pixel_to_world_values(*pixel_arrays)

    def world_to_pixel_values(self, *world_arrays):
        world_list = list(world_arrays)
        if len(world_list) > 0:
            world_list[0] = np.asarray(world_list[0]) % 360.0
        return self._wcs.world_to_pixel_values(*world_list)


class LCExtractor(Machine):
    """
    Subclass of Machine for working with Roman data.
    """

    def __init__(
        self,
        time: np.ndarray,
        flux: np.ndarray,
        flux_err: np.ndarray,
        ra: np.ndarray,
        dec: np.ndarray,
        sources: pd.DataFrame,
        column: np.ndarray,
        row: np.ndarray,
        cadenceno: Optional[np.ndarray] = None,
        wcs: Optional[Any] = None,
        sparse_dist_lim: int = 4,
        quality_mask: Optional[np.ndarray] = None,
        sources_flux_column: str = "flux",
        sources_mag_column: str = "F146",
        meta: Optional[dict] = None,
        dithered: bool = True,
        dq: Optional[np.ndarray] = None,
        dumo: Optional[np.ndarray] = None,
        dq_mask: Union[str, int, RomanDQMask] = "soft",
    ) -> None:
        """
        Repeated optional parameters are described in `Machine`.

        Parameters
        ----------
        time: numpy.ndarray
            Time values in JD
        flux: numpy.ndarray
            Flux values at each pixels and times in units of electrons / sec. Has shape
            [n_times, n_rows, n_columns]
        flux_err: numpy.ndarray
            Flux error values at each pixels and times in units of electrons / sec.
            Has shape [n_times, n_rows, n_columns]
        ra: numpy.ndarray
            Right Ascension coordinate of each pixel
        dec: numpy.ndarray
            Declination coordinate of each pixel
        sources: pandas.DataFrame
            DataFrame with source present in the images
        column: np.ndarray
            Data array containing the "columns" of the detector that each pixel is on.
        row: np.ndarray
            Data array containing the "columns" of the detector that each pixel is on.
        wcs : astropy.wcs
            World coordinates system solution for the FFI. Used for plotting.
        quality_mask : np.ndarray or booleans
            Boolean array of shape time indicating cadences with bad quality.
        meta : dictionary
            Meta data information related to the FFI

        Attributes
        ----------
        meta : dictionary
            Meta data information related to the FFI
        flux_3d : numpy.ndarray
            2D image representation of the FFI, used for plotting. Has shape [n_times,
            image_height, image_width]
        image_shape : tuple
            Shape of 2D image
        """

        time = coerce_mid_time_to_jd(time)
        self.ref_frame = 0
        if cadenceno is not None:
            self.cadenceno = cadenceno 
        else:
            self.cadenceno = np.arange(time.shape[0])

        self.meta = meta
        self.dithered = dithered
        self.dq_mask = dq_mask if isinstance(dq_mask, RomanDQMask) else RomanDQMask(dq_mask)
        if isinstance(self.meta, dict):
            self.meta.setdefault("DQ_MODE", self.dq_mask.mode)

        # keep 2d image shape
        self.image_shape = flux.shape[1:]
        self.sources_mag_column = sources_mag_column

        npix = np.multiply(*self.image_shape)
        flux = flux.reshape((-1, npix))
        flux_err = flux_err.reshape((-1, npix))
        ra = ra.reshape((-1, npix))
        dec = dec.reshape((-1, npix))
        row = row.reshape((-1, npix))
        column = column.reshape((-1, npix))
        self.dq = dq.reshape((-1, npix)) if dq is not None else None
        self.dumo = dumo.reshape((-1, npix)) if dumo is not None else None

        # init `machine` object
        super().__init__(
            time,
            flux,
            flux_err,
            ra,
            dec,
            sources,
            column,
            row,
            wcs=wcs,
            sparse_dist_lim=sparse_dist_lim,
            sources_flux_column=sources_flux_column,
        )
        self._mask_pixels()
        self.median_bkg = None
        self.bkg_pixel_mask = None
        self.diff_flux = None
        self.diff_flux_err = None
        self.dia_reference: Dict[int, Dict[str, Any]] = {}
        self._cached_pixel_coords = {}
        if quality_mask is None:
            self.quality_mask = np.zeros(len(time), dtype=int)
        else:
            self.quality_mask = quality_mask

    def __repr__(self) -> str:
        return f"LCExtractor (N sources, N times, N pixels): {self.shape}"

    @property
    def flux_3d(self) -> np.ndarray:
        return self.flux.reshape((self.nt, *self.image_shape))

    @property
    def flux_err_3d(self) -> np.ndarray:
        return self.flux_err.reshape((self.nt, *self.image_shape))

    @property
    def row_3d(self) -> np.ndarray:
        return self.row.reshape((-1, *self.image_shape))

    @property
    def column_3d(self) -> np.ndarray:
        return self.column.reshape((-1, *self.image_shape))

    @property
    def ra_3d(self) -> np.ndarray:
        return self.ra.reshape((-1, *self.image_shape))

    @property
    def dec_3d(self) -> np.ndarray:
        return self.dec.reshape((-1, *self.image_shape))

    @property
    def bkg_flux_3d(self) -> Optional[np.ndarray]:
        if hasattr(self, "bkg_flux") and self.bkg_flux is not None:
            return self.bkg_flux.reshape((-1, *self.image_shape))
        return None

    @property
    def bkg_flux_err_3d(self) -> Optional[np.ndarray]:
        if hasattr(self, "bkg_flux_err") and self.bkg_flux_err is not None:
            return self.bkg_flux_err.reshape((-1, *self.image_shape))
        return None

    @property
    def bkg_model_3d(self) -> Optional[np.ndarray]:
        if hasattr(self, "bkg_model") and self.bkg_model is not None:
            return self.bkg_model.reshape((-1, *self.image_shape))
        return None

    @property
    def bkg_model_err_3d(self) -> Optional[np.ndarray]:
        if hasattr(self, "bkg_model_err") and self.bkg_model_err is not None:
            return self.bkg_model_err.reshape((-1, *self.image_shape))
        return None

    @property
    def bkg_pixel_mask_3d(self) -> Optional[np.ndarray]:
        if hasattr(self, "bkg_pixel_mask") and self.bkg_pixel_mask is not None:
            return self.bkg_pixel_mask.reshape((-1, *self.image_shape))
        return None

    @property
    def diff_flux_3d(self) -> Optional[np.ndarray]:
        if hasattr(self, "diff_flux") and self.diff_flux is not None:
            return self.diff_flux.reshape((self.nt, *self.image_shape))
        return None

    @property
    def diff_flux_err_3d(self) -> Optional[np.ndarray]:
        if hasattr(self, "diff_flux_err") and self.diff_flux_err is not None:
            return self.diff_flux_err.reshape((self.nt, *self.image_shape))
        return None

    @staticmethod
    def from_file(
        fname: Union[str, List[str], np.ndarray],
        cutout_size: int = 32,
        cutout_center: Union[Tuple[float, float], Tuple[int, int]] = (0, 0),
        sources: Optional[pd.DataFrame] = None,
        file_version: str = "1.0",
        **kwargs,
    ) -> "LCExtractor":
        """
        Reads data from files and initiates a new object of LCExtractor class.
        Two options are available:
        1. If providing pixel coordinates with `cutout_origin`,
            the data will be fixed tothe pixel grid, no dithering
            correctin will be applied and the star field will move across the image.
        2. When providing `cutout_center` in RA, Dec coordinates,
            the data will be cetered in the target coordinate and account for
            dithering. The star field will be fixed, but the pixel grid will change.

        Parameters
        ----------
        fname : str or list of strings
            File name or list of file names of the FFI files.
        cutout_size : int, optional
            Size of the cutout in pixels, assumed to be squared.
        cutout_center : tuple of floats, optional
            Center of the cutout in RA, Dec coordinates. If provided, the cutout will be
            centered on this position and the pixel grid will be adjusted to account for
            dithering.
        sources : pandas.DataFrame
            Catalog with sources to be extracted by PSFMachine
        **kwargs : dictionary
            Keyword arguments that defines shape model in a `Machine` class object.
            See `psfmachine.Machine` for details.

        Returns
        -------
        LCExtractor : Machine object
            A Machine class object built from the FFI.
        """
        # check if source catalog is pandas DF
        if not isinstance(sources, pd.DataFrame):
            raise ValueError(
                "Source catalog has to be a Pandas DataFrame with columns "
                "['ra', 'dec', 'row', 'column', 'flux']"
            )

        # load FITS files and parse arrays
        (
            wcs,
            time,
            cadenceno,
            flux,
            flux_err,
            ra,
            dec,
            column,
            row,
            metadata,
            quality_mask,
        ) = _load_file(
            fname,
            cutout_size=cutout_size,
            cutout_center=cutout_center,
            file_version=file_version,
        )
        if ra.shape[0] > 1:
            dithered = True
        else:
            dithered = False

        #####
        # ra,dec and row,column are 3D arrays
        # with shape of [n_times, axis1, axis2]
        #####
        log.info("Initializing LCExtractor object...")
        return LCExtractor(
            time,
            flux,
            flux_err,
            ra,
            dec,
            sources,
            column,
            row,
            cadenceno=cadenceno,
            wcs=wcs,
            meta=metadata,
            quality_mask=quality_mask,
            dithered=dithered,
            **kwargs,
        )

    def _mask_pixels(
        self, pixel_saturation_limit: float = 6e4, magnitude_bright_limit: float = 13
    ) -> None:
        """
        Mask saturated pixels and halo/difraction pattern from bright sources.

        Parameters
        ----------
        pixel_saturation_limit: float
            Flux value at which pixels saturate.
        magnitude_bright_limit: float
            Magnitude limit for sources at which pixels are masked.
        """

        # mask saturated pixels.
        self.sat_pixel_mask = self._saturated_pixels_mask(
            saturation_limit=pixel_saturation_limit
        )
        # tolerance dependens on pixel scale
        # self.non_bright_source_mask = ~self._bright_sources_mask(
        #     magnitude_limit=magnitude_bright_limit, tolerance=10
        # )
        self.pixel_mask = ~self.sat_pixel_mask #& self.non_bright_source_mask
        if getattr(self, "dq", None) is not None:
            self.dq_pixel_mask = self.dq_mask.good_mask(self.dq)
            self.pixel_mask &= self.dq_pixel_mask

        # if not hasattr(self, "source_mask"):
        #     self._get_source_mask()
        #     # include saturated pixels in the source mask and uncontaminated mask
        #     self._remove_bad_pixels_from_source_mask()

        return

    def _saturated_pixels_mask(
        self, saturation_limit: float = 6e4, tolerance: int = 0
    ) -> np.ndarray:
        """
        Finds and removes saturated pixels, including bleed columns.

        Saturation limit defaul value set from:
        https://roman.gsfc.nasa.gov/science/docs/Roman_Cycle_1___Bright_Star_Saturation_and_Persistence_Effects.pdf

        Parameters
        ----------
        saturation_limit : foat
            Saturation limit at which pixels are removed.
        tolerance : int
            Number of pixels masked around the saturated pixel, remove bleeding.

        Returns
        -------
        mask : numpy.ndarray
            Boolean mask with rejected pixels
        """
        # which pixels are saturated at every time
        sat_mask = self.flux_3d > saturation_limit

        # add nan values to the mask
        sat_mask |= ~np.isfinite(self.flux_3d)

        # dilate the mask with tolerance
        if tolerance > 0:
            struct = np.zeros((3, 3, 3), dtype=bool)
            struct[1, :, :] = True
            sat_mask = ndimage.binary_dilation(sat_mask, struct, iterations=tolerance)

        return sat_mask.reshape(self.nt, -1)

    def _bright_sources_mask(
        self, magnitude_limit: float = 13, tolerance: float = 30
    ) -> np.ndarray:
        """
        Finds and mask pixels with halos produced by bright stars (e.g. <8 mag).

        Parameters
        ----------
        magnitude_limit : foat
            Magnitude limit at which bright sources are identified.
        tolerance : float
            Radius limit (in pixels) at which pixels around bright sources are masked.

        Returns
        -------
        mask : numpy.ndarray
            Boolean mask with rejected pixels
        """
        if self.sources_mag_column not in self.sources.columns:
            return np.zeros_like(self.ra[0], dtype=bool)
        bright_mask = self.sources[self.sources_mag_column] <= magnitude_limit

        mask = np.array([
            np.hypot(self.ra[0] - s.ra, self.dec[0] - s.dec) < tolerance
            for _, s in self.sources[bright_mask].iterrows()
        ])
        mask = mask.sum(axis=0) > 0

        return mask

    def _pointing_offset(self) -> None:
        """
        Computes pointing offsets due to dithering
        """
        self.ra_offset = (self.ra - self.ra[0]).mean(axis=1)
        self.dec_offset = (self.dec - self.dec[0]).mean(axis=1)

    def _compute_median_background(
        self,
        sigma: float = 3.0,
        max_iters: int = 5,
    ) -> np.ndarray:
        """
        Computes the median background flux as a function of time using only
        background pixels selected via sigma clipping statistics.

        Parameters
        ----------
        sigma : float, optional
            Number of standard deviations for sigma clipping. Default is 3.0.
        max_iters : int, optional
            Maximum number of iterations for sigma clipping. Default is 5.

        Returns
        -------
        median_bkg : np.ndarray
            1D array of shape (nt,) with the median background flux for each cadence.
        """
        median_bkg = np.zeros(self.nt, dtype=np.float64)
        bkg_pixel_mask = np.zeros_like(self.flux, dtype=bool)

        for tdx in range(self.nt):
            flux_frame = self.flux[tdx]
            if hasattr(self, "pixel_mask") and self.pixel_mask is not None:
                valid = self.pixel_mask[tdx] & np.isfinite(flux_frame)
            else:
                valid = np.isfinite(flux_frame)

            if np.sum(valid) < 3:
                if np.sum(valid) > 0:
                    median_bkg[tdx] = float(np.nanmedian(flux_frame[valid]))
                else:
                    median_bkg[tdx] = 0.0
                continue

            clipped = sigma_clip(
                flux_frame[valid],
                sigma=sigma,
                maxiters=max_iters,
                cenfunc="median",
                stdfunc="mad_std",
            )
            unclipped = ~clipped.mask
            if np.sum(unclipped) > 0:
                median_bkg[tdx] = float(np.nanmedian(flux_frame[valid][unclipped]))
                valid_indices = np.where(valid)[0]
                bkg_pixel_mask[tdx, valid_indices[unclipped]] = True
            else:
                median_bkg[tdx] = float(np.nanmedian(flux_frame[valid]))
                bkg_pixel_mask[tdx, valid] = True

        self.median_bkg = median_bkg
        self.bkg_pixel_mask = bkg_pixel_mask
        return median_bkg

    def load_prf_model(
        self,
        input: Optional[str] = None,
        plot: bool = False,
    ) -> Optional[matplotlib.figure.Figure | matplotlib.axes.Axes]:
        """
        Load and process a prf model for the sources.

        Parameters
        ----------
        input : str, optional
            The path to the shape model file or other input source. If None, defaults to a predefined
            shape model location.
        plot : bool, optional, default=False
            Whether to display a diagnostic plot of the loaded shape model. If set to True, the plot
            will be shown upon loading the model.

        Returns
        -------
        None
            This function does not return any value. It modifies the internal state of the object
            by loading the shape model and potentially creating plots.
        """
        if not getattr(self, "meta", None):
            raise AttributeError(
                "self.meta is not set; populate meta before calling load_prf_model"
            )

        if not isinstance(self.meta, dict):
            raise TypeError(
                f"expected self.meta to be dict, got {type(self.meta).__name__}"
            )

        sca = self.meta.get("SCA")
        filt = self.meta.get("FILTER")
        if sca is None or filt is None:
            raise KeyError("self.meta must contain 'SCA' and 'FILTER' keys")

        # check if file exists and is the right format
        self.prf_model = RomanSimplePSF(file_name=input, sca=sca, filter=filt)

        log.info(f"Loading shape model from {input}")
        if plot:
            return self.plot_prf_model(hires=True, stretch="log")
        return None

    def pixel_coordinates(self, frame_index: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculates pixel coordinates of sources for a given cadence.
        Supports both classic FITS WCS and APE 14 WCS (such as SlicedLowLevelWCS,
        HighLevelWCSWrapper, or GWCS). Results are memoized for performance.

        Parameters
        ----------
        frame_index : int
            Time index.

        Returns
        -------
        row, col : np.ndarray
            Row and column pixel coordinates of the sources in the catalog.
        """
        if hasattr(self, "_cached_pixel_coords") and self._cached_pixel_coords is not None:
            if frame_index in self._cached_pixel_coords:
                return self._cached_pixel_coords[frame_index]

        if self.WCSs is None:
            raise ValueError("WCS information is not available")
        wcs_obj = self.WCSs[frame_index]
        if hasattr(wcs_obj, "all_world2pix"):
            ROW, COL = wcs_obj.all_world2pix(self.sources.loc[:, ["ra", "dec"]].values, 0.0).T
            res = (np.asarray(ROW), np.asarray(COL))
            if hasattr(self, "_cached_pixel_coords") and self._cached_pixel_coords is not None:
                self._cached_pixel_coords[frame_index] = res
            return res
        elif hasattr(wcs_obj, "_gwcs"):
            wcs_obj = wcs_obj._gwcs

        # APE 14 world_to_pixel interface
        coords = SkyCoord(
            ra=self.sources["ra"].values * u.deg,
            dec=self.sources["dec"].values * u.deg,
            frame="icrs",
        )
        col_vals, row_vals = wcs_obj.world_to_pixel(coords)
        res = (np.asarray(row_vals), np.asarray(col_vals))
        if hasattr(self, "_cached_pixel_coords") and self._cached_pixel_coords is not None:
            self._cached_pixel_coords[frame_index] = res
        return res

    def precompute_pixel_coordinates(self) -> None:
        """
        Precomputes and caches pixel coordinates for all cadences in the dataset.
        """
        if self.WCSs is None:
            return
        if not hasattr(self, "_cached_pixel_coords") or self._cached_pixel_coords is None:
            self._cached_pixel_coords = {}
        for tdx in range(self.nt):
            self.pixel_coordinates(frame_index=tdx)

    def _get_cutout_pixel_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return cached flattened cutout pixel coordinates `(gx_flat, gy_flat)`."""
        ny, nx = self.image_shape
        cached_shape = getattr(self, "_cached_cutout_grid_shape", None)
        if cached_shape != (ny, nx):
            gx, gy = np.meshgrid(
                np.arange(nx, dtype=np.float64),
                np.arange(ny, dtype=np.float64),
                indexing="xy",
            )
            self._cached_cutout_gx_flat = gx.ravel()
            self._cached_cutout_gy_flat = gy.ravel()
            self._cached_cutout_grid_shape = (ny, nx)
        return self._cached_cutout_gx_flat, self._cached_cutout_gy_flat

    def draw_scene(
        self,
        frame_index: int = 0,
        offset: Tuple[float, float] = (0.0, 0.0),
        threshold: float = 1e-7,
        build_sparse: bool = True,
        return_grad: bool = False,
    ) -> Optional[Tuple[Optional[np.ndarray], Optional[np.ndarray]]]:
        """
        Convenient function to make the scene model, optionally applying sub-pixel
        pointing offsets (offset_row, offset_col) in cutout pixel coordinates.
        Uses batched spline evaluation when supported by ``self.prf_model``.
        """
        if not hasattr(self, "prf_model"):
            raise AttributeError(
                "No PRF interpolation model loaded, run `self.load_prf_model` first"
            )

        col = self.column[frame_index]
        row = self.row[frame_index]

        srow, scol = self.pixel_coordinates(frame_index=frame_index)

        if np.nanmean(srow) >= row.min():
            srow_cutout = srow - row.min()
            scol_cutout = scol - col.min()
        else:
            srow_cutout = srow
            scol_cutout = scol

        off_r, off_c = offset
        ny, nx = self.image_shape
        npix = ny * nx

        if hasattr(self.prf_model, "evaluate_batch"):
            gx_flat, gy_flat = self._get_cutout_pixel_grid()
            centers_row = srow_cutout + off_r
            centers_col = scol_cutout + off_c
            if return_grad:
                scene_dense, grad_r, grad_c = self.prf_model.evaluate_batch(
                    centers_row=centers_row,
                    centers_col=centers_col,
                    gx_flat=gx_flat,
                    gy_flat=gy_flat,
                    threshold=threshold,
                    return_grad=True,
                )
            else:
                scene_dense = self.prf_model.evaluate_batch(
                    centers_row=centers_row,
                    centers_col=centers_col,
                    gx_flat=gx_flat,
                    gy_flat=gy_flat,
                    threshold=threshold,
                    return_grad=False,
                )
                grad_r, grad_c = None, None
            self.scene_model = scene_dense
            if build_sparse:
                self.scene_model_sparse = sparse.csr_matrix(scene_dense)
            return (grad_r, grad_c) if return_grad else None

        if hasattr(self.prf_model, "evaluate_local"):
            row_inds = []
            col_inds = []
            vals = []
            for sdx in range(self.nsources):
                c_row = srow_cutout[sdx] + off_r
                c_col = scol_cutout[sdx] + off_c
                r_pix, c_pix, patch_vals = self.prf_model.evaluate_local(
                    center=(c_row, c_col),
                    shape=self.image_shape,
                    corner=(0, 0),
                    threshold=threshold,
                )
                if len(patch_vals) > 0:
                    flat_pix = r_pix * nx + c_pix
                    row_inds.append(np.full(len(patch_vals), sdx, dtype=int))
                    col_inds.append(flat_pix)
                    vals.append(patch_vals)

            if len(vals) > 0:
                row_inds = np.concatenate(row_inds)
                col_inds = np.concatenate(col_inds)
                vals = np.concatenate(vals)
                self.scene_model_sparse = sparse.csr_matrix(
                    (vals, (row_inds, col_inds)),
                    shape=(self.nsources, npix),
                    dtype=float,
                )
            else:
                self.scene_model_sparse = sparse.csr_matrix(
                    (self.nsources, npix), dtype=float
                )
            self.scene_model = self.scene_model_sparse.toarray()
        else:
            scene_model = []
            for sdx in range(self.nsources):
                eval = self.prf_model.evaluate_from_position(
                    center=(srow_cutout[sdx] + off_r, scol_cutout[sdx] + off_c),
                    corner=(0, 0),
                    shape=self.image_shape,
                )[-1]
                eval = np.nan_to_num(eval, nan=0.0)
                if threshold > 0:
                    max_v = np.max(eval)
                    if max_v > 0:
                        eval[eval < threshold * max_v] = 0.0
                scene_model.append(eval.ravel())
            self.scene_model = np.array(scene_model)
            if build_sparse:
                self.scene_model_sparse = sparse.csr_matrix(self.scene_model)
        return (None, None) if return_grad else None

    def plot_prf_model(
        self,
        ax: Optional[matplotlib.axes.Axes] = None,
        hires: bool = False,
        stretch: str = "linear",
    ) -> Optional[matplotlib.figure.Figure | matplotlib.axes.Axes]:
        """
        Plot the Point Response Function (PRF) model for the current LCExtractor instance.

        This function visualizes the PRF either at high resolution (supersampled) or at the
        native pixel sampling, depending on the `hires` flag. The PRF is computed using the
        spline basis and current PSF weights, and displayed as a color mesh or scatter plot.

        Parameters
        ----------
        ax : Optional[matplotlib.axes.Axes], default=None
            Matplotlib axis to plot on. If None, a new figure and axis will be created.
        hires : bool, default=False
            If True, plot a supersampled PRF model. If False, plot at the native pixel sampling.

        Returns
        -------
        ax : matplotlib.axes.Axes
            The matplotlib axis containing the PRF plot.
        """

        if ax is None:
            fig = plt.figure(figsize=(7, 7))
            ax_main = fig.add_subplot()
            # Create marginal Axes
            # ax_histx (top): positioned above the main axes
            ax_histx = ax_main.inset_axes(
                (0, 1.05, 1, 0.25), sharex=ax_main
            )  # [left, bottom, width, height]
            # ax_histy (right): positioned to the right of the main axes
            ax_histy = ax_main.inset_axes((1.05, 0, 0.25, 1), sharey=ax_main)

        # widen the annotated type so mypy accepts both QuadMesh and PathCollection
        cbar: Any = None

        if hires:
            dcol = np.linspace(0, self.image_shape[1], self.image_shape[1] * 6)
            drow = np.linspace(0, self.image_shape[0], self.image_shape[0] * 6)
            shape = (self.image_shape[0] * 6, self.image_shape[1] * 6)
        else:
            dcol = np.arange(0, self.image_shape[1], dtype=float)
            drow = np.arange(0, self.image_shape[0], dtype=float)
            shape = self.image_shape
        dcol, drow = np.meshgrid(dcol, drow)
        dcol -= self.image_shape[1] / 2
        drow -= self.image_shape[0] / 2

        model = self.prf_model.evaluate_from_array(dcol.ravel(), drow.ravel()).reshape(
            shape
        ).T

        cmap = simple_norm(model, stretch, percent=99.9)
        if isinstance(self.meta, dict) and "FILTER" in self.meta.keys():
            filt = self.meta["FILTER"]
        else:
            filt = ""
            
        if hires:
            ax_main.set_title(f"Super Sampled PRF | {filt}", y=1.1)
        else:
            ax_main.set_title(f"PRF in Cutout Pixel Grid | {filt}")

        cbar = ax_main.pcolormesh(
            dcol * self.pixel_scale.value,
            drow * self.pixel_scale.value,
            model,
            norm=cmap,
        )
        ax_histx.plot(dcol[0] * self.pixel_scale.value, model.mean(axis=0))
        ax_histy.plot(model.mean(axis=1), drow[:, 0] * self.pixel_scale.value)
        ax_histx.tick_params(
            axis="both",
            which="both",
            bottom=False,
            top=False,
            left=False,
            right=False,
            labelbottom=False,
            labelleft=False,
        )
        ax_histy.tick_params(
            axis="both",
            which="both",
            bottom=False,
            top=False,
            left=False,
            right=False,
            labelbottom=False,
            labelleft=False,
        )
        plt.colorbar(cbar, ax=ax_main, shrink=0.7, location="bottom", label="Normalized Flux")
        ax_main.set_xlabel(r"$\Delta$ Column [arcsec]")
        ax_main.set_ylabel(r"$\Delta$ Row [arcsec]")
        ax_main.set_aspect("equal")

        return ax

    def plot_image(
        self,
        data: str = "image",
        ax: Optional[matplotlib.axes.Axes] = None,
        sources: bool = False,
        frame_index: int = 0,
        coords: str = "sky",
        grid: Optional[bool] = None,
    ) -> matplotlib.axes.Axes:
        """
        Function to plot the image cutout in sky coordinates (with WCS projection)
        or in pixel space, optionally with Gaia sources.

        Parameters
        ----------
        data : str, optional
            Data plane to plot, "image" or "scene". Default is "image".
        ax : matplotlib.axes.Axes, optional
            Matplotlib axis can be provided. If not, one will be created and returned.
        sources : boolean, optional
            Whether to overplot or not the source catalog. Default is False.
        frame_index : int, optional
            Time index used to plot the image data. Default is 0.
        coords : str, optional
            Coordinate space for plotting: "sky" (with WCS celestial projection) or "pixel".
            Default is "sky".
        grid : bool, optional
            Whether to display the coordinate grid. If None, defaults to True for "sky"
            and False for "pixel".

        Returns
        -------
        ax : matplotlib.axes.Axes
            Matplotlib axis with the figure.
        """
        coords = coords.lower()
        if coords not in ("sky", "pixel"):
            raise ValueError(f"Unknown coords '{coords}'. Options are 'sky' or 'pixel'.")

        if grid is None:
            grid = True if coords == "sky" else False

        wcs_obj = None
        if coords == "sky" and self.WCSs is not None:
            wcs_obj = self.WCSs[frame_index]
            if hasattr(wcs_obj, "_gwcs"):
                wcs_obj = wcs_obj._gwcs
            elif hasattr(wcs_obj, "wcs") and not hasattr(wcs_obj, "pixel_to_world"):
                wcs_obj = wcs_obj.wcs

            # Wrap low-level WCS to ensure longitudes are mapped to [0, 360) during WCSAxes gridline inversion
            if hasattr(wcs_obj, "low_level_wcs"):
                safe_low = _SafeWCSWrapper(wcs_obj.low_level_wcs)
                wcs_obj = HighLevelWCSWrapper(safe_low)
            elif hasattr(wcs_obj, "world_to_pixel_values"):
                wcs_obj = HighLevelWCSWrapper(_SafeWCSWrapper(wcs_obj))

        if ax is None:
            _ = plt.figure(figsize=(10, 10))
            if coords == "sky" and wcs_obj is not None:
                ax = plt.subplot(projection=wcs_obj)
            else:
                ax = plt.subplot()

        if data == "image":
            to_plot = self.flux_3d[frame_index]
            title = "Image"
        elif data == "scene":
            self.draw_scene(frame_index=frame_index)
            to_plot = self.scene_model.T.dot(self.source_flux_estimates).reshape(
                self.image_shape
            )
            title = "Scene Model"
        else:
            raise ValueError(f"Unknown data '{data}'. Options are 'image' or 'scene'.")
        norm = simple_norm(to_plot.ravel(), "asinh", percent=99)

        if coords == "sky":
            ny, nx = to_plot.shape
            row_grid, col_grid = np.meshgrid(
                np.arange(ny),
                np.arange(nx),
                indexing="ij",
            )
        else:
            col_grid = self.column_3d[frame_index]
            row_grid = self.row_3d[frame_index]

        bar = ax.pcolormesh(
            col_grid,
            row_grid,
            to_plot,
            norm=norm,
            cmap=plt.cm.viridis,
            rasterized=True,
        )
        ax.set_aspect("equal", adjustable="box")
        plt.colorbar(bar, ax=ax, shrink=0.7, label=r"Flux [DN/s]")

        if coords == "sky" and hasattr(ax, "coords"):
            if grid:
                try:
                    ax.coords.grid(True, color="w", ls="-", alpha=0.7)
                except Exception:
                    ax.grid(True, which="major", axis="both", ls="-", color="w", alpha=0.7)
            try:
                ax.coords[0].set_axislabel("Right Ascension")
                ax.coords[1].set_axislabel("Declination")
            except Exception:
                pass
        else:
            if grid:
                ax.grid(True, which="major", axis="both", ls="-", color="w", alpha=0.7)
            else:
                ax.grid(False)
            ax.set_xlabel("Column [pixel]")
            ax.set_ylabel("Row [pixel]")

        ax.set_title(
            f"Roman | SCA {self.meta['SCA']} | {self.meta['FILTER']}\n"  # type: ignore
            f"Frame {self.cadenceno[frame_index]} | JD {self.time[frame_index]} \n"  # type: ignore
            f"{title}"
        )

        if sources:
            srow, scol = self.pixel_coordinates(frame_index=frame_index)
            if coords == "pixel":
                srow = srow + self.row[frame_index].min()
                scol = scol + self.column[frame_index].min()
            # marker size correlates with source magnitude when available
            if self.sources_mag_column in self.sources.columns:
                size = self.sources.loc[:, self.sources_mag_column].to_numpy(dtype=float)  # type: ignore
                size = np.clip(size, 15.0, 23.0)
                size = (23 - size) / (23 - 15)
                size = 10 + (50 - 10) * size
            else:
                size = 25.0
            ax.scatter(
                scol,
                srow,
                c="tab:red",
                marker="o",
                s=size,
                linewidths=0.1,
                alpha=0.8,
            )

        return ax

    def plot_pixel_masks(
        self, ax: Optional[matplotlib.axes.Axes] = None
    ) -> matplotlib.axes.Axes:
        """
        Function to plot the mask used to reject saturated and bright pixels.

        Parameters
        ----------
        ax : matplotlib.axes
            Matlotlib axis can be provided, if not one will be created and returned.

        Returns
        -------
        ax : matplotlib.axes
            Matlotlib axis with the figure.
        """

        if ax is None:
            _, ax = plt.subplots(1, figsize=(10, 10))
        if hasattr(self, "non_bright_source_mask"):
            ax.scatter(
                self.column_3d.ravel()[~self.non_bright_source_mask],
                self.row_3d.ravel()[~self.non_bright_source_mask],
                c="y",
                marker="s",
                s=1,
                label="bright mask",
            )
        if hasattr(self, "sat_pixel_mask"):
            ax.scatter(
                self.column_3d.ravel()[self.sat_pixel_mask],
                self.row_3d.ravel()[self.sat_pixel_mask],
                c="r",
                marker="s",
                s=1,
                label="saturated pixels",
                zorder=5000,
            )
        ax.legend(loc="best")

        ax.set_xlabel("Column Pixel Number")
        ax.set_ylabel("Row Pixel Number")
        ax.set_title("Pixel Mask")
        ax.set_xlim(self.column.min() - 5, self.column.max() + 5)
        ax.set_ylim(self.row.min() - 5, self.row.max() + 5)

        return ax

    def to_fits(
        self,
        target: Optional[Union[int, str]] = None,
        path: Optional[str] = None,
        overwrite: bool = True,
        extra_meta: Optional[Dict[str, Any]] = None,
        to_s3: bool = False,
        s3_fs: Optional[Any] = None,
        s3_kwargs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Union[fits.HDUList, Dict[Union[int, str], fits.HDUList]]:
        """
        Saves target light curve(s) to a standardized FITS file using `roman_lcs.io`.
        Supports saving to local disk or directly to an S3 bucket via `s3fs`.

        Parameters
        ----------
        target : int or str, optional
            Target index to save. If None, saves all extracted targets (or writes
            multiple files if path contains a formatting placeholder).
        path : str, optional
            Path or S3 key where the FITS file will be written.
        overwrite : bool, optional
            Whether to overwrite existing files. Default is True.
        extra_meta : dict, optional
            Additional metadata cards to include in PRIMARY header.
        to_s3 : bool, optional
            Whether to write the output directly to an S3 bucket using `s3fs`. Default is False.
        s3_fs : s3fs.S3FileSystem or fsspec filesystem, optional
            Pre-configured S3/fsspec filesystem instance.
        s3_kwargs : dict, optional
            Keyword arguments passed to `s3fs.S3FileSystem(...)`.
        **kwargs : Any
            Additional metadata keyword arguments for PRIMARY header.
            Accepts `bucket_name` (str) as the mandatory AWS S3 bucket name when writing to S3.

        Returns
        -------
        hdul : astropy.io.fits.HDUList or dict of HDULists
        """
        if not hasattr(self, "lcs") or len(self.lcs) == 0:
            raise AttributeError("No light curves extracted yet. Run `fit_prf_photometry` first.")

        bucket_name = kwargs.pop("bucket_name", None)

        from .io import write_lightcurve_fits

        # Build metadata from self.meta and extractor attributes
        base_meta = dict(self.meta) if hasattr(self, "meta") and self.meta else {}
        if extra_meta is not None:
            base_meta.update(extra_meta)
        base_meta.update(kwargs)
        if hasattr(self, "cutout_size"):
            base_meta["CUTSIZE"] = self.cutout_size
        elif hasattr(self, "image_shape"):
            base_meta["CUTSIZE"] = self.image_shape[0]

        if target is None:
            if len(self.lcs) == 1:
                target = list(self.lcs.keys())[0]
            else:
                out = {}
                for t in self.lcs.keys():
                    t_meta = dict(base_meta)
                    if hasattr(self, "sources") and t in self.sources.index:
                        if "roman_source_id" in self.sources.columns:
                            t_meta["TARGETID"] = self.sources.loc[t, "roman_source_id"]
                        elif "TARGETID" not in t_meta:
                            t_meta["TARGETID"] = t
                        if "ra" in self.sources.columns:
                            t_meta["RA_OBJ"] = self.sources.loc[t, "ra"]
                        if "dec" in self.sources.columns:
                            t_meta["DEC_OBJ"] = self.sources.loc[t, "dec"]
                    p = path.format(target=t) if path and "{target}" in path else path
                    out[t] = write_lightcurve_fits(
                        self.lcs[t],
                        output_path=p,
                        meta=t_meta,
                        cadenceno=self.cadenceno if hasattr(self, "cadenceno") else None,
                        overwrite=overwrite,
                        to_s3=to_s3,
                        bucket_name=bucket_name,
                        s3_fs=s3_fs,
                        s3_kwargs=s3_kwargs,
                    )
                return out

        target_lcs = self.lcs[target]
        if hasattr(self, "sources") and target in self.sources.index:
            if "roman_source_id" in self.sources.columns:
                base_meta["TARGETID"] = self.sources.loc[target, "roman_source_id"]
            elif "TARGETID" not in base_meta:
                base_meta["TARGETID"] = target
            if "ra" in self.sources.columns:
                base_meta["RA_OBJ"] = self.sources.loc[target, "ra"]
            if "dec" in self.sources.columns:
                base_meta["DEC_OBJ"] = self.sources.loc[target, "dec"]

        return write_lightcurve_fits(
            target_lcs,
            output_path=path,
            meta=base_meta,
            cadenceno=self.cadenceno if hasattr(self, "cadenceno") else None,
            overwrite=overwrite,
            to_s3=to_s3,
            bucket_name=bucket_name,
            s3_fs=s3_fs,
            s3_kwargs=s3_kwargs,
        )

    def fit_prf_photometry(
        self,
        targets: List[int] = [],
        model_bkg: bool = True,
        bkg_nknots: int = 3,
        bkg_sigma: float = 3.0,
        do_aperture: bool = True,
        aperture_radius: Union[float, int, Sequence[Union[float, int]]] = 3,
        do_isophote: bool = False,
        fit_offsets: bool = False,
        offset_max_iter: int = 5,
        offset_threshold: float = 0.01,
        use_analytic_grad: bool = True,
        solver_method: str = "cholesky",
        do_dia: bool = False,
        dia_oversampling: int = 6,
        dia_lambda_smooth: float = 0.01,
        dia_robust: bool = False,
        dia_oot_mask: Optional[np.ndarray] = None,
        fit_dia_bkg: Optional[bool] = None,
        use_fitted_offsets_for_dia: bool = True,
        use_dumo: bool = False,
    ) -> None:
        """
        Fits PRF photometry for the given targets in the image accounting for background
        stars and signal, with optional Difference Image Analysis (DIA) via `blotblob`.

        Parameters
        ----------
        targets : list of int, optional
            List of target indices to fit PRF photometry for. If None or empty, all sources in
            the image will be used.
        model_bkg : bool, optional
            Whether to model the background signal. Default is True.
        bkg_nknots : int, optional
            Number of spline knots for background modeling. Default is 3.
        bkg_sigma : float, optional
            Sigma clipping threshold for computing the median background. Default is 3.0.
        do_aperture : bool, optional
            Whether to compute aperture photometry. Default is True.
        aperture_radius : float, int, or sequence of numbers, optional
            Radius or list of radii for circular aperture photometry in pixels.
            Default is 3.
        do_isophote : bool, optional
            Whether to also compute isophote aperture photometry (`aperture_iso` /
            `aperture_iso_dia`). Default is False (computes only SNR-optimal and
            fixed-radius circular apertures).
        fit_offsets : bool, optional
            Whether to iteratively fit sub-pixel centroid offsets (drow, dcol) using
            scene model spatial gradients. Default is False.
        offset_max_iter : int, optional
            Maximum number of Gauss-Newton iterations for offset fitting. Default is 5.
        offset_threshold : float, optional
            Convergence threshold in pixels for incremental sub-pixel shifts.
            Default is 0.01 pix (~1.1 mas for Roman WFI).
        use_analytic_grad : bool, optional
            When ``fit_offsets=True``, use exact analytical B-spline spatial
            derivatives from ``prf_model.evaluate_batch`` when supported (falling
            back to finite-difference ``np.gradient`` for mock/custom PRFs).
            Default is True.
        solver_method : str, optional
            Linear solver method ('cholesky' or 'lu'). Default is 'cholesky'.
        do_dia : bool, optional
            If True, build an oversampled reference scene and per-frame difference cube
            using `blotblob`, perform one-pass reference photometry (storing reference
            fluxes and oversampled CROWDSAP/FLFRCSAP metadata), and extract PSF +
            aperture photometry on the difference images with `_dia` keys. Default is False.
        dia_oversampling : int, optional
            Oversampling factor for `blotblob.BlotBlob.fitSceneModel` and oversampled
            reference metric evaluation. Default is 6.
        dia_lambda_smooth : float, optional
            Smoothing penalty passed to `blotblob.BlotBlob.fitSceneModel`. Default is 0.01.
        dia_robust : bool, optional
            Whether to use Huber robust spline fitting (`RobustPenaltySpline2D`) in
            `blotblob.BlotBlob.fitSceneModel`. Default is False.
        dia_oot_mask : np.ndarray of bool, optional
            Optional out-of-transit boolean mask of length `nt` (True = included in
            reference scene fit). Defaults to all valid frames.
        fit_dia_bkg : bool, optional
            Whether to fit/subtract per-frame constant residual background on the
            difference images. If None, defaults to `model_bkg`.
        use_fitted_offsets_for_dia : bool, optional
            When `fit_offsets=True`, refine frame registration for `blotblob` using
            the fitted `(prf_drow, prf_dcol)` offsets. Default is True.
        """
        if targets is None or len(targets) == 0:
            targets = list(range(len(self.sources)))
        n_targets = len(targets)

        if isinstance(aperture_radius, (int, float, np.integer, np.floating)):
            radii = [aperture_radius]
        elif isinstance(aperture_radius, (list, tuple, np.ndarray)):
            radii = list(aperture_radius)
        else:
            raise TypeError(
                f"`aperture_radius` must be a float, int, or list of numbers, got {type(aperture_radius)}"
            )

        targets_prf_flux = np.zeros((self.nt, n_targets))
        targets_prf_flux_err = np.zeros((self.nt, n_targets))
        model_chi2 = np.zeros(self.nt)
        scene_model = np.zeros_like(self.flux)
        psf_quality = np.zeros(self.nt)

        self.prf_drow = np.zeros(self.nt, dtype=np.float64)
        self.prf_dcol = np.zeros(self.nt, dtype=np.float64)
        self.prf_fit_flags = np.zeros(self.nt, dtype=np.int32)
        targets_nominal_row = np.zeros((self.nt, n_targets), dtype=np.float64)
        targets_nominal_col = np.zeros((self.nt, n_targets), dtype=np.float64)
        targets_cutout_row = np.zeros((self.nt, n_targets), dtype=np.float64)
        targets_cutout_col = np.zeros((self.nt, n_targets), dtype=np.float64)

        if model_bkg:
            median_bkg = self._compute_median_background(sigma=bkg_sigma)
            bkg_terms = _make_A_cartesian(
                x=self.dcolumn[targets[0] if len(targets) > 0 else 0].ravel(), # type: ignore
                y=self.drow[targets[0] if len(targets) > 0 else 0].ravel(), # type: ignore
                n_knots=bkg_nknots,
            ).T
            n_bkg_terms = bkg_terms.shape[0]
            self.bkg_flux = np.zeros_like(self.flux)
            self.bkg_flux_err = np.zeros_like(self.flux)
        else:
            median_bkg = np.zeros(self.nt, dtype=np.float64)
            self.bkg_flux = None
            self.bkg_flux_err = None

        has_bkg_components = model_bkg or (len(targets) > 0 and len(self.sources) > len(targets))
        if has_bkg_components:
            self.bkg_model = np.zeros_like(self.flux)
            self.bkg_model_err = np.zeros_like(self.flux)
        else:
            self.bkg_model = None
            self.bkg_model_err = None

        self.precompute_pixel_coordinates()
        self.draw_scene(frame_index=0)
        if do_aperture and do_isophote:
            self._compute_aperture_cut()
        if do_aperture:
            self._compute_snr_optimal_pixel_count()

        need_target_prfs = do_dia or do_aperture
        target_prf_evals = (
            np.zeros((self.nt, n_targets, self.npixels), dtype=np.float64)
            if need_target_prfs
            else None
        )
        weighted_scene_flux = (
            np.zeros((self.nt, self.npixels), dtype=np.float64)
            if do_aperture
            else None
        )
        flux_weights = (
            np.maximum(np.asarray(self.source_flux_estimates, dtype=np.float64), 0.0)
            if hasattr(self, "source_flux_estimates") and self.source_flux_estimates is not None
            else None
        )

        use_dense_solver = solver_method in ("cholesky", "lu")
        if model_bkg:
            bkg_terms_dense = (
                bkg_terms.toarray()
                if sparse.issparse(bkg_terms)
                else np.asarray(bkg_terms, dtype=np.float64)
            )
            bkg_terms_sq = bkg_terms_dense ** 2
        else:
            bkg_terms_dense = None
            bkg_terms_sq = None

        if n_targets > 0:
            bkg_star_indices = ~np.isin(self.sources.index.values, targets)
            has_bkg_stars = bool(bkg_star_indices.any())
            bkg_star_flux = (
                np.delete(self.source_flux_estimates, targets)
                if has_bkg_stars
                else np.empty(0, dtype=np.float64)
            )
        else:
            bkg_star_indices = np.zeros(self.nsources, dtype=bool)
            has_bkg_stars = False
            bkg_star_flux = np.empty(0, dtype=np.float64)

        for tdx in tqdm(
            range(self.nt),
            desc="Fitting PRF photometry",
            total=self.nt,
            disable=self.quiet,
        ):
            # Record nominal positions of targets for this frame in original image pixel grid
            srow_nom, scol_nom = self.pixel_coordinates(frame_index=tdx)
            corner_row = self.row[tdx].min()
            corner_col = self.column[tdx].min()
            if np.nanmean(srow_nom) < corner_row:
                row_orig = srow_nom + corner_row
                col_orig = scol_nom + corner_col
            else:
                row_orig = srow_nom
                col_orig = scol_nom
            targets_nominal_row[tdx, :] = row_orig[targets]
            targets_nominal_col[tdx, :] = col_orig[targets]
            targets_cutout_row[tdx, :] = row_orig[targets] - corner_row
            targets_cutout_col[tdx, :] = col_orig[targets] - corner_col

            epoch_flag = PRFFitFlag.SUCCESS
            mask_k = self.pixel_mask[tdx]
            if np.sum(mask_k) < 10:
                epoch_flag |= PRFFitFlag.INSUFFICIENT_UNMASKED_PIXELS

            y_sub_raw = self.flux[tdx] - median_bkg[tdx]
            y_safe_t = np.where(mask_k, y_sub_raw, 0.0)
            safe_err2_t = np.where(
                mask_k,
                np.asarray(self.flux_err[tdx], dtype=np.result_type(self.flux_err.dtype, np.float32)) ** 2,
                1.0,
            )
            inv_var_t = np.where(mask_k, 1.0 / safe_err2_t, 0.0)

            if model_bkg and bkg_terms_dense is not None:
                Bw_t = bkg_terms_dense * inv_var_t[None, :]
                G_bb_t = Bw_t @ bkg_terms_dense.T
                rhs_b_t = Bw_t @ y_safe_t
            else:
                G_bb_t = None
                rhs_b_t = None

            drow_acc = 0.0
            dcol_acc = 0.0

            if fit_offsets:
                converged = False
                last_w = None
                last_step = np.inf
                need_final_redraw = True
                for it in range(offset_max_iter):
                    grads = self.draw_scene(
                        frame_index=tdx,
                        offset=(drow_acc, dcol_acc),
                        build_sparse=(not use_dense_solver),
                        return_grad=use_analytic_grad,
                    )
                    mean_dense = np.asarray(self.scene_model, dtype=np.float64)
                    if n_targets > 0:
                        targets_dense = mean_dense[targets]
                        if has_bkg_stars:
                            bkg_star_scene = (bkg_star_flux @ mean_dense[bkg_star_indices])[None, :]
                            stellar_dense = np.vstack([targets_dense, bkg_star_scene])
                        else:
                            stellar_dense = targets_dense
                    else:
                        stellar_dense = mean_dense

                    n_stellar = stellar_dense.shape[0]
                    if last_w is None:
                        try:
                            if use_dense_solver:
                                w_init = solve_dense_linear_model_blocked(
                                    A_var_T=stellar_dense,
                                    y_safe=y_safe_t,
                                    inv_var=inv_var_t,
                                    B_T=bkg_terms_dense,
                                    B_gram=G_bb_t,
                                    B_rhs=rhs_b_t,
                                    errors=False,
                                    method=solver_method,
                                )
                            else:
                                init_m = sparse.csr_matrix(stellar_dense)
                                if model_bkg:
                                    init_m = sparse.vstack([init_m, bkg_terms]).tocsr()
                                w_init = solve_linear_model(
                                    init_m.T,
                                    y=y_sub_raw,
                                    y_err=self.flux_err[tdx],
                                    errors=False,
                                    k=mask_k,
                                    method=solver_method,
                                )
                            w_stellar = w_init[:n_stellar]
                        except Exception:
                            w_stellar = np.array(
                                [self.source_flux_estimates[t] for t in targets],
                                dtype=np.float64,
                            )
                            if n_targets > 0 and has_bkg_stars:
                                w_stellar = np.append(w_stellar, 1.0)
                    else:
                        w_stellar = last_w[:n_stellar]

                    if (
                        use_analytic_grad
                        and grads is not None
                        and grads[0] is not None
                        and grads[1] is not None
                    ):
                        grad_r_all, grad_c_all = grads
                        if n_targets > 0:
                            w_full = np.zeros(self.nsources, dtype=np.float64)
                            w_full[targets] = w_stellar[:n_targets]
                            if has_bkg_stars:
                                w_full[bkg_star_indices] = w_stellar[n_targets] * bkg_star_flux
                        else:
                            w_full = w_stellar
                        G_row = -(w_full @ grad_r_all)
                        G_col = -(w_full @ grad_c_all)
                    else:
                        stellar_scene_2d = (w_stellar @ stellar_dense).reshape(self.image_shape)
                        dM_dr, dM_dc = np.gradient(stellar_scene_2d)
                        G_row = -dM_dr.ravel()
                        G_col = -dM_dc.ravel()

                    idx_Grow = n_stellar
                    idx_Gcol = n_stellar + 1
                    iter_var_dense = np.vstack([stellar_dense, G_row[None, :], G_col[None, :]])

                    try:
                        if use_dense_solver:
                            w, werr = solve_dense_linear_model_blocked(
                                A_var_T=iter_var_dense,
                                y_safe=y_safe_t,
                                inv_var=inv_var_t,
                                B_T=bkg_terms_dense,
                                B_gram=G_bb_t,
                                B_rhs=rhs_b_t,
                                errors=True,
                                method=solver_method,
                            )
                        else:
                            iter_model = sparse.csr_matrix(iter_var_dense)
                            if model_bkg:
                                iter_model = sparse.vstack([iter_model, bkg_terms]).tocsr()
                            w, werr = solve_linear_model(
                                iter_model.T,
                                y=y_sub_raw,
                                y_err=self.flux_err[tdx],
                                errors=True,
                                k=mask_k,
                                method=solver_method,
                            )
                        if not np.all(np.isfinite(w)):
                            epoch_flag |= PRFFitFlag.NON_FINITE_WEIGHTS
                            break
                    except np.linalg.LinAlgError as e:
                        log.error(f"Error solving linear model with offsets: {e}")
                        epoch_flag |= PRFFitFlag.LINALG_FAILED
                        break

                    delta_r = float(w[idx_Grow])
                    delta_c = float(w[idx_Gcol])

                    if (
                        max(abs(delta_r), abs(delta_c)) > 1.5
                        or max(abs(drow_acc + delta_r), abs(dcol_acc + delta_c)) > 2.0
                    ):
                        epoch_flag |= PRFFitFlag.DIVERGED_OFFSET

                    step_r = float(np.clip(delta_r, -0.5, 0.5))
                    step_c = float(np.clip(delta_c, -0.5, 0.5))
                    drow_acc += step_r
                    dcol_acc += step_c
                    last_step = max(abs(step_r), abs(step_c))

                    last_w = w

                    if max(abs(delta_r), abs(delta_c)) < offset_threshold:
                        converged = True
                        need_final_redraw = last_step > 1e-10
                        break

                if not converged:
                    epoch_flag |= PRFFitFlag.NOT_CONVERGED
                    if it == offset_max_iter - 1:
                        epoch_flag |= PRFFitFlag.MAX_ITER_REACHED

                if need_final_redraw:
                    self.draw_scene(
                        frame_index=tdx,
                        offset=(drow_acc, dcol_acc),
                        build_sparse=(not use_dense_solver),
                    )
            else:
                self.draw_scene(
                    frame_index=tdx,
                    build_sparse=(not use_dense_solver),
                )

            mean_dense = np.asarray(self.scene_model, dtype=np.float64)
            if n_targets > 0:
                targets_dense = mean_dense[targets]
                if has_bkg_stars:
                    bkg_star_scene = (bkg_star_flux @ mean_dense[bkg_star_indices])[None, :]
                    model_var_dense = np.vstack([targets_dense, bkg_star_scene])
                else:
                    model_var_dense = targets_dense
            else:
                model_var_dense = mean_dense

            if target_prf_evals is not None and n_targets > 0:
                target_prf_evals[tdx] = mean_dense[targets]
            if weighted_scene_flux is not None:
                if flux_weights is not None:
                    weighted_scene_flux[tdx] = flux_weights @ mean_dense
                else:
                    weighted_scene_flux[tdx] = np.sum(mean_dense, axis=0)

            n_model_rows = model_var_dense.shape[0] + (n_bkg_terms if model_bkg else 0)
            try:
                if use_dense_solver:
                    w, werr = solve_dense_linear_model_blocked(
                        A_var_T=model_var_dense,
                        y_safe=y_safe_t,
                        inv_var=inv_var_t,
                        B_T=bkg_terms_dense,
                        B_gram=G_bb_t,
                        B_rhs=rhs_b_t,
                        errors=True,
                        method=solver_method,
                    )
                else:
                    model_sp = sparse.csr_matrix(model_var_dense)
                    if model_bkg:
                        model_sp = sparse.vstack([model_sp, bkg_terms]).tocsr()
                    w, werr = solve_linear_model(
                        model_sp.T,
                        y=y_sub_raw,
                        y_err=self.flux_err[tdx],
                        errors=True,
                        k=mask_k,
                        method=solver_method,
                    )
                if not np.all(np.isfinite(w)):
                    epoch_flag |= PRFFitFlag.NON_FINITE_WEIGHTS
                targets_prf_flux[tdx, :] = w[:n_targets]
                targets_prf_flux_err[tdx, :] = werr[:n_targets]

                n_var_rows = model_var_dense.shape[0]
                fitted_scene = (w[:n_var_rows] @ model_var_dense) + median_bkg[tdx]
                if model_bkg and bkg_terms_dense is not None:
                    w_bkg = w[-n_bkg_terms:]
                    werr_bkg = werr[-n_bkg_terms:]
                    bkg_f = w_bkg @ bkg_terms_dense
                    fitted_scene = fitted_scene + bkg_f
                    bkg_var = (werr_bkg ** 2) @ bkg_terms_sq
                    total_bkg_f = bkg_f + median_bkg[tdx]
                    poisson_var = np.clip(total_bkg_f, 0, None)
                    bkg_var = np.where(
                        np.isfinite(bkg_var) & (bkg_var >= 0), bkg_var, poisson_var
                    )
                    self.bkg_flux[tdx] = total_bkg_f
                    self.bkg_flux_err[tdx] = np.sqrt(bkg_var)
                scene_model[tdx] = fitted_scene

                if self.bkg_model is not None and n_model_rows > n_targets:
                    if n_var_rows > n_targets and model_bkg and bkg_terms_dense is not None:
                        non_target_dense = np.vstack([model_var_dense[n_targets:], bkg_terms_dense])
                    elif n_var_rows > n_targets:
                        non_target_dense = model_var_dense[n_targets:]
                    else:
                        non_target_dense = bkg_terms_dense
                    w_non_target = w[n_targets:]
                    werr_non_target = werr[n_targets:]
                    bkg_mod_f = w_non_target @ non_target_dense
                    total_bkg_mod_f = bkg_mod_f + median_bkg[tdx]
                    bkg_mod_var = (werr_non_target ** 2) @ (non_target_dense ** 2)
                    poisson_mod_var = np.clip(total_bkg_mod_f, 0, None)
                    bkg_mod_var = np.where(
                        np.isfinite(bkg_mod_var) & (bkg_mod_var >= 0),
                        bkg_mod_var,
                        poisson_mod_var,
                    )
                    self.bkg_model[tdx] = total_bkg_mod_f
                    self.bkg_model_err[tdx] = np.sqrt(bkg_mod_var)
            except np.linalg.LinAlgError as e:
                log.error(f"Error solving linear model: {e}")
                log.error("Skipping PRF fit for this cadence.")
                epoch_flag |= PRFFitFlag.LINALG_FAILED
                targets_prf_flux[tdx, :] = -1e6
                targets_prf_flux_err[tdx, :] = -1e6

            if np.any(targets_prf_flux[tdx, :] < 0):
                epoch_flag |= PRFFitFlag.NEGATIVE_FLUX

            if tdx == 0:
                full_m_rank = (
                    np.vstack([model_var_dense, bkg_terms_dense])
                    if (model_bkg and bkg_terms_dense is not None)
                    else model_var_dense
                )
                model_rank = np.linalg.matrix_rank(full_m_rank)
            model_chi2[tdx] = ((self.flux[tdx] - scene_model[tdx]) ** 2).sum() / (
                np.prod(self.image_shape) - model_rank
            )
            if model_chi2[tdx] > 10.0:
                epoch_flag |= PRFFitFlag.HIGH_CHI2

            psf_quality[tdx] = (~self.pixel_mask[tdx]).sum()

            self.prf_drow[tdx] = drow_acc
            self.prf_dcol[tdx] = dcol_acc
            self.prf_fit_flags[tdx] = epoch_flag

        if use_dense_solver and hasattr(self, "scene_model"):
            self.scene_model_sparse = sparse.csr_matrix(self.scene_model)

        self.scene_model_cube = scene_model

        if not hasattr(self, "lcs"):
            self.lcs = {}
        for sdx, snum in enumerate(targets):
            if snum not in self.lcs:
                self.lcs[snum] = {}
            self.lcs[snum]["psf"] = {
                "time": self.time,
                "flux": targets_prf_flux[:, sdx],
                "flux_err": targets_prf_flux_err[:, sdx],
                "chi2": model_chi2,
                "quality": psf_quality,
                "drow": self.prf_drow,
                "dcol": self.prf_dcol,
                "row": targets_nominal_row[:, sdx],
                "column": targets_nominal_col[:, sdx],
                "fit_flag": self.prf_fit_flags,
            }

        ap_masks_dict: Optional[Dict[str, np.ndarray]] = None
        if do_aperture:
            ap_masks_dict = self._build_aperture_masks_batch(
                targets=targets,
                target_prf_evals=target_prf_evals,
                targets_cutout_row=targets_cutout_row,
                targets_cutout_col=targets_cutout_col,
                radii=radii,
                primary_aperture_type="snr",
                do_isophote=do_isophote,
            )
            self.aperture_masks = ap_masks_dict.get("aperture_snr")
            direct_ap_results = self._measure_aperture_photometry_vectorized(
                ap_masks_dict=ap_masks_dict,
                targets=targets,
                data_sub=(self.flux - self.bkg_flux) if self.bkg_flux is not None else self.flux,
                var_pix=(
                    (np.asarray(self.flux_err, dtype=np.result_type(self.flux_err.dtype, np.float32)) ** 2)
                    + (self.bkg_flux_err ** 2)
                    if self.bkg_flux_err is not None
                    else (np.asarray(self.flux_err, dtype=np.result_type(self.flux_err.dtype, np.float32)) ** 2)
                ),
                valid_mask=self.pixel_mask,
                bkg_pix=self.bkg_flux,
                bkg_var=(self.bkg_flux_err ** 2) if self.bkg_flux_err is not None else None,
                target_prf_evals=target_prf_evals,
                weighted_scene_flux=weighted_scene_flux,
                targets_nominal_row=targets_nominal_row,
                targets_nominal_col=targets_nominal_col,
            )
            self._populate_aperture_lcs(
                targets=targets,
                ap_results=direct_ap_results,
                ap_masks_dict=ap_masks_dict,
                targets_nominal_row=targets_nominal_row,
                targets_nominal_col=targets_nominal_col,
            )

        if do_dia:
            resolved_fit_dia_bkg = model_bkg if fit_dia_bkg is None else bool(fit_dia_bkg)
            self._run_dia_photometry(
                targets=targets,
                target_prf_evals=target_prf_evals,
                targets_nominal_row=targets_nominal_row,
                targets_nominal_col=targets_nominal_col,
                do_aperture=do_aperture,
                do_isophote=do_isophote,
                ap_masks_dict=ap_masks_dict,
                radii=radii,
                model_bkg=model_bkg,
                bkg_nknots=bkg_nknots,
                bkg_sigma=bkg_sigma,
                fit_dia_bkg=resolved_fit_dia_bkg,
                solver_method=solver_method,
                oversampling=dia_oversampling,
                lambda_smooth=dia_lambda_smooth,
                robust=dia_robust,
                oot_mask=dia_oot_mask,
                use_fitted_offsets=use_fitted_offsets_for_dia,
            )

        if use_dumo:
            if getattr(self, "dumo", None) is None:
                raise ValueError(
                    "use_dumo=True requires `dumo` array to be passed to LCExtractor."
                )
            orig_flux = self.flux
            orig_sat_mask = self.sat_pixel_mask
            orig_pixel_mask = self.pixel_mask.copy()
            orig_lcs = self.lcs
            orig_attrs = {
                k: getattr(self, k)
                for k in (
                    "prf_drow",
                    "prf_dcol",
                    "prf_fit_flags",
                    "scene_model",
                    "bkg_flux",
                    "bkg_flux_err",
                    "bkg_model",
                    "bkg_model_err",
                    "diff_flux",
                    "diff_flux_err",
                )
                if hasattr(self, k)
            }
            try:
                self.flux = orig_flux + np.nan_to_num(
                    self.dumo.astype(orig_flux.dtype, copy=False), nan=0.0
                )
                self._mask_pixels()
                self.lcs = {}
                self.fit_prf_photometry(
                    targets=targets,
                    model_bkg=model_bkg,
                    bkg_nknots=bkg_nknots,
                    bkg_sigma=bkg_sigma,
                    do_aperture=do_aperture,
                    aperture_radius=aperture_radius,
                    do_isophote=do_isophote,
                    fit_offsets=fit_offsets,
                    offset_max_iter=offset_max_iter,
                    offset_threshold=offset_threshold,
                    use_analytic_grad=use_analytic_grad,
                    solver_method=solver_method,
                    do_dia=do_dia,
                    dia_oversampling=dia_oversampling,
                    dia_lambda_smooth=dia_lambda_smooth,
                    dia_robust=dia_robust,
                    dia_oot_mask=dia_oot_mask,
                    fit_dia_bkg=fit_dia_bkg,
                    use_fitted_offsets_for_dia=use_fitted_offsets_for_dia,
                    use_dumo=False,
                )
                for t_idx, dumo_dict in self.lcs.items():
                    if t_idx not in orig_lcs:
                        orig_lcs[t_idx] = {}
                    for k, v in dumo_dict.items():
                        orig_lcs[t_idx][f"dumo_{k}"] = v
            finally:
                self.flux = orig_flux
                self.sat_pixel_mask = orig_sat_mask
                self.pixel_mask = orig_pixel_mask
                self.lcs = orig_lcs
                for k, v in orig_attrs.items():
                    setattr(self, k, v)

        return

    def _evaluate_psf_on_grid(
        self,
        dcol_grid: np.ndarray,
        drow_grid: np.ndarray,
    ) -> np.ndarray:
        """Evaluate unit-flux `self.prf_model` on arbitrary coordinate offsets (dcol, drow)."""
        dcol_arr = np.asarray(dcol_grid, dtype=np.float64)
        drow_arr = np.asarray(drow_grid, dtype=np.float64)
        out = np.zeros(dcol_arr.shape, dtype=np.float64)

        if hasattr(self.prf_model, "interp_func") and hasattr(self.prf_model.interp_func, "grid"):
            gx, gy = self.prf_model.interp_func.grid
            in_bounds = (
                (dcol_arr >= float(gx[0]))
                & (dcol_arr <= float(gx[-1]))
                & (drow_arr >= float(gy[0]))
                & (drow_arr <= float(gy[-1]))
            )
        else:
            in_bounds = np.isfinite(dcol_arr) & np.isfinite(drow_arr)

        if not np.any(in_bounds):
            return out

        if hasattr(self.prf_model, "evaluate_from_array"):
            vals = self.prf_model.evaluate_from_array(
                dcol_arr[in_bounds], drow_arr[in_bounds]
            )
            out[in_bounds] = np.nan_to_num(np.asarray(vals, dtype=np.float64), nan=0.0)
        elif hasattr(self.prf_model, "epsf"):
            vals = self.prf_model.epsf.evaluate(
                dcol_arr[in_bounds], drow_arr[in_bounds], flux=1.0, x_0=0.0, y_0=0.0
            )
            out[in_bounds] = np.nan_to_num(np.asarray(vals, dtype=np.float64), nan=0.0)
        else:
            raise AttributeError(
                "prf_model must define `evaluate_from_array` or `epsf` for grid evaluation."
            )
        return out

    def _build_blotblob_difference_cube(
        self,
        target_idx: int,
        oversampling: int = 6,
        lambda_smooth: float = 0.01,
        robust: bool = False,
        deg: int = 3,
        oot_mask: Optional[np.ndarray] = None,
        use_fitted_offsets: bool = True,
    ) -> Tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Build an oversampled reference scene and difference image cube via `blotblob`.

        Returns
        -------
        bb : blotblob.BlotBlob
            Fitted BlotBlob instance holding `SceneModel` and `DiffImages`.
        diff_3d : np.ndarray
            Difference flux cube of shape `(nt, ny, nx)`.
        in_bounds : np.ndarray
            Boolean validity mask of length `nt`.
        aligned_col_cut : np.ndarray
            Per-frame target column position in cutout pixels (len `nt`).
        aligned_row_cut : np.ndarray
            Per-frame target row position in cutout pixels (len `nt`).
        """
        try:
            from astropy.time import Time
            from blotblob import BlotBlob
            from blotblob.cutouts import Cube3
        except ImportError as exc:
            raise ImportError(
                "The `blotblob` package is required for Difference Image Analysis (`do_dia=True`). "
                "Install it from https://github.com/robertfwilson/blot-blob."
            ) from exc

        ny, nx = self.image_shape
        flux_3d = self.flux_3d
        flux_err_3d = self.flux_err_3d
        pix_mask_3d = self.pixel_mask.reshape((self.nt, ny, nx))

        in_bounds = np.any(np.isfinite(flux_3d), axis=(1, 2)) & (
            np.sum(pix_mask_3d, axis=(1, 2)) >= 10
        )
        aligned_col_cut = np.full(self.nt, np.nan, dtype=np.float64)
        aligned_row_cut = np.full(self.nt, np.nan, dtype=np.float64)
        pos_list: List[Any] = []

        has_offsets = (
            use_fitted_offsets
            and hasattr(self, "prf_dcol")
            and hasattr(self, "prf_drow")
            and hasattr(self, "prf_fit_flags")
        )

        for tdx in range(self.nt):
            srow, scol = self.pixel_coordinates(frame_index=tdx)
            corner_row = float(self.row[tdx].min())
            corner_col = float(self.column[tdx].min())
            if np.nanmean(srow) >= corner_row:
                r_cut = float(srow[target_idx] - corner_row)
                c_cut = float(scol[target_idx] - corner_col)
            else:
                r_cut = float(srow[target_idx])
                c_cut = float(scol[target_idx])

            if has_offsets:
                bad_off = bool(
                    int(self.prf_fit_flags[tdx])
                    & (PRFFitFlag.LINALG_FAILED | PRFFitFlag.DIVERGED_OFFSET)
                )
                if (
                    not bad_off
                    and np.isfinite(self.prf_dcol[tdx])
                    and np.isfinite(self.prf_drow[tdx])
                ):
                    c_cut += float(self.prf_dcol[tdx])
                    r_cut += float(self.prf_drow[tdx])

            if in_bounds[tdx] and np.isfinite(c_cut) and np.isfinite(r_cut):
                aligned_col_cut[tdx] = c_cut
                aligned_row_cut[tdx] = r_cut
                pos_list.append((c_cut, r_cut))
            else:
                in_bounds[tdx] = False
                pos_list.append((np.nan, np.nan))

        if not np.any(in_bounds):
            raise ValueError("No valid in-bounds frames available to build BlotBlob reference scene.")

        safe_err_3d = np.where(np.isfinite(flux_err_3d) & (flux_err_3d > 0), flux_err_3d, np.nan)
        dq_3d = np.where(~pix_mask_3d, 1, 0)

        meta_df = pd.DataFrame(
            {
                "in_bounds": in_bounds,
                "input_position_cutout": pos_list,
                "mid_time": Time(coerce_mid_time_to_jd(self.time), format="jd"),
            }
        )
        cutout_dict = {
            "flux": flux_3d,
            "flux_err": safe_err_3d,
            "dq": dq_3d,
            "meta": [meta_df],
        }

        cube = Cube3(cutout_dict, dumo=False)
        bb = BlotBlob(cube, prfmodel=None, oot_mask=oot_mask, qflags=["DO_NOT_USE"])
        bb.fitSceneModel(
            oot_mask=oot_mask,
            oversampling=oversampling,
            robust=robust,
            deg=deg,
            calculate_lu=False,
            lambda_smooth=lambda_smooth,
        )
        diff_3d = bb.calcDiffImages(return_uncertainty=False)
        return bb, diff_3d, in_bounds, aligned_col_cut, aligned_row_cut

    def _evaluate_dia_reference_frame(
        self,
        bb: Any,
        target_idx: int,
        oversampling: int,
        in_bounds: np.ndarray,
        aligned_col_cut: np.ndarray,
        aligned_row_cut: np.ndarray,
        model_bkg: bool,
        bkg_nknots: int,
        bkg_sigma: float,
        radii: List[Union[float, int]],
        solver_method: str,
        oot_mask: Optional[np.ndarray] = None,
        do_isophote: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluate the BlotBlob reference scene on a native pixel grid, perform one-pass
        PSF + aperture photometry, and compute oversampled CROWDSAP and FLFRCSAP metrics.
        """
        ny, nx = self.image_shape
        npix = ny * nx
        cx_ref = float(nx // 2)
        cy_ref = float(ny // 2)

        ref_dcol_1d = np.arange(nx, dtype=np.float64) - cx_ref
        ref_drow_1d = np.arange(ny, dtype=np.float64) - cy_ref
        ref_dcol_2d, ref_drow_2d = np.meshgrid(ref_dcol_1d, ref_drow_1d, indexing="xy")

        # 1. Native reference image from BlotBlob fitted SceneModel
        ref_img_1d = bb.SceneModel.predict(
            ref_dcol_2d.ravel(), ref_drow_2d.ravel(), return_uncertainty=False
        )
        ref_img_2d = ref_img_1d.reshape(ny, nx)

        # Reference frame uncertainty (median per-pixel error scaled by sqrt(N_ref))
        ref_frames = in_bounds.copy()
        if oot_mask is not None:
            ref_frames &= np.asarray(oot_mask, dtype=bool)
        n_ref = max(int(np.sum(ref_frames)), 1)
        pix_mask_3d = self.pixel_mask.reshape((self.nt, ny, nx))
        valid_errs = np.where(pix_mask_3d[ref_frames], self.flux_err_3d[ref_frames], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_err_2d = np.nanmedian(valid_errs, axis=0)
        fallback_err = float(np.nanmedian(med_err_2d))
        if not np.isfinite(fallback_err) or fallback_err <= 0:
            fallback_err = 1.0
        med_err_2d = np.where(np.isfinite(med_err_2d) & (med_err_2d > 0), med_err_2d, fallback_err)
        ref_err_2d = med_err_2d / np.sqrt(float(n_ref))

        # 2. Source positions relative to aligned target centroid
        rel_dcol = np.zeros((self.nt, self.nsources), dtype=np.float64)
        rel_drow = np.zeros((self.nt, self.nsources), dtype=np.float64)
        for tdx in np.where(in_bounds)[0]:
            srow, scol = self.pixel_coordinates(frame_index=tdx)
            corner_row = float(self.row[tdx].min())
            corner_col = float(self.column[tdx].min())
            if np.nanmean(srow) >= corner_row:
                r_src = srow - corner_row
                c_src = scol - corner_col
            else:
                r_src = srow
                c_src = scol
            rel_dcol[tdx] = c_src - aligned_col_cut[tdx]
            rel_drow[tdx] = r_src - aligned_row_cut[tdx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            dcol_src = np.nanmedian(rel_dcol[in_bounds], axis=0)
            drow_src = np.nanmedian(rel_drow[in_bounds], axis=0)
        dcol_src = np.nan_to_num(dcol_src, nan=0.0)
        drow_src = np.nan_to_num(drow_src, nan=0.0)
        dcol_src[target_idx] = 0.0
        drow_src[target_idx] = 0.0

        # 3. Evaluate native reference PSF scene for all sources
        ref_scene_models = np.zeros((self.nsources, npix), dtype=np.float64)
        ref_dcol_flat = ref_dcol_2d.ravel()
        ref_drow_flat = ref_drow_2d.ravel()
        for j in range(self.nsources):
            ref_scene_models[j] = self._evaluate_psf_on_grid(
                ref_dcol_flat - dcol_src[j],
                ref_drow_flat - drow_src[j],
            )

        # 4. One-pass PSF photometry on native reference image
        ref_valid = np.isfinite(ref_img_1d) & np.isfinite(ref_err_2d.ravel()) & (ref_err_2d.ravel() > 0)
        if model_bkg and np.any(ref_valid):
            clipped = sigma_clip(
                ref_img_1d[ref_valid],
                sigma=bkg_sigma,
                maxiters=5,
                cenfunc="median",
                stdfunc="mad_std",
            )
            unclipped = ~clipped.mask
            ref_med_bkg = float(
                np.nanmedian(ref_img_1d[ref_valid][unclipped])
                if np.any(unclipped)
                else np.nanmedian(ref_img_1d[ref_valid])
            )
            ref_bkg_terms = _make_A_cartesian(
                x=ref_dcol_flat,
                y=ref_drow_flat,
                n_knots=bkg_nknots,
            ).T
            n_ref_bkg_terms = ref_bkg_terms.shape[0]
        else:
            ref_med_bkg = 0.0
            ref_bkg_terms = None
            n_ref_bkg_terms = 0

        target_ref_row = sparse.csr_matrix(ref_scene_models[target_idx : target_idx + 1])
        bkg_star_indices = ~np.isin(np.arange(self.nsources), [target_idx])
        if np.any(bkg_star_indices):
            bkg_star_flux = np.nan_to_num(
                np.delete(self.source_flux_estimates, target_idx), nan=0.0
            )
            bkg_star_ref = ref_scene_models[bkg_star_indices].T.dot(bkg_star_flux)[None, :]
            ref_model = sparse.vstack([target_ref_row, sparse.csr_matrix(bkg_star_ref)]).tocsr()
        else:
            ref_model = target_ref_row

        if ref_bkg_terms is not None:
            ref_model = sparse.vstack([ref_model, ref_bkg_terms]).tocsr()

        ref_psf_flux = np.nan
        ref_psf_flux_err = np.nan
        ref_bkg_2d = np.full((ny, nx), ref_med_bkg, dtype=np.float64)
        ref_bkg_err_2d = np.zeros((ny, nx), dtype=np.float64)
        w_bkg_scale = 1.0

        if np.sum(ref_valid) >= 10:
            try:
                w_ref, werr_ref = solve_linear_model(
                    ref_model.T,
                    y=ref_img_1d - ref_med_bkg,
                    y_err=ref_err_2d.ravel(),
                    errors=True,
                    k=ref_valid,
                    method=solver_method,
                )
                ref_psf_flux = float(w_ref[0])
                ref_psf_flux_err = float(werr_ref[0])
                if np.any(bkg_star_indices) and np.isfinite(w_ref[1]) and w_ref[1] > 0:
                    w_bkg_scale = float(w_ref[1])
                if ref_bkg_terms is not None:
                    w_rb = w_ref[-n_ref_bkg_terms:]
                    werr_rb = werr_ref[-n_ref_bkg_terms:]
                    bkg_f = ref_bkg_terms.T.dot(w_rb).ravel() + ref_med_bkg
                    bkg_v = (ref_bkg_terms.power(2)).T.dot(werr_rb**2).ravel()
                    bkg_v = np.where(np.isfinite(bkg_v) & (bkg_v >= 0), bkg_v, 0.0)
                    ref_bkg_2d = bkg_f.reshape(ny, nx)
                    ref_bkg_err_2d = np.sqrt(bkg_v).reshape(ny, nx)
            except np.linalg.LinAlgError as exc:
                log.warning(f"Reference frame PSF fit failed: {exc}")

        # 5. Build reference aperture masks on native grid centered at (0, 0)
        ref_target_psf_1d = ref_scene_models[target_idx]
        ref_ap_masks: Dict[str, np.ndarray] = {}

        if hasattr(self, "snr_optimal_pixel_count"):
            n_opt = int(self.snr_optimal_pixel_count[target_idx])
        else:
            n_opt = min(npix, 12)
        n_opt = max(1, min(npix, n_opt))
        top_idx = np.argpartition(-ref_target_psf_1d, n_opt - 1)[:n_opt]
        snr_m = np.zeros(npix, dtype=bool)
        snr_m[top_idx] = True
        ref_ap_masks["aperture_snr"] = snr_m.reshape(ny, nx)

        if do_isophote:
            if hasattr(self, "prf_cut"):
                iso_m = ref_target_psf_1d >= float(self.prf_cut[target_idx])
            else:
                iso_m = snr_m.copy()
            if not np.any(iso_m):
                iso_m = snr_m.copy()
            ref_ap_masks["aperture_iso"] = iso_m.reshape(ny, nx)

        for r in radii:
            r_key = _format_aperture_key(r)
            circ_m = (np.hypot(ref_dcol_2d, ref_drow_2d) <= float(r))
            ref_ap_masks[r_key] = circ_m

        # 6. Oversampled grid (K x K subpixels per native pixel) for CROWDSAP and FLFRCSAP
        k_os = max(int(oversampling), 1)
        sub_off = (np.arange(k_os, dtype=np.float64) + 0.5) / float(k_os) - 0.5
        os_dcol_1d = (ref_dcol_1d[:, None] + sub_off[None, :]).ravel()
        os_drow_1d = (ref_drow_1d[:, None] + sub_off[None, :]).ravel()
        os_dcol_2d, os_drow_2d = np.meshgrid(os_dcol_1d, os_drow_1d, indexing="xy")
        os_dcol_flat = os_dcol_2d.ravel()
        os_drow_flat = os_drow_2d.ravel()

        flux_weights = np.maximum(
            np.nan_to_num(np.asarray(self.source_flux_estimates, dtype=np.float64), nan=0.0),
            0.0,
        )
        if np.any(bkg_star_indices):
            flux_weights[bkg_star_indices] *= w_bkg_scale
        if np.isfinite(ref_psf_flux) and ref_psf_flux > 0:
            flux_weights[target_idx] = ref_psf_flux

        target_psf_os = (
            self._evaluate_psf_on_grid(
                os_dcol_flat - dcol_src[target_idx],
                os_drow_flat - drow_src[target_idx],
            )
            / float(k_os**2)
        )
        total_scene_os = target_psf_os * flux_weights[target_idx]
        for j in range(self.nsources):
            if j == target_idx or flux_weights[j] <= 0:
                continue
            psf_j_os = (
                self._evaluate_psf_on_grid(
                    os_dcol_flat - dcol_src[j],
                    os_drow_flat - drow_src[j],
                )
                / float(k_os**2)
            )
            total_scene_os += psf_j_os * flux_weights[j]

        target_os_sum = float(np.sum(target_psf_os))
        ref_flux_sub = ref_img_2d - ref_bkg_2d
        ref_var_tot = ref_err_2d**2 + ref_bkg_err_2d**2

        apertures_ref: Dict[str, Dict[str, Any]] = {}
        for ap_key, mask_2d in ref_ap_masks.items():
            valid_ap_2d = mask_2d & np.isfinite(ref_flux_sub) & np.isfinite(ref_var_tot)
            npix_ap = int(np.sum(mask_2d))
            if np.any(valid_ap_2d):
                ap_flx = float(np.sum(ref_flux_sub[valid_ap_2d]))
                ap_err = float(np.sqrt(np.sum(ref_var_tot[valid_ap_2d])))
            else:
                ap_flx = np.nan
                ap_err = np.nan

            # Map native boolean mask to K x K oversampled grid
            mask_os = np.repeat(np.repeat(mask_2d, k_os, axis=0), k_os, axis=1).ravel()
            if target_os_sum > 0 and np.any(mask_os):
                flfrcsap_os = float(np.sum(target_psf_os[mask_os]) / target_os_sum)
            else:
                flfrcsap_os = 0.0

            target_in_mask_os = float(flux_weights[target_idx] * np.sum(target_psf_os[mask_os]))
            tot_in_mask_os = float(np.sum(total_scene_os[mask_os]))
            if tot_in_mask_os > 0 and np.any(mask_os):
                crowdsap_os = float(np.clip(target_in_mask_os / tot_in_mask_os, 0.0, 1.0))
            else:
                crowdsap_os = 1.0

            ap_flx_corr = (
                float((ap_flx * crowdsap_os) / flfrcsap_os)
                if np.isfinite(ap_flx) and flfrcsap_os > 0
                else np.nan
            )
            ap_err_corr = (
                float(ap_err / flfrcsap_os)
                if np.isfinite(ap_err) and flfrcsap_os > 0
                else np.nan
            )

            apertures_ref[ap_key] = {
                "ref_flux": ap_flx,
                "ref_flux_err": ap_err,
                "ref_flux_corr": ap_flx_corr,
                "ref_flux_err_corr": ap_err_corr,
                "ref_flfrcsap": flfrcsap_os,
                "ref_crowdsap": crowdsap_os,
                "ref_npix": npix_ap,
            }

        return {
            "oversampling": k_os,
            "ref_img": ref_img_2d,
            "ref_err": ref_err_2d,
            "ref_psf_flux": ref_psf_flux,
            "ref_psf_flux_err": ref_psf_flux_err,
            "apertures": apertures_ref,
        }

    def _vectorized_sigma_clip_rowwise(
        self,
        data: np.ndarray,
        valid_mask: np.ndarray,
        sigma: float = 3.0,
        max_iters: int = 3,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute row-wise sigma-clipped median background and MAD-based standard error
        across `(nt, npix)` frames using vectorized NumPy reductions.
        """
        nt = data.shape[0]
        med_out = np.zeros(nt, dtype=np.float64)
        med_err_out = np.zeros(nt, dtype=np.float64)

        has_valid = np.any(valid_mask, axis=1)
        if not np.any(has_valid):
            return med_out, med_err_out

        work = np.where(valid_mask, data, np.nan)
        clip_mask = valid_mask.copy()
        mad_scale = 1.482602218505602

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for _ in range(max_iters):
                vals = np.where(clip_mask, work, np.nan)
                med = np.nanmedian(vals, axis=1, keepdims=True)
                mad = mad_scale * np.nanmedian(np.abs(vals - med), axis=1, keepdims=True)
                new_clip = valid_mask & (np.abs(work - med) <= sigma * mad)
                empty_rows = ~np.any(new_clip, axis=1)
                if np.any(empty_rows):
                    new_clip[empty_rows] = clip_mask[empty_rows]
                if np.array_equal(new_clip, clip_mask):
                    break
                clip_mask = new_clip

            pts = np.where(clip_mask, work, np.nan)
            med_final = np.nanmedian(pts, axis=1)
            mad_final = mad_scale * np.nanmedian(np.abs(pts - med_final[:, None]), axis=1)
            n_pts = np.maximum(np.sum(clip_mask, axis=1), 1)
            err_final = mad_final / np.sqrt(n_pts)

        med_out[has_valid] = np.nan_to_num(med_final[has_valid], nan=0.0)
        med_err_out[has_valid] = np.nan_to_num(err_final[has_valid], nan=0.0)
        return med_out, med_err_out

    def _run_dia_photometry(
        self,
        targets: List[int],
        target_prf_evals: np.ndarray,
        targets_nominal_row: np.ndarray,
        targets_nominal_col: np.ndarray,
        do_aperture: bool,
        radii: List[Union[float, int]],
        model_bkg: bool,
        bkg_nknots: int,
        bkg_sigma: float,
        fit_dia_bkg: bool,
        solver_method: str,
        oversampling: int = 6,
        lambda_smooth: float = 0.01,
        robust: bool = False,
        oot_mask: Optional[np.ndarray] = None,
        use_fitted_offsets: bool = True,
        do_isophote: bool = False,
        ap_masks_dict: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """
        Execute Difference Image Analysis (DIA) via `blotblob`, run one-pass reference
        photometry + oversampled aperture metrics, and extract vectorized DIA PSF &
        aperture light curves.
        """
        if len(targets) == 0:
            return

        if not hasattr(self, "dia_reference"):
            self.dia_reference = {}

        npix = int(np.prod(self.image_shape))
        n_dia_par = 2 if fit_dia_bkg else 1

        for sdx, snum in enumerate(targets):
            bb, diff_3d, in_bounds, aligned_col_cut, aligned_row_cut = (
                self._build_blotblob_difference_cube(
                    target_idx=snum,
                    oversampling=oversampling,
                    lambda_smooth=lambda_smooth,
                    robust=robust,
                    deg=3,
                    oot_mask=oot_mask,
                    use_fitted_offsets=use_fitted_offsets,
                )
            )
            diff_flat = diff_3d.reshape(self.nt, npix)
            self.diff_flux = diff_flat
            self.diff_flux_err = self.flux_err

            ref_info = self._evaluate_dia_reference_frame(
                bb=bb,
                target_idx=snum,
                oversampling=oversampling,
                in_bounds=in_bounds,
                aligned_col_cut=aligned_col_cut,
                aligned_row_cut=aligned_row_cut,
                model_bkg=model_bkg,
                bkg_nknots=bkg_nknots,
                bkg_sigma=bkg_sigma,
                radii=radii,
                solver_method=solver_method,
                oot_mask=oot_mask,
                do_isophote=do_isophote,
            )
            self.dia_reference[snum] = ref_info

            # 1. Vectorized DIA PSF Photometry via closed-form 2x2 / 1x1 WLS across all nt frames
            valid_k = (
                self.pixel_mask
                & np.isfinite(diff_flat)
                & np.isfinite(self.flux_err)
                & (self.flux_err > 0)
            )
            dia_quality = (~valid_k).sum(axis=1).astype(np.float64)
            n_valid = np.sum(valid_k, axis=1)
            solve_ok = n_valid >= 10

            if fit_dia_bkg:
                dia_bkg_med, dia_bkg_med_err = self._vectorized_sigma_clip_rowwise(
                    data=diff_flat,
                    valid_mask=valid_k,
                    sigma=bkg_sigma,
                    max_iters=3,
                )
            else:
                dia_bkg_med = np.zeros(self.nt, dtype=np.float64)
                dia_bkg_med_err = np.zeros(self.nt, dtype=np.float64)

            dia_psf_flux = np.full(self.nt, np.nan, dtype=np.float64)
            dia_psf_flux_err = np.full(self.nt, np.nan, dtype=np.float64)
            dia_chi2 = np.full(self.nt, np.nan, dtype=np.float64)
            dia_fit_flags = np.zeros(self.nt, dtype=np.int32)
            dia_fit_flags[~solve_ok] |= PRFFitFlag.INSUFFICIENT_UNMASKED_PIXELS
            dia_model_flat = np.full((self.nt, npix), np.nan, dtype=np.float64)

            safe_err2 = np.where(valid_k, self.flux_err ** 2, 1.0)
            inv_var = np.where(valid_k, 1.0 / safe_err2, 0.0)
            safe_diff = np.where(valid_k, diff_flat, 0.0)
            p = target_prf_evals[:, sdx, :]

            S_pp = np.sum(inv_var * p * p, axis=1)
            b_p = np.sum(inv_var * p * safe_diff, axis=1)

            if fit_dia_bkg:
                S_p1 = np.sum(inv_var * p, axis=1)
                S_11 = np.sum(inv_var, axis=1)
                b_1 = np.sum(inv_var * safe_diff, axis=1)
                det = S_pp * S_11 - S_p1 * S_p1
                good = solve_ok & np.isfinite(det) & (det > 0) & np.isfinite(S_11) & (S_11 > 0)
                if np.any(good):
                    w0 = (S_11[good] * b_p[good] - S_p1[good] * b_1[good]) / det[good]
                    w1 = (S_pp[good] * b_1[good] - S_p1[good] * b_p[good]) / det[good]
                    werr0 = np.sqrt(S_11[good] / det[good])
                    fitted_d = w0[:, None] * p[good] + w1[:, None]
                    dia_model_flat[good] = fitted_d
                    res = safe_diff[good] - fitted_d
                    dof = np.maximum(n_valid[good] - n_dia_par, 1)
                    chi2_vals = np.sum(inv_var[good] * (res * res), axis=1) / dof
            else:
                good = solve_ok & np.isfinite(S_pp) & (S_pp > 0)
                if np.any(good):
                    w0 = b_p[good] / S_pp[good]
                    werr0 = np.sqrt(1.0 / S_pp[good])
                    fitted_d = w0[:, None] * p[good]
                    dia_model_flat[good] = fitted_d
                    res = safe_diff[good] - fitted_d
                    dof = np.maximum(n_valid[good] - n_dia_par, 1)
                    chi2_vals = np.sum(inv_var[good] * (res * res), axis=1) / dof

            self.dia_model_cube = dia_model_flat.reshape((self.nt, *self.image_shape))

            dia_fit_flags[solve_ok & (~good)] |= PRFFitFlag.LINALG_FAILED
            if np.any(good):
                dia_psf_flux[good] = w0
                dia_psf_flux_err[good] = werr0
                dia_chi2[good] = chi2_vals

                non_finite = (~np.isfinite(w0)) | (~np.isfinite(werr0))
                good_idx = np.where(good)[0]
                if np.any(non_finite):
                    dia_fit_flags[good_idx[non_finite]] |= PRFFitFlag.NON_FINITE_WEIGHTS
                high_chi2 = chi2_vals > 10.0
                if np.any(high_chi2):
                    dia_fit_flags[good_idx[high_chi2]] |= PRFFitFlag.HIGH_CHI2

            ref_psf_val = ref_info.get("ref_psf_flux", np.nan)
            psf_dia_flux_abs = (
                dia_psf_flux + float(ref_psf_val)
                if np.isfinite(ref_psf_val)
                else dia_psf_flux
            )

            self.lcs[snum]["psf_dia"] = {
                "time": self.time,
                "flux": psf_dia_flux_abs,
                "flux_err": dia_psf_flux_err,
                "chi2": dia_chi2,
                "quality": dia_quality,
                "drow": self.prf_drow,
                "dcol": self.prf_dcol,
                "row": targets_nominal_row[:, sdx],
                "column": targets_nominal_col[:, sdx],
                "fit_flag": dia_fit_flags,
                "ref_flux": ref_psf_val,
                "ref_flux_err": ref_info["ref_psf_flux_err"],
                "oversampling": ref_info["oversampling"],
            }

            # 2. Vectorized DIA Aperture Photometry reusing exact direct aperture masks
            if do_aperture:
                ap_names = ["aperture_snr"]
                if do_isophote:
                    ap_names.append("aperture_iso")
                ap_names.extend(_format_aperture_key(r) for r in radii)

                target_masks: Dict[str, np.ndarray] = {}
                for ap_key in ap_names:
                    if ap_key not in self.lcs[snum]:
                        continue
                    if ap_masks_dict is not None and ap_key in ap_masks_dict:
                        target_masks[ap_key] = ap_masks_dict[ap_key][:, sdx : sdx + 1, :]
                    else:
                        target_masks[ap_key] = np.asarray(
                            self.lcs[snum][ap_key]["aperture_mask"], dtype=bool
                        )[:, None, :]

                if target_masks:
                    diff_sub = diff_flat - dia_bkg_med[:, None]
                    var_dia = (self.flux_err ** 2) + (dia_bkg_med_err[:, None] ** 2)
                    dia_ap_res = self._measure_aperture_photometry_vectorized(
                        ap_masks_dict=target_masks,
                        targets=[snum],
                        data_sub=diff_sub,
                        var_pix=var_dia,
                        valid_mask=valid_k,
                        bkg_scalar=dia_bkg_med,
                        bkg_err_scalar=dia_bkg_med_err,
                        compute_metrics=False,
                        compute_centroids=False,
                    )

                    crowd_dia = np.ones(self.nt, dtype=np.float64)
                    for ap_key, res_ap in dia_ap_res.items():
                        direct_ap = self.lcs[snum][ap_key]
                        ap_flux_dia = res_ap["flux"][:, 0]
                        ap_err_dia = res_ap["flux_err"][:, 0]
                        ap_bkg_dia = res_ap["bkg_flux"][:, 0]
                        ap_bkg_err_dia = res_ap["bkg_flux_err"][:, 0]
                        ap_qual_dia = res_ap["quality"][:, 0]
                        masks_flat = target_masks[ap_key][:, 0, :]

                        flfrc_arr = np.asarray(direct_ap["flfrcsap"], dtype=np.float64)
                        with np.errstate(divide="ignore", invalid="ignore"):
                            ap_flux_corr_dia = np.where(
                                flfrc_arr > 0, ap_flux_dia / flfrc_arr, np.nan
                            )
                            ap_err_corr_dia = np.where(
                                flfrc_arr > 0, ap_err_dia / flfrc_arr, np.nan
                            )

                        ref_ap = ref_info["apertures"].get(ap_key, {})
                        ref_ap_flux = ref_ap.get("ref_flux", np.nan)
                        ref_ap_flux_corr = ref_ap.get("ref_flux_corr", np.nan)
                        ap_flux_dia_abs = (
                            ap_flux_dia + float(ref_ap_flux)
                            if np.isfinite(ref_ap_flux)
                            else ap_flux_dia
                        )
                        ap_flux_corr_dia_abs = (
                            ap_flux_corr_dia + float(ref_ap_flux_corr)
                            if np.isfinite(ref_ap_flux_corr)
                            else ap_flux_corr_dia
                        )

                        self.lcs[snum][f"{ap_key}_dia"] = {
                            "time": self.time,
                            "flux": ap_flux_dia_abs,
                            "flux_err": ap_err_dia,
                            "flux_corr": ap_flux_corr_dia_abs,
                            "flux_err_corr": ap_err_corr_dia,
                            "flfrcsap": flfrc_arr,
                            "crowdsap": crowd_dia,
                            "centroid_x": direct_ap["centroid_x"],
                            "centroid_y": direct_ap["centroid_y"],
                            "bkg_flux": ap_bkg_dia,
                            "bkg_flux_err": ap_bkg_err_dia,
                            "aperture_mask": masks_flat,
                            "quality": ap_qual_dia,
                            "ref_flux": ref_ap_flux,
                            "ref_flux_err": ref_ap.get("ref_flux_err", np.nan),
                            "ref_flux_corr": ref_ap_flux_corr,
                            "ref_flfrcsap": ref_ap.get("ref_flfrcsap", np.nan),
                            "ref_crowdsap": ref_ap.get("ref_crowdsap", np.nan),
                            "ref_npix": ref_ap.get("ref_npix", 0),
                            "oversampling": ref_info["oversampling"],
                        }

        return

    def _compute_aperture_cut(self, percentile_cut: Optional[np.ndarray] = None):
        """
        Computes the cut for aperture photometry based on the enclosed flux
        percentile (default 90%) of the PRF scene model.
        """
        if percentile_cut is None:
            percentile_cut = np.array([90] * self.nsources)
        elif isinstance(percentile_cut, (int, float, np.integer, np.floating)):
            percentile_cut = np.array([percentile_cut] * self.nsources)

        cuts = np.zeros(self.nsources, dtype=float)
        for s_idx, (obj, per) in enumerate(zip(self.scene_model, percentile_cut)):
            if hasattr(obj, "toarray"):
                flat = obj.toarray().ravel()
            else:
                flat = np.asarray(obj).ravel()
            valid = np.isfinite(flat) & (flat > 0)
            if not np.any(valid):
                cuts[s_idx] = 0.0
                continue
            sorted_vals = np.sort(flat[valid])[::-1]
            cumsum = np.cumsum(sorted_vals)
            frac = per / 100.0 if per > 1.0 else per
            target = frac * cumsum[-1]
            idx = min(np.searchsorted(cumsum, target), len(sorted_vals) - 1)
            cuts[s_idx] = sorted_vals[idx]
        self.prf_cut = cuts
        return

    def _compute_snr_optimal_pixel_count(self) -> np.ndarray:
        """
        Precomputes the optimal pixel count N_opt for each source based on the
        median noise across all epochs and the reference frame scene model.
        """
        median_error = np.nanmedian(self.flux_err, axis=0)
        sat_limit = getattr(self, "pixel_saturation_limit", 6e4)
        pixel_counts = np.zeros(self.nsources, dtype=int)
        for sdx in range(self.nsources):
            flux_est = (
                float(self.source_flux_estimates[sdx])
                if hasattr(self, "source_flux_estimates")
                and np.isfinite(self.source_flux_estimates[sdx])
                and self.source_flux_estimates[sdx] > 0
                else 1.0
            )
            signal = self.scene_model[sdx] * flux_est
            mask = make_snr_optimal_aperture(
                signal=signal,
                error=median_error,
                sat_flux=sat_limit,
                plot=False,
            )
            pixel_counts[sdx] = int(mask.sum())
        self.snr_optimal_pixel_count = pixel_counts
        return self.snr_optimal_pixel_count

    def _compute_circular_aperture_mask(
        self, frame_index: int = 0, radius: float = 3.0
    ) -> np.ndarray:
        """
        Computes circular aperture boolean mask of given radius for all sources.

        Parameters
        ----------
        frame_index : int
            Time index.
        radius : float
            Aperture radius in pixels.

        Returns
        -------
        mask : np.ndarray
            Boolean array of shape [nsources, npixels].
        """
        col = self.column[frame_index]
        row = self.row[frame_index]
        srow, scol = self.pixel_coordinates(frame_index=frame_index)

        if np.nanmean(srow) >= row.min():
            srow_cutout = srow - row.min()
            scol_cutout = scol - col.min()
        else:
            srow_cutout = srow
            scol_cutout = scol

        col_cutout = col - col.min()
        row_cutout = row - row.min()

        # Distance from each pixel to each source: shape (nsources, npixels)
        dx = col_cutout[None, :] - scol_cutout[:, None]
        dy = row_cutout[None, :] - srow_cutout[:, None]
        dist = np.hypot(dx, dy)

        return dist <= radius

    def _compute_snr_optimal_aperture_mask(
        self, frame_index: int = 0
    ) -> np.ndarray:
        """
        Computes SNR optimal aperture boolean mask for all sources at frame_index
        using a precomputed constant pixel count per source (tracking the top-N
        pixels of each source's scene model).

        Parameters
        ----------
        frame_index : int
            Time index.

        Returns
        -------
        mask : np.ndarray
            Boolean array of shape [nsources, npixels].
        """
        if not hasattr(self, "snr_optimal_pixel_count"):
            self._compute_snr_optimal_pixel_count()

        masks = np.zeros((self.nsources, self.scene_model.shape[1]), dtype=bool)
        for sdx in range(self.nsources):
            n_opt = int(self.snr_optimal_pixel_count[sdx])
            flat_sig = np.asarray(self.scene_model[sdx]).ravel()
            n_opt = max(1, min(len(flat_sig), n_opt))
            top_indices = np.argpartition(-flat_sig, n_opt - 1)[:n_opt]
            masks[sdx, top_indices] = True
        return masks

    def _measure_aperture_photometry(
        self,
        frame_index: int,
        targets: List[int],
        aperture_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Measures flux and aperture diagnostics for targets using the given aperture mask.
        Vectorized with BLAS matrix products for speed.
        """
        if len(targets) == 0:
            return np.empty((0, 9)), np.empty((0, aperture_mask.shape[1]), dtype=bool)

        # combine aperture mask with pixel mask to remove bad pixels from aperture photometry
        if hasattr(self, "pixel_mask"):
            _aperture_mask = aperture_mask & self.pixel_mask[frame_index][None, :]
        else:
            _aperture_mask = aperture_mask

        # check for background model on self
        if hasattr(self, "bkg_flux") and self.bkg_flux is not None:
            bkg = self.bkg_flux[frame_index]
            bkg_err = (
                self.bkg_flux_err[frame_index]
                if hasattr(self, "bkg_flux_err") and self.bkg_flux_err is not None
                else None
            )
            flux_sub = self.flux[frame_index] - bkg
        else:
            bkg = None
            bkg_err = None
            flux_sub = self.flux[frame_index]

        _aperture_mask_tar = _aperture_mask[targets].astype(float)

        # sum flux, flux error, and background in the aperture (vectorized)
        f_vals = _aperture_mask_tar.dot(flux_sub)
        if bkg_err is not None:
            var_pix = (self.flux_err[frame_index] ** 2) + (bkg_err ** 2)
            err_vals = np.sqrt(_aperture_mask_tar.dot(var_pix))
        else:
            err_vals = np.sqrt(_aperture_mask_tar.dot(self.flux_err[frame_index] ** 2))
        targets_ap_flux = np.column_stack([f_vals, err_vals])

        if bkg is not None:
            b_vals = _aperture_mask_tar.dot(bkg)
            b_err_vals = (
                np.sqrt(_aperture_mask_tar.dot(bkg_err ** 2))
                if bkg_err is not None
                else np.zeros(len(targets))
            )
        else:
            b_vals = np.zeros(len(targets))
            b_err_vals = np.zeros(len(targets))
        targets_bkg = np.column_stack([b_vals, b_err_vals])

        # compute aperture metrics
        flux_weights = (
            np.asarray(self.source_flux_estimates, dtype=float)
            if hasattr(self, "source_flux_estimates") and self.source_flux_estimates is not None
            else None
        )
        scene_mod = getattr(self, "scene_model_sparse", self.scene_model)
        flux_metrics = np.column_stack(
            [
                compute_FLFRCSAP(scene_mod, _aperture_mask)[targets],
                compute_CROWDSAP(
                    scene_mod,
                    _aperture_mask,
                    flux_weights=flux_weights,
                )[targets],
            ]
        )

        # compute centroids using flux weighted average of pixel coordinates in the aperture (vectorized)
        col_frame = self.column[frame_index]
        row_frame = self.row[frame_index]
        srow_nom, scol_nom = self.pixel_coordinates(frame_index=frame_index)
        corner_row = row_frame.min()
        corner_col = col_frame.min()
        if np.nanmean(srow_nom) < corner_row:
            row_orig = srow_nom[targets] + corner_row
            col_orig = scol_nom[targets] + corner_col
        else:
            row_orig = srow_nom[targets]
            col_orig = scol_nom[targets]

        w_pix = np.clip(flux_sub, 0, None)
        W = _aperture_mask_tar * w_pix[None, :]
        w_sum = W.sum(axis=1)
        mask_sum = _aperture_mask_tar.sum(axis=1)

        dc = np.full(len(targets), np.nan)
        dr = np.full(len(targets), np.nan)

        valid_w = w_sum > 0
        if np.any(valid_w):
            dc[valid_w] = (W[valid_w].dot(col_frame) / w_sum[valid_w]) - col_orig[valid_w]
            dr[valid_w] = (W[valid_w].dot(row_frame) / w_sum[valid_w]) - row_orig[valid_w]

        unweighted = (~valid_w) & (mask_sum > 0)
        if np.any(unweighted):
            dc[unweighted] = (_aperture_mask_tar[unweighted].dot(col_frame) / mask_sum[unweighted]) - col_orig[unweighted]
            dr[unweighted] = (_aperture_mask_tar[unweighted].dot(row_frame) / mask_sum[unweighted]) - row_orig[unweighted]

        targets_centroid = np.column_stack([dc, dr])

        if hasattr(self, "pixel_mask"):
            bad_pix = (~self.pixel_mask[frame_index]).astype(float)
            quality = aperture_mask[targets].astype(float).dot(bad_pix)
        else:
            quality = np.zeros(len(targets))

        return (
            np.column_stack([targets_ap_flux, flux_metrics, targets_centroid, targets_bkg, quality]),
            aperture_mask[targets],
        )

    def _single_frame_aperture_photometry(
        self,
        frame_index: int = 0,
        targets: List[int] = [],
        aperture_type: str = "snr",
        radius: float = 3.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Performs aperture photometry for a single frame and given targets in the image.

        Parameters
        ----------
        frame_index : int
            Time index.
        targets : list of int
            List of target indices.
        aperture_type : str, optional
            Aperture type: 'snr' (optimal SNR mask), 'circular' (fixed radius),
            or 'isophote'/'iso' (scene PRF isophote cut). Default is 'snr'.
        radius : float, optional
            Radius in pixels if aperture_type is 'circular'. Default is 3.0.
        """
        if aperture_type == "circular":
            aperture_mask = self._compute_circular_aperture_mask(
                frame_index=frame_index, radius=radius
            )
        elif aperture_type in ("isophote", "iso"):
            aperture_mask = np.array(self.scene_model >= self.prf_cut[::, None])
        else:
            aperture_mask = self._compute_snr_optimal_aperture_mask(
                frame_index=frame_index
            )

        return self._measure_aperture_photometry(
            frame_index=frame_index,
            targets=targets,
            aperture_mask=aperture_mask,
        )

    def _build_aperture_masks_batch(
        self,
        targets: List[int],
        target_prf_evals: np.ndarray,
        targets_cutout_row: np.ndarray,
        targets_cutout_col: np.ndarray,
        radii: Sequence[Union[float, int]],
        primary_aperture_type: str = "snr",
        do_isophote: bool = False,
    ) -> Dict[str, np.ndarray]:
        """
        Construct `(nt, n_targets, npix)` boolean aperture masks simultaneously across
        all cadences for SNR-optimal, fixed-radius circular, and optional isophote apertures.
        """
        n_targets = len(targets)
        npix = int(np.prod(self.image_shape))
        masks: Dict[str, np.ndarray] = {}

        if primary_aperture_type == "circular":
            primary_r = float(radii[0]) if len(radii) > 0 else 3.0
        elif primary_aperture_type in ("isophote", "iso"):
            if not hasattr(self, "prf_cut"):
                self._compute_aperture_cut()
            masks["aperture_snr"] = target_prf_evals >= self.prf_cut[None, targets, None]
        else:
            if not hasattr(self, "snr_optimal_pixel_count"):
                self._compute_snr_optimal_pixel_count()
            snr_masks = np.zeros((self.nt, n_targets, npix), dtype=bool)
            for sdx, snum in enumerate(targets):
                n_opt = max(1, min(npix, int(self.snr_optimal_pixel_count[snum])))
                if n_opt >= npix:
                    snr_masks[:, sdx, :] = True
                else:
                    top_idx = np.argpartition(
                        -target_prf_evals[:, sdx, :], n_opt - 1, axis=1
                    )[:, :n_opt]
                    np.put_along_axis(snr_masks[:, sdx, :], top_idx, True, axis=1)
            masks["aperture_snr"] = snr_masks

        if do_isophote:
            if not hasattr(self, "prf_cut"):
                self._compute_aperture_cut()
            masks["aperture_iso"] = target_prf_evals >= self.prf_cut[None, targets, None]

        if len(radii) > 0 or primary_aperture_type == "circular":
            col_cutout = self.column - np.min(self.column, axis=1, keepdims=True)
            row_cutout = self.row - np.min(self.row, axis=1, keepdims=True)
            dx = col_cutout[:, None, :] - targets_cutout_col[..., None]
            dy = row_cutout[:, None, :] - targets_cutout_row[..., None]
            dist = np.hypot(dx, dy)
            if primary_aperture_type == "circular":
                masks["aperture_snr"] = dist <= primary_r
            for r in radii:
                masks[_format_aperture_key(r)] = dist <= float(r)

        return masks

    def _measure_aperture_photometry_vectorized(
        self,
        ap_masks_dict: Dict[str, np.ndarray],
        targets: List[int],
        data_sub: np.ndarray,
        var_pix: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
        bkg_pix: Optional[np.ndarray] = None,
        bkg_var: Optional[np.ndarray] = None,
        bkg_scalar: Optional[np.ndarray] = None,
        bkg_err_scalar: Optional[np.ndarray] = None,
        target_prf_evals: Optional[np.ndarray] = None,
        weighted_scene_flux: Optional[np.ndarray] = None,
        targets_nominal_row: Optional[np.ndarray] = None,
        targets_nominal_col: Optional[np.ndarray] = None,
        compute_metrics: bool = True,
        compute_centroids: bool = True,
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Measure vectorized aperture fluxes, uncertainties, backgrounds, completeness/crowding
        metrics, centroids, and bad-pixel quality counts across all cadences without Python loops.
        """
        results: Dict[str, Dict[str, np.ndarray]] = {}
        n_targets = len(targets)
        if n_targets == 0:
            return results

        if valid_mask is not None:
            safe_data = np.where(valid_mask, data_sub, 0.0)
            safe_var = np.where(valid_mask, var_pix, 0.0)
            bad_pix = (~valid_mask).astype(np.float64)
        else:
            safe_data = data_sub
            safe_var = var_pix
            bad_pix = np.zeros_like(data_sub, dtype=np.float64)

        if compute_metrics:
            if target_prf_evals is None or weighted_scene_flux is None:
                raise ValueError("target_prf_evals and weighted_scene_flux required for metrics.")
            target_tot = np.sum(target_prf_evals, axis=-1)
            if hasattr(self, "source_flux_estimates") and self.source_flux_estimates is not None:
                flux_w = np.maximum(np.asarray(self.source_flux_estimates, dtype=np.float64), 0.0)
                target_weight = flux_w[targets]
            else:
                target_weight = np.ones(n_targets, dtype=np.float64)

        if compute_centroids:
            w_pos = np.clip(safe_data, 0.0, None)

        for ap_key, mask_arr in ap_masks_dict.items():
            eff_mask = (mask_arr & valid_mask[:, None, :]) if valid_mask is not None else mask_arr
            m_val = eff_mask.astype(np.float64)

            ap_flux = np.einsum("tsp,tp->ts", m_val, safe_data)
            ap_err = np.sqrt(np.einsum("tsp,tp->ts", m_val, safe_var))
            ap_qual = np.einsum("tsp,tp->ts", mask_arr.astype(np.float64), bad_pix)

            n_ap = m_val.sum(axis=-1)
            if bkg_scalar is not None:
                ap_bkg = n_ap * bkg_scalar[:, None]
                ap_bkg_err = (
                    np.sqrt(n_ap) * bkg_err_scalar[:, None]
                    if bkg_err_scalar is not None
                    else np.zeros((self.nt, n_targets), dtype=np.float64)
                )
            elif bkg_pix is not None:
                safe_bkg = np.where(valid_mask, bkg_pix, 0.0) if valid_mask is not None else bkg_pix
                ap_bkg = np.einsum("tsp,tp->ts", m_val, safe_bkg)
                if bkg_var is not None:
                    safe_bvar = np.where(valid_mask, bkg_var, 0.0) if valid_mask is not None else bkg_var
                    ap_bkg_err = np.sqrt(np.einsum("tsp,tp->ts", m_val, safe_bvar))
                else:
                    ap_bkg_err = np.zeros((self.nt, n_targets), dtype=np.float64)
            else:
                ap_bkg = np.zeros((self.nt, n_targets), dtype=np.float64)
                ap_bkg_err = np.zeros((self.nt, n_targets), dtype=np.float64)

            if bkg_scalar is not None:
                no_pix = n_ap == 0
                if np.any(no_pix):
                    ap_flux[no_pix] = np.nan
                    ap_err[no_pix] = np.nan
                    ap_bkg[no_pix] = np.nan
                    ap_bkg_err[no_pix] = np.nan

            out_entry: Dict[str, np.ndarray] = {
                "flux": ap_flux,
                "flux_err": ap_err,
                "bkg_flux": ap_bkg,
                "bkg_flux_err": ap_bkg_err,
                "quality": ap_qual,
            }

            if compute_metrics:
                target_in_mask = np.einsum("tsp,tsp->ts", m_val, target_prf_evals)
                flf = np.zeros_like(target_in_mask)
                np.divide(target_in_mask, target_tot, out=flf, where=target_tot > 0)

                crw_num = target_in_mask * target_weight[None, :]
                crw_den = np.einsum("tsp,tp->ts", m_val, weighted_scene_flux)
                crw = np.ones_like(crw_num)
                np.divide(crw_num, crw_den, out=crw, where=crw_den > 0)
                crw = np.clip(crw, 0.0, 1.0)
                out_entry["flfrcsap"] = flf
                out_entry["crowdsap"] = crw

            if compute_centroids:
                w_pix = m_val * w_pos[:, None, :]
                w_sum = w_pix.sum(axis=-1)
                valid_w = w_sum > 0
                unweighted = (~valid_w) & (n_ap > 0)

                cx_off = np.full((self.nt, n_targets), np.nan, dtype=np.float64)
                cy_off = np.full((self.nt, n_targets), np.nan, dtype=np.float64)
                w_col = np.einsum("tsp,tp->ts", w_pix, self.column)
                w_row = np.einsum("tsp,tp->ts", w_pix, self.row)
                u_col = np.einsum("tsp,tp->ts", m_val, self.column)
                u_row = np.einsum("tsp,tp->ts", m_val, self.row)

                if np.any(valid_w):
                    cx_off[valid_w] = (w_col[valid_w] / w_sum[valid_w]) - targets_nominal_col[valid_w]
                    cy_off[valid_w] = (w_row[valid_w] / w_sum[valid_w]) - targets_nominal_row[valid_w]
                if np.any(unweighted):
                    cx_off[unweighted] = (
                        (u_col[unweighted] / n_ap[unweighted]) - targets_nominal_col[unweighted]
                    )
                    cy_off[unweighted] = (
                        (u_row[unweighted] / n_ap[unweighted]) - targets_nominal_row[unweighted]
                    )
                out_entry["dcol_centroid"] = cx_off
                out_entry["drow_centroid"] = cy_off

            results[ap_key] = out_entry

        return results

    def _populate_aperture_lcs(
        self,
        targets: List[int],
        ap_results: Dict[str, Dict[str, np.ndarray]],
        ap_masks_dict: Dict[str, np.ndarray],
        targets_nominal_row: np.ndarray,
        targets_nominal_col: np.ndarray,
    ) -> None:
        """Apply flux corrections and store vectorized direct aperture results on `self.lcs`."""
        if not hasattr(self, "lcs"):
            self.lcs = {}
        for sdx, snum in enumerate(targets):
            if snum not in self.lcs:
                self.lcs[snum] = {}
            for ap_key, res_ap in ap_results.items():
                flux_corr, flux_err_corr = correct_aperture_flux(
                    flux=res_ap["flux"][:, sdx],
                    flux_err=res_ap["flux_err"][:, sdx],
                    flfrcsap=res_ap["flfrcsap"][:, sdx],
                    crowdsap=res_ap["crowdsap"][:, sdx],
                )
                self.lcs[snum][ap_key] = {
                    "time": self.time,
                    "flux": res_ap["flux"][:, sdx],
                    "flux_err": res_ap["flux_err"][:, sdx],
                    "flux_corr": flux_corr,
                    "flux_err_corr": flux_err_corr,
                    "flfrcsap": res_ap["flfrcsap"][:, sdx],
                    "crowdsap": res_ap["crowdsap"][:, sdx],
                    "centroid_x": targets_nominal_col[:, sdx] + res_ap["dcol_centroid"][:, sdx],
                    "centroid_y": targets_nominal_row[:, sdx] + res_ap["drow_centroid"][:, sdx],
                    "bkg_flux": res_ap["bkg_flux"][:, sdx],
                    "bkg_flux_err": res_ap["bkg_flux_err"][:, sdx],
                    "aperture_mask": ap_masks_dict[ap_key][:, sdx, :],
                    "quality": res_ap["quality"][:, sdx],
                }

    def do_aperture_photometry(
        self,
        targets: List[int] = [],
        aperture_radius: Union[float, int, Sequence[Union[float, int]]] = 3,
        aperture_type: str = "snr",
        do_isophote: bool = False,
    ) -> None:
        """
        Performs vectorized aperture photometry for the given targets across all cadences.

        Parameters
        ----------
        targets : list of int, optional
            List of target indices to extract aperture photometry for. If None or empty,
            all sources in the scene will be used.
        aperture_radius : float, int, or sequence of numbers, optional
            Radius or list of radii for circular aperture photometry in pixels.
            Default is 3.
        aperture_type : str, optional
            Default primary aperture method: 'snr' (optimal SNR aperture) or 'isophote'.
            Default is 'snr'.
        do_isophote : bool, optional
            Whether to also compute `aperture_iso`. Default is False.
        """
        if targets is None or len(targets) == 0:
            targets = list(range(len(self.sources)))
        n_targets = len(targets)

        if isinstance(aperture_radius, (int, float, np.integer, np.floating)):
            radii = [aperture_radius]
        elif isinstance(aperture_radius, (list, tuple, np.ndarray)):
            radii = list(aperture_radius)
        else:
            raise TypeError(
                f"`aperture_radius` must be a float, int, or list of numbers, got {type(aperture_radius)}"
            )

        self.precompute_pixel_coordinates()
        self.draw_scene(frame_index=0)
        if do_isophote or aperture_type in ("isophote", "iso"):
            self._compute_aperture_cut()
        self._compute_snr_optimal_pixel_count()

        targets_nominal_row = np.zeros((self.nt, n_targets), dtype=np.float64)
        targets_nominal_col = np.zeros((self.nt, n_targets), dtype=np.float64)
        targets_cutout_row = np.zeros((self.nt, n_targets), dtype=np.float64)
        targets_cutout_col = np.zeros((self.nt, n_targets), dtype=np.float64)
        target_prf_evals = np.zeros((self.nt, n_targets, self.npixels), dtype=np.float64)
        weighted_scene_flux = np.zeros((self.nt, self.npixels), dtype=np.float64)
        flux_weights = (
            np.maximum(np.asarray(self.source_flux_estimates, dtype=np.float64), 0.0)
            if hasattr(self, "source_flux_estimates") and self.source_flux_estimates is not None
            else None
        )

        for tdx in tqdm(
            range(self.nt),
            desc="Performing aperture photometry",
            total=self.nt,
            disable=self.quiet,
        ):
            srow_nom, scol_nom = self.pixel_coordinates(frame_index=tdx)
            corner_row = self.row[tdx].min()
            corner_col = self.column[tdx].min()
            if np.nanmean(srow_nom) < corner_row:
                row_orig = srow_nom + corner_row
                col_orig = scol_nom + corner_col
            else:
                row_orig = srow_nom
                col_orig = scol_nom
            targets_nominal_row[tdx, :] = row_orig[targets]
            targets_nominal_col[tdx, :] = col_orig[targets]
            targets_cutout_row[tdx, :] = row_orig[targets] - corner_row
            targets_cutout_col[tdx, :] = col_orig[targets] - corner_col

            self.draw_scene(frame_index=tdx)
            mean_model = getattr(self, "scene_model_sparse", sparse.csr_matrix(self.scene_model))
            if n_targets > 0:
                target_prf_evals[tdx] = (
                    mean_model[targets].toarray()
                    if sparse.issparse(mean_model)
                    else np.asarray(mean_model[targets], dtype=np.float64)
                )
            if flux_weights is not None:
                weighted_scene_flux[tdx] = np.asarray(mean_model.T.dot(flux_weights)).ravel()
            else:
                weighted_scene_flux[tdx] = np.asarray(mean_model.sum(axis=0)).ravel()

        ap_masks_dict = self._build_aperture_masks_batch(
            targets=targets,
            target_prf_evals=target_prf_evals,
            targets_cutout_row=targets_cutout_row,
            targets_cutout_col=targets_cutout_col,
            radii=radii,
            primary_aperture_type=aperture_type,
            do_isophote=do_isophote,
        )
        self.aperture_masks = ap_masks_dict.get("aperture_snr")

        has_bkg = hasattr(self, "bkg_flux") and self.bkg_flux is not None
        has_bkg_err = hasattr(self, "bkg_flux_err") and self.bkg_flux_err is not None
        ap_results = self._measure_aperture_photometry_vectorized(
            ap_masks_dict=ap_masks_dict,
            targets=targets,
            data_sub=(self.flux - self.bkg_flux) if has_bkg else self.flux,
            var_pix=(
                (self.flux_err ** 2) + (self.bkg_flux_err ** 2)
                if has_bkg_err
                else (self.flux_err ** 2)
            ),
            valid_mask=self.pixel_mask if hasattr(self, "pixel_mask") else None,
            bkg_pix=self.bkg_flux if has_bkg else None,
            bkg_var=(self.bkg_flux_err ** 2) if has_bkg_err else None,
            target_prf_evals=target_prf_evals,
            weighted_scene_flux=weighted_scene_flux,
            targets_nominal_row=targets_nominal_row,
            targets_nominal_col=targets_nominal_col,
        )
        self._populate_aperture_lcs(
            targets=targets,
            ap_results=ap_results,
            ap_masks_dict=ap_masks_dict,
            targets_nominal_row=targets_nominal_row,
            targets_nominal_col=targets_nominal_col,
        )
        return
    

def _load_file(
    fname: Union[str, List[str], np.ndarray],
    cutout_size: int = 32,
    cutout_center: Union[Tuple[int, int], Tuple[float, float]] = (0, 0),
    file_version: str = "1.0",
) -> Tuple[
    List[Any],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict,
    np.ndarray,
]:
    """
    Helper function to load FFI files and parse data. It parses the FITS files to
    extract the image data and metadata. It checks that all files provided in fname
    correspond to FFIs from the same mission.

    Parameters
    ----------
    fname : string or list of strings
        Name of the FFI files
    cutout_size: int
        Size of (square) portion of FFIs to cut out
    cutout_center: tuple of ints or floats
        Coordinates of the center of the cut out (row, column) or (RA, Dec).

    Returns
    -------
    wcs : astropy.wcs
        World coordinates system solution for the FFI. Used to convert RA, Dec to pixels
    time : numpy.array
        Array with time values in MJD
    flux : numpy.ndarray
        3D array of flux values
    flux_err : numpy.ndarray
        3D array of flux errors
    ra_3d : numpy.ndarray
        Array with 3D (time, image) representation of flux RA
    dec_3d : numpy.ndarray
        Array with 3D (time, image) representation of flux Dec
    col_2d : numpy.ndarray
        Array with 2D (image) representation of pixel column
    row_3d : numpy.ndarray
        Array with 2D (image) representation of pixel row
    meta : dict
        Dictionary with metadata
    """
    if not isinstance(fname, (list, np.ndarray)):
        fname = np.sort([fname])
    if len(cutout_center) != 2:
        raise ValueError(
            "`cutout_center` must be a tuple of two values (row, column) or (RA, Dec)."
        )
    if isinstance(cutout_center[0], (int, np.int32, np.int64)):
        rowcol = cutout_center
        radec = (None, None)
        dithered = False
    elif isinstance(cutout_center[0], (float, np.float32, np.float64)):
        radec = cutout_center
        rowcol = (None, None)
        dithered = True
    else:
        raise ValueError(
            "`cutout_center` must be a tuple of two int values (row, column) or float (RA, Dec)."
        )
    field = int(os.path.basename(fname[0]).split("_")[5][5:])
    sca = int(os.path.basename(fname[0]).split("_")[4][3:])
    filter = os.path.basename(fname[0]).split("_")[3]
    if "asdf" in os.path.basename(fname[0]):
        format = "asdf"
    elif "fits" in os.path.basename(fname[0]):
        format = "fits"
    else:
        raise ValueError("Input file is not one of 'asdf' or 'fits'.")

    rcube = RomanCuts(
        field=field,
        sca=sca,
        filter=filter,
        file_list=fname,
        file_format=format,
        file_version=file_version,
    )
    rcube.make_cutout(
        rowcol=rowcol, radec=radec, size=(cutout_size, cutout_size), dithered=dithered
    )
    log.info("Cutout made...")

    # put row,col and ra,dec into 3D arrasy [ntimes, axis1, axis2]
    if dithered:
        row_3d, col_3d = np.vstack(
            [
                [np.meshgrid(r, c, indexing="ij")]
                for r, c in zip(rcube.row, rcube.column)
            ]
        ).transpose((1, 0, 2, 3))
        ra_3d, dec_3d = np.vstack(
            [[x.all_pix2world(r, c, 0)] for x, r, c in zip(rcube.wcss, row_3d, col_3d)]
        ).transpose((1, 0, 2, 3))
    else:
        row_3d, col_3d = np.meshgrid(rcube.row, rcube.column, indexing="ij")
        row_3d = np.atleast_3d(row_3d).transpose((2, 0, 1))
        col_3d = np.atleast_3d(col_3d).transpose((2, 0, 1))
        ra_3d, dec_3d = np.vstack(
            [[x.all_pix2world(row_3d[0], col_3d[0], 0)] for x in rcube.wcss]
        ).transpose((1, 0, 2, 3))

    return (
        rcube.wcss,
        rcube.time,
        rcube.exposureno,
        rcube.flux,
        rcube.flux_err,
        ra_3d,
        dec_3d,
        col_3d,
        row_3d,
        rcube.metadata,
        rcube.quality,
    )
