"""
Class to manage PSF loading and evaluation
"""
import os
from typing import Optional, Tuple, Union

import numpy as np
from astropy.io import fits

# from astropy.convolution import Box2DKernel, convolve
from scipy import interpolate
from scipy.ndimage import (
    convolve,
    gaussian_filter,
    map_coordinates,
    spline_filter,
    uniform_filter,
)
from stpsf import roman
from tqdm import tqdm

from . import PACKAGEDIR

PATH = os.path.dirname(os.path.dirname(PACKAGEDIR))

class RomanSimplePSF(object):
    """
    Class to manage PSF loading and evaluation for Roman WFI observations.
    
    Loads pre-computed PSF models from FITS files and provides interpolation
    for PSF evaluation at arbitrary positions.
    
    Parameters
    ----------
    sca : int, optional
        Sensor chip assembly number (default: 2)
    filter : str, optional
        Filter name for PSF model (default: "F146")
    sky_space : bool, optional
        If True, express coordinates in sky space using pixel scale.
        If False, use detector coordinates (default: False)
    conv : bool, optional
        If True, apply box convolution to PSF model (default: True)
    
    Attributes
    ----------
    prf : ndarray
        2D array containing the PSF model
    oversample_factor : int
        Oversampling factor of the PSF model
    pixel_scale : float
        Pixel scale in appropriate units
    detector_center : tuple
        (x, y) coordinates of detector center
    drow, dcol : ndarray
        Row and column coordinate grids relative to PSF center
    interp_func : scipy.interpolate.RectBivariateSpline
        Interpolation function for PSF evaluation
    
    Raises
    ------
    FileNotFoundError
        If PSF model file not found at expected path
    """
    def __init__(
        self,
        sca: int = 2,
        filter: str = "F146",
        sky_space: bool = False,
        conv: str = True,
        file_name: Optional[str] = None,
        interp_method: str = "linear",
    ):

        if file_name is not None:
            self.fname = file_name
        else:
            self.fname = f"{PATH}/data/prf_models/rimtimsim_wfi_psfmodel_{filter}_SCA{sca:02}_spectype_M0V_jitter_12mas_nlambda_10.fits"
        
        if not os.path.isfile(self.fname):
            print(self.fname)
            raise FileNotFoundError
        
        self.filter = filter
        self.sca = sca
        self.hdul = fits.open(self.fname)

        self.prf = self.hdul[0].data
        self.oversample_factor = self.hdul[0].header["OVERSAMP"]
        self.naxis = (self.hdul[0].header["NAXIS1"], self.hdul[0].header["NAXIS2"])
        self.difraction_limit = self.hdul[0].header["DIFFLMT"]
        self.pixel_scale = self.hdul[0].header["PIXELSCL"] * self.oversample_factor
        self.detector_center = (
            self.hdul[0].header["DET_X"],
            self.hdul[0].header["DET_Y"],
        )
        self.detector = self.hdul[0].header["DETECTOR"]

        y = np.linspace(0, self.prf.shape[0], num=self.prf.shape[0])
        x = np.linspace(0, self.prf.shape[1], num=self.prf.shape[1])
        x, y = np.meshgrid(x, y, indexing="xy")

        rpos = y[:, 0].mean()
        cpos = x[0, :].mean()

        self.dy = (y - rpos) / self.oversample_factor
        self.dx = (x - cpos) / self.oversample_factor

        if sky_space:
            self.dy *= self.pixel_scale
            self.dx *= self.pixel_scale

        if conv:
            # box_kernel = Box2DKernel(self.oversample_factor)
            # self.prf = convolve(self.prf, box_kernel)

            self.prf = uniform_filter(self.prf, size=self.oversample_factor)
        
        self.prf_sum = self.prf.sum()

        self._build_interpolator(method=interp_method)

    def _build_interpolator(self, method: str = "linear"):
        """
        Build 2D interpolation function for PSF model.
        
        Creates a RectBivariateSpline interpolator from the loaded PSF data
        for efficient evaluation at arbitrary positions.
        """
        self.interp_func = interpolate.RegularGridInterpolator(
            (self.dx[0, :], self.dy[:, 0]), self.prf, method=method
        )
        return

    def evaluate_from_position(
        self,
        center: tuple[float, float] = (12.5, 12.5), 
        shape: tuple[int, int] = (25, 25), 
        corner: tuple[int, int] = (0, 0),
        ):
        """
        Evaluate PSF at a specified position within a region.

        Parameters
        ----------
        center : tuple of float, optional
            (row, col) center position of PSF in pixel coordinates (default: (12.5, 12.5))
        shape : tuple of int, optional
            (height, width) of evaluation region in pixels (default: (25, 25))
        corner : tuple of int, optional
            (row, col) corner position of evaluation region (default: (0, 0))

        Returns
        -------
        x : ndarray
            X coordinates of evaluation grid
        y : ndarray
            Y coordinates of evaluation grid
        psf_values : ndarray
            2D array of interpolated PSF values at grid positions
        """
        dx = np.arange(corner[1], corner[1] + shape[1], dtype=float)
        dy = np.arange(corner[0], corner[0] + shape[0], dtype=float)
        dx, dy = np.meshgrid(dx, dy, indexing="xy")

        dx -= (center[1])
        dy -= (center[0])
        eval = self.interp_func((dy, dx))
        # if transpose:
        #     eval = eval.T

        return dx + center[1], dy + center[0], eval

    def evaluate_local(
        self,
        center: tuple[float, float] = (12.5, 12.5),
        shape: tuple[int, int] = (25, 25),
        corner: tuple[int, int] = (0, 0),
        radius: Optional[float] = None,
        threshold: float = 1e-7,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluate PSF locally around center with threshold clipping.

        Parameters
        ----------
        center : tuple of float
            (row, col) center position in cutout coordinates.
        shape : tuple of int
            (ny, nx) shape of the overall image cutout.
        corner : tuple of int, optional
            (row_min, col_min) corner of the cutout.
        radius : float, optional
            Bounding box half-width in pixels. If None, derived from kernel footprint.
        threshold : float, optional
            Threshold clipping fraction relative to peak (default: 1e-7).

        Returns
        -------
        r_pix, c_pix : ndarray
            1D integer row and column pixel coordinates within the cutout.
        vals : ndarray
            1D array of non-zero PSF values at those pixels.
        """
        row_c, col_c = center
        ny, nx = shape

        if radius is None:
            oversamp = getattr(self, "oversample_factor", 1)
            radius = (max(self.prf.shape) / (2.0 * float(oversamp))) + 1.0

        rmin = max(int(np.floor(row_c - radius)), corner[0])
        rmax = min(int(np.ceil(row_c + radius)), corner[0] + ny - 1)
        cmin = max(int(np.floor(col_c - radius)), corner[1])
        cmax = min(int(np.ceil(col_c + radius)), corner[1] + nx - 1)

        if rmin > rmax or cmin > cmax:
            return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=float)

        dx = np.arange(cmin, cmax + 1, dtype=float) - col_c
        dy = np.arange(rmin, rmax + 1, dtype=float) - row_c
        dx_grid, dy_grid = np.meshgrid(dx, dy, indexing="xy")

        try:
            eval_patch = self.interp_func((dy_grid, dx_grid))
        except (ValueError, IndexError):
            eval_patch = np.zeros_like(dx_grid)
        eval_patch = np.nan_to_num(eval_patch, nan=0.0)

        if threshold > 0:
            max_v = np.max(eval_patch)
            if max_v > 0:
                eval_patch[eval_patch < threshold * max_v] = 0.0
            else:
                eval_patch[:] = 0.0

        r_mesh, c_mesh = np.meshgrid(
            np.arange(rmin, rmax + 1, dtype=int),
            np.arange(cmin, cmax + 1, dtype=int),
            indexing="ij",
        )
        nonzero = eval_patch > 0
        if not np.any(nonzero):
            return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=float)

        return r_mesh[nonzero], c_mesh[nonzero], eval_patch[nonzero]

    def evaluate_from_array(self, dx: np.ndarray, dy: np.ndarray):
        """
        Evaluate PSF at specified offset coordinates.
        
        Parameters
        ----------
        dx : ndarray
            X-offset coordinates from PSF center
        dy : ndarray
            Y-offset coordinates from PSF center
        
        Returns
        -------
        psf_values : ndarray
            Interpolated PSF values at given offset coordinates
        """
        return self.interp_func((dy, dx))


class PerturbedPSF(RomanSimplePSF):
    """
    A class for handling perturbed PSF data.
    """

    def __init__(self, file_name: str, sca: int, filter: str):
        super().__init__(file_name, sca, filter)

    


def apply_wfi_detector_effects(
    psf_data, ipc_center=0.9119, symmetric_ipc=True, diffuse=False, diffusion_sigma=0.3
):
    """
    Applies Inter-Pixel Capacitance (IPC) and Charge Diffusion to a PSF image.
    
    Parameters:
    - psf_data: 2D numpy array (the monochromatic PSF)
    - ipc_alpha: Coupling coefficient for nearest neighbors (typical WFI ~0.008)
    - diffusion_sigma: Sigma for Gaussian charge diffusion in pixels.
    """
    # apply charge diffusion (Gaussian blur). this is already incorporated in latest
    # version of STPSF
    if diffuse:
        psf_data = gaussian_filter(psf_data, sigma=diffusion_sigma)
    
    # apply inter-pixel capacitance (IPC)
    # Standard 3x3 IPC kernel
    # See Roman WFI detector documentation for updated alpha values per SCA
    if symmetric_ipc:
        # using central value and symmetric matrix given in Roman Doc:
        # https://roman.ipac.caltech.edu/page/param-db
        ipc_res = (1 - ipc_center)/4
        ipc_kernel = np.array(
            [[0, ipc_res, 0], [ipc_res, ipc_center, ipc_res], [0, ipc_res, 0]]
        )
    else:
        # taken from:
        # https://roman.gsfc.nasa.gov/science/RRI/Roman_WFI_Reference_Information_20210125.pdf
        ipc_kernel = np.array(
            [[0.21, 1.90, 0.21], [1.84, 91.19, 1.82], [0.22, 1.98, 0.22]]
        ) / 100.0

    
    psf_data = convolve(psf_data, ipc_kernel)
    return psf_data

def generate_chromatic_psf_library(
    filter_name="F146",
    detector="WFI01",
    positions=[(1000, 1000)],
    step_um=0.05,
    oversample=7,
    dir_path=None,
):
    """
    Generates a library of monochromatic PRFs across the filter bandpass.
    """
    wfi = roman.WFI()
    wfi.filter = filter_name
    wfi.detector = detector
    wfi.options["parity"] = "odd"
    if isinstance(positions, tuple):
        positions = [positions]
    
    # define wavelength grid based on F146 (approx 0.93 - 2.00 um)
    # using microns as input, converting to meters for STPSF
    wavelens_um = np.arange(0.95, 2.05, step_um)
    
    psf_library = {}

    print(f"Generating PSF library for {filter_name} {detector}")
    print(f"Wavelength range: {wavelens_um[0]:.2f} - {wavelens_um[-1]:.2f} um, step: {step_um:.2f} um")
    print(f"Total Positions: {len(positions)}")
    for pos in tqdm(positions, total=len(positions), desc="Processing positions"):
        wfi.detector_position = pos
        pos_key = f"{pos[0]}_{pos[1]}"
        psf_library[pos_key] = {}
        for wl in tqdm(
            wavelens_um,
            total=len(wavelens_um),
            desc="Processing wavelength",
            leave=False,
        ):
            wl_meters = wl * 1e-6
            
            # calculate monochromatic PSF
            # 'fov_pixels' should be sized to capture the wings for high-precision photometry
            hdul = wfi.calc_psf(
                monochromatic=wl_meters, fov_pixels=101, oversample=oversample
            )
            
            # ext 0 is the oversampled PSF
            # ext 1 is the detector sampled PSF
            # ext 2 is the oversampled distorted PSF, including charge diffusion
            # ext 3 is the detector sampled distorted PSF, including charge diffusion
            
            # apply detector effects (IPC & diffusion) this should be applied to 
            # detector sampled PSF
            over_prf_dist = apply_wfi_detector_effects(hdul[2].data, diffuse=False)
            det_prf_dist = apply_wfi_detector_effects(hdul[3].data, diffuse=False)

            hdul[2].data = over_prf_dist
            hdul[2].header.set("IPCTYPE", "symmetric", "IPC kernel definition", after="CHDFSIGM")
            hdul[2].header.set("IPCENT", 0.9119, "IPC kernel definition", after="IPCTYPE")
            hdul[2].header["HISTORY"] = "Applied IPC"
            
            hdul[3].data = det_prf_dist
            hdul[3].header.set("IPCTYPE", "symmetric", "IPC kernel definition", after="CHDFSIGM")
            hdul[3].header.set("IPCENT", 0.9119, "IPC kernel definition", after="IPCTYPE")
            hdul[3].header["HISTORY"] = "Applied inter-pixel capacitance (IPC)"

            if dir_path is not None:
                output_file = os.path.join(dir_path, f"roman_psf_{filter_name}_{detector}_{pos_key}_{wl:.2f}um.fits")
                hdul.writeto(output_file, overwrite=True)
            
            psf_library[pos_key][wl] = over_prf_dist

    return psf_library


class PhotutilsPSFAdapter:
    """Adapts a photutils ImagePSF / EPSFModel from roman-epsf to LCExtractor's PRF interface."""

    def __init__(self, model):
        self.epsf = model
        oversamp = getattr(model, "oversampling", (1, 1))
        oversamp_area = (
            float(oversamp[0] * oversamp[1])
            if hasattr(oversamp, "__len__")
            else float(oversamp) ** 2
        )
        # Unit-flux normalized integral on detector pixels
        self.prf_sum = float(model.data.sum() / oversamp_area)

        # Cache prefiltered spline coefficients when backed by a uniform RectBivariateSpline
        self._has_fast_spline = False
        self._spline_coeffs: Optional[np.ndarray] = None
        self._spline_order = 3
        self._spline_origin = (0.0, 0.0)
        self._spline_oversampling = (1.0, 1.0)
        self._spline_shape = (0, 0)

        interp = getattr(model, "interpolator", None)
        data = getattr(model, "data", None)
        origin = getattr(model, "origin", None)
        if (
            data is not None
            and origin is not None
            and isinstance(interp, interpolate.RectBivariateSpline)
            and np.ndim(data) == 2
        ):
            kx, ky = getattr(interp, "degrees", (3, 3))
            if kx == ky and 1 <= kx <= 5 and np.all(np.isfinite(data)):
                osx = float(oversamp[0]) if hasattr(oversamp, "__len__") else float(oversamp)
                osy = float(oversamp[1]) if hasattr(oversamp, "__len__") else float(oversamp)
                self._spline_order = int(kx)
                self._spline_coeffs = spline_filter(
                    np.asarray(data, dtype=np.float64),
                    order=self._spline_order,
                    mode="nearest",
                )
                self._spline_pad = (
                    np.pad(self._spline_coeffs, 2, mode="edge")
                    if self._spline_order == 3
                    else None
                )
                self._spline_origin = (float(origin[0]), float(origin[1]))
                self._spline_oversampling = (osx, osy)
                self._spline_shape = (int(data.shape[0]), int(data.shape[1]))
                self._has_fast_spline = True

    def evaluate_from_position(self, center, shape, corner=(0, 0)):
        """Evaluates ePSF over a 2D cutout grid given center=(row, col)."""
        row_c, col_c = center
        ny, nx = shape
        dx = np.arange(corner[1], corner[1] + nx, dtype=float) - col_c
        dy = np.arange(corner[0], corner[0] + ny, dtype=float) - row_c
        dx_grid, dy_grid = np.meshgrid(dx, dy, indexing="xy")
        eval_stamp = self.epsf.evaluate(dx_grid, dy_grid, flux=1.0, x_0=0.0, y_0=0.0)
        return dx_grid + col_c, dy_grid + row_c, eval_stamp

    def evaluate_local(
        self,
        center: Tuple[float, float],
        shape: Tuple[int, int],
        corner: Tuple[int, int] = (0, 0),
        radius: Optional[float] = None,
        threshold: float = 1e-7,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Evaluates ePSF locally around center with threshold clipping.

        Parameters
        ----------
        center : tuple of float
            (row, col) center position in cutout coordinates.
        shape : tuple of int
            (ny, nx) shape of the overall image cutout.
        corner : tuple of int, optional
            (row_min, col_min) corner of the cutout.
        radius : float, optional
            Bounding box half-width in pixels. If None, derived from kernel footprint.
        threshold : float, optional
            Threshold clipping fraction relative to peak (default: 1e-7).

        Returns
        -------
        r_pix, c_pix : ndarray
            1D integer row and column pixel coordinates within the cutout.
        vals : ndarray
            1D array of non-zero ePSF values at those pixels.
        """
        row_c, col_c = center
        ny, nx = shape

        if radius is None:
            oversamp = getattr(self.epsf, "oversampling", (1, 1))
            oversamp_val = oversamp[0] if hasattr(oversamp, "__len__") else oversamp
            if hasattr(self.epsf, "data"):
                radius = (max(self.epsf.data.shape) / (2.0 * float(oversamp_val))) + 1.0
            else:
                radius = 15.0

        rmin = max(int(np.floor(row_c - radius)), corner[0])
        rmax = min(int(np.ceil(row_c + radius)), corner[0] + ny - 1)
        cmin = max(int(np.floor(col_c - radius)), corner[1])
        cmax = min(int(np.ceil(col_c + radius)), corner[1] + nx - 1)

        if rmin > rmax or cmin > cmax:
            return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=float)

        dx = np.arange(cmin, cmax + 1, dtype=float) - col_c
        dy = np.arange(rmin, rmax + 1, dtype=float) - row_c
        dx_grid, dy_grid = np.meshgrid(dx, dy, indexing="xy")

        eval_patch = self.epsf.evaluate(dx_grid, dy_grid, flux=1.0, x_0=0.0, y_0=0.0)
        eval_patch = np.nan_to_num(eval_patch, nan=0.0)

        if threshold > 0:
            max_v = np.max(eval_patch)
            if max_v > 0:
                eval_patch[eval_patch < threshold * max_v] = 0.0
            else:
                eval_patch[:] = 0.0

        r_mesh, c_mesh = np.meshgrid(
            np.arange(rmin, rmax + 1, dtype=int),
            np.arange(cmin, cmax + 1, dtype=int),
            indexing="ij",
        )
        nonzero = eval_patch > 0
        if not np.any(nonzero):
            return np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0, dtype=float)

        return r_mesh[nonzero], c_mesh[nonzero], eval_patch[nonzero]

    def evaluate_from_array(self, dcol, drow):
        """Evaluates ePSF for 1D or 2D coordinate offsets."""
        return self.epsf.evaluate(dcol, drow, flux=1.0, x_0=0.0, y_0=0.0)

    def evaluate_batch(
        self,
        centers_row: np.ndarray,
        centers_col: np.ndarray,
        gx_flat: np.ndarray,
        gy_flat: np.ndarray,
        threshold: float = 1e-7,
        return_grad: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
        """
        Evaluate the unit-flux ePSF across all sources simultaneously on a cutout pixel grid.

        Uses prefiltered spline evaluation (no radius truncation beyond the model's full
        data bounds and ``threshold`` clipping) and optionally computes exact analytical
        spatial partial derivatives ``(dPSF/drow, dPSF/dcol)``.
        """
        centers_r = np.asarray(centers_row, dtype=np.float64)
        centers_c = np.asarray(centers_col, dtype=np.float64)
        dx_all = gx_flat[None, :] - centers_c[:, None]
        dy_all = gy_flat[None, :] - centers_r[:, None]

        nsrc, npix = dx_all.shape
        vals = np.zeros((nsrc, npix), dtype=np.float64)
        grad_r: Optional[np.ndarray] = None
        grad_c: Optional[np.ndarray] = None

        if self._has_fast_spline and self._spline_coeffs is not None:
            ox, oy = self._spline_origin
            osx, osy = self._spline_oversampling
            ny_d, nx_d = self._spline_shape
            xi = ox + dx_all * osx
            yi = oy + dy_all * osy
            inb = (
                (xi >= 0.0)
                & (xi <= float(nx_d - 1))
                & (yi >= 0.0)
                & (yi <= float(ny_d - 1))
            )
            if np.any(inb):
                xi_inb = xi[inb]
                yi_inb = yi[inb]
                if return_grad and self._spline_order == 3 and self._spline_pad is not None:
                    v_inb, gr_inb, gc_inb = self._eval_cubic_bspline_with_grad(
                        xi_inb, yi_inb
                    )
                    vals[inb] = v_inb
                    grad_r = np.zeros((nsrc, npix), dtype=np.float64)
                    grad_c = np.zeros((nsrc, npix), dtype=np.float64)
                    grad_r[inb] = gr_inb
                    grad_c[inb] = gc_inb
                else:
                    vals[inb] = map_coordinates(
                        self._spline_coeffs,
                        [yi_inb, xi_inb],
                        order=self._spline_order,
                        mode="nearest",
                        prefilter=False,
                    )
                    if return_grad:
                        grad_r = np.zeros((nsrc, npix), dtype=np.float64)
                        grad_c = np.zeros((nsrc, npix), dtype=np.float64)
                        grad_c[inb] = (
                            self.epsf.interpolator(xi_inb, yi_inb, dx=1, dy=0, grid=False)
                            * osx
                        )
                        grad_r[inb] = (
                            self.epsf.interpolator(xi_inb, yi_inb, dx=0, dy=1, grid=False)
                            * osy
                        )
            elif return_grad:
                grad_r = np.zeros((nsrc, npix), dtype=np.float64)
                grad_c = np.zeros((nsrc, npix), dtype=np.float64)
        else:
            vals = np.nan_to_num(
                np.asarray(
                    self.epsf.evaluate(dx_all, dy_all, flux=1.0, x_0=0.0, y_0=0.0),
                    dtype=np.float64,
                ),
                nan=0.0,
            )

        if threshold > 0 and vals.size > 0:
            max_v = np.max(vals, axis=1, keepdims=True)
            zero_mask = (max_v <= 0.0) | (vals < (threshold * max_v))
            vals[zero_mask] = 0.0
            if grad_r is not None and grad_c is not None:
                grad_r[zero_mask] = 0.0
                grad_c[zero_mask] = 0.0

        if return_grad:
            return vals, grad_r, grad_c
        return vals

    def _eval_cubic_bspline_with_grad(
        self, xi: np.ndarray, yi: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fused separable uniform cubic B-spline evaluator returning
        ``(values, dval/drow, dval/dcol)`` in a single pass over padded spline
        coefficients.
        """
        pad_c = self._spline_pad
        ny_d, nx_d = self._spline_shape
        osx, osy = self._spline_oversampling

        ix = np.minimum(np.floor(xi).astype(np.intp), max(nx_d - 2, 0))
        iy = np.minimum(np.floor(yi).astype(np.intp), max(ny_d - 2, 0))
        tx = xi - ix
        ty = yi - iy

        omx = 1.0 - tx
        omy = 1.0 - ty
        wx0 = (1.0 / 6.0) * omx * omx * omx
        wx1 = (2.0 / 3.0) - 0.5 * tx * tx * (2.0 - tx)
        wx2 = (1.0 / 6.0) * (1.0 + 3.0 * tx * (1.0 + tx * omx))
        wx3 = (1.0 / 6.0) * tx * tx * tx

        wy0 = (1.0 / 6.0) * omy * omy * omy
        wy1 = (2.0 / 3.0) - 0.5 * ty * ty * (2.0 - ty)
        wy2 = (1.0 / 6.0) * (1.0 + 3.0 * ty * (1.0 + ty * omy))
        wy3 = (1.0 / 6.0) * ty * ty * ty

        dwx0 = -0.5 * omx * omx
        dwx1 = tx * (1.5 * tx - 2.0)
        dwx2 = 0.5 * (1.0 + tx * (2.0 - 3.0 * tx))
        dwx3 = 0.5 * tx * tx

        dwy0 = -0.5 * omy * omy
        dwy1 = ty * (1.5 * ty - 2.0)
        dwy2 = 0.5 * (1.0 + ty * (2.0 - 3.0 * ty))
        dwy3 = 0.5 * ty * ty

        ix0 = ix + 1
        iy0 = iy + 1
        ix1 = ix0 + 1
        ix2 = ix0 + 2
        ix3 = ix0 + 3

        r0, r1, r2, r3 = iy0, iy0 + 1, iy0 + 2, iy0 + 3
        c00, c01, c02, c03 = pad_c[r0, ix0], pad_c[r0, ix1], pad_c[r0, ix2], pad_c[r0, ix3]
        c10, c11, c12, c13 = pad_c[r1, ix0], pad_c[r1, ix1], pad_c[r1, ix2], pad_c[r1, ix3]
        c20, c21, c22, c23 = pad_c[r2, ix0], pad_c[r2, ix1], pad_c[r2, ix2], pad_c[r2, ix3]
        c30, c31, c32, c33 = pad_c[r3, ix0], pad_c[r3, ix1], pad_c[r3, ix2], pad_c[r3, ix3]

        vy0 = wx0 * c00 + wx1 * c01 + wx2 * c02 + wx3 * c03
        vy1 = wx0 * c10 + wx1 * c11 + wx2 * c12 + wx3 * c13
        vy2 = wx0 * c20 + wx1 * c21 + wx2 * c22 + wx3 * c23
        vy3 = wx0 * c30 + wx1 * c31 + wx2 * c32 + wx3 * c33

        dvy0 = dwx0 * c00 + dwx1 * c01 + dwx2 * c02 + dwx3 * c03
        dvy1 = dwx0 * c10 + dwx1 * c11 + dwx2 * c12 + dwx3 * c13
        dvy2 = dwx0 * c20 + dwx1 * c21 + dwx2 * c22 + dwx3 * c23
        dvy3 = dwx0 * c30 + dwx1 * c31 + dwx2 * c32 + dwx3 * c33

        val = wy0 * vy0 + wy1 * vy1 + wy2 * vy2 + wy3 * vy3
        grad_c = (wy0 * dvy0 + wy1 * dvy1 + wy2 * dvy2 + wy3 * dvy3) * osx
        grad_r = (dwy0 * vy0 + dwy1 * vy1 + dwy2 * vy2 + dwy3 * vy3) * osy
        return val, grad_r, grad_c
