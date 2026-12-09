"""Collection of utility functions"""

import datetime
import logging
import os
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time
from astropy.visualization import simple_norm
from matplotlib import animation, colors, patches
from patsy import dmatrix
from scipy import linalg as scipy_linalg
from scipy import optimize, sparse
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

from . import PACKAGEDIR, __version__

log = logging.getLogger(__name__)

warnings.simplefilter("ignore", sparse.SparseEfficiencyWarning)


def _make_A_polar(
    phi: npt.ArrayLike,
    r: npt.ArrayLike,
    cut_r: float = 6,
    rmin: float = 1,
    rmax: float = 18,
    n_r_knots: int = 12,
    n_phi_knots: int = 15,
) -> sparse.spmatrix:
    """
    Creates a design matrix (DM) in polar coordinates (r, phi). It will enforce r-only
    dependency within `cut_r` radius. This is useful when less data points are available
    near the center.

    Parameters
    ----------
    phi : np.ndarray
        Array of angle (phi) values in polar coordinates. Must have values in the
        [-pi, pi] range.
    r : np.ndarray
        Array of radii values in polar coordinates.
    cut_r : float
        Radius (units consistent with `r`) whitin the DM only has radius dependency
        and not angle.
    rmin : float
        Radius where the DM starts.
    rmax : float
        Radius where the DM ends.
    n_r_knots : int
        Number of knots used for the spline in radius.
    n_phi_knots : int
        Number of knots used for the spline in angle.
    Returns
    -------
    X : sparse CSR matrix
        A DM with bspline basis in polar coordinates.
    """
    # create the spline bases for radius and angle
    phi_spline = sparse.csr_matrix(wrapped_spline(phi, order=3, nknots=n_phi_knots).T)
    r_knots = np.linspace(rmin**0.5, rmax**0.5, n_r_knots) ** 2
    cut_r_int = np.where(r_knots <= cut_r)[0].max()
    r_spline = sparse.csr_matrix(
        np.asarray(
            dmatrix(
                "bs(x, knots=knots, degree=3, include_intercept=True)",
                {"x": list(np.hstack([r, rmin, rmax])), "knots": r_knots},
            )
        )
    )[:-2]

    # build full desing matrix
    X = sparse.hstack(
        [phi_spline.multiply(r_spline[:, idx]) for idx in range(r_spline.shape[1])],
        format="csr",
    )
    # find and remove the angle dependency for all basis for radius < 6
    cut = np.arange(0, phi_spline.shape[1] * cut_r_int)
    a = list(set(np.arange(X.shape[1])) - set(cut))
    X1 = sparse.hstack(
        [X[:, a], r_spline[:, 1:cut_r_int], sparse.csr_matrix(np.ones(X.shape[0])).T],
        format="csr",
    )
    return X1


def spline1d(
    x: npt.ArrayLike, knots: npt.ArrayLike, degree: int = 3, include_knots: bool = False
) -> sparse.spmatrix:
    """
    Make a bspline design matrix (DM) for 1D variable `x`.

    Parameters
    ----------
    x : np.ndarray
        Array of values to create the DM.
    knots : np.ndarray
        Array of knots to be used in the DM.
    degree : int
        Degree of the spline, default is 3.
    include_knots : boolean
        Include or not the knots in the `x` vector, this forces knots in case
        out of bound values.

    Returns
    -------
    X : sparse CSR matrix
        A DM with bspline basis for vector `x`.
    """
    if include_knots:
        x = np.hstack([knots.min(), x, knots.max()])
    X = sparse.csr_matrix(
        np.asarray(
            dmatrix(
                "bs(x, knots=knots, degree=degree, include_intercept=True)",
                {"x": list(x), "knots": knots, "degree": degree},
            )
        )
    )
    if include_knots:
        X = X[1:-1]
        x = x[1:-1]
    if not X.shape[0] == x.shape[0]:
        raise ValueError("`patsy` has made the wrong matrix.")
    X = X[:, np.asarray(X.sum(axis=0) != 0)[0]]
    return X


def _make_A_cartesian(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    n_knots: int = 10,
    radius: Optional[float] = None,
    degree: int = 3,
    knot_spacing_type: str = "sqrt",
) -> sparse.spmatrix:
    """
    Creates a design matrix (DM) in Cartersian coordinates (r, phi).

    Parameters
    ----------
    x : np.ndarray
        Array of x values in Cartersian coordinates.
    y : np.ndarray
        Array of y values in Cartersian coordinates.
    n_knots : int
        Number of knots used for the spline.
    radius : float
        Distance from 0 to the furthes knot.
    knot_spacing_type : string
        Type of spacing betwen knots, options are "linear" or "sqrt".
    degree : int
        Degree of the spline, default is 3.

    Returns
    -------
    X : sparse CSR matrix
        A DM with bspline basis in Cartersian coordinates.
    """
    # Must be odd
    n_odd_knots = n_knots if n_knots % 2 == 1 else n_knots + 1
    if radius is not None:
        if knot_spacing_type == "sqrt":
            x_knots = np.linspace(-np.sqrt(radius), np.sqrt(radius), n_odd_knots)
            x_knots = np.sign(x_knots) * x_knots**2
            y_knots = np.linspace(-np.sqrt(radius), np.sqrt(radius), n_odd_knots)
            y_knots = np.sign(y_knots) * y_knots**2
        else:
            x_knots = np.linspace(-radius, radius, n_odd_knots)
            y_knots = np.linspace(-radius, radius, n_odd_knots)
    else:
        x_knots = np.linspace(*np.percentile(x, [0, 100]), n_odd_knots)
        y_knots = np.linspace(*np.percentile(y, [0, 100]), n_odd_knots)

    x_spline = spline1d(x, knots=x_knots, degree=degree, include_knots=True)
    y_spline = spline1d(y, knots=y_knots, degree=degree, include_knots=True)

    x_spline = x_spline[:, np.asarray(x_spline.sum(axis=0))[0] != 0]
    y_spline = y_spline[:, np.asarray(y_spline.sum(axis=0))[0] != 0]
    X = sparse.hstack(
        [x_spline.multiply(y_spline[:, idx]) for idx in range(y_spline.shape[1])],
        format="csr",
    )
    return X


def wrapped_spline(
    input_vector: npt.ArrayLike, order: int = 2, nknots: int = 10
) -> np.ndarray:
    """
    Creates a vector of folded-spline basis according to the input data. This is meant
    to be used to build the basis vectors for periodic data, like the angle in polar
    coordinates.

    Parameters
    ----------
    input_vector : numpy.ndarray
        Input data to create basis, angle values MUST BE BETWEEN -PI and PI.
    order : int
        Order of the spline basis
    nknots : int
         Number of knots for the splines

    Returns
    -------
    folded_basis : numpy.ndarray
        Array of folded-spline basis
    """

    if not ((input_vector >= -np.pi) & (input_vector <= np.pi)).all():
        raise ValueError("Must be between -pi and pi")
    x = np.copy(input_vector)
    x1 = np.hstack([x, x + np.pi * 2])
    nt = (nknots * 2) + 1

    t = np.linspace(-np.pi, 3 * np.pi, nt)
    dt = np.median(np.diff(t))
    # Zeroth order basis
    basis = np.asarray(
        [
            ((x1 >= t[idx]) & (x1 < t[idx + 1])).astype(float)
            for idx in range(len(t) - 1)
        ]
    )
    # Higher order basis
    for order in np.arange(1, 4):
        basis_1 = []
        for idx in range(len(t) - 1):
            a = ((x1 - t[idx]) / (dt * order)) * basis[idx]

            if (idx + order + 1) < (nt - 1):
                b = (-(x1 - t[(idx + order + 1)]) / (dt * order)) * basis[
                    (idx + 1) % (nt - 1)
                ]
            else:
                b = np.zeros(len(x1))
            basis_1.append(a + b)
        basis = np.vstack(basis_1)

    folded_basis = np.copy(basis)[: nt // 2, : len(x)]
    for idx in np.arange(-order, 0):
        folded_basis[idx, :] += np.copy(basis)[nt // 2 + idx, len(x) :]
    return folded_basis


def solve_linear_model(
    A: Union[npt.ArrayLike, sparse.spmatrix],
    y: npt.ArrayLike,
    y_err: Optional[npt.ArrayLike] = None,
    prior_mu: Optional[float] = None,
    prior_sigma: Optional[float] = None,
    k: Optional[npt.ArrayLike] = None,
    errors: bool = False,
    nnls: bool = False,
    method: str = "cholesky",
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Solves a linear model with design matrix A and observations y:
        Aw = y
    return the solutions w for the system assuming Gaussian priors.
    Alternatively the observation errors, priors, and a boolean mask for the
    observations (row axis) can be provided.

    Adapted from Luger, Foreman-Mackey & Hogg, 2017
    (https://ui.adsabs.harvard.edu/abs/2017RNAAS...1....7L/abstract)

    Parameters
    ----------
    A: numpy ndarray or scipy sparce csr matrix
        Desging matrix with solution basis
        shape n_observations x n_basis
    y: numpy ndarray
        Observations
        shape n_observations
    y_err: numpy ndarray, optional
        Observation errors
        shape n_observations
    prior_mu: float, optional
        Mean of Gaussian prior values for the weights (w)
    prior_sigma: float, optional
        Standard deviation of Gaussian prior values for the weights (w)
    k: boolean, numpy ndarray, optional
        Mask that sets the observations to be used to solve the system
        shape n_observations
    errors: boolean
        Whether to return error estimates of the best fitting weights
    nnls: boolean, optional
        Whether to use non-negative least squares
    method: str, optional
        Linear solver method to use: 'cholesky' (default, fast for SPD systems)
        or 'lu' (standard LU decomposition via np.linalg.solve). If Cholesky
        fails due to ill-conditioning, it will automatically fall back to LU.

    Returns
    -------
    w: numpy ndarray
        Array with the estimations for the weights
        shape n_basis
    werrs: numpy ndarray
        Array with the error estimations for the weights, returned if `error` is True
        shape n_basis
    """
    if k is None:
        k = np.ones(len(y), dtype=bool)

    if y_err is not None:
        sigma_w_inv = A[k].T.dot(A[k].multiply(1 / y_err[k, None] ** 2))
        B = A[k].T.dot((y[k] / y_err[k] ** 2))
    else:
        sigma_w_inv = A[k].T.dot(A[k])
        B = A[k].T.dot(y[k])

    if prior_mu is not None and prior_sigma is not None:
        sigma_w_inv += np.diag(1 / prior_sigma**2)
        B += prior_mu / prior_sigma**2

    if isinstance(sigma_w_inv, (sparse.csr_matrix, sparse.csc_matrix)):
        sigma_w_inv = sigma_w_inv.toarray()
    if isinstance(sigma_w_inv, np.matrix):
        sigma_w_inv = np.asarray(sigma_w_inv)

    if nnls:
        w, _ = optimize.nnls(
            sigma_w_inv,
            B,
        )
        if errors is True:
            w_err = np.linalg.inv(sigma_w_inv).diagonal() ** 0.5
            return w, w_err
        return w

    return solve_normal_equations(
        sigma_w_inv=sigma_w_inv,
        rhs=B,
        errors=errors,
        method=method,
    )


def solve_normal_equations(
    sigma_w_inv: np.ndarray,
    rhs: np.ndarray,
    errors: bool = False,
    method: str = "cholesky",
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Solve the symmetric normal-equation system ``sigma_w_inv @ w = rhs``.

    Parameters
    ----------
    sigma_w_inv : np.ndarray
        Symmetric information / Gram matrix of shape ``(n_basis, n_basis)``.
    rhs : np.ndarray
        Right-hand side vector of shape ``(n_basis,)``.
    errors : bool, optional
        If True, also return standard error estimates ``sqrt(diag(inv(sigma_w_inv)))``.
    method : str, optional
        Linear solver method: ``'cholesky'`` (default, with automatic LU fallback
        on non-positive-definite matrices) or ``'lu'``.

    Returns
    -------
    w : np.ndarray
        Best-fit weights of shape ``(n_basis,)``.
    w_err : np.ndarray, optional
        1-sigma uncertainties returned when ``errors=True``.
    """
    if method == "cholesky":
        try:
            c, low = scipy_linalg.cho_factor(sigma_w_inv, lower=True, check_finite=False)
            w = scipy_linalg.cho_solve((c, low), rhs, check_finite=False)
            if errors is True:
                n_dim = sigma_w_inv.shape[0]
                L_inv = scipy_linalg.solve_triangular(
                    c, np.eye(n_dim), lower=True, check_finite=False
                )
                diag_var = np.sum(L_inv**2, axis=0)
                w_err = np.sqrt(np.maximum(diag_var, 0.0))
                return w, w_err
            return w
        except (scipy_linalg.LinAlgError, np.linalg.LinAlgError, ValueError):
            w = np.linalg.solve(sigma_w_inv, rhs)
            if errors is True:
                diag_var = np.linalg.inv(sigma_w_inv).diagonal()
                w_err = np.sqrt(np.maximum(diag_var, 0.0))
                return w, w_err
            return w
    elif method == "lu":
        w = np.linalg.solve(sigma_w_inv, rhs)
        if errors is True:
            diag_var = np.linalg.inv(sigma_w_inv).diagonal()
            w_err = np.sqrt(np.maximum(diag_var, 0.0))
            return w, w_err
        return w
    else:
        raise ValueError(f"Unknown solver method '{method}', expected 'cholesky' or 'lu'")


def solve_dense_linear_model(
    A: npt.ArrayLike,
    y: npt.ArrayLike,
    y_err: Optional[npt.ArrayLike] = None,
    inv_var: Optional[npt.ArrayLike] = None,
    prior_mu: Optional[float] = None,
    prior_sigma: Optional[float] = None,
    k: Optional[npt.ArrayLike] = None,
    errors: bool = False,
    method: str = "cholesky",
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Fast BLAS dense weighted least-squares solver matching :func:`solve_linear_model`.

    Uses dense matrix multiplication (``dgemm``) rather than sparse indexing/CSR
    products, making it substantially faster on compact cutout design matrices.

    Parameters
    ----------
    A : array_like
        Dense design matrix of shape ``(n_observations, n_basis)``.
    y : array_like
        Observations vector of shape ``(n_observations,)``.
    y_err : array_like, optional
        1-sigma observation uncertainties of shape ``(n_observations,)``.
        Ignored if ``inv_var`` is provided.
    inv_var : array_like, optional
        Precomputed inverse variance weights ``(1 / y_err**2)`` masked to 0 on
        excluded observations, shape ``(n_observations,)``.
    prior_mu : float, optional
        Gaussian prior mean applied identically across weights.
    prior_sigma : float, optional
        Gaussian prior standard deviation.
    k : array_like of bool, optional
        Boolean observation mask of shape ``(n_observations,)``.
    errors : bool, optional
        Whether to return parameter uncertainties alongside weights.
    method : str, optional
        ``'cholesky'`` (default) or ``'lu'``.

    Returns
    -------
    w : np.ndarray
        Fitted parameter weights of shape ``(n_basis,)``.
    w_err : np.ndarray, optional
        Parameter 1-sigma uncertainties when ``errors=True``.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if k is not None:
        mask = np.asarray(k, dtype=bool)
        A_arr = A_arr[mask]
        y_arr = y_arr[mask]
        if inv_var is not None:
            w_obs = np.asarray(inv_var, dtype=np.float64)[mask]
        elif y_err is not None:
            y_err_k = np.asarray(y_err, dtype=np.float64)[mask]
            w_obs = 1.0 / (y_err_k**2)
        else:
            w_obs = None
    else:
        if inv_var is not None:
            w_obs = np.asarray(inv_var, dtype=np.float64)
        elif y_err is not None:
            w_obs = 1.0 / (np.asarray(y_err, dtype=np.float64) ** 2)
        else:
            w_obs = None

    A_T = A_arr.T
    if w_obs is not None:
        Aw = A_T * w_obs[None, :]
        sigma_w_inv = Aw @ A_arr
        rhs = Aw @ y_arr
    else:
        sigma_w_inv = A_T @ A_arr
        rhs = A_T @ y_arr

    if prior_mu is not None and prior_sigma is not None:
        inv_p2 = 1.0 / (float(prior_sigma) ** 2)
        sigma_w_inv = sigma_w_inv.copy()
        sigma_w_inv[np.diag_indices_from(sigma_w_inv)] += inv_p2
        rhs = rhs + float(prior_mu) * inv_p2

    return solve_normal_equations(
        sigma_w_inv=sigma_w_inv,
        rhs=rhs,
        errors=errors,
        method=method,
    )


def solve_dense_linear_model_blocked(
    A_var_T: np.ndarray,
    y_safe: np.ndarray,
    inv_var: np.ndarray,
    B_T: Optional[np.ndarray] = None,
    B_gram: Optional[np.ndarray] = None,
    B_rhs: Optional[np.ndarray] = None,
    errors: bool = True,
    method: str = "cholesky",
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Solve weighted least squares for a composite basis ``[A_var; B]^T w = y``, reusing
    a precomputed Gram block ``B_gram = (B_T * inv_var) @ B_T.T`` and ``B_rhs`` for
    invariant basis rows (such as frame-constant background spline knots).

    All inputs are assumed already sanitized (``inv_var == 0`` and ``y_safe == 0``
    on masked-out pixels) to avoid per-iteration boolean slicing allocations.
    """
    Aw_var = A_var_T * inv_var[None, :]
    G_aa = Aw_var @ A_var_T.T
    rhs_a = Aw_var @ y_safe

    if B_T is not None and B_T.shape[0] > 0:
        if B_gram is None or B_rhs is None:
            Bw = B_T * inv_var[None, :]
            B_gram = Bw @ B_T.T
            B_rhs = Bw @ y_safe
        G_ab = Aw_var @ B_T.T
        n_a = G_aa.shape[0]
        n_b = B_gram.shape[0]
        sigma_w_inv = np.empty((n_a + n_b, n_a + n_b), dtype=np.float64)
        sigma_w_inv[:n_a, :n_a] = G_aa
        sigma_w_inv[:n_a, n_a:] = G_ab
        sigma_w_inv[n_a:, :n_a] = G_ab.T
        sigma_w_inv[n_a:, n_a:] = B_gram
        rhs = np.concatenate([rhs_a, B_rhs])
    else:
        sigma_w_inv = G_aa
        rhs = rhs_a

    return solve_normal_equations(
        sigma_w_inv=sigma_w_inv,
        rhs=rhs,
        errors=errors,
        method=method,
    )


def sparse_lessthan(
    arr: sparse.spmatrix, limit: Union[float, npt.ArrayLike]
) -> sparse.spmatrix:
    """
    Compute less than operation on sparse array by evaluating only non-zero values
    and reconstructing the sparse array. This function return a sparse array, which is
    crutial to keep operating large matrices.

    Notes: when doing `x < a` for a sparse array `x` and `a > 0` it effectively compares
    all zero and non-zero values. Then we get a dense boolean array with `True` where
    the condition is met but also `True` where the sparse array was zero.
    To avoid this we evaluate the condition only for non-zero values in the sparse
    array and later reconstruct the sparse array with the right shape and content.
    When `x` is a [N * M] matrix and `a` is [N] array, and we want to evaluate the
    condition per row, we need to iterate over rows to perform the evaluation and then
    reconstruct the masked sparse array.

    Parameters
    ----------
    arr : scipy.sparse
        Sparse array to be masked, is a 2D matrix.
    limit : float, numpy.array
        Upper limit to evaluate less than. If float will do `arr < limit`. If array,
        shape has to match first dimension of `arr` to do `arr < limi[:, None]`` and
        evaluate the condition per row.

    Returns
    -------
    masked_arr : scipy.sparse.csr_matrix
        Sparse array after less than evaluation.
    """
    nonz_idx = arr.nonzero()
    # apply condition for each row
    if isinstance(limit, np.ndarray) and limit.shape[0] == arr.shape[0]:
        mask = [arr[s].data < limit[s] for s in set(nonz_idx[0])]
        # flatten mask
        mask = [x for sub in mask for x in sub]
    else:
        mask = arr.data < limit
    # reconstruct sparse array
    masked_arr = sparse.csr_matrix(
        (arr.data[mask], (nonz_idx[0][mask], nonz_idx[1][mask])),
        shape=arr.shape,
    ).astype(bool)
    return masked_arr


def _combine_A(
    A: sparse.spmatrix,
    poscorr: Optional[List[np.ndarray]] = None,
    time: Optional[npt.ArrayLike] = None,
) -> sparse.spmatrix:
    """
    Combines a design matrix A (cartesian) with a time corrector type.
    If poscorr is provided, A will be combined with both axis of the pos corr as a
    1st degree polynomial.
    If time is provided, A will be combined with the time values as a 3rd degree
    polynomialin time.

    Parameters
    ----------
    A : sparse.csr_matrix
        A sparse design matix in of cartesian coordinates created with _make_A_cartesian
    poscorr : list
        A list of pos_corr arrays for axis 1 and 2
    time : numpy.array
        An array with time values
    """
    if poscorr:
        # Cartesian spline with poscor dependence
        A2 = sparse.hstack(
            [
                A,
                A.multiply(poscorr[0].ravel()[:, None]),
                A.multiply(poscorr[1].ravel()[:, None]),
                A.multiply((poscorr[0] * poscorr[1]).ravel()[:, None]),
            ],
            format="csr",
        )
        return A2
    elif time is not None:
        # Cartesian spline with time dependence
        A2 = sparse.hstack(
            [
                A,
                A.multiply(time.ravel()[:, None]),
                A.multiply(time.ravel()[:, None] ** 2),
                A.multiply(time.ravel()[:, None] ** 3),
            ],
            format="csr",
        )
        return A2


def threshold_bin(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    z: npt.ArrayLike,
    z_err: Optional[npt.ArrayLike] = None,
    abs_thresh: int = 10,
    bins: int = 15,
    statistic: Callable = np.nanmedian,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Function to bin 2D data and compute array statistic based on density.
    This function inputs 2D coordinates, e.g. `X` and `Y` locations, and a number value
    `Z` for each point in the 2D space. It bins the 2D spatial data to then compute
    a `statistic`, e.g. median, on the Z value based on bin members. The `statistic`
    is computed only for bins with more than `abs_thresh` members. It preserves data
    when the number of bin memebers is lower than `abs_thresh`.

    Parameters
    ----------
    x : numpy.ndarray
        Data array with spatial coordinate 1.
    y : numpy.ndarray
        Data array with spatial coordinate 2.
    z : numpy.ndarray
        Data array with the number values for each (X, Y) point.
    z_err : numpy.ndarray
        Array with errors values for z.
    abs_thresh : int
        Absolute threshold is the number of bib members to compute the statistic,
        otherwise data will be preserved.
    bins : int or list of ints
        Number of bins. If int, both axis will have same number of bins. If list, number
        of bins for first (x) and second (y) dimension.
    statistic : callable()
        The statistic as a callable function that will be use in each bin.
        Default is `numpy.nanmedian`.

    Returns
    -------
    bin_map : numpy.ndarray
        2D histogram values
    new_x : numpy.ndarray
        Binned X data.
    new_y : numpy.ndarray
        Binned Y data.
    new_z : numpy.ndarray
        Binned Z data.
    new_z_err : numpy.ndarray
        BInned Z_err data if errors were provided. If no, inverse of the number of
        bin members are returned as weights.
    """
    if bins < 2 or bins > len(x):
        raise ValueError(
            "Number of bins is negative or higher than number of points in (x, y, z)"
        )
    if abs_thresh < 1:
        raise ValueError(
            "Absolute threshold is 0 or negative, please input a value > 0"
        )
    if isinstance(bins, int):
        bins = [bins, bins]

    xedges = np.linspace(np.nanmin(x), np.nanmax(x), num=bins[0] + 1)
    yedges = np.linspace(np.nanmin(y), np.nanmax(y), num=bins[1] + 1)
    bin_mask = np.zeros_like(z, dtype=bool)
    new_x, new_y, new_z, new_z_err, bin_map = [], [], [], [], []

    for j in range(1, len(xedges)):
        for k in range(1, len(yedges)):
            idx = np.where(
                (x >= xedges[j - 1])
                & (x < xedges[j])
                & (y >= yedges[k - 1])
                & (y < yedges[k])
            )[0]
            if len(idx) >= abs_thresh:
                bin_mask[idx] = True
                # we agregate bin memebers
                new_x.append((xedges[j - 1] + xedges[j]) / 2)
                new_y.append((yedges[k - 1] + yedges[k]) / 2)
                new_z.append(statistic(z[idx]))
                bin_map.append(len(idx))
                if isinstance(z_err, np.ndarray):
                    # agregate errors if provided and sccale by bin member number
                    new_z_err.append(np.sqrt(np.nansum(z_err[idx] ** 2)) / len(idx))

    # adding non-binned datapoints
    new_x.append(x[~bin_mask])
    new_y.append(y[~bin_mask])
    new_z.append(z[~bin_mask])
    bin_map.append(np.ones_like(z)[~bin_mask])

    if isinstance(z_err, np.ndarray):
        # keep original z errors if provided
        new_z_err.append(z_err[~bin_mask])
    else:
        new_z_err = 1 / np.hstack(bin_map)

    return (
        np.hstack(bin_map),
        np.hstack(new_x),
        np.hstack(new_y),
        np.hstack(new_z),
        np.hstack(new_z_err),
    )


def get_breaks(time: npt.ArrayLike, include_ext: bool = False) -> np.ndarray:
    """
    Finds discontinuity in the time array and return the break indexes.

    Parameters
    ----------
    time : numpy.ndarray
        Array with time values

    Returns
    -------
    splits : numpy.ndarray
        An array of indexes with the break positions
    """
    dts = np.diff(time)
    if include_ext:
        return np.hstack([0, np.where(dts > 5 * np.median(dts))[0] + 1, len(time)])
    else:
        return np.where(dts > 5 * np.median(dts))[0] + 1


def gaussian_smooth(
    y: npt.ArrayLike,
    x: Optional[npt.ArrayLike] = None,
    do_segments: bool = False,
    filter_size: int = 13,
    mode: str = "mirror",
    breaks: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Applies a Gaussian smoothing to a curve.

    Parameters
    ----------
    y : numpy.ndarray or list of numpy.ndarray
        Arrays to be smoothen in the last axis
    x : numpy.ndarray
        Time array of same shape of `y` last axis used to find data discontinuity.
    filter_size : int
        Filter window size
    mode : str
        The `mode` parameter determines how the input array is extended
        beyond its boundaries. Options are {'reflect', 'constant', 'nearest', 'mirror',
        'wrap'}. Default is 'mirror'

    Returns
    -------
    y_smooth : numpy.ndarray
        Smooth array.
    """
    if isinstance(y, list):
        y = np.asarray(y)
    else:
        y = np.atleast_2d(y)

    if do_segments:
        if breaks is None and x is None:
            raise ValueError("Please provide `x` or `breaks` to have splits.")
        elif breaks is None and x is not None:
            splits = get_breaks(x, include_ext=True)
        else:
            splits = np.array(breaks)
        # find discontinuity in y according to x if provided
        if x is not None:
            grads = np.gradient(y, x, axis=1)
            # the 7-sigma here is hardcoded and found to work ok
            splits = np.unique(
                np.concatenate(
                    [splits, np.hstack([np.where(g > 7 * g.std())[0] for g in grads])]
                )
            )
    else:
        splits = [0, y.shape[-1]]

    y_smooth = []
    for i in range(1, len(splits)):
        y_smooth.append(
            gaussian_filter1d(
                y[:, splits[i - 1] : splits[i]],
                filter_size,
                mode=mode,
                axis=1,
            )
        )
    return np.hstack(y_smooth)


def bspline_smooth(
    y: npt.ArrayLike,
    x: Optional[npt.ArrayLike] = None,
    degree: int = 3,
    do_segments: bool = False,
    breaks: Optional[List[int]] = None,
    n_knots: int = 100,
) -> np.ndarray:
    """
    Applies a spline smoothing to a curve.

    Parameters
    ----------
    y : numpy.ndarray or list of numpy.ndarray
        Arrays to be smoothen in the last axis
    x : numpy.ndarray
        Optional. x array, as `y = f(x)`` used to find discontinuities in `f(x)`. If x
        is given then splits will be computed, if not `breaks` argument as to be provided.
    degree : int
        Degree of the spline fit, default is 3.
    do_segments : boolean
        Do the splines per segments with splits computed from data `x` or given in `breaks`.
    breaks : list of ints
        List of break indexes in `y`.
    n_knots : int
        Number of knots for the B-Spline. If `do_segments` is True, knots will be
        distributed in each segment.

    Returns
    -------
    y_smooth : numpy.ndarray
        Smooth array.
    """
    if isinstance(y, list):
        y = np.asarray(y)
    else:
        y = np.atleast_2d(y)

    if do_segments:
        if breaks is None and x is None:
            raise ValueError("Please provide `x` or `breaks` to have splits.")
        elif breaks is None and x is not None:
            splits = get_breaks(x)
        else:
            splits = np.array(breaks)
        # find discontinuity in y according to x if provided
        if x is not None:
            grads = np.gradient(y, x, axis=1)
            # the 7-sigma here is hardcoded and found to work ok
            splits = np.unique(
                np.concatenate(
                    [splits, np.hstack([np.where(g > 7 * g.std())[0] for g in grads])]
                )
            )
    else:
        splits = [0, y.shape[-1]]

    y_smooth = []
    v = np.arange(y.shape[-1])
    DM = spline1d(
        v, knots=np.linspace(v.min(), v.max(), n_knots), degree=degree
    ).toarray()
    # do segments
    arr_splits = np.array_split(np.arange(len(v)), splits)
    masks = np.asarray(
        [np.in1d(np.arange(len(v)), x1).astype(float) for x1 in arr_splits]
    ).T
    DM = np.hstack([DM[:, idx][:, None] * masks for idx in range(DM.shape[1])])

    prior_mu = np.zeros(DM.shape[1])
    prior_sigma = np.ones(DM.shape[1]) * 1e5
    # iterate over vectors in y
    for v in range(y.shape[0]):
        weights = solve_linear_model(
            DM,
            y[v],
            prior_mu=prior_mu,
            prior_sigma=prior_sigma,
        )
        y_smooth.append(DM.dot(weights))
    return np.array(y_smooth)


def _find_uncontaminated_pixels(mask: sparse.spmatrix) -> sparse.spmatrix:
    """
    creates a mask of shape nsources x npixels where targets are not contaminated.
    This mask is used to select pixels to build the PSF model.
    """

    new_mask = mask.multiply(np.asarray(mask.sum(axis=0) == 1)[0]).tocsr()
    new_mask.eliminate_zeros()
    return new_mask


def to_fits(
    data: dict, path: Optional[str] = None, overwrite: bool = False, **extra_data: Any
) -> "fits.HDUList":
    """Converts the light curve to a FITS file in the Kepler/TESS file format.

    The FITS file will be returned as a `~astropy.io.fits.HDUList` object.
    If a `path` is specified then the file will also be written to disk.

    Parameters
    ----------
    data : dict
        Lightcurve data, time, flux, and flux_err
    path : str or None
        Location where the FITS file will be written, which is optional.
    overwrite : bool
        Whether or not to overwrite the file, if `path` is set.
    extra_data : dict
        Extra keywords or columns to include in the FITS file.
        Arguments of type str, int, float, or bool will be stored as
        keywords in the primary header.
        Arguments of type np.array or list will be stored as columns
        in the first extension.

    Returns
    -------
    hdu : `~astropy.io.fits.HDUList`
        Returns an `~astropy.io.fits.HDUList` object.
    """
    typedir = {
        int: "J",
        str: "A",
        float: "D",
        bool: "L",
        np.int16: "J",
        np.int32: "K",
        np.float32: "E",
        np.float64: "D",
    }

    def _header_template(extension):
        """Returns a template `fits.Header` object for a given extension."""
        template_fn = os.path.join(
            PACKAGEDIR,
            "templates",
            f"lc-ext{extension}-header.txt",
        )
        return fits.Header.fromtextfile(template_fn)

    def _make_primary_hdu(extra_data=None):
        """Returns the primary extension (#0)."""
        if extra_data is None:
            extra_data = {}
        hdu = fits.PrimaryHDU()
        # Copy the default keywords from a template file from the MAST archive
        tmpl = _header_template(0)
        for kw in tmpl:
            hdu.header[kw] = (tmpl[kw], tmpl.comments[kw])

        # Override the defaults where necessary
        default = {
            "ORIGIN": "Unofficial data product",
            "DATE": datetime.datetime.now().strftime("%Y-%m-%d"),
            "CREATOR": "trexs-roman-lcs.to_fits",
            "PROCVER": str(__version__),
        }

        for kw in default:
            hdu.header["{}".format(kw).upper()] = default[kw]
            if default[kw] is None:
                log.info("Value for {} is None.".format(kw))

        for kw in extra_data:
            if isinstance(extra_data[kw], (str, float, int, bool, type(None), tuple)):
                hdu.header["{}".format(kw).upper()] = extra_data[kw]
                if extra_data[kw] is None:
                    log.info("Value for {} is None.".format(kw))
        return hdu

    def _make_lightcurve_extension(data, extra_data=None):
        """Create the 'LIGHTCURVE' extension (i.e. extension #1)."""
        # Turn the data arrays into fits columns and initialize the HDU
        if extra_data is None:
            extra_data = {}
        cols = []
        if "time" in data.keys():
            cols.append(
                fits.Column(
                    name="TIME",
                    format="D",
                    unit="d",
                    array=data["time"],
                )
            )
        if "flux" in data.keys():
            cols.append(
                fits.Column(
                    name="FLUX",
                    format="E",
                    unit="e-/s",
                    array=data["flux"],
                )
            )
        if "flux_err" in data.keys():
            cols.append(
                fits.Column(
                    name="FLUX_ERR",
                    format="E",
                    unit="e-/s",
                    array=data["flux_err"],
                )
            )
        if "cadenceno" in data.keys():
            cols.append(
                fits.Column(name="CADENCENO", format="J", array=data["cadenceno"])
            )
        if "quality" in data.keys():
            cols.append(fits.Column(name="QUALITY", format="J", array=data["quality"]))
        for kw in extra_data:
            if isinstance(extra_data[kw], (np.ndarray, list)):
                if "flux" in kw.lower():
                    unit = "e-/s"
                elif "ra" in kw.lower():
                    unit = "deg"
                elif "dec" in kw.lower():
                    unit = "deg"
                else:
                    unit = None
                cols.append(
                    fits.Column(
                        name="{}".format(kw).upper(),
                        format=typedir[extra_data[kw].dtype.type],
                        unit=unit,
                        array=extra_data[kw],
                    )
                )

        coldefs = fits.ColDefs(cols)
        hdu = fits.BinTableHDU.from_columns(coldefs)
        hdu.header["EXTNAME"] = "LIGHTCURVE"
        return hdu

    def _hdulist(data, **extra_data):
        """Returns an astropy.io.fits.HDUList object."""
        list_out = fits.HDUList(
            [
                _make_primary_hdu(extra_data=extra_data),
                _make_lightcurve_extension(data, extra_data=extra_data),
            ]
        )
        return list_out

    hdu = _hdulist(data, **extra_data)
    if path is not None:
        hdu.writeto(path, overwrite=overwrite, checksum=True)
    return hdu


def clean_blends_in_catalog(
    catalog: pd.DataFrame,
    blend_limit: float,
    filter: str = "F146",
) -> pd.DataFrame:
    """
    Cleans the catalog by removing sources withing `blend_limit`.

    Parameters
    ----------
    catalog : pd.DataFrame
        The input catalog DataFrame containing 'ra' and 'dec' columns.
    blend_limit : float
        The distance limit in arcseconds to consider a source as a blend.

    Returns
    -------
    pd.DataFrame
        A cleaned DataFrame with rows containing NaN in 'ra' or 'dec' removed.
    """
    log.info(f"Limiting blended sources to > {blend_limit} arcsec")
    cat = SkyCoord(ra=catalog.ra.values * u.degree, dec=catalog.dec.values * u.degree)
    idxc, idxcat, d2d, _ = cat.search_around_sky(cat, blend_limit * u.arcsec)
    idxc = idxc[d2d > 0]
    idxcat = idxcat[d2d > 0]
    d2d = d2d[d2d > 0]
    dropfaint = []
    for ls, rs in zip(idxc, idxcat):
        if catalog.loc[ls, filter] > catalog.loc[rs, filter]:
            dropfaint.append(ls)
        else:
            dropfaint.append(rs)
    dropfaint = np.unique(dropfaint)
    log.info(f"Dropping {len(dropfaint)} faint blended catalog")
    catalog.drop(dropfaint, axis=0, inplace=True)
    catalog.reset_index(drop=True, inplace=True)

    return catalog


def matrix_solve(model, data, data_err=None, power=2.0):
    A = model.T
    # A = np.array(model)[:,None].T
    x = data.ravel()[:, None]

    if data_err is not None:
        x_err = data_err.ravel()[:, None]
        A = 1.0 / x_err**power * A
        x = 1.0 / x_err**power * x

    w = np.linalg.solve(A.T.dot(A), A.T.dot(x))

    return w

def weighted_std(values, weights, ddof=0):
    """
    Calculates the weighted standard deviation for a population or a sample.

    Parameters:
    values (array_like): The data array.
    weights (array_like): The weights array, must be the same shape as values.
    ddof (int): Delta Degrees of Freedom.
                Use 0 for population standard deviation (default).
                Use 1 for sample standard deviation (Bessel's correction).

    Returns:
    float: The weighted standard deviation.
    """
    # Calculate the weighted mean
    weighted_mean = np.average(values, weights=weights)

    # Calculate the weighted variance components
    numerator = np.sum(weights * (values - weighted_mean) ** 2)
    sum_of_weights = np.sum(weights)

    if ddof == 0:
        # Population weighted standard deviation
        weighted_variance = numerator / sum_of_weights
    elif ddof == 1:
        # Sample weighted standard deviation (Bessel's correction)
        # Formula: sum(w * (x - mean)^2) / (sum(w) - 1) is not always correct.
        # The correct unbiased sample variance depends on the nature of weights.
        # A common approximation for reliability weights is:
        N = len(weights)
        if N <= 1:
            return np.nan  # Cannot calculate sample std with 1 or fewer observations
        weighted_variance = numerator / (sum_of_weights * (N / (N - 1)))
        # Note: A more standard statistical formula might be used depending on context.
    else:
        raise ValueError("ddof can only be 0 (population) or 1 (sample).")

    # Standard deviation is the square root of variance
    weighted_stdev = np.sqrt(weighted_variance)

    return weighted_stdev

def plot_img_aperture(
    img: np.ndarray,
    aperture_mask: Optional[np.ndarray] = None,
    cbar: bool = True,
    ax: Optional[plt.Axes] = None,
    corner: Tuple[int, int] = (0, 0),
    marker: Optional[Tuple[float, float]] = None,
    title: str = "",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cnorm: Optional[colors.Normalize] = None,
    cmap: str = "viridis",
):
    """
    Plots an image with an optional aperture mask.

    This function displays an image, optionally overlaying an aperture mask, and
    provides several customization options such as color scaling, title, and axis control.

    Parameters
    ----------
    img : 2D array
        The image data to be plotted, typically a 2D array or matrix representing pixel values.
    aperture_mask : 2D array, default=None
        A binary mask (same shape as `img`) indicating the aperture region to be overlaid on the image.
    cbar : bool, default=True
        Whether to display a color bar alongside the plot.
    ax : matplotlib.axes.Axes, default=None
        The axes object where the plot will be drawn. If not provided, a new axes will be created.
    corner : list of two ints, default=[0, 0]
        The (row, column) coordinates of the lower left corner of the image.
    marker : tuple of float, default=None
        The (row, column) coordinates at which to plot a marker in the figure.
        This can be used to plot the position of the moving object.
    title : str, default=""
        Title of the plot. If None, no title will be shown.
    vmin : float, optional, default=None
        Minimum value for color scale. If None, the 3%-percentile is used.
    vmax : float, optional, default=None
        Maximum value for color scale. If None, the 97%-percentile is used.
    cnorm : optional, default=None
        Color matplotlib normalization object (e.g. astropy.visualization.simple_norm). If provided,
        then `vmax` and `vmin` are not used.

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes object containing the plot.
    """

    # Initialise ax
    if ax is None:
        _, ax = plt.subplots()

    # Define the x and y axis tick labels when using plt.imshow() using `corner`
    # and the image shape
    extent = (
        corner[1] - 0.5,
        corner[1] + img.shape[1] - 0.5,
        corner[0] - 0.5,
        corner[0] + img.shape[0] - 0.5,
    )

    # Define vmin and vmax
    if vmin is None and vmax is None and cnorm is None:
        vmin, vmax = np.nanpercentile(img.ravel(), [3, 97])

    # Plot image, colorbar and marker
    im = ax.imshow(
        img,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        norm=cnorm,
        rasterized=True,
        origin="lower",
        extent=extent,
    )
    if cbar:
        plt.colorbar(im, ax=ax, location="right", shrink=0.8, label="Flux [DN/s]")
    if marker is not None:
        ax.scatter(marker[1], marker[0], marker="x", c="deeppink", alpha=1, s=50)

    ax.set_aspect("equal", "box")
    ax.set_title(title)

    # Plot aperture mask
    if aperture_mask is not None:
        row, col = np.mgrid[
            corner[0] : corner[0] + img.shape[0], corner[1] : corner[1] + img.shape[1]
        ]
        for i, pi in enumerate(row[:, 0]):
            for j, pj in enumerate(col[0, :]):
                if aperture_mask[i, j]:
                    # print("here")
                    rect = patches.Rectangle(
                        xy=(pj - 0.5, pi - 0.5),
                        width=1,
                        height=1,
                        color="deeppink",
                        fill=False,
                        # hatch="//",
                        alpha=0.8,
                    )
                    ax.add_patch(rect)

    ax.set_xlabel("Pixel Column")
    ax.set_ylabel("Pixel Row")

    return ax


def animate_cube(
    cube: np.ndarray,
    aperture_mask: Optional[np.ndarray] = None,
    corner: Union[Tuple, np.ndarray] = (0, 0),
    ephemeris: Optional[np.ndarray] = None,
    cadenceno: Optional[np.ndarray] = None,
    time: Optional[np.ndarray] = None,
    interval: int = 200,
    repeat_delay: int = 1000,
    step: int = 1,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    cnorm: bool = False,
    suptitle: str = "",
    cmap: str = "viridis",
):
    """
    Creates an animated visualization of a 3D image cube, with an optional aperture mask and
    other customization options.

    This function animates the slices of a 3D image cube, optionally overlaying an aperture mask,
    and provides controls for animation speed, title, and tracking information.

    Parameters
    ----------
    cube : 3D array
        A 3D array representing the image cube (e.g., a stack of 2D images over time).
    aperture_mask : 2D or 3D array, optional
        A binary mask (same shape or a 2D slice of `cube`) to overlay on each frame of the animation.
        If a 2D mask is passed, it will be repeated for all times.
    corner : list of two ints or 2D array, default=[0, 0]
        The (row, column) coordinates of the lower left corner of the image.
    ephemeris : 2D array, optional, default=None
        A 2D array of object positions (row, column) to be displayed on the plot.
        For proper display of object position, if `corner` is [0, 0] then `ephemeris` needs to be relative to `corner`.
        If `corner` is provided, `ephemeris` needs to be absolute.
        If None, no tracking information is shown.
    cadenceno : int, optional, default=None
        The cadence number of the frames, used for information display.
    time : array-like, optional, default=None
        Array of time values corresponding to the slices in the cube.
    interval : int, default=200
        The time interval (in milliseconds) between each frame of the animation.
    repeat_delay : int, default=1000
        The time delay (in milliseconds) before the animation restarts once it finishes.
    step : int
        Spacing between frames, i.e. plot every nth frame.
    vmin : float, optional, default=None
        Minimum value for color scale. If None, the 3%-percentile is used.
    vmax : float, optional, default=None
        Maximum value for color scale. If None, the 97%-percentile is used.
    cnorm : optional, default=False
        Whether to use asinh color normalization (from astropy.visualization.simple_norm).
        This can be useful for cases when the moving object is too faint compared to other
        features in the background. If provided, then `vmax` and `vmin` are not used.
    suptitle : str, optional, default=""
        A string to be used as the super title of the animation.
        It can be used to provide additional context or information about the animated data,
        for example the target name or observing sector/camera/ccd.

    Returns
    -------
    ani : matplotlib.animation.FuncAnimation
        The animation object that can be displayed or saved.
    """

    # Initialise figure and set title
    fig, ax = plt.subplots()
    fig.suptitle(suptitle)

    if aperture_mask is None:
        aperture_mask = np.repeat([None], len(cube), axis=0)
    # If aperture_mask is 2D, repeat for all times.
    elif aperture_mask.shape == cube.shape[1:]:
        aperture_mask = np.repeat([aperture_mask], len(cube), axis=0)

    if ephemeris is None:
        ephemeris = np.repeat([None], len(cube), axis=0)
    if cadenceno is None:
        cadenceno = np.repeat([None], len(cube), axis=0)
    if time is None:
        time = np.repeat([None], len(cube), axis=0)

    if cnorm:
        norm = simple_norm(cube.ravel(), "asinh", percent=98)
    elif vmin is None and vmax is None:
        # Ignore warning that arises from all NaN values.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="All-NaN slice encountered", category=RuntimeWarning
            )
            vmin, vmax = np.nanpercentile(cube, [3, 97])

    # If corner is list of two ints, repeat for all times.
    if len(corner) == 2:
        corner = np.repeat([corner], len(cube), axis=0)

    # Plot first image in cube.
    nt = 0
    ax = plot_img_aperture(
        cube[nt],
        aperture_mask=aperture_mask[nt],
        cbar=True,
        ax=ax,
        corner=corner[nt],
        marker=ephemeris[nt],
        title=f"CAD {cadenceno[nt]} | BTJD {time[nt]:.4f}",
        vmin=vmin if not cnorm else None,
        vmax=vmax if not cnorm else None,
        cnorm=norm if cnorm else None,
        cmap=cmap if cmap else None
    )

    # Define function for animation
    def animate(nt):
        ax.clear()
        _ = plot_img_aperture(
            cube[nt],
            aperture_mask=aperture_mask[nt],
            cbar=False,
            ax=ax,
            corner=corner[nt],
            marker=ephemeris[nt],
            title=f"CAD {cadenceno[nt]} | JD {time[nt]:.4f}",
            vmin=vmin if not cnorm else None,
            vmax=vmax if not cnorm else None,
            cnorm=norm if cnorm else None,
            cmap=cmap if cmap else None
        )

        return ()

    # Prevent second figure from showing up in interactive mode
    plt.close(ax.figure)  # type: ignore

    # Create the animation
    ani = animation.FuncAnimation(
        fig,
        animate,
        frames=range(0, len(cube), step),
        interval=interval,
        blit=True,
        repeat_delay=repeat_delay,
        repeat=True,
    )

    return ani


def _resolve_njy_per_dn_s(
    meta: Optional[Union[Dict[str, Any], Any]] = None,
    conversion_megajanskys: Optional[float] = None,
    pixelarea_steradians: Optional[float] = None,
) -> float:
    """Resolve the conversion factor from L2 DN/s to nJy using Roman photometry metadata."""
    c_mjy_sr = conversion_megajanskys
    pix_sr = pixelarea_steradians
    c_ujy_arcsec = None
    pix_arcsec = None

    if meta is not None:
        phot = None
        if hasattr(meta, "meta") and isinstance(meta.meta, dict):
            phot = meta.meta.get("photometry", meta.meta)
        elif isinstance(meta, dict):
            if "roman" in meta and "meta" in meta["roman"]:
                phot = meta["roman"]["meta"].get("photometry", {})
            elif "photometry" in meta:
                phot = meta["photometry"]
            else:
                phot = meta

        if phot is not None:
            c_mjy_sr = c_mjy_sr or phot.get("conversion_megajanskys")
            pix_sr = (
                pix_sr or phot.get("pixelarea_steradians") or phot.get("pixel_area")
            )
            c_ujy_arcsec = phot.get("conversion_microjanskys")
            pix_arcsec = phot.get("pixelarea_arcsecsq")

    if c_mjy_sr is not None and pix_sr is not None:
        return float(c_mjy_sr) * float(pix_sr) * 1e15
    if c_ujy_arcsec is not None and pix_arcsec is not None:
        return float(c_ujy_arcsec) * float(pix_arcsec) * 1e3

    njy_per_dn_s = 67.509
    print(
        f"Warning: Photometry metadata not found. Using nominal F146 factor ({njy_per_dn_s:.3f} nJy / (DN/s))."
    )
    return njy_per_dn_s


def convert_l4_flux_to_l2(
    flux_njy: Union[float, np.ndarray],
    flux_err_njy: Optional[Union[float, np.ndarray]] = None,
    meta: Optional[Union[Dict[str, Any], Any]] = None,
    conversion_megajanskys: Optional[float] = None,
    pixelarea_steradians: Optional[float] = None,
) -> Union[
    Union[float, np.ndarray], Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]
]:
    """
    Convert Roman L4 source catalog fluxes (in nJy) back to L2 image units (DN/s).

    Parameters
    ----------
    flux_njy : float or array-like
        Flux value(s) in nanojanskys (nJy), e.g. `psf_flux`, `segment_flux`,
        or `aper*_flux` from a Roman L4 parquet/ASDF catalog.
    flux_err_njy : float or array-like, optional
        Uncertainty on the flux in nJy. If provided, it is scaled by the same factor.
    meta : dict, astropy.table.Table, or asdf.AsdfFile, optional
        Metadata container holding the Roman photometry header. Can be:
        - The L4 catalog table (e.g. `table.meta['photometry']`)
        - An L2 ASDF file/dict (e.g. `asdf_file.tree['roman']['meta']['photometry']`)
        - A dictionary containing 'conversion_megajanskys' and 'pixelarea_steradians'
    conversion_megajanskys : float, optional
        Explicit conversion factor from DN/s to MJy/sr (overrides `meta`).
    pixelarea_steradians : float, optional
        Explicit average pixel solid angle in steradians (overrides `meta`).

    Returns
    -------
    flux_dn_s : float or np.ndarray
        Flux in L2 calibrated image units (DN/s), ready to scale a normalized ePSF model.
    flux_err_dn_s : float or np.ndarray (optional)
        Flux uncertainty in DN/s (only returned if `flux_err_njy` is provided).
    """
    njy_per_dn_s = _resolve_njy_per_dn_s(
        meta=meta,
        conversion_megajanskys=conversion_megajanskys,
        pixelarea_steradians=pixelarea_steradians,
    )

    # 3. Perform inverse transformation: nJy -> DN/s
    flux_dn_s = np.asarray(flux_njy, dtype=float) / njy_per_dn_s
    if np.ndim(flux_njy) == 0:
        flux_dn_s = float(flux_dn_s)

    if flux_err_njy is not None:
        flux_err_dn_s = np.asarray(flux_err_njy, dtype=float) / njy_per_dn_s
        if np.ndim(flux_err_njy) == 0:
            flux_err_dn_s = float(flux_err_dn_s)
        return flux_dn_s, flux_err_dn_s

    return flux_dn_s


def convert_abmag_to_l2_flux(
    ab_mag: Union[float, np.ndarray],
    ab_mag_err: Optional[Union[float, np.ndarray]] = None,
    meta: Optional[Union[Dict[str, Any], Any]] = None,
    conversion_megajanskys: Optional[float] = None,
    pixelarea_steradians: Optional[float] = None,
) -> Union[
    Union[float, np.ndarray], Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]
]:
    """
    Convert Roman AB magnitude(s) to L2 calibrated image flux (DN/s)
    by converting AB mag -> nJy and calling convert_l4_flux_to_l2.
    Parameters
    ----------
    ab_mag : float or array-like
        AB magnitude value(s) (e.g. `kron_abmag`, `aper*_abmag`).
    ab_mag_err : float or array-like, optional
        Uncertainty on the AB magnitude.
    meta : dict, astropy.table.Table, or asdf.AsdfFile, optional
        Metadata container holding Roman photometry attributes.
    conversion_megajanskys : float, optional
        Explicit conversion factor from DN/s to MJy/sr (overrides meta).
    pixelarea_steradians : float, optional
        Explicit average pixel solid angle in steradians (overrides meta).
    Returns
    -------
    flux_dn_s : float or np.ndarray
        Flux in L2 calibrated image units (DN/s).
    flux_err_dn_s : float or np.ndarray (optional)
        Flux uncertainty in DN/s (only returned if `ab_mag_err` is provided).
    """
    mag_arr = np.asarray(ab_mag, dtype=float)
    # 1. Convert AB magnitude to flux in nJy: F_nJy = 10^(-0.4 * (m - 31.40))
    flux_njy = 10.0 ** (-0.4 * (mag_arr - 31.40))
    # 2. Propagate magnitude uncertainty to flux uncertainty in nJy if provided:
    #    sigma_F_nJy = F_nJy * (ln(10) / 2.5) * sigma_m
    flux_err_njy = None
    if ab_mag_err is not None:
        err_arr = np.asarray(ab_mag_err, dtype=float)
        flux_err_njy = flux_njy * (np.log(10.0) / 2.5) * err_arr
    # 3. Delegate conversion (nJy -> DN/s) to convert_l4_flux_to_l2
    return convert_l4_flux_to_l2(
        flux_njy=flux_njy,
        flux_err_njy=flux_err_njy,
        meta=meta,
        conversion_megajanskys=conversion_megajanskys,
        pixelarea_steradians=pixelarea_steradians,
    )


def convert_instmag_to_l2_flux(
    inst_mag: Union[float, np.ndarray],
    inst_mag_err: Optional[Union[float, np.ndarray]] = None,
    zeropoint_ab: Optional[float] = None,
    meta: Optional[Union[Dict[str, Any], Any]] = None,
    conversion_megajanskys: Optional[float] = None,
    pixelarea_steradians: Optional[float] = None,
    flux_scale: float = 1.0,
) -> Union[
    Union[float, np.ndarray], Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]
]:
    """
    Convert Roman instrumental magnitude(s) (e.g. from ``MATCHUP.MASTER.XYM``)
    to L2 calibrated image flux units (DN/s).

    Parameters
    ----------
    inst_mag : float or array-like
        Instrumental magnitude value(s) (e.g. ``-2.5 * log10(flux_rate)``).
    inst_mag_err : float or array-like, optional
        Uncertainty on the instrumental magnitude.
    zeropoint_ab : float, optional
        Optional offset ``m_AB = inst_mag + zeropoint_ab``; when supplied, delegates
        to :func:`convert_abmag_to_l2_flux` using ``meta`` calibration.
    meta : dict, astropy.table.Table, or asdf.AsdfFile, optional
        Metadata container holding Roman photometry attributes (used when ``zeropoint_ab``
        is provided).
    conversion_megajanskys : float, optional
        Explicit conversion factor from DN/s to MJy/sr (when ``zeropoint_ab`` is provided).
    pixelarea_steradians : float, optional
        Explicit average pixel solid angle in steradians (when ``zeropoint_ab`` is provided).
    flux_scale : float, default=1.0
        Multiplicative scale applied to ``10**(-0.4 * inst_mag)`` when ``zeropoint_ab`` is None.

    Returns
    -------
    flux_dn_s : float or np.ndarray
        Flux in L2 image units (DN/s).
    flux_err_dn_s : float or np.ndarray (optional)
        Flux uncertainty in DN/s (only returned if ``inst_mag_err`` is provided).
    """
    mag_arr = np.asarray(inst_mag, dtype=float)
    if zeropoint_ab is not None:
        ab_mag = mag_arr + float(zeropoint_ab)
        if np.ndim(inst_mag) == 0:
            ab_mag = float(ab_mag)
        return convert_abmag_to_l2_flux(
            ab_mag=ab_mag,
            ab_mag_err=inst_mag_err,
            meta=meta,
            conversion_megajanskys=conversion_megajanskys,
            pixelarea_steradians=pixelarea_steradians,
        )

    flux_dn_s = float(flux_scale) * (10.0 ** (-0.4 * mag_arr))
    if np.ndim(inst_mag) == 0:
        flux_dn_s = float(flux_dn_s)

    if inst_mag_err is not None:
        err_arr = np.asarray(inst_mag_err, dtype=float)
        flux_err_dn_s = flux_dn_s * (np.log(10.0) / 2.5) * err_arr
        if np.ndim(inst_mag_err) == 0:
            flux_err_dn_s = float(flux_err_dn_s)
        return flux_dn_s, flux_err_dn_s

    return flux_dn_s


def convert_l2_flux_to_abmag(
    flux_dn_s: Union[float, np.ndarray],
    flux_err_dn_s: Optional[Union[float, np.ndarray]] = None,
    meta: Optional[Union[Dict[str, Any], Any]] = None,
    conversion_megajanskys: Optional[float] = None,
    pixelarea_steradians: Optional[float] = None,
) -> Union[
    Union[float, np.ndarray], Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]
]:
    """
    Convert Roman L2 calibrated image flux (DN/s) to AB magnitude(s).

    Inverse of :func:`convert_abmag_to_l2_flux`: converts DN/s -> nJy using
    Roman photometry metadata and evaluates ``m_AB = 31.40 - 2.5 * log10(F_nJy)``.
    Non-positive fluxes yield ``NaN``.
    """
    njy_per_dn_s = _resolve_njy_per_dn_s(
        meta=meta,
        conversion_megajanskys=conversion_megajanskys,
        pixelarea_steradians=pixelarea_steradians,
    )
    is_scalar = np.ndim(flux_dn_s) == 0
    flux_arr = np.asarray(flux_dn_s, dtype=float)
    valid = np.isfinite(flux_arr) & (flux_arr > 0)

    ab_mag = np.full(flux_arr.shape, np.nan, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ab_mag[valid] = 31.40 - 2.5 * np.log10(flux_arr[valid] * njy_per_dn_s)

    if is_scalar:
        ab_mag_out: Union[float, np.ndarray] = float(ab_mag)
    else:
        ab_mag_out = ab_mag

    if flux_err_dn_s is not None:
        err_arr = np.asarray(flux_err_dn_s, dtype=float)
        ab_mag_err = np.full(flux_arr.shape, np.nan, dtype=float)
        ab_mag_err[valid] = (2.5 / np.log(10.0)) * (err_arr[valid] / flux_arr[valid])
        if np.ndim(flux_err_dn_s) == 0 and is_scalar:
            return ab_mag_out, float(ab_mag_err)
        return ab_mag_out, ab_mag_err

    return ab_mag_out


def convert_instmag_to_abmag(
    inst_mag: Union[float, np.ndarray],
    inst_mag_err: Optional[Union[float, np.ndarray]] = None,
    zeropoint_ab: Optional[float] = None,
    meta: Optional[Union[Dict[str, Any], Any]] = None,
    conversion_megajanskys: Optional[float] = None,
    pixelarea_steradians: Optional[float] = None,
    flux_scale: float = 1.0,
) -> Union[
    Union[float, np.ndarray], Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]
]:
    """
    Convert Roman instrumental magnitude(s) (e.g. from ``MATCHUP.MASTER.XYM``)
    to AB magnitude(s).

    When ``zeropoint_ab`` is provided, evaluates ``m_AB = inst_mag + zeropoint_ab``.
    Otherwise, converts ``inst_mag`` to L2 flux (DN/s) using ``flux_scale`` and
    applies the L2 photometry calibration from ``meta`` (or explicit
    ``conversion_megajanskys`` and ``pixelarea_steradians``).
    """
    if zeropoint_ab is not None:
        mag_arr = np.asarray(inst_mag, dtype=float) + float(zeropoint_ab)
        ab_out: Union[float, np.ndarray] = float(mag_arr) if np.ndim(inst_mag) == 0 else mag_arr
        if inst_mag_err is not None:
            err_arr = np.asarray(inst_mag_err, dtype=float)
            err_out: Union[float, np.ndarray] = float(err_arr) if np.ndim(inst_mag_err) == 0 else err_arr
            return ab_out, err_out
        return ab_out

    conv = convert_instmag_to_l2_flux(
        inst_mag=inst_mag,
        inst_mag_err=inst_mag_err,
        flux_scale=flux_scale,
    )
    if inst_mag_err is not None:
        flux_dn_s, flux_err_dn_s = conv  # type: ignore[misc]
        return convert_l2_flux_to_abmag(
            flux_dn_s=flux_dn_s,
            flux_err_dn_s=flux_err_dn_s,
            meta=meta,
            conversion_megajanskys=conversion_megajanskys,
            pixelarea_steradians=pixelarea_steradians,
        )
    return convert_l2_flux_to_abmag(
        flux_dn_s=conv,  # type: ignore[arg-type]
        meta=meta,
        conversion_megajanskys=conversion_megajanskys,
        pixelarea_steradians=pixelarea_steradians,
    )


def _extract_time_and_flux(
    flux: np.ndarray,
    time: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract clean 1D time and flux arrays from numpy arrays.
    Filters out non-finite (NaN/Inf) values and sorts chronologically by time.
    """
    f = np.asarray(flux, dtype=float).ravel()
    if time is not None:
        t = np.asarray(time, dtype=float).ravel()
        if len(t) != len(f):
            raise ValueError(
                f"Length mismatch: time ({len(t)}) and flux ({len(f)}) must have the same length."
            )
    else:
        t = np.arange(len(f), dtype=float)

    valid = np.isfinite(t) & np.isfinite(f)
    t = t[valid]
    f = f[valid]

    if len(t) > 1 and np.any(np.diff(t) < 0):
        sort_idx = np.argsort(t)
        t = t[sort_idx]
        f = f[sort_idx]

    return t, f


def compute_p2p_scatter(
    flux: np.ndarray,
    time: Optional[np.ndarray] = None,
    normalize: bool = False,
    ppm: bool = False,
    ppt: bool = False,
) -> float:
    r"""
    Compute the point-to-point ($\sigma_{\text{P2P}}$) scatter of a light curve.

    The point-to-point scatter is calculated using:
    $$\sigma_{\text{P2P}} = \frac{1.4826}{\sqrt{2}} \text{MAD}(\Delta y)$$
    where $\Delta y$ is the difference between consecutive points in the flux
    or magnitude time-series, and $\text{MAD}(\Delta y)$ is the median absolute
    deviation of $\Delta y$:
    $$\text{MAD}(\Delta y) = \text{median}(|\Delta y - \text{median}(\Delta y)|)$$

    Parameters
    ----------
    flux : np.ndarray
        Flux or magnitude time-series array.
    time : np.ndarray, optional
        Time values corresponding to the cadences. If provided, observations are
        sorted by time before computing consecutive differences.
    normalize : bool, default=False
        If True, normalize by the median flux (dimensionless relative scatter).
    ppm : bool, default=False
        If True, normalize by the median flux and express in parts-per-million (ppm).
        Overrides `normalize` and `ppt`.
    ppt : bool, default=False
        If True, normalize by the median flux and express in parts-per-thousand (ppt).
        Overrides `normalize`.

    Returns
    -------
    p2p_scatter : float
        Point-to-point scatter $\sigma_{\text{P2P}}$.
    """
    t, f = _extract_time_and_flux(flux, time)
    if len(f) < 2:
        return 0.0

    diff_y = np.diff(f)
    diff_y = diff_y[np.isfinite(diff_y)]
    if len(diff_y) == 0:
        return 0.0

    mad = float(np.median(np.abs(diff_y - np.median(diff_y))))
    sigma_p2p = (1.4826 / np.sqrt(2.0)) * mad

    med = float(np.median(f))
    if ppm:
        norm = med if med != 0 else 1.0
        return float((sigma_p2p / norm) * 1e6)
    elif ppt:
        norm = med if med != 0 else 1.0
        return float((sigma_p2p / norm) * 1e3)
    elif normalize:
        norm = med if med != 0 else 1.0
        return float(sigma_p2p / norm)

    return float(sigma_p2p)


def compute_rms(
    flux: np.ndarray,
    time: Optional[np.ndarray] = None,
    normalize: bool = False,
    ppm: bool = False,
    ppt: bool = False,
    sigma_clip: Optional[float] = None,
) -> float:
    """
    Compute the root-mean-square (RMS) scatter of a light curve around its median.

    Parameters
    ----------
    flux : np.ndarray
        Flux or magnitude time-series array.
    time : np.ndarray, optional
        Time values corresponding to the cadences.
    normalize : bool, default=False
        If True, normalize by the median flux (dimensionless relative scatter).
    ppm : bool, default=False
        If True, normalize by the median flux and express in parts-per-million (ppm).
        Overrides `normalize` and `ppt`.
    ppt : bool, default=False
        If True, normalize by the median flux and express in parts-per-thousand (ppt).
        Overrides `normalize`.
    sigma_clip : float, optional
        If provided, clip outliers separated from the median by more than `sigma_clip`
        times the robust standard deviation (1.4826 * MAD).

    Returns
    -------
    rms : float
        RMS scatter.
    """
    t, f = _extract_time_and_flux(flux, time)
    if len(f) == 0:
        return 0.0

    if sigma_clip is not None and len(f) > 2:
        med = np.median(f)
        std_robust = 1.4826 * np.median(np.abs(f - med))
        if std_robust > 0:
            mask = np.abs(f - med) <= sigma_clip * std_robust
            f = f[mask]

    if len(f) == 0:
        return 0.0

    med = float(np.median(f))
    rms = float(np.sqrt(np.mean((f - med) ** 2)))

    if ppm:
        norm = med if med != 0 else 1.0
        return float((rms / norm) * 1e6)
    elif ppt:
        norm = med if med != 0 else 1.0
        return float((rms / norm) * 1e3)
    elif normalize:
        norm = med if med != 0 else 1.0
        return float(rms / norm)

    return float(rms)


def compute_cdpp(
    flux: np.ndarray,
    time: Optional[np.ndarray] = None,
    transit_duration: int = 13,
    savgol_window: int = 101,
    savgol_polyorder: int = 2,
    sigma: float = 5.0,
    niters: int = 3,
    ppt: bool = True,
    ppm: bool = False,
) -> float:
    """
    Estimate the Combined Differential Photometric Precision (CDPP) metric
    using the Savitzky-Golay (SG) proxy method implemented purely with NumPy and SciPy.

    Parameters
    ----------
    flux : np.ndarray
        Flux time-series array.
    time : np.ndarray, optional
        Time values corresponding to the cadences.
    transit_duration : int, default=13
        Transit duration in units of number of cadences (window size for running mean).
    savgol_window : int, default=101
        Width of Savitzky-Golay filter in cadences (must be odd).
    savgol_polyorder : int, default=2
        Polynomial order for Savitzky-Golay filter.
    sigma : float, default=5.0
        Outlier clipping threshold in standard deviations.
    niters : int, default=3
        Number of iterations for outlier rejection during Savitzky-Golay trend estimation.
    ppt : bool, default=True
        Whether to express CDPP in parts-per-thousand (ppt). Default is True.
    ppm : bool, default=False
        Whether to express CDPP in parts-per-million (ppm). Overrides `ppt`.

    Returns
    -------
    cdpp : float
        CDPP noise metric in parts-per-thousand (ppt) by default, or ppm / fraction.
    """
    t, f = _extract_time_and_flux(flux, time)
    n_pts = len(f)
    if n_pts < 3:
        return 0.0

    # Ensure savgol_window is an odd integer <= n_pts and > savgol_polyorder
    win = savgol_window
    if win >= n_pts:
        win = n_pts if n_pts % 2 == 1 else n_pts - 1
    if win <= savgol_polyorder:
        win = (
            savgol_polyorder + 1
            if (savgol_polyorder + 1) % 2 == 1
            else savgol_polyorder + 2
        )

    # 1. Iterative Savitzky-Golay detrending
    if n_pts > savgol_polyorder + 1 and win > savgol_polyorder:
        f_work = f.copy()
        mask = np.ones(n_pts, dtype=bool)
        trend = np.full_like(f_work, np.median(f_work))
        for _ in range(niters):
            if np.sum(mask) >= win:
                tr = savgol_filter(
                    f_work[mask],
                    window_length=win,
                    polyorder=savgol_polyorder,
                )
                trend = np.interp(t, t[mask], tr)
            else:
                trend = np.full_like(
                    f_work,
                    np.median(f_work[mask]) if np.any(mask) else np.median(f_work),
                )
            res = f_work - trend
            std_r = np.std(res[mask]) if np.any(mask) else 0.0
            if std_r > 0:
                mask = np.abs(res) <= 3.0 * std_r
            else:
                break
    else:
        trend = np.full_like(f, np.median(f))

    # Guard against zero or negative trend values
    trend_safe = np.where(trend > 0, trend, np.median(f))
    detrended = f / trend_safe

    # 2. Outlier rejection (sigma clipping on detrended series)
    med = float(np.median(detrended))
    std_out = float(np.std(detrended))
    if std_out > 0:
        clean_mask = np.abs(detrended - med) <= sigma * std_out
        detrended_clean = detrended[clean_mask]
    else:
        detrended_clean = detrended

    if len(detrended_clean) < 2:
        return 0.0

    # 3. Normalize in parts-per-thousand (ppt) by default (or ppm / relative)
    med_clean = float(np.median(detrended_clean))
    scale = 1e6 if ppm else (1e3 if ppt else 1.0)
    norm_scaled = (detrended_clean / med_clean - 1.0) * scale

    # 4. Running mean with window transit_duration
    dur = min(transit_duration, len(norm_scaled))
    if dur <= 1:
        return float(np.std(norm_scaled))

    cumsum = np.cumsum(np.insert(norm_scaled, 0, 0.0))
    rm = (cumsum[dur:] - cumsum[:-dur]) / float(dur)
    return float(np.std(rm))


def compute_lightcurve_metrics(
    flux: np.ndarray,
    time: Optional[np.ndarray] = None,
    transit_duration: int = 13,
    savgol_window: int = 101,
    savgol_polyorder: int = 2,
    sigma: float = 5.0,
    ppt: bool = True,
    ppm: bool = False,
    normalize: bool = True,
) -> Dict[str, float]:
    """
    Compute comprehensive light curve precision metrics: CDPP, RMS, P2P, and MAD scatter.

    Parameters
    ----------
    flux : np.ndarray
        Flux or magnitude time-series array.
    time : np.ndarray, optional
        Time values corresponding to the cadences.
    transit_duration : int, default=13
        Transit duration in units of number of cadences for CDPP computation.
    savgol_window : int, default=101
        Width of Savitzky-Golay filter in cadences for CDPP detrending.
    savgol_polyorder : int, default=2
        Polynomial order for Savitzky-Golay filter.
    sigma : float, default=5.0
        Outlier rejection threshold in standard deviations for CDPP and RMS.
    ppt : bool, default=True
        Whether to return metrics in parts-per-thousand (ppt). Default is True.
    ppm : bool, default=False
        Whether to return metrics in parts-per-million (ppm). Overrides `ppt`.
    normalize : bool, default=True
        Whether to normalize RMS, P2P, and MAD scatter by median flux.

    Returns
    -------
    metrics : dict of float
        Dictionary containing:
        - 'cdpp': CDPP noise metric (in ppt by default)
        - 'rms': RMS scatter (in ppt by default, or ppm/relative/raw)
        - 'p2p': Point-to-point scatter sigma_P2P (in ppt by default, or ppm/relative/raw)
        - 'mad': Median absolute deviation of flux (in ppt by default, or ppm/relative/raw)
    """
    t, f = _extract_time_and_flux(flux, time)
    cdpp_val = compute_cdpp(
        f,
        time=t,
        transit_duration=transit_duration,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
        sigma=sigma,
        ppt=ppt,
        ppm=ppm,
    )
    rms_val = compute_rms(f, time=t, normalize=normalize, ppm=ppm, ppt=ppt, sigma_clip=sigma)
    p2p_val = compute_p2p_scatter(f, time=t, normalize=normalize, ppm=ppm, ppt=ppt)

    med = float(np.median(f)) if len(f) > 0 else 1.0
    mad_val = float(np.median(np.abs(f - med))) if len(f) > 0 else 0.0
    if ppm:
        norm = med if med != 0 else 1.0
        mad_val = float((mad_val / norm) * 1e6)
    elif ppt:
        norm = med if med != 0 else 1.0
        mad_val = float((mad_val / norm) * 1e3)
    elif normalize:
        norm = med if med != 0 else 1.0
        mad_val = float(mad_val / norm)

    return {
        "cdpp": cdpp_val,
        "rms": rms_val,
        "p2p": p2p_val,
        "mad": mad_val,
    }


# Alias for compute_lightcurve_metrics
compute_precision_metrics = compute_lightcurve_metrics


ROMAN_WFI_F146_GBTDS_DEFAULTS: Dict[str, float] = {
    "exposure_time": 66.41188,        # s (IM_66_6_V2, MA Table 1049: 21 reads * 3.16247 s)
    "n_resultants": 6,                # MultiAccum resultants in IM_66_6_V2
    "frames_per_resultant": 3.5,      # Effective average frames per resultant (21 / 6)
    "zeropoint_ab": 27.65,            # AB mag yielding 1 e-/s in F146 (IPAC param-db / WFI02)
    "n_eff_pixels": 12.18,            # Effective PSF noise pixels 1 / sum(P_i^2) for F146 (IPAC)
    "encircled_fraction": 1.0,        # Encircled energy fraction (1.0 for PSF-weighted photometry)
    "sky_background": 2.5,            # e-/s/pix (zodiacal + thermal + diffuse bulge)
    "dark_current": 0.016,            # e-/s/pix (STScI TVAC average < 0.02 e-/s/pix)
    "read_noise": 10.0,               # e-/pix single-frame uncorrelated read noise
    "correlated_noise_floor": 5.0,    # e-/pix ramp correlated noise floor (STScI Quick Ref)
    "spatial_corr_rho": 0.15,         # Spatial 1/f correlation across adjacent PSF row pixels
    "systematic_floor_ppm": 1000.0,   # ppm (~1 mmag bright-end GBTDS systematic floor)
    "gain": 1.67,                     # e-/DN IPC-corrected effective gain
}


def compute_wfi_noise_floor(
    ab_mag: Union[float, npt.ArrayLike],
    exposure_time: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["exposure_time"],
    n_resultants: int = int(ROMAN_WFI_F146_GBTDS_DEFAULTS["n_resultants"]),
    frames_per_resultant: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["frames_per_resultant"],
    zeropoint_ab: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["zeropoint_ab"],
    n_eff_pixels: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["n_eff_pixels"],
    encircled_fraction: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["encircled_fraction"],
    sky_background: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["sky_background"],
    dark_current: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["dark_current"],
    read_noise: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["read_noise"],
    correlated_noise_floor: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["correlated_noise_floor"],
    spatial_corr_rho: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["spatial_corr_rho"],
    systematic_floor_ppm: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["systematic_floor_ppm"],
    n_exposures: int = 1,
    gain: float = ROMAN_WFI_F146_GBTDS_DEFAULTS["gain"],
    meta: Optional[Union[Dict[str, Any], Any]] = None,
    unit: str = "ppt",
    return_components: bool = False,
) -> Union[float, np.ndarray, Dict[str, Union[float, np.ndarray]]]:
    r"""
    Compute the expected photometric noise floor for Roman WFI as a function of AB magnitude.

    By default, parameters are configured for 66-second exposures in the **F146** wide filter
    matching the **Galactic Bulge Time-Domain Survey (GBTDS)** MultiAccum sequence
    (`IM_66_6_V2`, MA Table 1049), combining specifications from STScI RDox, the IPAC
    Roman Parameter Database (`wfi_imaging`), and Rauscher et al. (2007) ramp-fitting statistics.

    The variance budget in electrons$^2$ for a single exposure is modeled as:

    .. math::
        \sigma_{\text{tot}, e^-}^2 = f_{\text{ramp,shot}} \, S
            + N_{\text{eff}} \, f_{\text{ramp,shot}} \, (\dot{B}_{\text{sky}} + \dot{D}) \, t_{\text{exp}}
            + N_{\text{eff}} \left[ 1 + \rho_{1/f} \left(\sqrt{N_{\text{eff}}} - 1\right) \right]
              \left(\sigma_{\text{rn,white}}^2 + \sigma_{\text{corr,ramp}}^2\right)

    where:
    - $f_{\text{ramp,shot}} = \frac{6(n^2 + 1)}{5n(n + 1)}$ is the MultiAccum Poisson ramp correlation factor,
    - $\sigma_{\text{rn,white}}^2 = \frac{12(n - 1)}{m n(n + 1)} \sigma_{\text{read}}^2$ is the ramp-reduced uncorrelated read noise,
    - $\sigma_{\text{corr,ramp}}$ is the temporal correlated noise floor (5 $e^-$/pix),
    - $\rho_{1/f}$ models residual spatial $1/f$ striping covariance across the PSF footprint.

    Finally, the relative photon + detector noise across `n_exposures` is combined in
    quadrature with the bright-end instrumental systematic noise floor (`systematic_floor_ppm`).

    Parameters
    ----------
    ab_mag : float or array-like
        Source AB magnitude(s) in the target bandpass (e.g., F146).
    exposure_time : float, default=66.41188
        Effective integration time per exposure in seconds (`IM_66_6_V2`).
    n_resultants : int, default=6
        Number of MultiAccum resultants along the ramp ($n \ge 2$).
    frames_per_resultant : float, default=3.5
        Effective number of averaged detector frames per resultant ($m$).
    zeropoint_ab : float, default=27.65
        AB magnitude yielding a total count rate of $1\,\text{e}^-/\text{s}$ (used when `meta` is None).
    n_eff_pixels : float, default=12.18
        Effective number of PSF noise pixels $N_{\text{eff}} = 1 / \sum P_i^2$ (IPAC F146 default).
        For circular aperture photometry of radius $r$, pass $\pi r^2$.
    encircled_fraction : float, default=1.0
        Fraction of total stellar flux recovered within the photometric weighting/aperture
        (`1.0` for PSF-weighted photometry).
    sky_background : float, default=2.5
        Total sky + zodiacal + telescope thermal + diffuse background rate ($\text{e}^-/\text{s}/\text{pixel}$).
    dark_current : float, default=0.016
        Detector dark current rate ($\text{e}^-/\text{s}/\text{pixel}$).
    read_noise : float, default=10.0
        Uncorrelated per-read white read noise ($\text{e}^-/\text{pixel}$).
    correlated_noise_floor : float, default=5.0
        Correlated read-noise floor per pixel ($\text{e}^-/\text{pixel}$, STScI WFI Quick Reference).
    spatial_corr_rho : float, default=0.15
        Effective spatial $1/f$ noise correlation coefficient across pixels in the PSF footprint
        ($0 \le \rho_{1/f} \le 1$).
    systematic_floor_ppm : float, default=1000.0
        Bright-end correlated instrumental systematic noise floor in ppm (e.g., jitter/flat/IPC/PSF
        residuals; `1000` ppm $\approx 1\,\text{mmag}$ in GBTDS simulations). Set to `0.0` for pure
        photon + detector floor.
    n_exposures : int, default=1
        Number of co-added or binned exposures (scales stochastic variance by $1/N_{\text{exp}}$;
        systematic floor is kept unscaled unless explicitly adjusted by caller).
    gain : float, default=1.67
        Effective IPC-corrected detector gain ($\text{e}^-/\text{DN}$), used when `meta` is provided.
    meta : dict, astropy.table.Table, or asdf.AsdfFile, optional
        Optional Roman L2 photometry metadata container passed to `convert_abmag_to_l2_flux`
        to compute exact DN/s rate before scaling by `gain`.
    unit : {'ppm', 'ppt', 'mmag', 'rel', 'fraction', 'snr'}, default='ppt'
        Output unit for the returned noise floor (or SNR).
    return_components : bool, default=False
        If True, return a dictionary decomposing `total`, `photon`, `background`, `dark`,
        `read_noise`, `correlated_noise`, `systematic`, `flux_e`, and `snr`.

    Returns
    -------
    noise_floor : float, np.ndarray, or dict
        Expected relative photometric noise in `unit` (or component dict if `return_components=True`).
    """
    if exposure_time <= 0:
        raise ValueError(f"exposure_time must be positive, got {exposure_time}.")
    if n_resultants < 2:
        raise ValueError(f"n_resultants must be >= 2 for up-the-ramp fitting, got {n_resultants}.")
    if frames_per_resultant <= 0:
        raise ValueError(f"frames_per_resultant must be positive, got {frames_per_resultant}.")
    if n_eff_pixels <= 0:
        raise ValueError(f"n_eff_pixels must be positive, got {n_eff_pixels}.")
    if not (0.0 < encircled_fraction <= 1.0):
        raise ValueError(f"encircled_fraction must be in (0, 1], got {encircled_fraction}.")
    if sky_background < 0 or dark_current < 0 or read_noise < 0 or correlated_noise_floor < 0:
        raise ValueError("Noise and background rates must be non-negative.")
    if not (0.0 <= spatial_corr_rho <= 1.0):
        raise ValueError(f"spatial_corr_rho must be in [0, 1], got {spatial_corr_rho}.")
    if systematic_floor_ppm < 0:
        raise ValueError(f"systematic_floor_ppm must be non-negative, got {systematic_floor_ppm}.")
    if n_exposures < 1:
        raise ValueError(f"n_exposures must be >= 1, got {n_exposures}.")
    if gain <= 0:
        raise ValueError(f"gain must be positive, got {gain}.")

    unit_norm = unit.strip().lower()
    if unit_norm == "fraction":
        unit_norm = "rel"
    if unit_norm not in ("ppm", "ppt", "mmag", "rel", "snr"):
        raise ValueError(
            f"Unsupported unit '{unit}'. Expected 'ppm', 'ppt', 'mmag', 'rel', or 'snr'."
        )

    is_scalar = np.ndim(ab_mag) == 0
    mag_arr = np.asarray(ab_mag, dtype=float)

    # 1. Source count rate in electrons/s and total electrons
    if meta is not None:
        flux_rate_dn_s = np.asarray(convert_abmag_to_l2_flux(mag_arr, meta=meta), dtype=float)
        flux_rate_e = flux_rate_dn_s * float(gain)
    else:
        flux_rate_e = 10.0 ** (-0.4 * (mag_arr - float(zeropoint_ab)))

    total_flux_e = flux_rate_e * float(exposure_time)
    signal_e = float(encircled_fraction) * total_flux_e

    # 2. Rauscher et al. (2007) MultiAccum ramp factors
    n = float(n_resultants)
    m = float(frames_per_resultant)
    f_ramp_shot = (6.0 * (n**2 + 1.0)) / (5.0 * n * (n + 1.0))
    f_ramp_rn = (12.0 * (n - 1.0)) / (m * n * (n + 1.0))

    # 3. Single-exposure variance terms (in electrons^2)
    var_photon_e2 = f_ramp_shot * signal_e
    var_bkg_e2 = float(n_eff_pixels) * f_ramp_shot * float(sky_background) * float(exposure_time)
    var_dark_e2 = float(n_eff_pixels) * f_ramp_shot * float(dark_current) * float(exposure_time)

    # Read noise & correlated noise (temporal ramp floor + spatial 1/f row correlation)
    var_rn_white_pix = f_ramp_rn * (float(read_noise) ** 2)
    var_corr_ramp_pix = float(correlated_noise_floor) ** 2
    spatial_factor = float(spatial_corr_rho) * max(np.sqrt(float(n_eff_pixels)) - 1.0, 0.0)

    var_rn_white_e2 = float(n_eff_pixels) * var_rn_white_pix
    var_corr_e2 = float(n_eff_pixels) * (
        var_corr_ramp_pix + spatial_factor * (var_rn_white_pix + var_corr_ramp_pix)
    )

    # 4. Relative noise contributions across n_exposures
    inv_sig_nexp = 1.0 / (signal_e * np.sqrt(float(n_exposures)))
    rel_photon = np.sqrt(var_photon_e2) * inv_sig_nexp
    rel_bkg = np.sqrt(var_bkg_e2) * inv_sig_nexp
    rel_dark = np.sqrt(var_dark_e2) * inv_sig_nexp
    rel_rn = np.sqrt(var_rn_white_e2) * inv_sig_nexp
    rel_corr = np.sqrt(var_corr_e2) * inv_sig_nexp
    rel_sys = np.full_like(mag_arr, float(systematic_floor_ppm) * 1e-6, dtype=float)

    rel_total = np.sqrt(
        rel_photon**2 + rel_bkg**2 + rel_dark**2 + rel_rn**2 + rel_corr**2 + rel_sys**2
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        snr_total = np.where(rel_total > 0, 1.0 / rel_total, np.inf)

    def _convert(rel_val: np.ndarray) -> Union[float, np.ndarray]:
        if unit_norm == "ppm":
            out = rel_val * 1e6
        elif unit_norm == "ppt":
            out = rel_val * 1e3
        elif unit_norm == "mmag":
            out = (2.5 / np.log(10.0)) * 1e3 * rel_val
        elif unit_norm == "rel":
            out = rel_val
        else:  # "snr"
            with np.errstate(divide="ignore", invalid="ignore"):
                out = np.where(rel_val > 0, 1.0 / rel_val, np.inf)
        return float(out) if is_scalar else out

    if return_components:
        return {
            "total": _convert(rel_total),
            "photon": _convert(rel_photon),
            "background": _convert(rel_bkg),
            "dark": _convert(rel_dark),
            "read_noise": _convert(rel_rn),
            "correlated_noise": _convert(rel_corr),
            "systematic": _convert(rel_sys),
            "flux_e": float(signal_e) if is_scalar else signal_e,
            "snr": float(snr_total) if is_scalar else snr_total,
        }

    return _convert(rel_total)


def coerce_mid_time_to_jd(values: Any) -> np.ndarray:
    """
    Convert a sequence or column of timestamps into a 1D ``float64`` array of JD values.

    Handles ``astropy.time.Time`` objects (scalar or vector), numeric JD floats/ints,
    ``NaN``/``None`` placeholders (mapped to ``np.nan``), and time strings/datetimes
    parseable by ``astropy.time.Time``. Mixed ``object`` columns containing both
    ``Time`` objects and ``np.nan`` entries from failed cutout frames are converted
    without error.
    """
    if isinstance(values, Time):
        return np.atleast_1d(np.asarray(values.jd, dtype=np.float64)).astype(
            np.float64, copy=False
        )

    if isinstance(values, np.ndarray) and np.issubdtype(values.dtype, np.number):
        return np.atleast_1d(np.asarray(values, dtype=np.float64))

    if isinstance(values, pd.Series) and pd.api.types.is_numeric_dtype(values.dtype):
        return values.to_numpy(dtype=np.float64, na_value=np.nan)

    seq = list(values)
    out = np.empty(len(seq), dtype=np.float64)
    for i, x in enumerate(seq):
        if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)):
            out[i] = np.nan
        elif isinstance(x, Time) or hasattr(x, "jd"):
            out[i] = float(x.jd)
        elif isinstance(x, (bool, np.bool_)):
            raise TypeError(f"Unsupported boolean value in mid_time: {x!r}")
        elif isinstance(x, (int, float, np.number)):
            out[i] = float(x)
        elif pd.isna(x):
            out[i] = np.nan
        else:
            out[i] = float(Time(x).jd)
    return out



