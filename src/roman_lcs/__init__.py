#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import absolute_import

import os
from importlib import metadata

__version__ = metadata.version("roman_lcs")

PACKAGEDIR = os.path.abspath(os.path.dirname(__file__))

from .catalog import (  # noqa
    DEFAULT_BANDS,
    format_coord_id,
    load_catalog,
    normalize_catalog,
    register_catalog_format,
)
from .lc_extractor import LCExtractor, PRFFitFlag  # noqa
from .machine import Machine  # noqa
from .prf import PhotutilsPSFAdapter  # noqa
from .utils import (  # noqa: E402
    compute_lightcurve_metrics,
    convert_abmag_to_l2_flux,
    convert_instmag_to_abmag,
    convert_instmag_to_l2_flux,
    convert_l2_flux_to_abmag,
)

__all__ = [
    "DEFAULT_BANDS",
    "LCExtractor",
    "Machine",
    "PhotutilsPSFAdapter",
    "PRFFitFlag",
    "compute_lightcurve_metrics",
    "convert_abmag_to_l2_flux",
    "convert_instmag_to_abmag",
    "convert_instmag_to_l2_flux",
    "convert_l2_flux_to_abmag",
    "format_coord_id",
    "load_catalog",
    "normalize_catalog",
    "register_catalog_format",
]
