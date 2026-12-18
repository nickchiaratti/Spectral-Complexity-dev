"""
Reference Hyperspectral Anomaly Detection Baselines.

Strict-fidelity Python implementations and wrappers of canonical published
hyperspectral anomaly detectors:
    - ``detect_grx``: Global RX via Spectral Python (Reed & Yu, 1990)
    - ``detect_lrx``: Local Dual-Window RX from GatorSense ``rx_anomaly.m``
    - ``detect_lsunrsorad``: LSUNRSORAD from Tan et al. (2019) ``fun_LSUNRS_ED_ORAD.m``
    - ``detect_fcbad``: FCBAD from GatorSense ``fcbad_anomaly.m`` (Hytla et al., 2009)
    - ``detect_osp_godec``: OSP-GoDec from Chang et al. (2021)
"""

from .fcbad_gatorsense import detect_fcbad
from .grx_spectral import detect_grx
from .lrx_gatorsense import detect_lrx
from .lsunrsorad_tan2019 import detect_lsunrsorad
from .osp_godec_chang2021 import detect_osp_godec

__all__ = [
    "detect_grx",
    "detect_lrx",
    "detect_lsunrsorad",
    "detect_fcbad",
    "detect_osp_godec",
]
