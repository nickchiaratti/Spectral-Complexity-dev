"""
Publication-Grade 2D Pixel-Exact Window Schematics (HySpex 1 cm GSD)
====================================================================
Pure Python + Matplotlib vector renderer (no HDF5 or GPU dependencies) generating
pixel-accurate 2D schematics of the implemented annular & literature baseline windows:
  1. `window_B1_w13_fullbar` : Primary B1-Direct Regime C (W_in=13, t_guard=5, n_bar=23, |Omega|=92)
  2. `window_B1_w13_budget`  : Sparse B1-Direct Regime B (W_in=13, t_guard=5, n_bar=9,  |Omega|=36)
  3. `window_B1_w17_budget`  : Secondary B1-Direct Regime B (W_in=17, t_guard=5, n_bar=11, |Omega|=44)
  4. `window_RLRX_PCA_lit`   : Literature R_LRX_lit / PCA_res_lit (W_in=3, W_guard=25, W_out=49, stride=2, M=456)
  5. `window_ArchC_3x3_g25_sq1px`             : Architecture C0 Vol_5^{3EM} (W_in=3, W_guard=25, W_out=27, closed 1-px square, |Omega|=104)
  6. `window_ArchC_C1a_cardinal_3x1_radial`   : Architecture C1a (W_in=3, W_guard=25, W_out=31, 4 cardinal 3x1 radial spokes, |Omega|=12)
  7. `window_ArchC_C1b_cardinal_3x1_tangential`: Architecture C1b (W_in=3, W_guard=25, W_out=27, 4 cardinal 3x1 tangential bars, |Omega|=12)
  8. `window_ArchC_C2_sparse_sq24`            : Architecture C2 (W_in=3, W_guard=25, W_out=27, 24-pt sparse square perimeter, |Omega|=24)
  9. `window_ArchC_C3_iso_circle16`           : Architecture C3 (W_in=3, D_guard=25 circular, W_out=27, 16-pt iso-radius circle, |Omega|=16)

Exports standalone single-panel figures and comparison figures in 300 DPI PNG
and vector PDF under `archB1_roc_outputs/window_schematics/` (B1 / R_LRX) and
`archC_methodology/` (Architecture C).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)


# =============================================================================
# TOP-OF-FILE CONFIGURABLE SWITCHES & OUTPUT PATHS
# =============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "archB_methodology"
ARCHC_OUT_DIR = SCRIPT_DIR / "archC_methodology"

SHOW_TARGET_OVERLAY: bool = True       # Toggle 12 x 7 px (11.9 x 6.4 cm) primary target outline
TARGET_W_PX: int = 12                  # Cross-track major extent (px = cm at 1 cm GSD)
TARGET_H_PX: int = 7                   # Along-track minor extent (px = cm at 1 cm GSD)

COMPARISON_W_IN: int = 13              # Switch comparison panels (a)/(b) between W_in=13 and W_in=17
MATCH_PHYSICAL_SCALE: bool = False     # False: equal visual fill per panel | True: locked 1:1 px scale
RENDER_ARCHC_VS_RLRX_PAIR: bool = True # Render 1x2 Architecture C vs. R-LRX comparison figure
ARCHC_PAIR_MATCH_PHYSICAL_SCALE: bool = True  # Lock 1:1 physical scale in Architecture C vs. R-LRX pair
EXPORT_SVG: bool = False               # Optional vector SVG alongside 300 DPI PNG + vector PDF

GRID_PAD_PX: int = 2                   # Gridlines extend 2 px beyond W_out on all 4 sides

# Colorblind-safe academic vector palette (exact Panel-a visual hierarchy)
PALETTE = {
    "bg": "#FFFFFF",
    "grid": "#D9DEE3",
    "in_fill": "#F6B8B8",
    "in_border": "#D63B3B",
    "center_fill": "#E05252",
    "target_edge": "#4A5D23",
    "guard_fill": "#EDF0F2",
    "guard_hatch": "#B8C0C8",
    "guard_border": "#7F8C99",
    "omega_fill": "#D7E6F5",
    "omega_border": "#2B6CB0",
    "omega_dot": "#1D4E89",
    "leader": "#2D3748",
    "bracket": "#1A202C",
}


# =============================================================================
# DUAL-STREAM STDOUT + LOG FILE WRITER
# =============================================================================
class TeeLogger:
    """Mirror stdout to both terminal and a persistent UTF-8 log file."""

    def __init__(self, log_path: Path):
        self._terminal = sys.stdout
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(log_path, "w", encoding="utf-8")

    def write(self, msg: str) -> int:
        self._terminal.write(msg)
        self._file.write(msg)
        return len(msg)

    def flush(self) -> None:
        self._terminal.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.close()


# =============================================================================
# EXACT STENCIL GENERATORS (IDENTICAL TO stepA / run_archB1_3em_fullstrip.py)
# =============================================================================
def build_dense_square_stencil(w_in: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense W_in x W_in square stencil (internal stride = 1)."""
    if w_in % 2 != 1 or w_in < 3:
        raise ValueError(f"W_in must be an odd integer >= 3, got {w_in}")
    hw = w_in // 2
    gy, gx = np.meshgrid(np.arange(-hw, hw + 1), np.arange(-hw, hw + 1), indexing="ij")
    return gy.ravel().astype(np.int64), gx.ravel().astype(np.int64)


def resolve_regime_nbar(w_in: int, regime: str, t_guard: int = 5) -> tuple[int, int, float]:
    """Exact 4-bar sampling solver matching `run_archB1_3em_fullstrip.py`."""
    L = w_in + 2 * t_guard
    area_in = w_in * w_in
    if regime == "A":
        n_bar = min(7, L)
    elif regime == "B":
        if 4 * L > 2 * area_in:
            n_bar = area_in // 2
        else:
            n_bar = max(7, int(round(L / 2.5)))
        if 4 * n_bar > 2 * area_in:
            raise AssertionError(f"Regime B violated 4*n_bar <= 2*|W_in| for W_in={w_in}")
    elif regime == "C":
        n_bar = L
    else:
        raise ValueError(f"Unknown 4-bar regime '{regime}'")
    spacing = float(L - 1) / max(n_bar - 1, 1)
    return n_bar, L, spacing


def build_4bar_stencil(w_in: int, n_bar: int, t_guard: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Exact 1-px-thick 4-bar annulus offsets matching `run_archB1_3em_fullstrip.py`."""
    if w_in % 2 != 1:
        raise ValueError(f"W_in must be odd, got {w_in}")
    L = w_in + 2 * t_guard
    h = (L - 1) // 2
    g = (w_in + 2 * t_guard + 1) // 2  # (W_in + 11) // 2 for t_guard = 5
    pos = np.round(np.linspace(-h, h, n_bar)).astype(np.int64)
    pos = np.unique(pos)
    if pos.size != n_bar:
        raise RuntimeError(f"Duplicate bar positions generated for W_in={w_in}, n_bar={n_bar}")

    drs = np.concatenate([
        np.full(n_bar, -g, dtype=np.int64),
        np.full(n_bar, +g, dtype=np.int64),
        pos,
        pos,
    ])
    dcs = np.concatenate([
        pos,
        pos,
        np.full(n_bar, -g, dtype=np.int64),
        np.full(n_bar, +g, dtype=np.int64),
    ])
    return drs, dcs


def build_square_ring_stencil(w_out: int, w_guard: int, ring_stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact square annulus W_out \\ W_guard offsets matching `run_archB1_3em_fullstrip.py`."""
    ho, hg = w_out // 2, w_guard // 2
    drs, dcs = [], []
    for dr in range(-ho, ho + 1, ring_stride):
        for dc in range(-ho, ho + 1, ring_stride):
            if abs(dr) <= hg and abs(dc) <= hg:
                continue
            drs.append(dr)
            dcs.append(dc)
    return np.asarray(drs, dtype=np.int64), np.asarray(dcs, dtype=np.int64)


def build_archc_c1a_radial_stencil() -> tuple[np.ndarray, np.ndarray]:
    """Architecture C1a: 4 cardinal 3x1 radial spokes outside 25x25 guard (12 px, W_out=31)."""
    pts = [
        (-15, 0), (-14, 0), (-13, 0),   # North spoke
        (13, 0), (14, 0), (15, 0),      # South spoke
        (0, -15), (0, -14), (0, -13),   # West spoke
        (0, 13), (0, 14), (0, 15),      # East spoke
    ]
    arr = np.asarray(pts, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def build_archc_c1b_tangential_stencil() -> tuple[np.ndarray, np.ndarray]:
    """Architecture C1b: 4 cardinal 3x1 tangential bars flush on 25x25 guard (12 px, W_out=27)."""
    pts = [
        (-13, -1), (-13, 0), (-13, 1),  # North bar
        (13, -1), (13, 0), (13, 1),     # South bar
        (-1, -13), (0, -13), (1, -13),  # West bar
        (-1, 13), (0, 13), (1, 13),     # East bar
    ]
    arr = np.asarray(pts, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def build_archc_c2_sparse_sq24_stencil() -> tuple[np.ndarray, np.ndarray]:
    """Architecture C2: 24-pt decorrelated sparse square perimeter (8-fold symmetry, 4-5 cm spacing)."""
    vals = (-13, -9, -4, 0, 4, 9, 13)
    pts = sorted(
        {(-13, v) for v in vals}
        | {(13, v) for v in vals}
        | {(v, -13) for v in vals}
        | {(v, 13) for v in vals}
    )
    arr = np.asarray(pts, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def build_archc_c3_iso_circle16_stencil() -> tuple[np.ndarray, np.ndarray]:
    """Architecture C3: 16-pt iso-radius Pythagorean circular ring (R_guard=12.5, R_ring~13.0 cm)."""
    pts = [
        (-13, 0), (-12, -5), (-12, 5), (-9, -9), (-9, 9), (-5, -12), (-5, 12),
        (0, -13), (0, 13),
        (5, -12), (5, 12), (9, -9), (9, 9), (12, -5), (12, 5), (13, 0),
    ]
    arr = np.asarray(pts, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


def compute_min_nn_dist(drs: np.ndarray, dcs: np.ndarray) -> float:
    """Minimum Euclidean nearest-neighbor distance (in px = cm at 1 cm GSD) within Omega."""
    coords = np.column_stack([drs.astype(np.float64), dcs.astype(np.float64)])
    diff = coords[:, None, :] - coords[None, :, :]
    dmat = np.hypot(diff[:, :, 0], diff[:, :, 1])
    np.fill_diagonal(dmat, np.inf)
    return float(np.min(dmat))


# =============================================================================
# IMPLEMENTED WINDOW CONFIGURATION REGISTRY
# =============================================================================
@dataclass(frozen=True)
class WindowSpec:
    key: str
    out_stem: str
    title: str
    short_title: str
    kind: str               # '4bar', 'ring', 'cardinal_radial', 'cardinal_tangential', 'sparse_square', 'iso_circle'
    w_in: int
    w_guard: int
    w_out: int
    t_guard: int
    regime: str | None = None
    ring_stride: int = 1
    expected_omega: int = 0
    omega_label: str = ""
    omega_sub: str = ""
    guard_shape: str = "square"   # 'square' or 'circle'
    subtitle: str = ""
    short_tag: str = ""
    omega_summary_tag: str = ""


WINDOW_SPECS: list[WindowSpec] = [
    WindowSpec(
        key="window_B1_w13_fullbar",
        out_stem="fig_win_B1_w13_fullbar",
        title="1-px 4-Bar Annulus ($W_{\\mathrm{in}}=13$, $|\\Omega|=92$)",
        short_title="1-px 4-Bar Annulus ($W_{\\mathrm{in}}=13$, $|\\Omega|=92$)",
        kind="4bar",
        w_in=13,
        w_guard=23,
        w_out=25,
        t_guard=5,
        regime="C",
        expected_omega=92,
        omega_label="4-Bar Annulus ($\\Omega$)",
        omega_sub="Regime C ($n_{\\mathrm{bar}}=23$)\n$|\\Omega|=92$ px ($0.54\\times |W_{\\mathrm{in}}|$)",
    ),
    WindowSpec(
        key="window_B1_w13_budget",
        out_stem="fig_win_B1_w13_budget",
        title="Sparse 1-px 4-Bar Annulus ($W_{\\mathrm{in}}=13$, $|\\Omega|=36$)",
        short_title="Sparse 1-px 4-Bar Annulus ($W_{\\mathrm{in}}=13$, $|\\Omega|=36$)",
        kind="4bar",
        w_in=13,
        w_guard=23,
        w_out=25,
        t_guard=5,
        regime="B",
        expected_omega=36,
        omega_label="4-Bar Annulus ($\\Omega$)",
        omega_sub="Regime B ($n_{\\mathrm{bar}}=9$, $\\Delta=2.75$ px)\n$|\\Omega|=36$ px ($0.21\\times |W_{\\mathrm{in}}|$)",
    ),
    WindowSpec(
        key="window_B1_w17_budget",
        out_stem="fig_win_B1_w17_budget",
        title="Sparse 1-px 4-Bar Annulus ($W_{\\mathrm{in}}=17$, $|\\Omega|=44$)",
        short_title="Sparse 1-px 4-Bar Annulus ($W_{\\mathrm{in}}=17$, $|\\Omega|=44$)",
        kind="4bar",
        w_in=17,
        w_guard=27,
        w_out=29,
        t_guard=5,
        regime="B",
        expected_omega=44,
        omega_label="4-Bar Annulus ($\\Omega$)",
        omega_sub="Regime B ($n_{\\mathrm{bar}}=11$, $\\Delta=2.60$ px)\n$|\\Omega|=44$ px ($0.15\\times |W_{\\mathrm{in}}|$)",
    ),
    WindowSpec(
        key="window_RLRX_PCA_lit",
        out_stem="fig_win_RLRX_PCA_lit",
        title="Baseline Ring (R-LRX / Local PCA: $W_{\\mathrm{in}}=3$, $W_{\\mathrm{out}}=49$, $M=456$)",
        short_title="R-LRX / Local PCA ($W_{\\mathrm{in}}=3$, $W_{\\mathrm{out}}=49$, $M=456$)",
        kind="ring",
        w_in=3,
        w_guard=25,
        w_out=49,
        t_guard=11,
        ring_stride=2,
        expected_omega=456,
        omega_label="Outer Ring ($\\Omega$)",
        omega_sub="Stride 2 ($W_{\\mathrm{out}}\\setminus W_{\\mathrm{guard}}$)\n$M=456$ px ($50.7\\times |W_{\\mathrm{in}}|$)",
    ),
]

ARCHC_SPEC = WindowSpec(
    key="window_ArchC_3x3_g25_sq1px",
    out_stem="fig_win_ArchC_3x3_g25_sq1px",
    title="Architecture C: Spectral-Domain Annular Union Window ($\\mathrm{Vol}_{5}^{3\\mathrm{EM}}$)",
    short_title="Architecture C ($3\\times 3$ / $25\\times 25$ / $27\\times 27$, $|\\Omega|=104$)",
    kind="ring",
    w_in=3,
    w_guard=25,
    w_out=27,
    t_guard=11,
    ring_stride=1,
    expected_omega=104,
    omega_label="1-px Square Annulus ($\\Omega$)",
    omega_sub="Closed ring (all 4 corners)\n$|\\Omega|=104$ px ($|\\Omega\\cup W_{\\mathrm{in}}|=113$)",
    guard_shape="square",
    subtitle="3×3 Core | 25×25 Guard | Complete 1-px Square Annulus (1 cm GSD)",
    short_tag="C0",
    omega_summary_tag="1-px closed square",
)

ARCHC_SPECS: list[WindowSpec] = [
    ARCHC_SPEC,
    WindowSpec(
        key="window_ArchC_C1a_cardinal_3x1_radial",
        out_stem="fig_win_ArchC_C1a_cardinal_3x1_radial",
        title="Architecture C1a: 4 Cardinal $3\\times 1$ Radial Spokes ($\\mathrm{Vol}_{5}^{3\\mathrm{EM}}$)",
        short_title="C1a Cardinal $3\\times 1$ Radial ($|\\Omega|=12$ px)",
        kind="cardinal_radial",
        w_in=3,
        w_guard=25,
        w_out=31,
        t_guard=11,
        expected_omega=12,
        omega_label="4 Radial Spokes ($\\Omega$)",
        omega_sub="Four $3\\times 1$ cardinal spokes\n$|\\Omega|=12$ px ($|\\Omega\\cup W_{\\mathrm{in}}|=21$)",
        guard_shape="square",
        subtitle="3×3 Core | 25×25 Guard | 4 Cardinal 3×1 Radial Spokes, 31×31 Envelope (1 cm GSD)",
        short_tag="C1a",
        omega_summary_tag="4 cardinal 3×1 radial spokes",
    ),
    WindowSpec(
        key="window_ArchC_C1b_cardinal_3x1_tangential",
        out_stem="fig_win_ArchC_C1b_cardinal_3x1_tangential",
        title="Architecture C1b: 4 Cardinal $3\\times 1$ Tangential Bars ($\\mathrm{Vol}_{5}^{3\\mathrm{EM}}$)",
        short_title="C1b Cardinal $3\\times 1$ Tangential ($|\\Omega|=12$ px)",
        kind="cardinal_tangential",
        w_in=3,
        w_guard=25,
        w_out=27,
        t_guard=11,
        expected_omega=12,
        omega_label="4 Tangential Bars ($\\Omega$)",
        omega_sub="Four $3\\times 1$ flush pads\n$|\\Omega|=12$ px ($|\\Omega\\cup W_{\\mathrm{in}}|=21$)",
        guard_shape="square",
        subtitle="3×3 Core | 25×25 Guard | 4 Cardinal 3×1 Tangential Bars, 27×27 Envelope (1 cm GSD)",
        short_tag="C1b",
        omega_summary_tag="4 cardinal 3×1 tangential bars",
    ),
    WindowSpec(
        key="window_ArchC_C2_sparse_sq24",
        out_stem="fig_win_ArchC_C2_sparse_sq24",
        title="Architecture C2: 24-Point Sparse Square Perimeter ($\\mathrm{Vol}_{5}^{3\\mathrm{EM}}$)",
        short_title="C2 Sparse Square Perimeter ($|\\Omega|=24$ px)",
        kind="sparse_square",
        w_in=3,
        w_guard=25,
        w_out=27,
        t_guard=11,
        expected_omega=24,
        omega_label="Sparse Square Ring ($\\Omega$)",
        omega_sub="8-fold symmetric ($4$–$5$ cm step)\n$|\\Omega|=24$ px ($|\\Omega\\cup W_{\\mathrm{in}}|=33$)",
        guard_shape="square",
        subtitle="3×3 Core | 25×25 Guard | 24-Point Decorrelated Sparse Square Perimeter (1 cm GSD)",
        short_tag="C2",
        omega_summary_tag="24-pt sparse square (4–5 cm)",
    ),
    WindowSpec(
        key="window_ArchC_C3_iso_circle16",
        out_stem="fig_win_ArchC_C3_iso_circle16",
        title="Architecture C3: 16-Point Iso-Radius Circular Ring ($\\mathrm{Vol}_{5}^{3\\mathrm{EM}}$)",
        short_title="C3 Iso-Radius Circle ($|\\Omega|=16$ px)",
        kind="iso_circle",
        w_in=3,
        w_guard=25,
        w_out=27,
        t_guard=11,
        expected_omega=16,
        omega_label="Iso-Radius Ring ($\\Omega$)",
        omega_sub="$R_{\\mathrm{ring}}\\approx 13.0$ cm (16 pts, $\\Delta s\\approx 5.0$ cm)\n$|\\Omega|=16$ px ($|\\Omega\\cup W_{\\mathrm{in}}|=25$)",
        guard_shape="circle",
        subtitle="3×3 Core | Circular Guard D=25 cm (R=12.5) | 16-Point Pythagorean Ring (1 cm GSD)",
        short_tag="C3",
        omega_summary_tag="16-pt circular ring, R~13.0 cm",
    ),
]


def verify_archc_geometry(spec: WindowSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fail-fast verification of Architecture C pixel counts, guard clearance, symmetry, and disjoint union."""
    dr_in, dc_in, dr_om, dc_om = resolve_spec_offsets(spec)
    in_set = set(zip(dr_in.tolist(), dc_in.tolist()))
    om_set = set(zip(dr_om.tolist(), dc_om.tolist()))

    ho = spec.w_out // 2
    hg = spec.w_guard // 2
    hi = spec.w_in // 2

    if len(in_set) != 9 or not np.all(np.maximum(np.abs(dr_in), np.abs(dc_in)) <= hi):
        raise AssertionError(f"{spec.key}: W_in must satisfy max(|dr|, |dc|) <= {hi} with 9 pixels.")
    if len(om_set) != spec.expected_omega:
        raise AssertionError(f"{spec.key}: expected {spec.expected_omega} unique Omega pixels, got {len(om_set)}.")
    if not np.all(np.maximum(np.abs(dr_om), np.abs(dc_om)) <= ho):
        raise AssertionError(f"{spec.key}: Omega extends beyond W_out={spec.w_out}.")
    if not in_set.isdisjoint(om_set) or len(in_set | om_set) != 9 + spec.expected_omega:
        raise AssertionError(f"{spec.key}: |Omega U W_in| must equal {9 + spec.expected_omega} disjoint pixels.")

    if spec.guard_shape == "square":
        if not np.all(np.maximum(np.abs(dr_om), np.abs(dc_om)) > hg):
            raise AssertionError(f"{spec.key}: Omega pixel intrudes into {spec.w_guard}x{spec.w_guard} square guard.")
        n_guard_excl = spec.w_guard * spec.w_guard - spec.w_in * spec.w_in
        if n_guard_excl != 616 or (spec.w_guard - spec.w_in) // 2 != 11:
            raise AssertionError(f"{spec.key}: square guard must exclude 616 pixels with t_guard=11 px/side.")
    elif spec.guard_shape == "circle":
        radii = np.hypot(dr_om.astype(np.float64), dc_om.astype(np.float64))
        r_guard = spec.w_guard / 2.0
        if not np.all(radii > r_guard):
            raise AssertionError(f"{spec.key}: Omega pixel intrudes into circular guard R={r_guard}.")
    else:
        raise ValueError(f"Unsupported guard_shape '{spec.guard_shape}' for {spec.key}.")

    if spec.kind == "ring":
        expected_corners = {(-ho, -ho), (-ho, ho), (ho, -ho), (ho, ho)}
        if not np.all(np.maximum(np.abs(dr_om), np.abs(dc_om)) == ho):
            raise AssertionError(f"{spec.key}: C0 Omega must satisfy max(|dr|, |dc|) == {ho}.")
        if not expected_corners.issubset(om_set):
            raise AssertionError(f"{spec.key}: missing closed-square corner pixels {expected_corners - om_set}.")
    elif spec.kind == "sparse_square":
        if not np.all(np.maximum(np.abs(dr_om), np.abs(dc_om)) == ho):
            raise AssertionError(f"{spec.key}: C2 Omega must lie strictly on max(|dr|, |dc|) == {ho}.")
        nn_min = compute_min_nn_dist(dr_om, dc_om)
        if abs(nn_min - 4.0) > 1e-9:
            raise AssertionError(f"{spec.key}: C2 expected NN_min=4.0 cm, got {nn_min:.4f}.")
    elif spec.kind == "iso_circle":
        radii = np.hypot(dr_om.astype(np.float64), dc_om.astype(np.float64))
        n_r13 = int(np.sum(np.isclose(radii, 13.0, atol=1e-9)))
        n_diag = int(np.sum(np.isclose(radii, np.hypot(9.0, 9.0), atol=1e-9)))
        if n_r13 != 12 or n_diag != 4:
            raise AssertionError(f"{spec.key}: C3 expected 12 pts at r=13.0 and 4 at r=sqrt(162), got {n_r13}/{n_diag}.")
        nn_min = compute_min_nn_dist(dr_om, dc_om)
        if abs(nn_min - 5.0) > 1e-9:
            raise AssertionError(f"{spec.key}: C3 expected NN_min=5.0 cm, got {nn_min:.4f}.")
    return dr_in, dc_in, dr_om, dc_om


def resolve_spec_offsets(spec: WindowSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate and fail-fast verify exact integer (dr, dc) offsets for W_in and Omega."""
    dr_in, dc_in = build_dense_square_stencil(spec.w_in)
    if int(dr_in.size) != spec.w_in * spec.w_in:
        raise AssertionError(f"{spec.key}: |W_in| mismatch.")

    if spec.kind == "4bar":
        if spec.regime is None:
            raise ValueError(f"{spec.key}: regime must be set for kind='4bar'.")
        n_bar, L, _ = resolve_regime_nbar(spec.w_in, spec.regime, t_guard=spec.t_guard)
        if L != spec.w_guard or spec.w_out != spec.w_guard + 2:
            raise AssertionError(f"{spec.key}: guard/out dimensions mismatch.")
        dr_om, dc_om = build_4bar_stencil(spec.w_in, n_bar, t_guard=spec.t_guard)
    elif spec.kind == "ring":
        dr_om, dc_om = build_square_ring_stencil(spec.w_out, spec.w_guard, ring_stride=spec.ring_stride)
    elif spec.kind == "cardinal_radial":
        dr_om, dc_om = build_archc_c1a_radial_stencil()
    elif spec.kind == "cardinal_tangential":
        dr_om, dc_om = build_archc_c1b_tangential_stencil()
    elif spec.kind == "sparse_square":
        dr_om, dc_om = build_archc_c2_sparse_sq24_stencil()
    elif spec.kind == "iso_circle":
        dr_om, dc_om = build_archc_c3_iso_circle16_stencil()
    else:
        raise ValueError(f"Unsupported WindowSpec kind '{spec.kind}'")

    if int(dr_om.size) != spec.expected_omega:
        raise AssertionError(
            f"{spec.key}: expected |Omega|={spec.expected_omega}, got {dr_om.size}."
        )
    return dr_in, dc_in, dr_om, dc_om


# =============================================================================
# VECTOR DRAWING HELPERS (DIMENSION BRACKETS, CALLOUTS & SCHEMATIC PANEL)
# =============================================================================
def _draw_bracket_h(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y: float,
    label: str,
    cap_h: float = 0.55,
    text_offset: float = 0.45,
    fontsize: float = 8.4,
    ext_y_top: float | None = None,
) -> None:
    """Horizontal flat-end engineering dimension bracket with optional faint extension lines."""
    clr = PALETTE["bracket"]
    if ext_y_top is not None:
        ax.plot([x0, x0], [ext_y_top, y], color="#9AA5B1", lw=0.7, ls=":", zorder=2)
        ax.plot([x1, x1], [ext_y_top, y], color="#9AA5B1", lw=0.7, ls=":", zorder=2)
    ax.plot([x0, x1], [y, y], color=clr, lw=1.25, zorder=10)
    ax.plot([x0, x0], [y - cap_h, y + cap_h], color=clr, lw=1.25, zorder=10)
    ax.plot([x1, x1], [y - cap_h, y + cap_h], color=clr, lw=1.25, zorder=10)
    ax.text(
        0.5 * (x0 + x1), y - text_offset, label,
        ha="center", va="top", fontsize=fontsize, fontweight="bold", color=clr, zorder=11,
    )


def _draw_bracket_v(
    ax: plt.Axes,
    x: float,
    y0: float,
    y1: float,
    label: str,
    cap_w: float = 0.55,
    text_offset: float = 0.45,
    fontsize: float = 8.4,
    ext_x_right: float | None = None,
) -> None:
    """Vertical flat-end engineering dimension bracket on the left margin."""
    clr = PALETTE["bracket"]
    if ext_x_right is not None:
        ax.plot([x, ext_x_right], [y0, y0], color="#9AA5B1", lw=0.7, ls=":", zorder=2)
        ax.plot([x, ext_x_right], [y1, y1], color="#9AA5B1", lw=0.7, ls=":", zorder=2)
    ax.plot([x, x], [y0, y1], color=clr, lw=1.25, zorder=10)
    ax.plot([x - cap_w, x + cap_w], [y0, y0], color=clr, lw=1.25, zorder=10)
    ax.plot([x - cap_w, x + cap_w], [y1, y1], color=clr, lw=1.25, zorder=10)
    ax.text(
        x - text_offset, 0.5 * (y0 + y1), label,
        ha="right", va="center", rotation=90, fontsize=fontsize, fontweight="bold", color=clr, zorder=11,
    )


def _draw_leader_callout(
    ax: plt.Axes,
    anchor_xy: tuple[float, float],
    text_xy: tuple[float, float],
    header: str,
    sub: str,
    ha: str,
    va: str = "center",
    hdr_color: str = "#1A202C",
    fontsize: float = 8.3,
) -> None:
    """Clean dark-slate leader line with small anchor dot and two-line sans-serif label."""
    lc = PALETTE["leader"]
    ax.scatter([anchor_xy[0]], [anchor_xy[1]], s=18, color=lc, zorder=12)
    elbow_x = text_xy[0] + (-0.5 if ha == "left" else 0.5)
    ax.plot(
        [anchor_xy[0], elbow_x, text_xy[0]],
        [anchor_xy[1], text_xy[1], text_xy[1]],
        color=lc, lw=1.05, zorder=11,
    )
    txt = f"{header}\n{sub}" if sub else header
    ax.text(
        text_xy[0] + (0.25 if ha == "left" else -0.25),
        text_xy[1],
        txt,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=hdr_color,
        linespacing=1.25,
        fontweight="medium",
        bbox=dict(facecolor="white", alpha=0.92, edgecolor="none", pad=1.2),
        zorder=13,
    )


def draw_window_schematic(
    ax: plt.Axes,
    spec: WindowSpec,
    panel_title: str,
    show_target: bool = SHOW_TARGET_OVERLAY,
    fixed_hw_grid: float | None = None,
    compact_fonts: bool = False,
) -> None:
    """
    Draw one pixel-exact annular/ring window schematic onto `ax` with unit gridlines,
    colored regions, sampled pixel dots, dimension brackets, and leader callouts.
    """
    _, _, dr_om, dc_om = resolve_spec_offsets(spec)

    hw_in = spec.w_in / 2.0
    hw_gd = spec.w_guard / 2.0
    hw_out = spec.w_out / 2.0
    hw_grid = float(fixed_hw_grid) if fixed_hw_grid is not None else (hw_out + GRID_PAD_PX)

    ax.set_facecolor(PALETTE["bg"])
    ax.set_aspect("equal", adjustable="box")

    # 1. Unit 1-px gridlines aligned strictly to cell boundaries [k - 0.5, k + 0.5]
    # Note: for odd W_out, hw_grid is a half-integer (.5); lines span [-hw_grid, +hw_grid].
    n_cells = int(round(2.0 * hw_grid))
    edges = np.linspace(-hw_grid, hw_grid, n_cells + 1)
    ax.vlines(edges, -hw_grid, hw_grid, colors=PALETTE["grid"], lw=0.45 if spec.w_out <= 31 else 0.35, zorder=1)
    ax.hlines(edges, -hw_grid, hw_grid, colors=PALETTE["grid"], lw=0.45 if spec.w_out <= 31 else 0.35, zorder=1)

    # 2. Guard band (W_guard \ W_in) using an explicit compound hole PathPatch so hatching never enters W_in
    inner_gd = np.array([[-hw_in, -hw_in], [-hw_in, hw_in], [hw_in, hw_in], [hw_in, -hw_in], [-hw_in, -hw_in]])
    rect_codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO, MplPath.CLOSEPOLY]
    gd_codes = np.array(rect_codes * 2)

    if spec.guard_shape == "circle":
        theta = np.linspace(0.0, 2.0 * np.pi, 129, endpoint=True)
        outer_circ = np.column_stack([hw_gd * np.cos(theta), hw_gd * np.sin(theta)])
        circ_codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(theta) - 2) + [MplPath.CLOSEPOLY]
        gd_patch = PathPatch(
            MplPath(np.concatenate([outer_circ, inner_gd]), np.array(circ_codes + rect_codes)),
            facecolor=PALETTE["guard_fill"],
            edgecolor=PALETTE["guard_hatch"],
            hatch="////",
            lw=0.6,
            zorder=3,
        )
        ax.add_patch(gd_patch)
        # Subtle dotted 25x25 square reference outline for comparison against circular clearance
        ax.add_patch(
            Rectangle(
                (-hw_gd, -hw_gd), spec.w_guard, spec.w_guard,
                fill=False, edgecolor=PALETTE["guard_border"], ls=":", lw=0.85, alpha=0.45, zorder=4,
            )
        )
        # Crisp circular guard outer border (R_guard = 12.5 cm)
        ax.add_patch(
            Circle(
                (0.0, 0.0), radius=hw_gd,
                fill=False, edgecolor=PALETTE["guard_border"], lw=1.55, zorder=5,
            )
        )
    else:
        outer_gd = np.array([[-hw_gd, -hw_gd], [hw_gd, -hw_gd], [hw_gd, hw_gd], [-hw_gd, hw_gd], [-hw_gd, -hw_gd]])
        gd_verts = np.concatenate([outer_gd, inner_gd])
        gd_patch = PathPatch(
            MplPath(gd_verts, gd_codes),
            facecolor=PALETTE["guard_fill"],
            edgecolor=PALETTE["guard_hatch"],
            hatch="////",
            lw=0.6,
            zorder=3,
        )
        ax.add_patch(gd_patch)
        # Clean crisp guard outer border (matches Panel-a style)
        ax.add_patch(
            Rectangle(
                (-hw_gd, -hw_gd), spec.w_guard, spec.w_guard,
                fill=False, edgecolor=PALETTE["guard_border"], lw=1.45, zorder=5,
            )
        )

    # 3. Outer annulus Omega (light steel-blue fill + steel-blue outline)
    if spec.kind == "4bar":
        L = float(spec.w_guard)
        g = hw_gd + 0.5  # bar center coordinate (12.0 for W_in=13, 14.0 for W_in=17)
        bars = [
            (-hw_gd, g - 0.5, L, 1.0),     # Top bar
            (-hw_gd, -g - 0.5, L, 1.0),    # Bottom bar
            (-g - 0.5, -hw_gd, 1.0, L),    # Left bar
            (g - 0.5, -hw_gd, 1.0, L),     # Right bar
        ]
        for bx, by, bw, bh in bars:
            ax.add_patch(
                Rectangle(
                    (bx, by), bw, bh,
                    facecolor=PALETTE["omega_fill"], edgecolor=PALETTE["omega_border"],
                    lw=1.55, zorder=4,
                )
            )
    elif spec.kind == "cardinal_radial":
        spokes = [
            (-0.5, hw_gd, 1.0, 3.0),           # North 3x1 radial spoke
            (-0.5, -(hw_gd + 3.0), 1.0, 3.0),  # South 3x1 radial spoke
            (-(hw_gd + 3.0), -0.5, 3.0, 1.0),  # West 3x1 radial spoke
            (hw_gd, -0.5, 3.0, 1.0),           # East 3x1 radial spoke
        ]
        for bx, by, bw, bh in spokes:
            ax.add_patch(
                Rectangle(
                    (bx, by), bw, bh,
                    facecolor=PALETTE["omega_fill"], edgecolor=PALETTE["omega_border"],
                    lw=1.55, zorder=4,
                )
            )
    elif spec.kind == "cardinal_tangential":
        pads = [
            (-1.5, hw_gd, 3.0, 1.0),           # North 3x1 tangential bar
            (-1.5, -(hw_gd + 1.0), 3.0, 1.0),  # South 3x1 tangential bar
            (-(hw_gd + 1.0), -1.5, 1.0, 3.0),  # West 3x1 tangential bar
            (hw_gd, -1.5, 1.0, 3.0),           # East 3x1 tangential bar
        ]
        for bx, by, bw, bh in pads:
            ax.add_patch(
                Rectangle(
                    (bx, by), bw, bh,
                    facecolor=PALETTE["omega_fill"], edgecolor=PALETTE["omega_border"],
                    lw=1.55, zorder=4,
                )
            )
    elif spec.kind == "sparse_square":
        # Light dashed underlying 1-px square perimeter track so sparse 4-5 cm skipping is obvious
        outer_om = np.array([[-hw_out, -hw_out], [hw_out, -hw_out], [hw_out, hw_out], [-hw_out, hw_out], [-hw_out, -hw_out]])
        hole_om = np.array([[-hw_gd, -hw_gd], [-hw_gd, hw_gd], [hw_gd, hw_gd], [hw_gd, -hw_gd], [-hw_gd, -hw_gd]])
        ax.add_patch(
            PathPatch(
                MplPath(np.concatenate([outer_om, hole_om]), gd_codes),
                facecolor=PALETTE["omega_fill"], alpha=0.25,
                edgecolor=PALETTE["omega_border"], ls="--", lw=1.0, zorder=3.5,
            )
        )
        # Crisp 1x1 steel-blue cell fills strictly on the 24 sampled pixels
        for dr_i, dc_i in zip(dr_om, dc_om):
            ax.add_patch(
                Rectangle(
                    (float(dc_i) - 0.5, float(-dr_i) - 0.5), 1.0, 1.0,
                    facecolor=PALETTE["omega_fill"], edgecolor=PALETTE["omega_border"],
                    lw=1.35, zorder=4.5,
                )
            )
    elif spec.kind == "iso_circle":
        # Subtle dashed steel-blue reference circle at R = 13.0 cm connecting the 16 sampled pixels
        ax.add_patch(
            Circle(
                (0.0, 0.0), radius=13.0,
                fill=False, edgecolor=PALETTE["omega_border"], ls="--", lw=1.15, alpha=0.65, zorder=4,
            )
        )
        # Crisp 1x1 steel-blue cell fills strictly on the 16 sampled pixels
        for dr_i, dc_i in zip(dr_om, dc_om):
            ax.add_patch(
                Rectangle(
                    (float(dc_i) - 0.5, float(-dr_i) - 0.5), 1.0, 1.0,
                    facecolor=PALETTE["omega_fill"], edgecolor=PALETTE["omega_border"],
                    lw=1.35, zorder=4.5,
                )
            )
    else:
        # Full outer square ring W_out \ W_guard (compound path with inner hole)
        outer_om = np.array([[-hw_out, -hw_out], [hw_out, -hw_out], [hw_out, hw_out], [-hw_out, hw_out], [-hw_out, -hw_out]])
        hole_om = np.array([[-hw_gd, -hw_gd], [-hw_gd, hw_gd], [hw_gd, hw_gd], [hw_gd, -hw_gd], [-hw_gd, -hw_gd]])
        om_patch = PathPatch(
            MplPath(np.concatenate([outer_om, hole_om]), gd_codes),
            facecolor=PALETTE["omega_fill"], edgecolor=PALETTE["omega_border"], lw=1.55, zorder=4,
        )
        ax.add_patch(om_patch)

    # 4. Exact sampled pixels in Omega as pixel-scaled vector Circles (zero overlap!)
    dot_r = 0.27 if spec.w_out <= 31 else 0.31
    circles = [Circle((float(dc), float(-dr)), radius=dot_r) for dr, dc in zip(dr_om, dc_om)]
    pc = PatchCollection(
        circles,
        facecolor=PALETTE["omega_dot"],
        edgecolor=PALETTE["omega_dot"],
        linewidths=0.4,
        zorder=7,
    )
    ax.add_collection(pc)

    # 5. Inner window W_in (coral-red fill + crimson border) & center pixel (0, 0)
    ax.add_patch(
        Rectangle(
            (-hw_in, -hw_in), spec.w_in, spec.w_in,
            facecolor=PALETTE["in_fill"], alpha=0.60, edgecolor="none", zorder=5,
        )
    )
    ax.add_patch(
        Rectangle(
            (-0.5, -0.5), 1.0, 1.0,
            facecolor=PALETTE["center_fill"], alpha=0.88, edgecolor="#9B1C1C", lw=0.8, zorder=6,
        )
    )
    ax.add_patch(
        Rectangle(
            (-hw_in, -hw_in), spec.w_in, spec.w_in,
            fill=False, edgecolor=PALETTE["in_border"], lw=1.9, zorder=8,
        )
    )

    # 6. Optional 12 x 7 px primary target footprint overlay centered inside W_in
    if show_target:
        ax.add_patch(
            Rectangle(
                (-TARGET_W_PX / 2.0, -TARGET_H_PX / 2.0), TARGET_W_PX, TARGET_H_PX,
                fill=False, edgecolor=PALETTE["target_edge"], ls="--", lw=1.4, zorder=9,
            )
        )

    # 7. Clean engineering brackets & leader-line callouts in whitespace outside grid
    scale_ref = hw_grid  # scales margins proportionally when W_out=49 or locked physical scale
    fs_b = 7.4 if compact_fonts else 8.4
    fs_c = 7.3 if compact_fonts else 8.3
    cap_sz = max(0.42, 0.028 * scale_ref)
    text_offset_h = cap_sz + max(0.55, 0.042 * scale_ref)
    text_offset_v = cap_sz + max(0.45, 0.032 * scale_ref)

    # Bottom horizontal brackets: W_in and W_out (generous vertical clearance below ticks)
    y_b1 = -(hw_grid + max(1.35, 0.095 * scale_ref))
    y_b2 = -(hw_grid + max(5.2, 0.36 * scale_ref))
    _draw_bracket_h(
        ax, -hw_in, hw_in, y_b1,
        f"$W_{{\\mathrm{{in}}}} = {spec.w_in}$ px ({spec.w_in} cm)",
        cap_h=cap_sz, text_offset=text_offset_h, fontsize=fs_b, ext_y_top=-hw_in,
    )
    _draw_bracket_h(
        ax, -hw_out, hw_out, y_b2,
        f"$W_{{\\mathrm{{out}}}} = {spec.w_out}$ px ({spec.w_out} cm)",
        cap_h=cap_sz, text_offset=text_offset_h, fontsize=fs_b, ext_y_top=-hw_out,
    )

    # Left vertical bracket: W_guard (or circular D_guard)
    x_bl = -(hw_grid + max(1.4, 0.10 * scale_ref))
    guard_bracket_lbl = (
        f"$D_{{\\mathrm{{guard}}}} = {spec.w_guard}$ cm ($R={hw_gd:.1f}$)"
        if spec.guard_shape == "circle"
        else f"$W_{{\\mathrm{{guard}}}} = {spec.w_guard}$ px ({spec.w_guard} cm)"
    )
    _draw_bracket_v(
        ax, x_bl, -hw_gd, hw_gd,
        guard_bracket_lbl,
        cap_w=cap_sz, text_offset=text_offset_v, fontsize=fs_b,
        ext_x_right=0.0 if spec.guard_shape == "circle" else -hw_gd,
    )

    # Dedicated callout zones around perimeter (guaranteed non-overlapping)
    call_x_right = hw_grid + max(1.4, 0.10 * scale_ref)

    # Top margin (above grid): Inner Tile / Test Core W_in (keeps left W_guard bracket 100% clear)
    in_anchor = (-max(0.5, 0.30 * hw_in), max(0.5, 0.30 * hw_in))
    top_text_y = hw_grid + max(1.4, 0.10 * scale_ref)
    ax.scatter([in_anchor[0]], [in_anchor[1]], s=18, color=PALETTE["leader"], zorder=12)
    ax.plot(
        [in_anchor[0], -max(2.0, 0.16 * scale_ref), -max(2.6, 0.22 * scale_ref)],
        [in_anchor[1], top_text_y, top_text_y],
        color=PALETTE["leader"], lw=1.05, zorder=11,
    )
    ax.text(
        -max(2.8, 0.24 * scale_ref), top_text_y,
        f"{'Inner Tile' if spec.w_in > 3 else 'Test Core'}: "
        f"$W_{{\\mathrm{{in}}}}={spec.w_in}\\times{spec.w_in}$ ({spec.w_in**2} px)\nCenter (0, 0) assigned",
        ha="right", va="center", fontsize=fs_c, color="#9B1C1C", linespacing=1.22,
        bbox=dict(facecolor="white", alpha=0.92, edgecolor="none", pad=1.2), zorder=13,
    )

    # Top-Right: Outer Annulus Omega
    if spec.kind == "4bar":
        om_anchor = (hw_gd - 2.0, hw_gd + 0.5)
    elif spec.kind == "cardinal_radial":
        om_anchor = (0.5, hw_gd + 1.5)
    elif spec.kind == "cardinal_tangential":
        om_anchor = (1.5, hw_gd + 0.5)
    elif spec.kind == "sparse_square":
        om_anchor = (hw_out, 9.0)
    elif spec.kind == "iso_circle":
        om_anchor = (9.5, 9.0)
    elif spec.w_out - spec.w_guard == 2:
        # 1-px closed square ring: anchor along right edge so all 4 corner pixels remain unobstructed
        om_anchor = (0.5 * (hw_gd + hw_out), hw_gd - 1.0)
    else:
        om_anchor = (0.5 * (hw_gd + hw_out), 0.5 * (hw_gd + hw_out))
    _draw_leader_callout(
        ax,
        anchor_xy=om_anchor,
        text_xy=(call_x_right, 0.74 * hw_grid),
        header=spec.omega_label,
        sub=spec.omega_sub,
        ha="left",
        hdr_color="#1D4E89",
        fontsize=fs_c,
    )

    # Middle-Right: Guard Band
    gd_anchor = (0.5 * (hw_in + hw_gd), 0.0)
    guard_hdr = "Circular Guard" if spec.guard_shape == "circle" else "Guard Band"
    guard_sub = (
        f"$D_{{\\mathrm{{guard}}}}={spec.w_guard}$ cm ($R={hw_gd:.1f}$)\nIsotropic clearance"
        if spec.guard_shape == "circle"
        else f"$t_{{\\mathrm{{guard}}}}={spec.t_guard}$ px/side\n($W_{{\\mathrm{{guard}}}}={spec.w_guard}\\times{spec.w_guard}$)"
    )
    _draw_leader_callout(
        ax,
        anchor_xy=gd_anchor,
        text_xy=(call_x_right, 0.05 * hw_grid),
        header=guard_hdr,
        sub=guard_sub,
        ha="left",
        hdr_color="#4A5568",
        fontsize=fs_c,
    )

    # Bottom-Right: Optional 12x7 target footprint callout
    if show_target:
        tgt_anchor = (TARGET_W_PX / 2.0, -TARGET_H_PX / 2.0)
        _draw_leader_callout(
            ax,
            anchor_xy=tgt_anchor,
            text_xy=(call_x_right, -0.68 * hw_grid),
            header="Primary Target",
            sub=f"${TARGET_W_PX}\\times{TARGET_H_PX}$ px (11.9×6.4 cm)",
            ha="left",
            hdr_color="#3B4D1B",
            fontsize=fs_c,
        )

    # Data limits leaving generous whitespace for brackets and callouts
    pad_l = max(8.5, 0.62 * scale_ref)
    pad_r = max(14.5, 0.98 * scale_ref)
    pad_b = max(9.0, 0.62 * scale_ref)
    pad_t = max(4.2, 0.30 * scale_ref)
    ax.set_xlim(-(hw_grid + pad_l), hw_grid + pad_r)
    ax.set_ylim(-(hw_grid + pad_b), hw_grid + pad_t)

    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    ax.set_title(panel_title, fontsize=9.8 if compact_fonts else 10.6, fontweight="bold", pad=6.0)


def _save_multi_format(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    include_pdf: bool = False,
) -> list[Path]:
    """Save figure in 300 DPI PNG (plus vector PDF when requested, and SVG if EXPORT_SVG is True)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    formats: list[tuple[str, int | None]] = [("png", 300)]
    if include_pdf:
        formats.append(("pdf", None))
    if EXPORT_SVG:
        formats.append(("svg", None))
    for ext, dpi in formats:
        p = out_dir / f"{stem}.{ext}"
        kw = {"bbox_inches": "tight", "facecolor": "white"}
        if dpi is not None:
            kw["dpi"] = dpi
        fig.savefig(p, **kw)
        saved.append(p)
    return saved


def _draw_archc_family_summary_card(
    ax_card: plt.Axes,
    metrics_rows: list[tuple[str, int, int, float, int, float]],
) -> None:
    """Render shared legend, Architecture C union test statistic, and 5-config ablation summary card."""
    ax_card.axis("off")
    ax_card.set_xlim(0.0, 1.0)
    ax_card.set_ylim(0.0, 1.0)

    # Outer card container
    ax_card.add_patch(
        Rectangle(
            (0.02, 0.02), 0.96, 0.96,
            facecolor="#F7FAFC", edgecolor="#CBD5E0", lw=1.2, zorder=1,
        )
    )

    ax_card.text(
        0.50, 0.93,
        "Architecture C Test Statistic & Ablation Matrix",
        ha="center", va="top", fontsize=9.8, fontweight="bold", color="#1A202C", zorder=3,
    )

    formula_line = (
        r"$S_{\mathrm{ArchC}} = \sqrt{\frac{\mathrm{Vol}_{5}^{3\mathrm{EM}}(\Omega \cup W_{\mathrm{in}})}"
        r"{\mathrm{Vol}_{5}^{3\mathrm{EM}}(\Omega)}}$"
    )
    ax_card.text(
        0.50, 0.79,
        formula_line,
        ha="center", va="center", fontsize=11.0, color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CBD5E0", lw=0.9),
        zorder=3,
    )

    # Compact legend items
    legend_items = [
        (0.08, 0.63, PALETTE["in_fill"], PALETTE["in_border"], None, "Inner Core $W_{\\mathrm{in}}$ ($3\\times 3$, 9 px)"),
        (0.08, 0.56, PALETTE["guard_fill"], PALETTE["guard_border"], "////", "Guard Band (25 cm, $t_{\\mathrm{guard}}=11$ px)"),
        (0.08, 0.49, PALETTE["omega_fill"], PALETTE["omega_border"], None, "Sampled Background $\\Omega$ (dark-blue dots)"),
        (0.08, 0.42, "none", PALETTE["target_edge"], None, f"Primary Target (${TARGET_W_PX}\\times{TARGET_H_PX}$ px, dashed)"),
    ]
    for lx, ly, fc, ec, ht, label in legend_items:
        ls = "--" if fc == "none" else "-"
        ax_card.add_patch(
            Rectangle(
                (lx, ly - 0.018), 0.055, 0.036,
                facecolor=fc, edgecolor=ec, hatch=ht, ls=ls, lw=1.2, zorder=3,
            )
        )
        if fc == PALETTE["omega_fill"]:
            ax_card.scatter([lx + 0.0275], [ly], s=14, color=PALETTE["omega_dot"], zorder=4)
        ax_card.text(lx + 0.075, ly, label, ha="left", va="center", fontsize=8.0, color="#2D3748", zorder=3)

    # Compact verified metrics table
    header = f"{'Cfg':4s} {'|Ω|':>4s} {'|U|':>4s} {'|U|/|Ω|':>7s} {'W_out':>5s} {'NN_min':>7s}"
    lines = [header, "-" * len(header)]
    for tag, n_om, n_u, ratio, w_out, nn_min in metrics_rows:
        lines.append(f"{tag:4s} {n_om:4d} {n_u:4d} {ratio:7.3f} {w_out:5d} {nn_min:4.1f} cm")
    ax_card.text(
        0.50, 0.21,
        "\n".join(lines),
        ha="center", va="center", fontsize=7.6, family="monospace", color="#1A202C",
        linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#E2E8F0", lw=0.8),
        zorder=3,
    )


def render_archc_schematics(spec_map: dict[str, WindowSpec]) -> list[Path]:
    """
    Render all 5 Architecture C standalone schematics (each with bottom formula callout box),
    the 5-panel Architecture C family overview at locked 1:1 physical scale, and the optional
    1x2 Architecture C0 vs. R-LRX physical-scale comparison figure under `ARCHC_OUT_DIR`
    in both 300 DPI PNG and vector PDF.
    """
    ARCHC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    metrics_rows: list[tuple[str, int, int, float, int, float]] = []

    print("\n--- Verified Architecture C Window Configurations (All W_in = 3x3, 9 px) ---")
    print(
        f"{'Key':38s} | {'|W_in|':>6s} | {'|Omega|':>7s} | {'|Om U W_in|':>11s} | "
        f"{'|U|/|Om|':>8s} | {'W_out':>5s} | {'R_min':>6s} | {'R_max':>6s} | {'NN_min_cm':>9s}"
    )
    print("-" * 116)

    formula_line = (
        r"$S_{\mathrm{ArchC}} = \sqrt{\frac{\mathrm{Vol}_{5}^{3\mathrm{EM}}(\Omega \cup W_{\mathrm{in}})}"
        r"{\mathrm{Vol}_{5}^{3\mathrm{EM}}(\Omega)}}$"
    )

    for spec in ARCHC_SPECS:
        dr_in, _, dr_om, dc_om = verify_archc_geometry(spec)
        n_in = int(dr_in.size)
        n_om = int(dr_om.size)
        n_u = n_in + n_om
        ratio = n_u / n_om
        radii = np.hypot(dr_om.astype(np.float64), dc_om.astype(np.float64))
        r_min, r_max = float(np.min(radii)), float(np.max(radii))
        nn_min = compute_min_nn_dist(dr_om, dc_om)
        metrics_rows.append((spec.short_tag, n_om, n_u, ratio, spec.w_out, nn_min))

        print(
            f"{spec.key:38s} | {n_in:6d} | {n_om:7d} | {n_u:11d} | "
            f"{ratio:8.4f} | {spec.w_out:5d} | {r_min:6.2f} | {r_max:6.2f} | {nn_min:9.2f}"
        )

        # 1. Standalone Architecture C schematic (~7.0 x 7.2 in) with bottom formula callout box
        fig = plt.figure(figsize=(7.0, 7.2), constrained_layout=True)
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.16], hspace=0.02)
        ax = fig.add_subplot(gs[0])
        ax_formula = fig.add_subplot(gs[1])
        ax_formula.axis("off")

        draw_window_schematic(
            ax,
            spec,
            panel_title=spec.subtitle,
            show_target=SHOW_TARGET_OVERLAY,
        )
        ax.set_title(
            spec.subtitle,
            fontsize=8.8,
            fontweight="medium",
            color="#4A5568",
            pad=4.0,
        )
        fig.suptitle(
            spec.title,
            fontsize=10.8,
            fontweight="bold",
            color="#1A202C",
        )

        summary_line = (
            f"$|W_{{\\mathrm{{in}}}}| = {n_in}$ px   |   $|\\Omega| = {n_om}$ px ({spec.omega_summary_tag})   |   "
            f"$|\\Omega \\cup W_{{\\mathrm{{in}}}}| = {n_u}$ px"
        )
        ax_formula.text(
            0.5,
            0.52,
            f"{formula_line}\n{summary_line}",
            ha="center",
            va="center",
            fontsize=9.3,
            color="#1A202C",
            linespacing=1.75,
            bbox=dict(
                boxstyle="round,pad=0.55",
                facecolor="#F7FAFC",
                edgecolor="#CBD5E0",
                linewidth=1.1,
            ),
            transform=ax_formula.transAxes,
        )

        saved.extend(_save_multi_format(fig, ARCHC_OUT_DIR, spec.out_stem, include_pdf=True))
        plt.close(fig)

    # 2. Combined 5-Panel Architecture C Family Overview (2 x 3 grid at locked 1:1 physical scale)
    family_hw = max(s.w_out / 2.0 + GRID_PAD_PX for s in ARCHC_SPECS)
    family_titles = [
        "(a) C0 Complete Square (104 px)",
        "(b) C1a Cardinal 3×1 Radial (12 px)",
        "(c) C1b Cardinal 3×1 Tangential (12 px)",
        "(d) C2 Sparse Square Perimeter (24 px)",
        "(e) C3 Iso-Radius Circle (16 px)",
    ]
    fig_fam, axes_fam = plt.subplots(2, 3, figsize=(16.2, 11.2), constrained_layout=True)
    flat_axes = axes_fam.ravel()
    for ax_f, sp, ptitle in zip(flat_axes[:5], ARCHC_SPECS, family_titles):
        draw_window_schematic(
            ax_f,
            sp,
            panel_title=ptitle,
            show_target=SHOW_TARGET_OVERLAY,
            fixed_hw_grid=family_hw,
            compact_fonts=True,
        )
    _draw_archc_family_summary_card(flat_axes[5], metrics_rows)
    fig_fam.suptitle(
        "Architecture C ($\\mathrm{Vol}_{5}^{3\\mathrm{EM}}$) Annular Union Window Family — Locked 1:1 Physical Scale (1 cm GSD)",
        fontsize=12.2,
        fontweight="bold",
        color="#1A202C",
    )
    saved.extend(
        _save_multi_format(
            fig_fam,
            ARCHC_OUT_DIR,
            "fig_win_ArchC_family_5configs",
            include_pdf=True,
        )
    )
    plt.close(fig_fam)

    # 3. Optional 1 x 2 Side-by-Side Comparison: Architecture C0 vs. Literature R-LRX / Local PCA
    if RENDER_ARCHC_VS_RLRX_PAIR:
        rlrx_spec = spec_map["window_RLRX_PCA_lit"]
        pair_specs = [ARCHC_SPEC, rlrx_spec]
        shared_hw = (
            max(s.w_out / 2.0 + GRID_PAD_PX for s in pair_specs)
            if ARCHC_PAIR_MATCH_PHYSICAL_SCALE
            else None
        )

        fig_pair, axes_pair = plt.subplots(1, 2, figsize=(13.0, 6.2), constrained_layout=True)
        for ax_p, sp in zip(axes_pair, pair_specs):
            draw_window_schematic(
                ax_p,
                sp,
                panel_title=sp.short_title,
                show_target=SHOW_TARGET_OVERLAY,
                fixed_hw_grid=shared_hw,
                compact_fonts=True,
            )

        sample_ratio = rlrx_spec.expected_omega / ARCHC_SPEC.expected_omega
        fig_pair.suptitle(
            f"Matched 3×3 Core & 25×25 Guard (1 cm GSD): Architecture C0 ($|\\Omega|=104$) vs. "
            f"R-LRX / Local PCA ($M=456$, {sample_ratio:.1f}× larger background sample)",
            fontsize=11.0,
            fontweight="bold",
            color="#1A202C",
        )
        saved.extend(
            _save_multi_format(
                fig_pair,
                ARCHC_OUT_DIR,
                "fig_win_ArchC_vs_RLRX_comparison",
                include_pdf=True,
            )
        )
        plt.close(fig_pair)

    return saved


# =============================================================================
# MAIN RENDERING PIPELINE
# =============================================================================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render pixel-exact 2D window schematics (Architecture B1, R-LRX, and Architecture C)."
    )
    parser.add_argument(
        "--only",
        choices=["all", "b1", "archC"],
        default="all",
        help="Select figure suite to render: 'archC' (Architecture C only), 'b1' (B1 & R-LRX only), or 'all'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    if args.only == "archC":
        ARCHC_OUT_DIR.mkdir(parents=True, exist_ok=True)
        log_path = ARCHC_OUT_DIR / "archC_schematics_summary.txt"
    else:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        log_path = OUT_DIR / "window_schematics_summary.txt"

    tee = TeeLogger(log_path)
    sys.stdout = tee
    try:
        print("=" * 98)
        print("Pixel-Exact Implemented Window Schematics Renderer (Pure Matplotlib Vector)")
        print("=" * 98)
        print(f"Render Mode           : --only {args.only}")
        if args.only in ("all", "b1"):
            print(f"B1 Output Directory   : {OUT_DIR}")
            print(f"COMPARISON_W_IN       : {COMPARISON_W_IN} px")
            print(f"MATCH_PHYSICAL_SCALE  : {MATCH_PHYSICAL_SCALE}")
        if args.only in ("all", "archC"):
            print(f"ArchC Output Directory: {ARCHC_OUT_DIR}")
            print(f"RENDER_ARCHC_VS_RLRX  : {RENDER_ARCHC_VS_RLRX_PAIR} (physical scale={ARCHC_PAIR_MATCH_PHYSICAL_SCALE})")
        print(f"SHOW_TARGET_OVERLAY   : {SHOW_TARGET_OVERLAY} ({TARGET_W_PX}x{TARGET_H_PX} px)")

        saved_files: list[Path] = []
        spec_map = {s.key: s for s in WINDOW_SPECS}

        if args.only in ("all", "b1"):
            print("\n--- Verified Implemented Window Configurations ---")
            print(f"{'Key':24s} | {'|W_in|':>8s} | {'W_guard':>7s} | {'W_out':>5s} | {'|Omega|':>7s} | {'|Om|/|W_in|':>11s}")
            print("-" * 78)
            for spec in WINDOW_SPECS:
                dr_in, _, dr_om, _ = resolve_spec_offsets(spec)
                print(
                    f"{spec.key:24s} | {dr_in.size:4d} ({spec.w_in:2d}) | {spec.w_guard:7d} | "
                    f"{spec.w_out:5d} | {dr_om.size:7d} | {dr_om.size / dr_in.size:11.4f}"
                )

                # 1. Standalone 6.5 x 6.5 in figure
                fig, ax = plt.subplots(figsize=(6.8, 6.5), constrained_layout=True)
                draw_window_schematic(ax, spec, panel_title=spec.title, show_target=SHOW_TARGET_OVERLAY)
                saved_files.extend(_save_multi_format(fig, OUT_DIR, spec.out_stem))
                plt.close(fig)

            # 2. Combined 1 x 3 Comparison Figure (16 x 5.8 in)
            if COMPARISON_W_IN == 13:
                comp_specs = [
                    spec_map["window_B1_w13_fullbar"],
                    spec_map["window_B1_w13_budget"],
                    spec_map["window_RLRX_PCA_lit"],
                ]
            elif COMPARISON_W_IN == 17:
                # Build matching W_in=17 fullbar spec dynamically alongside W_in=17 budget and R_LRX_lit
                w17_full = WindowSpec(
                    key="window_B1_w17_fullbar",
                    out_stem="fig_win_B1_w17_fullbar",
                    title="1-px 4-Bar Annulus ($W_{\\mathrm{in}}=17$, $|\\Omega|=108$)",
                    short_title="1-px 4-Bar Annulus ($W_{\\mathrm{in}}=17$, $|\\Omega|=108$)",
                    kind="4bar",
                    w_in=17,
                    w_guard=27,
                    w_out=29,
                    t_guard=5,
                    regime="C",
                    expected_omega=108,
                    omega_label="4-Bar Annulus ($\\Omega$)",
                    omega_sub="Regime C ($n_{\\mathrm{bar}}=27$)\n$|\\Omega|=108$ px ($0.37\\times |W_{\\mathrm{in}}|$)",
                )
                comp_specs = [w17_full, spec_map["window_B1_w17_budget"], spec_map["window_RLRX_PCA_lit"]]
            else:
                raise ValueError(f"COMPARISON_W_IN must be 13 or 17, got {COMPARISON_W_IN}")

            shared_hw = max(s.w_out / 2.0 + GRID_PAD_PX for s in comp_specs) if MATCH_PHYSICAL_SCALE else None
            fig_cmp, axes_cmp = plt.subplots(1, 3, figsize=(16.5, 5.8), constrained_layout=True)
            panel_tags = [" ", " ", " "]
            for ax, tag, sp in zip(axes_cmp, panel_tags, comp_specs):
                draw_window_schematic(
                    ax,
                    sp,
                    panel_title=f"{tag} {sp.short_title}",
                    show_target=SHOW_TARGET_OVERLAY,
                    fixed_hw_grid=shared_hw,
                    compact_fonts=True,
                )
            fig_cmp.suptitle(
                f"Annular Windows at 1 cm GSD ($W_{{\\mathrm{{in}}}}={COMPARISON_W_IN}$, 1-px 4-Bar) vs. Local-PCA and RX Literature Implementations",
                fontsize=11.8, fontweight="bold",
            )
            saved_files.extend(_save_multi_format(fig_cmp, OUT_DIR, "fig_win_comparison_B1_vs_RLRX"))
            plt.close(fig_cmp)

        if args.only in ("all", "archC"):
            saved_files.extend(render_archc_schematics(spec_map))

        print(f"\nExported {len(saved_files)} vector/PNG schematic files in {time.perf_counter() - t0:.2f}s:")
        for fp in saved_files:
            print(f"  - {fp.relative_to(SCRIPT_DIR)} ({fp.stat().st_size / 1024:.1f} KB)")
        print(f"Saved runtime summary : {log_path}")
    finally:
        sys.stdout = tee._terminal
        tee.close()


if __name__ == "__main__":
    main()
