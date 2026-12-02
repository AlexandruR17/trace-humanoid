"""Clasificarea traversabilității: ce mod de deplasare cere fiecare celulă.

Baseline bazat pe reguli (geometrie). În raport se compară cu varianta învățată
(rețea mică antrenată pe reușitele/eșecurile politicii RL în simulare).

Reguli:
  * spațiul liber vertical (clearance) decide modul minim: mers / ghemuit / târâre
  * treapta față de vecini > max_step al modului => modul următor sau blocat
  * pantă > max_slope => blocat
  * "umflare" cu raza robotului: o celulă primește cel mai restrictiv mod din jurul ei
"""
from __future__ import annotations

import warnings

import numpy as np

from sar.config import MODES, MOVABLE_MODES, ROBOT_RADIUS, Mode


def max_filter(arr: np.ndarray, radius_cells: int, fill) -> np.ndarray:
    """Maxim pe un disc de rază dată (dilatare morfologică)."""
    if radius_cells <= 0:
        return arr.copy()
    r = radius_cells
    p = np.pad(arr, r, mode="constant", constant_values=fill)
    out = arr.copy()
    for dx in range(-r, r + 1):
        for dy in range(-r, r + 1):
            if dx * dx + dy * dy > r * r:
                continue
            out = np.maximum(out, p[r + dx:r + dx + arr.shape[0], r + dy:r + dy + arr.shape[1]])
    return out


def step_height(ground: np.ndarray) -> np.ndarray:
    """Diferența maximă de înălțime față de vecinii din 8-vecinătate."""
    g = np.where(np.isfinite(ground), ground, np.nan)
    p = np.pad(g, 1, mode="edge")
    diffs = [np.abs(p[1 + dx:1 + dx + g.shape[0], 1 + dy:1 + dy + g.shape[1]] - g)
             for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # celule complet necunoscute
        return np.nan_to_num(np.nanmax(np.stack(diffs), axis=0), nan=0.0)


def classify(ground: np.ndarray, clearance: np.ndarray, known: np.ndarray, resolution: float,
             max_slope_deg: float = 30.0, unknown_mode: Mode | None = None) -> np.ndarray:
    """Matrice cu Mode (int) pentru fiecare celulă.

    unknown_mode: ce mod se presupune pentru celulele necunoscute
                  (None => BLOCKED; Mode.WALK => explorare optimistă).
    """
    modes = np.full(ground.shape, int(Mode.BLOCKED), dtype=int)
    step = step_height(ground)
    slope = np.degrees(np.arctan(step / resolution))
    clr = np.nan_to_num(clearance, nan=0.0)
    for m in reversed(MOVABLE_MODES):  # de la cel mai restrictiv la cel mai permisiv
        spec = MODES[m]
        ok = known & (clr >= spec.min_clearance) & (step <= spec.max_step) & (slope <= max_slope_deg)
        modes[ok] = int(m)
    if unknown_mode is not None:
        modes[~known] = int(unknown_mode)
    r = int(np.ceil(ROBOT_RADIUS / resolution))
    return max_filter(modes, r, fill=int(Mode.BLOCKED))
