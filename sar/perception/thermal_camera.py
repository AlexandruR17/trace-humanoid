"""Cameră termică simulată (Isaac Sim nu are una nativă).

Intrări (din Isaac Sim / Replicator): segmentare semantică + adâncime.
Pași:
  1. temperatura fiecărui pixel din clasa semantică (+ variație per instanță și spațială)
  2. atenuare prin praf/fum: T_ap = tau * T_obj + (1 - tau) * T_aer, tau = exp(-beta * d)
     (aproximare liniară a transferului radiativ, valabilă pentru diferențe mici de temperatură)
  3. rezoluție de senzor microbolometric (ex. 160x120), blur optic, zgomot NETD
  4. conversie la imagine 8 biți pe un interval fix de temperatură

Conține și un detector clasic (prag + componente conexe), folosit ca bază de
comparație pentru YOLO în raport.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# (medie °C, abatere între instanțe °C)
DEFAULT_CLASS_TEMPS = {
    "background": (17.0, 1.0),
    "rubble": (18.0, 2.0),
    "concrete": (17.5, 1.5),
    "metal": (15.5, 1.5),
    "wood": (18.5, 1.5),
    "victim_skin": (34.0, 0.8),
    "victim_clothes": (29.0, 1.5),
}


@dataclass
class ThermalCameraConfig:
    out_width: int = 160
    out_height: int = 120
    air_temp: float = 17.0
    dust_extinction: float = 0.05   # 1/m; 0 = aer curat, 0.3+ = praf dens
    netd: float = 0.05              # K, zgomot echivalent
    blur_sigma_px: float = 0.8      # în pixeli de ieșire
    spatial_noise: float = 0.3      # K, textură pe suprafețe
    t_range: tuple = (10.0, 40.0)   # interval pentru conversia la 8 biți
    class_temps: dict = field(default_factory=lambda: dict(DEFAULT_CLASS_TEMPS))


def _gaussian_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    k = _gaussian_kernel(sigma)
    r = len(k) // 2
    h, w = img.shape
    p = np.pad(img, r, mode="edge")                          # (h+2r, w+2r)
    tmp = sum(k[i] * p[:, i:i + w] for i in range(len(k)))   # orizontal -> (h+2r, w)
    return sum(k[i] * tmp[i:i + h, :] for i in range(len(k)))  # vertical -> (h, w)


def area_downsample(img: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = img.shape
    ys = np.linspace(0, h, out_h + 1).astype(int)
    xs = np.linspace(0, w, out_w + 1).astype(int)
    rows = np.add.reduceat(img, ys[:-1], axis=0) / np.diff(ys)[:, None]
    return np.add.reduceat(rows, xs[:-1], axis=1) / np.diff(xs)[None, :]


class ThermalCamera:
    def __init__(self, cfg: ThermalCameraConfig | None = None, seed: int | None = None):
        self.cfg = cfg or ThermalCameraConfig()
        self.rng = np.random.default_rng(seed)

    def temperature_field(self, semantic: np.ndarray, id_to_class: dict,
                          instance: np.ndarray | None = None) -> np.ndarray:
        """Temperatura obiectelor (°C) la rezoluția de intrare."""
        t = np.full(semantic.shape, self.cfg.air_temp, dtype=float)
        for sid, cname in id_to_class.items():
            mean, std = self.cfg.class_temps.get(cname, DEFAULT_CLASS_TEMPS["background"])
            mask = semantic == sid
            if not mask.any():
                continue
            if instance is None:
                t[mask] = mean + self.rng.normal(0, std)
            else:
                for iid in np.unique(instance[mask]):
                    t[mask & (instance == iid)] = mean + self.rng.normal(0, std)
        t += self.rng.normal(0, self.cfg.spatial_noise, t.shape)
        return t

    def render(self, semantic: np.ndarray, depth: np.ndarray, id_to_class: dict,
               instance: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Returnează (temperaturi aparente °C la rezoluția senzorului, imagine uint8)."""
        return self._image(self.temperature_field(semantic, id_to_class, instance), depth)

    def render_field(self, surface: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """La fel, când temperatura fiecărui pixel e deja știută."""
        return self._image(surface + self.rng.normal(0, self.cfg.spatial_noise, surface.shape), depth)

    def _image(self, t_obj: np.ndarray, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        d = np.nan_to_num(depth, nan=50.0, posinf=50.0)
        tau = np.exp(-c.dust_extinction * d)
        t_app = tau * t_obj + (1 - tau) * c.air_temp
        t_low = area_downsample(t_app, c.out_height, c.out_width)
        t_low = gaussian_blur(t_low, c.blur_sigma_px)
        t_low = t_low + self.rng.normal(0, c.netd, t_low.shape)
        lo, hi = c.t_range
        img8 = (np.clip((t_low - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        return t_low, img8


def detect_hot_blobs(temps: np.ndarray, threshold: float = 27.0, min_area: int = 6):
    """Detector clasic: prag + componente conexe (4-vecinătate).

    Returnează listă de dicturi: bbox (x0, y0, x1, y1), centroid (x, y), area, t_max.
    """
    mask = temps > threshold
    labels = np.zeros(mask.shape, dtype=int)
    blobs, cur = [], 0
    h, w = mask.shape
    for y0, x0 in zip(*np.nonzero(mask)):
        if labels[y0, x0]:
            continue
        cur += 1
        stack, pix = [(y0, x0)], []
        labels[y0, x0] = cur
        while stack:
            y, x = stack.pop()
            pix.append((y, x))
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = cur
                    stack.append((ny, nx))
        if len(pix) < min_area:
            continue
        ys, xs = np.array(pix).T
        blobs.append({
            "bbox": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
            "centroid": (float(xs.mean()), float(ys.mean())),
            "area": len(pix),
            "t_max": float(temps[ys, xs].max()),
        })
    return blobs
