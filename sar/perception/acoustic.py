"""Localizarea acustică a victimelor (voce / bătăi în moloz).

  * simulare: semnal sursă -> întârzieri fracționare la fiecare microfon, atenuare 1/r,
    atenuare suplimentară prin moloz, zgomot pe fiecare canal (SNR dat)
  * GCC-PHAT: diferența de timp de sosire (TDOA) pentru fiecare pereche de microfoane
  * direcția sursei (DOA) prin cele mai mici pătrate, model de undă plană:
        t_i - t_j = -(p_i - p_j) . u / c
  * triangulare: intersecția în sensul celor mai mici pătrate a direcțiilor
    măsurate din mai multe poziții ale robotului
"""
from __future__ import annotations

import itertools

import numpy as np

SPEED_OF_SOUND = 343.0

# 4 microfoane pe capul robotului (cadrul capului, m): 3 în plan + 1 sus => 3D
DEFAULT_MIC_POSITIONS = np.array([
    [0.07, 0.0, 0.0],
    [-0.035, 0.0606, 0.0],
    [-0.035, -0.0606, 0.0],
    [0.0, 0.0, 0.07],
])


def _yaw_matrix(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def source_signal(kind: str, fs: int, duration: float, rng: np.random.Generator) -> np.ndarray:
    n = int(fs * duration)
    if kind == "voice":
        # zgomot limitat în banda vocii (300-3400 Hz) cu anvelopă de silabe
        spec = np.fft.rfft(rng.normal(size=n))
        f = np.fft.rfftfreq(n, 1 / fs)
        spec[(f < 300) | (f > 3400)] = 0
        sig = np.fft.irfft(spec, n)
        t = np.arange(n) / fs
        env = 0.6 + 0.4 * np.sin(2 * np.pi * 4.0 * t) ** 2
        return sig * env
    if kind == "knock":
        sig = np.zeros(n)
        for k in range(3):
            start = int((0.05 + 0.08 * k) * fs)
            m = min(int(0.03 * fs), n - start)
            if m <= 0:
                break
            t = np.arange(m) / fs
            sig[start:start + m] += np.sin(2 * np.pi * 900 * t) * np.exp(-t / 0.004)
        return sig
    raise ValueError(kind)


def fractional_delay(sig: np.ndarray, delay_s: float, fs: int) -> np.ndarray:
    n = len(sig)
    spec = np.fft.rfft(sig, 2 * n)
    f = np.fft.rfftfreq(2 * n, 1 / fs)
    return np.fft.irfft(spec * np.exp(-2j * np.pi * f * delay_s), 2 * n)[:n]


def simulate_array(source_pos, head_pos, head_yaw: float, *, kind: str = "voice", fs: int = 48000,
                   duration: float = 0.25, snr_db: float = 20.0, rubble_atten_db: float = 0.0,
                   mic_positions: np.ndarray = DEFAULT_MIC_POSITIONS, rng=None) -> np.ndarray:
    """Semnalele (M, N) captate de matricea de microfoane."""
    rng = rng or np.random.default_rng()
    src = source_signal(kind, fs, duration, rng)
    pad = np.zeros(int(0.02 * fs))
    src = np.concatenate([pad, src, pad])
    mics_world = np.asarray(head_pos) + mic_positions @ _yaw_matrix(head_yaw).T
    dists = np.linalg.norm(mics_world - np.asarray(source_pos), axis=1)
    gain = 10 ** (-rubble_atten_db / 20) / np.maximum(dists, 0.1)
    out = np.stack([g * fractional_delay(src, d / SPEED_OF_SOUND, fs) for g, d in zip(gain, dists)])
    p_sig = np.mean(out ** 2)
    out += rng.normal(0, np.sqrt(p_sig / 10 ** (snr_db / 10)), out.shape)
    return out


def gcc_phat(sig: np.ndarray, ref: np.ndarray, fs: int, max_tau: float | None = None,
             interp: int = 16) -> float:
    """Întârzierea lui sig față de ref (s); pozitivă dacă sig ajunge mai târziu."""
    n = len(sig) + len(ref)
    r = np.fft.rfft(sig, n) * np.conj(np.fft.rfft(ref, n))
    cc = np.fft.irfft(r / (np.abs(r) + 1e-12), interp * n)
    max_shift = interp * n // 2
    if max_tau is not None:
        max_shift = min(int(interp * fs * max_tau), max_shift)
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))
    return (np.argmax(np.abs(cc)) - max_shift) / float(interp * fs)


def estimate_doa(signals: np.ndarray, fs: int, mic_positions: np.ndarray = DEFAULT_MIC_POSITIONS):
    """Direcția sursei în cadrul capului. Returnează (vector unitar u, azimut rad, elevație rad)."""
    max_tau = 1.1 * np.max(np.linalg.norm(mic_positions[:, None] - mic_positions[None], axis=-1)) / SPEED_OF_SOUND
    rows, rhs = [], []
    for i, j in itertools.combinations(range(len(mic_positions)), 2):
        tau_ij = gcc_phat(signals[i], signals[j], fs, max_tau)
        rows.append(mic_positions[i] - mic_positions[j])
        rhs.append(-SPEED_OF_SOUND * tau_ij)
    u, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    u = u / (np.linalg.norm(u) + 1e-12)
    return u, float(np.arctan2(u[1], u[0])), float(np.arcsin(np.clip(u[2], -1, 1)))


def bearing_world(signals: np.ndarray, fs: int, head_yaw: float,
                  mic_positions: np.ndarray = DEFAULT_MIC_POSITIONS) -> float:
    """Azimutul sursei în cadrul lumii (rad)."""
    _, az, _ = estimate_doa(signals, fs, mic_positions)
    return float(np.arctan2(np.sin(az + head_yaw), np.cos(az + head_yaw)))


def triangulate(observations: list[tuple[np.ndarray, float]]):
    """Poziția 2D a sursei din observații (poziție_robot_xy, azimut_lume).

    Minimizează suma distanțelor perpendiculare la pătrat față de dreptele de vizare.
    Returnează (poziție, rezidual RMS m) sau (None, inf) dacă geometria e degenerată.
    """
    if len(observations) < 2:
        return None, float("inf")
    a, b, projs = np.zeros((2, 2)), np.zeros(2), []
    for p, th in observations:
        d = np.array([np.cos(th), np.sin(th)])
        proj = np.eye(2) - np.outer(d, d)
        a += proj
        b += proj @ np.asarray(p, dtype=float)
        projs.append((proj, np.asarray(p, dtype=float), d))
    if np.linalg.cond(a) > 1e6:
        return None, float("inf")
    x = np.linalg.solve(a, b)
    # sursa trebuie să fie în fața fiecărui observator
    if any((x - p) @ d < 0 for _, p, d in projs):
        return None, float("inf")
    res = np.sqrt(np.mean([np.sum((proj @ (x - p)) ** 2) for proj, p, _ in projs]))
    return x, float(res)


# ---------------------------------------------------------------- răspunsul victimei: „bateți de două ori”
def knock_reply(times, fs: int, duration: float, snr_db: float, rng) -> np.ndarray:
    """Un microfon: câte o bătaie (impuls amortizat) la fiecare moment din `times`, plus zgomot de fond."""
    n = int(fs * duration)
    sig, t = np.zeros(n), np.arange(int(0.12 * fs)) / fs
    hit = np.exp(-t / 0.018) * (np.sin(2 * np.pi * 420 * t) + 0.6 * np.sin(2 * np.pi * 1150 * t))
    for tk in times:
        i = int(tk * fs)
        m = min(len(hit), n - i)
        if m > 0:
            sig[i:i + m] += rng.uniform(0.8, 1.0) * hit[:m]
    return sig + rng.normal(0, 0.5 * 10 ** (-snr_db / 20), n)


def count_knocks(sig: np.ndarray, fs: int, k: float = 6.0, dead_time: float = 0.12) -> int:
    """Câte bătăi se aud: vârfuri ale energiei pe ferestre de 10 ms, peste fondul estimat cu mediana."""
    w = int(0.01 * fs)
    e = np.sqrt(np.mean(sig[: len(sig) // w * w].reshape(-1, w) ** 2, 1))
    med = np.median(e)
    thr = med + k * 1.4826 * np.median(np.abs(e - med)) + 0.5 * med
    n, last = 0, -1.0
    for i in np.flatnonzero(e > thr):
        t = i * w / fs
        if t - last > dead_time:
            n += 1
        last = t
    return n
