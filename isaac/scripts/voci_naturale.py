"""Generează replicile misiunii cu voci neurale românești (Emil și Alina, de la Microsoft). Se rulează o singură dată.

    uv run --no-project --with edge-tts --with soundfile --with numpy python voci_naturale.py

Are nevoie de internet: trimite la Microsoft doar textele din `assets/sunete/replici.json`, prin serviciul „Citire cu voce
tare” din Edge. Fișierele rămân pe acest PC, în `assets/sunete/naturale` (nu se urcă pe GitHub), iar misiunea le folosește
automat. Ca să revii la vocile vechi, șterge dosarul `naturale`.
"""
import argparse
import io
import json
import os

import numpy as np
import soundfile as sf

FOLDER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trace_isaac", "assets", "sunete"))
RATE = 22050
# cine vorbește, după prima literă a numelui: (voce, ritm, înălțime, banda difuzorului [Hz])
CAST = {
    "r": ("ro-RO-EmilNeural", "+4%", "+0Hz", (110, 9500)),  # robotul
    "c": ("ro-RO-EmilNeural", "+4%", "+0Hz", (110, 9500)),  # robotul, răspuns la o comandă
    "v": ("ro-RO-AlinaNeural", "-6%", "+0Hz", (80, 10500)),  # victima
    "s": ("ro-RO-EmilNeural", "+8%", "-14Hz", (80, 10500)),  # salvatorul
}
RADIO = {"s_receptionat": (350, 3400)}  # se aude prin stație


def shape(x: np.ndarray, rate: int, band: tuple[float, float]) -> np.ndarray:
    """Trece la 22 050 Hz, păstrează banda difuzorului, taie tăcerea de la capete și aduce la același nivel."""
    x = x if x.ndim == 1 else x.mean(1)
    n = round(len(x) * RATE / rate)
    spec = np.fft.rfft(x)
    f = np.arange(len(spec)) * rate / len(x)
    gain = 1 / np.sqrt(1 + (band[0] / np.maximum(f, 1e-3)) ** 6) / np.sqrt(1 + (f / band[1]) ** 8)
    full = np.zeros(n // 2 + 1, complex)
    k = min(len(full), len(spec))
    full[:k] = (spec * gain)[:k]
    y = np.fft.irfft(full, n) * n / len(x)
    loud = np.flatnonzero(np.abs(y) > 0.012 * np.abs(y).max())
    pad = int(0.04 * RATE)
    y = y[max(0, loud[0] - pad): loud[-1] + pad]
    edge = np.linspace(0, 1, int(0.008 * RATE))
    y[: len(edge)] *= edge
    y[-len(edge):] *= edge[::-1]
    return 0.85 * y / np.abs(y).max()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--robot", choices=("emil", "alina"), default="emil", help="vocea robotului")
    robot = p.parse_args().robot
    import edge_tts

    with open(os.path.join(FOLDER, "replici.json"), encoding="utf-8") as f:
        lines = json.load(f)
    out = os.path.join(FOLDER, "naturale")
    os.makedirs(out, exist_ok=True)
    done = 0
    for name, text in lines.items():
        voice, rate, pitch, band = CAST[name[0]]
        if name[0] in "rc":
            voice = f"ro-RO-{robot.capitalize()}Neural"
        try:
            mp3 = b"".join(c["data"] for c in edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).stream_sync() if c["type"] == "audio")
            x, fs = sf.read(io.BytesIO(mp3))
            y = shape(x, fs, RADIO.get(name, band))
        except Exception as e:  # noqa: BLE001  (o replică lipsă rămâne cu vocea veche)
            print(f"  {name}: nu a mers ({type(e).__name__}: {e})")
            continue
        sf.write(os.path.join(out, name + ".wav"), y, RATE, subtype="PCM_16")
        done += 1
        print(f"  {name}: {len(y) / RATE:.1f} s  {text}")
    print(f"{done} din {len(lines)} replici generate în {out}")


if __name__ == "__main__":
    main()
