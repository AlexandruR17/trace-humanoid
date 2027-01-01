"""Sunetul misiunii: vocea robotului, răspunsul victimei, stația radio, pași, vânt.

Fișierele sunt în `assets/sunete` (surse și licențe: `SURSE.md`). Pe Windows redarea folosește direct `winmm.dll`, deci
nu cere nimic de instalat; pe alte sisteme misiunea rulează fără sunet. O eroare de sunet nu oprește misiunea.

Volumul și panoramarea stânga/dreapta se calculează la pornirea fiecărui sunet, din poziția lui față de robot.
"""
from __future__ import annotations

import math
import os
import queue
import sys
import threading
import time
import wave

import numpy as np

FOLDER = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets", "sunete"))
RATE = 22050
VOICE_GAP = 0.25  # [s] pauza dintre două replici


def load(name: str) -> np.ndarray:
    path = os.path.join(FOLDER, "naturale", name + ".wav")  # vocile generate pe acest PC cu `scripts/voci_naturale.py`
    if not os.path.isfile(path):
        path = os.path.join(FOLDER, name + ".wav")
    with wave.open(path, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def stereo(x: np.ndarray, volume: float, pan: float) -> bytes:
    """`pan`: −1 stânga … +1 dreapta, cu putere constantă."""
    a = (min(max(pan, -1.0), 1.0) + 1.0) * math.pi / 4
    out = np.stack([x * math.cos(a), x * math.sin(a)], 1) * volume * math.sqrt(2.0)
    return (np.clip(out, -1.0, 1.0) * 32767).astype(np.int16).tobytes()


def place(source, listener, yaw: float, reference: float = 2.0) -> tuple[float, float]:
    """(volum, panoramare) pentru un sunet de la `source`, auzit de robot."""
    dx, dy = source[0] - listener[0], source[1] - listener[1]
    d = math.hypot(dx, dy)
    side = math.sin(math.atan2(dy, dx) - yaw) if d > 0.3 else 0.0  # + = în stânga
    return min(1.0, reference / max(d, 0.1)), -0.7 * side


class _WinMM:
    """Redare prin waveOut: câte un canal pentru fiecare sunet; sistemul de operare le amestecă."""

    def __init__(self):
        import ctypes  # noqa: PLC0415
        from ctypes import wintypes as wt  # noqa: PLC0415

        class Format(ctypes.Structure):
            _pack_ = 1
            _fields_ = [("tag", wt.WORD), ("channels", wt.WORD), ("rate", wt.DWORD), ("bytes_s", wt.DWORD),
                        ("align", wt.WORD), ("bits", wt.WORD), ("extra", wt.WORD)]

        class Header(ctypes.Structure):
            _fields_ = [("data", ctypes.c_void_p), ("length", wt.DWORD), ("recorded", wt.DWORD),
                        ("user", ctypes.c_void_p), ("flags", wt.DWORD), ("loops", wt.DWORD),
                        ("next", ctypes.c_void_p), ("reserved", ctypes.c_void_p)]

        self.ct, self.Header, self.mm = ctypes, Header, ctypes.WinDLL("winmm")
        self.fmt = Format(1, 2, RATE, RATE * 4, 4, 16, 0)
        p, u = ctypes.c_void_p, ctypes.c_uint
        self.mm.waveOutOpen.argtypes = [p, u, p, p, p, wt.DWORD]
        for f in ("waveOutPrepareHeader", "waveOutWrite", "waveOutUnprepareHeader"):
            getattr(self.mm, f).argtypes = [p, p, u]
        for f in ("waveOutReset", "waveOutClose"):
            getattr(self.mm, f).argtypes = [p]
        self.active: list = []

    def play(self, data: bytes, loop: bool, key: str):
        ct = self.ct
        handle = ct.c_void_p()
        err = self.mm.waveOutOpen(ct.byref(handle), 0xFFFFFFFF, ct.byref(self.fmt), None, None, 0)
        if err:
            raise OSError(f"waveOutOpen: codul {err}")
        buf = ct.create_string_buffer(data, len(data))
        hdr = self.Header(data=ct.cast(buf, ct.c_void_p), length=len(data))
        size = ct.sizeof(hdr)
        self.mm.waveOutPrepareHeader(handle, ct.byref(hdr), size)
        if loop:
            hdr.flags |= 0x4 | 0x8  # WHDR_BEGINLOOP | WHDR_ENDLOOP
            hdr.loops = 0xFFFFFFFF
        self.mm.waveOutWrite(handle, ct.byref(hdr), size)
        self.active.append((key, handle, hdr, buf))  # memoria trebuie păstrată cât se redă

    def clean(self, stop: str | None = None):
        """Închide canalele terminate și pe cele cu cheia `stop` ("*" = toate)."""
        keep = []
        for item in self.active:
            key, handle, hdr, _ = item
            if stop in (key, "*"):
                self.mm.waveOutReset(handle)
            elif not hdr.flags & 0x1:  # WHDR_DONE
                keep.append(item)
                continue
            self.mm.waveOutUnprepareHeader(handle, self.ct.byref(hdr), self.ct.sizeof(hdr))
            self.mm.waveOutClose(handle)
        self.active = keep


class Audio:
    def __init__(self, enabled: bool = True, backend=None):
        self.backend, self.cache = backend, {}
        self.voice_free = 0.0  # [s, timp real] când se termină ultima replică
        self.history: list[tuple[float, str]] = []
        self.q: queue.Queue = queue.Queue()
        self.thread = None
        if enabled and backend is None and sys.platform == "win32":
            try:
                self.backend = _WinMM()
            except Exception as e:  # noqa: BLE001
                print(f"[TRACE] fără sunet ({type(e).__name__}: {e})")
        if self.backend is not None and enabled:
            self.thread = threading.Thread(target=self._run, daemon=True, name="trace-sunet")
            self.thread.start()

    def length(self, name: str) -> float:
        """Durata [s]; misiunea o folosește ca să aștepte sfârșitul replicii și când sunetul e oprit."""
        return len(self._get(name)) / RATE

    def _get(self, name: str) -> np.ndarray:
        if name not in self.cache:
            self.cache[name] = load(name)
        return self.cache[name]

    def play(self, name: str, volume: float = 1.0, pan: float = 0.0, loop: bool = False, delay: float = 0.0):
        self._send(time.time() + delay, name, stereo(self._get(name), volume, pan), loop)

    def say(self, name: str, volume: float = 1.0, pan: float = 0.0) -> float:
        """O replică: așteaptă să se termine cea dinainte. Întoarce peste cât timp se va termina [s]."""
        now = time.time()
        start = max(now, self.voice_free)
        self.voice_free = start + self.length(name) + VOICE_GAP
        self.play(name, volume, pan, delay=start - now)
        return self.voice_free - now

    def breathing(self, rate: float, seconds: float, volume: float, pan: float = 0.0):
        """Respirația înregistrată, repetată în ritmul victimei."""
        one, step = self._get("respiratie"), int(60 / rate * RATE)
        out = np.zeros(int(seconds * RATE), np.float32)
        for i in range(0, len(out) - len(one), step):
            out[i:i + len(one)] += one
        self._send(time.time(), "respiratie", stereo(out, volume, pan), False)

    def stop(self, name: str):
        self.q.put((0.0, "stop", name, None, False))

    def close(self):
        if self.thread is not None:
            self.q.put((0.0, "gata", "*", None, False))
            self.thread.join(2.0)
            self.thread = None

    def _send(self, when: float, name: str, data: bytes, loop: bool):
        self.history.append((when, name))
        if self.thread is not None:
            self.q.put((when, "sunet", name, data, loop))

    def _run(self):
        """Firul de sunet: deschiderea canalelor durează câteva milisecunde și nu trebuie să țină simularea."""
        waiting: list = []
        errors = 0
        while True:
            try:
                item = self.q.get(timeout=0.02)
            except queue.Empty:
                item = None
            try:
                if item is not None:
                    if item[1] in ("stop", "gata"):
                        waiting = [w for w in waiting if item[2] not in (w[2], "*")]
                        self.backend.clean(item[2])
                        if item[1] == "gata":
                            return
                    else:
                        waiting.append(item)
                now = time.time()
                for w in [w for w in waiting if w[0] <= now]:
                    waiting.remove(w)
                    self.backend.play(w[3], w[4], w[2])
                self.backend.clean()
            except Exception as e:  # noqa: BLE001
                errors += 1
                if errors == 1:
                    print(f"[TRACE] eroare de sunet ({type(e).__name__}: {e}); misiunea continuă")
                if errors > 20:
                    return
