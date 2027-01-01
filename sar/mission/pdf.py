"""Raportul în PDF. Îl tipărește browserul instalat (Edge e în orice Windows), fără nimic de instalat.

Tipărirea durează câteva secunde, deci se face pe alt fir, cât misiunea continuă. Se face de două ori: la trimiterea
raportului și la final, când se adaugă comparația om–robot; al doilea PDF îl înlocuiește pe primul.
"""
from __future__ import annotations

import os
import pathlib
import queue
import shutil
import subprocess
import tempfile
import threading

NAMES = ("msedge", "chrome", "chromium", "google-chrome", "microsoft-edge")
PLACES = (r"Microsoft\Edge\Application\msedge.exe", r"Google\Chrome\Application\chrome.exe")


def browser() -> str | None:
    roots = [os.environ.get(k) for k in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA")]
    for place in PLACES:
        for root in roots:
            if root and os.path.isfile(os.path.join(root, place)):
                return os.path.join(root, place)
    return next((p for p in map(shutil.which, NAMES) if p), None)


def folder(wanted: str, fallback: str) -> str:
    """Dosarul cerut, creat dacă lipsește; dacă discul nu există, cel de rezervă."""
    try:
        if os.name != "nt" and ":" in wanted:
            raise OSError("cale de Windows")
        os.makedirs(wanted, exist_ok=True)
        return wanted
    except OSError as e:
        print(f"[TRACE] nu pot folosi dosarul {wanted} ({e}); raportul PDF merge în {fallback}")
        return fallback


def to_pdf(html: str, pdf: str, exe: str, timeout: float = 60.0):
    """Tipărește pagina `html` în fișierul `pdf`; îl înlocuiește doar dacă a reușit."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # profil separat: merge și cu Edge deja deschis
        part = os.path.join(tmp, "raport.pdf")
        cmd = [exe, "--headless", "--disable-gpu", "--no-first-run", "--disable-extensions", "--disable-background-networking",
               "--disable-component-update", "--disable-sync", f"--user-data-dir={os.path.join(tmp, 'profil')}",
               "--no-pdf-header-footer", f"--print-to-pdf={part}", pathlib.Path(html).resolve().as_uri()]
        if os.name != "nt" and os.geteuid() == 0:
            cmd.insert(1, "--no-sandbox")
        done = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        if not os.path.isfile(part) or os.path.getsize(part) < 1000:
            raise RuntimeError(f"browserul nu a scris PDF-ul (cod {done.returncode})")
        shutil.copyfile(part, pdf)


class PdfReport:
    def __init__(self, wanted: str, fallback: str, when):
        self.wanted, self.fallback = wanted, fallback
        self.name = when.strftime("Raport_TRACE_%Y-%m-%d_%H-%M-%S")
        self.where = None
        self.jobs: queue.Queue = queue.Queue()
        self.thread = None

    def make(self, html: str):
        """Cere un PDF nou; nu așteaptă și nu oprește misiunea dacă nu reușește."""
        if self.thread is None:
            self.thread = threading.Thread(target=self._run, daemon=True, name="trace-pdf")
            self.thread.start()
        with open(html, encoding="utf-8") as f:
            self.jobs.put((html, f.read()))

    def _run(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            try:
                self._print(*job)
            except Exception as e:  # noqa: BLE001
                print(f"[TRACE] raportul PDF nu s-a putut face ({type(e).__name__}: {e}); rămâne {job[0]}")

    def _print(self, html: str, page: str):
        exe = browser()
        if exe is None:
            raise RuntimeError("nu găsesc Edge sau Chrome")
        self.where = self.where or folder(self.wanted, self.fallback)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # copia: pagina se poate schimba între timp
            copy = os.path.join(tmp, "raport.html")
            with open(copy, "w", encoding="utf-8") as f:
                f.write(page)
            pdf = os.path.join(self.where, self.name + ".pdf")
            try:
                to_pdf(copy, pdf, exe)
            except PermissionError:  # primul PDF e deschis într-un program care îl blochează
                pdf = os.path.join(self.where, self.name + "_final.pdf")
                to_pdf(copy, pdf, exe)
        print(f"[TRACE] raport PDF salvat: {pdf}")

    def close(self, wait: float = 90.0):
        """Așteaptă ultimul PDF înainte de închidere."""
        if self.thread is not None:
            self.jobs.put(None)
            self.thread.join(wait)
