"""Explicit OCR through ocrmypdf (``pip install 'pdfreq[ocr]'`` plus a system Tesseract)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

from pdfreq._compat import require

TESSERACT_LANGS = {
    "en": "eng",
    "de": "deu",
    "hr": "hrv",
    "fr": "fra",
    "es": "spa",
    "it": "ita",
    "sl": "slv",
    "sr": "srp",
    "bs": "bos",
}


class OCRError(RuntimeError):
    pass


def check_available() -> None:
    require("ocrmypdf", "ocr", "OCR")
    if shutil.which("tesseract") is None:
        raise OCRError(
            "OCR needs Tesseract on PATH (for example: apt install tesseract-ocr, brew install tesseract)"
        )


def run_ocrmypdf(
    data: bytes, lang: str | None = None, force: bool = False, timeout: float | None = None
) -> bytes:
    """Run ocrmypdf as a subprocess and return the OCRed PDF bytes."""
    check_available()
    with tempfile.TemporaryDirectory(prefix="pdfreq-ocr-") as td:
        src = os.path.join(td, "in.pdf")
        dst = os.path.join(td, "out.pdf")
        with open(src, "wb") as fh:
            fh.write(data)
        cmd = [
            sys.executable,
            "-m",
            "ocrmypdf",
            "--force-ocr" if force else "--skip-text",
            "--output-type",
            "pdf",
            "--quiet",
        ]
        if lang:
            code = TESSERACT_LANGS.get(lang.split("-")[0].lower(), lang)
            cmd += ["--language", code]
        cmd += [src, dst]
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        if proc.returncode != 0 or not os.path.isfile(dst):
            err = proc.stderr.decode("utf-8", "replace").strip()
            raise OCRError(f"ocrmypdf failed with exit code {proc.returncode}: {err[-2000:]}")
        with open(dst, "rb") as fh:
            return fh.read()
