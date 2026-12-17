"""Explicit OCR through ocrmypdf (``pip install 'pdfreq[ocr]'`` plus a system Tesseract)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

from pdfreq._compat import require

TESSERACT_LANGS = {
    "af": "afr",
    "ar": "ara",
    "bg": "bul",
    "bn": "ben",
    "br": "bre",
    "bs": "bos",
    "ca": "cat",
    "cs": "ces",
    "cy": "cym",
    "da": "dan",
    "de": "deu",
    "el": "ell",
    "en": "eng",
    "eo": "epo",
    "es": "spa",
    "et": "est",
    "eu": "eus",
    "fa": "fas",
    "fi": "fin",
    "fr": "fra",
    "ga": "gle",
    "gl": "glg",
    "gu": "guj",
    "he": "heb",
    "hi": "hin",
    "hr": "hrv",
    "hu": "hun",
    "hy": "hye",
    "id": "ind",
    "is": "isl",
    "it": "ita",
    "ja": "jpn",
    "ka": "kat",
    "ko": "kor",
    "ku": "kmr",
    "la": "lat",
    "lt": "lit",
    "lv": "lav",
    "mk": "mkd",
    "mr": "mar",
    "ms": "msa",
    "mt": "mlt",
    "nl": "nld",
    "no": "nor",
    "pl": "pol",
    "pt": "por",
    "ro": "ron",
    "ru": "rus",
    "sk": "slk",
    "sl": "slv",
    "sq": "sqi",
    "sr": "srp",
    "sv": "swe",
    "sw": "swa",
    "ta": "tam",
    "th": "tha",
    "tl": "tgl",
    "tr": "tur",
    "uk": "ukr",
    "ur": "urd",
    "vi": "vie",
    "yo": "yor",
    "zh": "chi_sim",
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
        if lang and lang not in ("auto", "und"):
            code = "+".join(
                TESSERACT_LANGS.get(part.split("-")[0].lower(), part) for part in lang.split("+")
            )
            cmd += ["--language", code]
        cmd += [src, dst]
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        if proc.returncode != 0 or not os.path.isfile(dst):
            err = proc.stderr.decode("utf-8", "replace").strip()
            raise OCRError(f"ocrmypdf failed with exit code {proc.returncode}: {err[-2000:]}")
        with open(dst, "rb") as fh:
            return fh.read()
