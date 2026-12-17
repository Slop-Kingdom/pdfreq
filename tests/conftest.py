from __future__ import annotations

from pathlib import Path

import pytest

import pdfreq
import pdfs


@pytest.fixture(scope="session")
def fixture_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("pdfs")
    pdfs.make_sample(root / "sample.pdf")
    pdfs.make_plain(
        root / "plain_a.pdf", [["Alpha beta gamma.", "Beta gamma delta."], ["Gamma delta epsilon."]]
    )
    pdfs.make_plain(root / "plain_b.pdf", [["Delta epsilon zeta.", "Alpha alpha alpha."]])
    sub = root / "nested"
    sub.mkdir()
    pdfs.make_plain(
        sub / "plain_c.pdf",
        [["Eta theta iota.", "Kappa lambda alpha."], ["Mu nu xi."], ["Omicron pi rho."]],
    )
    return root


@pytest.fixture(scope="session")
def sample_pdf(fixture_dir: Path) -> Path:
    return fixture_dir / "sample.pdf"


@pytest.fixture(scope="session")
def sample(sample_pdf: Path) -> pdfreq.Corpus:
    return pdfreq.load(sample_pdf, cache=False)


@pytest.fixture(scope="session")
def multi(fixture_dir: Path) -> pdfreq.Corpus:
    return pdfreq.load(
        [fixture_dir / "sample.pdf", fixture_dir / "plain_a.pdf", fixture_dir / "plain_b.pdf"],
        cache=False,
    )
