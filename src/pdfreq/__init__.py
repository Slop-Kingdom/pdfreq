"""pdfreq: raw linguistic and structural data from PDFs, ready for your own analysis.

pdfreq counts and represents. It extracts token streams, layout, structure and counts from
PDFs and hands them over as numpy, scipy, PyTorch, pandas, polars and Arrow structures.
It performs no statistical analysis.
"""

from pdfreq import stopwords
from pdfreq._version import __version__
from pdfreq.api import load
from pdfreq.cache import default_cache_dir
from pdfreq.config import ExtractConfig, TokenizerConfig
from pdfreq.corpus import LEVELS, SEGMENT_LEVELS, Corpus, Tokens
from pdfreq.counts import Counts, PairCounts
from pdfreq.heuristics import LayoutConfig, Role
from pdfreq.lemma import simplemma_lemmatizer
from pdfreq.sections import DocumentView
from pdfreq.sparse import CSR
from pdfreq.stats import Stats
from pdfreq.table import Table
from pdfreq.vocab import NgramVocabulary, Vocabulary

__all__ = [
    "CSR",
    "LEVELS",
    "SEGMENT_LEVELS",
    "Corpus",
    "Counts",
    "DocumentView",
    "ExtractConfig",
    "LayoutConfig",
    "NgramVocabulary",
    "PairCounts",
    "Role",
    "Stats",
    "Table",
    "TokenizerConfig",
    "Tokens",
    "Vocabulary",
    "__version__",
    "default_cache_dir",
    "load",
    "simplemma_lemmatizer",
    "stopwords",
]
