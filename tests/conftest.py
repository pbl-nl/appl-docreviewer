"""
Shared pytest configuration and fixtures for the ingest and query test suites.
All tests run offline: LLMs, embedding models, rerankers and tokenizers are replaced by fakes.
"""
import importlib
import os
import sys
from typing import Callable, List

import pytest

# The tested code never needs `transformers`, but `langchain_text_splitters` imports it optionally.
# On network-mounted environments that import scans all package metadata and takes several minutes,
# so make it unavailable (the optional import then falls back gracefully).
sys.modules.setdefault("transformers", None)

# settings.py is not under version control; fall back to the template on fresh checkouts
try:
    import settings  # noqa: F401
except ModuleNotFoundError:
    sys.modules["settings"] = importlib.import_module("settings_template")

import fitz  # noqa: E402
from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from langdetect import DetectorFactory  # noqa: E402

# make language detection deterministic
DetectorFactory.seed = 0

ENGLISH_TEXT = (
    "The document reviewer application ingests files into a vector store and answers questions "
    "about their contents using a large language model."
)


@pytest.fixture
def english_text() -> str:
    return ENGLISH_TEXT


@pytest.fixture
def fake_embeddings() -> DeterministicFakeEmbedding:
    """Offline embeddings model returning deterministic vectors per text"""
    return DeterministicFakeEmbedding(size=16)


@pytest.fixture
def make_pdf() -> Callable[..., str]:
    """
    Factory creating a pdf file in which every string becomes a separate text block.
    `pages` is a list of pages, each page being a list of block texts (an empty list gives an empty page)
    """
    def _make_pdf(path: os.PathLike, pages: List[List[str]], metadata: dict = None) -> str:
        doc = fitz.open()
        for blocks in pages:
            page = doc.new_page()
            y_position = 72
            for block_text in blocks:
                page.insert_text((72, y_position), block_text)
                y_position += 60
        if metadata:
            doc.set_metadata(metadata)
        doc.save(str(path))
        doc.close()
        return str(path)

    return _make_pdf
