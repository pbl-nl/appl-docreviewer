"""
Tests for ingest/splitter_creator.py
"""
import langchain_text_splitters as splitter
import pytest

import settings
from ingest.splitter_creator import SplitterCreator


def test_defaults_are_taken_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "TEXT_SPLITTER_METHOD", "NLTKTextSplitter")
    monkeypatch.setattr(settings, "CHUNK_SIZE", 123)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 12)

    creator = SplitterCreator()

    assert creator.text_splitter_method == "NLTKTextSplitter"
    assert creator.chunk_size == 123
    assert creator.chunk_overlap == 12


def test_explicit_parameters_override_settings():
    creator = SplitterCreator("RecursiveCharacterTextSplitter", 50, 5)

    assert creator.text_splitter_method == "RecursiveCharacterTextSplitter"
    assert creator.chunk_size == 50
    assert creator.chunk_overlap == 5


@pytest.mark.parametrize("method", ["RecursiveCharacterTextSplitter", "unknown_method"])
def test_recursive_character_splitter_is_default(method):
    text_splitter = SplitterCreator(method, 100, 10).get_splitter()

    assert type(text_splitter) is splitter.RecursiveCharacterTextSplitter
    assert text_splitter._chunk_size == 100
    assert text_splitter._chunk_overlap == 10
    assert text_splitter._separators == ["\n\n", "\n", ".", "!", "?", ",", " ", ""]


def test_recursive_character_splitter_respects_chunk_size():
    text = " ".join(f"word{i}" for i in range(100))

    chunks = SplitterCreator("RecursiveCharacterTextSplitter", 60, 0).get_splitter().split_text(text)

    assert len(chunks) > 1
    assert all(len(chunk) <= 60 for chunk in chunks)
    assert " ".join(chunks) == text


@pytest.fixture
def make_nltk_splitter():
    def _make_nltk_splitter(chunk_size, chunk_overlap, language):
        try:
            return SplitterCreator("NLTKTextSplitter", chunk_size, chunk_overlap).get_splitter(language)
        except LookupError:
            pytest.skip(f"NLTK tokenizer data for {language} is not available locally")

    return _make_nltk_splitter


@pytest.mark.parametrize("language", ["english", "dutch"])
def test_nltk_splitter_uses_language(language, make_nltk_splitter):
    text_splitter = make_nltk_splitter(100, 10, language)

    assert isinstance(text_splitter, splitter.NLTKTextSplitter)
    assert text_splitter._language == language
    assert text_splitter._separator == ""
    assert text_splitter._use_span_tokenize is True
    assert text_splitter._chunk_size == 100
    assert text_splitter._chunk_overlap == 10


def test_nltk_splitter_splits_on_sentences(make_nltk_splitter):
    text = "This is the first sentence. This is the second sentence. And here is a third one."

    chunks = make_nltk_splitter(60, 0, "english").split_text(text)

    assert chunks == ["This is the first sentence. This is the second sentence.",
                      "And here is a third one."]
