"""
Tests for ingest/embeddings_creator.py
Provider classes are replaced by mocks, so no model is loaded and no network call is made
"""
from unittest.mock import MagicMock

import pytest

import settings
from ingest import embeddings_creator as module
from ingest.embeddings_creator import EmbeddingsCreator

PROVIDER_CLASSES = ("OpenAIEmbeddings", "HuggingFaceEmbeddings", "OllamaEmbeddings", "AzureOpenAIEmbeddings")


@pytest.fixture
def providers(monkeypatch):
    mocks = {name: MagicMock(name=name) for name in PROVIDER_CLASSES}
    for name, mock in mocks.items():
        monkeypatch.setattr(module, name, mock)
    monkeypatch.setattr(settings, "AZURE_EMBEDDING_DEPLOYMENT_MAP", {"ada": "ada-deployment"})
    monkeypatch.setattr(settings, "AZURE_OPENAI_ENDPOINT", "https://settings.endpoint/")
    monkeypatch.setattr(settings, "AZURE_OPENAI_API_VERSION", "2024-01-01")
    return mocks


def test_defaults_are_taken_from_settings(monkeypatch, providers):
    monkeypatch.setattr(settings, "EMBEDDINGS_PROVIDER", "openai")
    monkeypatch.setattr(settings, "EMBEDDINGS_MODEL", "text-embedding-3-small")

    creator = EmbeddingsCreator()

    assert creator.embeddings_provider == "openai"
    assert creator.embeddings_model == "text-embedding-3-small"
    assert not hasattr(creator, "azure_embeddings_deployment_name")


def test_openai_embeddings(providers):
    embeddings = EmbeddingsCreator("openai", "text-embedding-3-small").get_embeddings()

    providers["OpenAIEmbeddings"].assert_called_once_with(model="text-embedding-3-small")
    assert embeddings is providers["OpenAIEmbeddings"].return_value


def test_huggingface_embeddings(providers):
    embeddings = EmbeddingsCreator("huggingface", "all-MiniLM-L6-v2").get_embeddings()

    providers["HuggingFaceEmbeddings"].assert_called_once_with(model_name="all-MiniLM-L6-v2")
    assert embeddings is providers["HuggingFaceEmbeddings"].return_value


def test_ollama_embeddings(providers):
    embeddings = EmbeddingsCreator("ollama", "nomic-embed-text").get_embeddings()

    providers["OllamaEmbeddings"].assert_called_once_with(model="nomic-embed-text")
    assert embeddings is providers["OllamaEmbeddings"].return_value


def test_azureopenai_embeddings_use_settings_for_endpoint_and_version(providers):
    creator = EmbeddingsCreator("azureopenai", "ada")

    embeddings = creator.get_embeddings()

    assert creator.azure_embeddings_deployment_name == "ada-deployment"
    providers["AzureOpenAIEmbeddings"].assert_called_once_with(model="ada",
                                                               azure_deployment="ada-deployment",
                                                               api_version="2024-01-01",
                                                               azure_endpoint="https://settings.endpoint/",
                                                               client=None)
    assert embeddings is providers["AzureOpenAIEmbeddings"].return_value


def test_azureopenai_embeddings_with_explicit_endpoint_and_version(providers):
    EmbeddingsCreator("azureopenai", "ada", azure_openai_endpoint="https://custom/",
                      azure_openai_api_version="2025-01-01").get_embeddings()

    kwargs = providers["AzureOpenAIEmbeddings"].call_args.kwargs
    assert kwargs["azure_endpoint"] == "https://custom/"
    assert kwargs["api_version"] == "2025-01-01"


def test_azureopenai_with_unmapped_model_raises(providers):
    with pytest.raises(KeyError):
        EmbeddingsCreator("azureopenai", "not-deployed")


def test_unknown_provider_returns_none(providers):
    assert EmbeddingsCreator("unknown", "model").get_embeddings() is None
    for mock in providers.values():
        mock.assert_not_called()
