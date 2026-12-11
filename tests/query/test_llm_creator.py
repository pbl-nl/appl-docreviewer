"""
Tests for query/llm_creator.py
Provider classes are replaced by mocks, so no model is loaded and no network call is made
"""
from unittest.mock import MagicMock

import pytest

import settings
from query import llm_creator as module
from query.llm_creator import LLMCreator

PROVIDER_CLASSES = ("ChatOpenAI", "HuggingFaceHub", "Ollama", "AzureChatOpenAI", "StreamingStdOutCallbackHandler")


@pytest.fixture
def providers(monkeypatch):
    mocks = {name: MagicMock(name=name) for name in PROVIDER_CLASSES}
    for name, mock in mocks.items():
        monkeypatch.setattr(module, name, mock)
    # LLMCreator currently looks up every model in the Azure deployment map, whatever the provider
    monkeypatch.setattr(settings, "AZURE_LLM_DEPLOYMENT_MAP", {
        "gpt-4o": "gpt-4o-deployment",
        "gpt-4o-mini": "gpt-4o-mini-deployment",
        "google/flan-t5-base": "unused",
        "zephyr": "unused",
    })
    monkeypatch.setattr(settings, "AZURE_OPENAI_ENDPOINT", "https://settings.endpoint/")
    monkeypatch.setattr(settings, "AZURE_OPENAI_API_VERSION", "2024-01-01")
    return mocks


def test_defaults_are_taken_from_settings(monkeypatch, providers):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "azureopenai")
    monkeypatch.setattr(settings, "LLM_MODEL", "gpt-4o-mini")

    creator = LLMCreator()

    assert creator.llm_provider == "azureopenai"
    assert creator.llm_model == "gpt-4o-mini"
    assert creator.azure_llm_deployment_name == "gpt-4o-mini-deployment"
    assert creator.azure_openai_endpoint == "https://settings.endpoint/"
    assert creator.azure_openai_api_version == "2024-01-01"


def test_openai_llm(providers):
    llm = LLMCreator("openai", "gpt-4o").get_llm()

    providers["ChatOpenAI"].assert_called_once_with(client=None, model="gpt-4o", temperature=0)
    assert llm is providers["ChatOpenAI"].return_value


def test_huggingface_flan_t5_llm(providers):
    llm = LLMCreator("huggingface", "google/flan-t5-base").get_llm()

    providers["HuggingFaceHub"].assert_called_once_with(repo_id="google/flan-t5-base",
                                                        model_kwargs={"temperature": 0, "max_length": 512})
    assert llm is providers["HuggingFaceHub"].return_value


def test_ollama_llm_streams_to_stdout(providers):
    llm = LLMCreator("ollama", "zephyr").get_llm()

    providers["Ollama"].assert_called_once_with(
        model="zephyr", callbacks=[providers["StreamingStdOutCallbackHandler"].return_value])
    assert llm is providers["Ollama"].return_value


def test_azureopenai_llm_uses_settings_for_endpoint_and_version(providers):
    llm = LLMCreator("azureopenai", "gpt-4o").get_llm()

    providers["AzureChatOpenAI"].assert_called_once_with(model="gpt-4o",
                                                         azure_deployment="gpt-4o-deployment",
                                                         api_version="2024-01-01",
                                                         azure_endpoint="https://settings.endpoint/",
                                                         temperature=0)
    assert llm is providers["AzureChatOpenAI"].return_value


def test_azureopenai_llm_with_explicit_endpoint_and_version(providers):
    LLMCreator("azureopenai", "gpt-4o", azure_openai_endpoint="https://custom/",
               azure_openai_api_version="2025-01-01").get_llm()

    kwargs = providers["AzureChatOpenAI"].call_args.kwargs
    assert kwargs["azure_endpoint"] == "https://custom/"
    assert kwargs["api_version"] == "2025-01-01"


def test_azureopenai_with_unmapped_model_raises(providers):
    with pytest.raises(KeyError):
        LLMCreator("azureopenai", "not-deployed")


def test_unknown_provider_returns_none(providers):
    assert LLMCreator("unknown", "gpt-4o").get_llm() is None
    for name in ("ChatOpenAI", "HuggingFaceHub", "Ollama", "AzureChatOpenAI"):
        providers[name].assert_not_called()


@pytest.mark.xfail(raises=KeyError, strict=True,
                   reason="Known issue: LLMCreator looks up AZURE_LLM_DEPLOYMENT_MAP for non-Azure providers too")
def test_non_azure_model_does_not_need_azure_deployment(providers):
    LLMCreator("ollama", "llama3").get_llm()

    providers["Ollama"].assert_called_once()


@pytest.mark.xfail(raises=UnboundLocalError, strict=True,
                   reason="Known issue: max_length is only defined for google/flan-t5-base")
def test_huggingface_other_model(providers, monkeypatch):
    monkeypatch.setitem(settings.AZURE_LLM_DEPLOYMENT_MAP, "other/model", "unused")

    LLMCreator("huggingface", "other/model").get_llm()

    providers["HuggingFaceHub"].assert_called_once()
