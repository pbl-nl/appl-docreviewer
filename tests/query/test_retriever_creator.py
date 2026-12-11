"""
Tests for query/retriever_creator.py
The flashrank reranker and the multiquery LLM are replaced by offline fakes
"""
from typing import Any, Optional, Sequence
from unittest.mock import MagicMock

import pydantic
import pytest
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_classic.retrievers.multi_query import MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.vectorstores import VectorStoreRetriever

import settings
from query import retriever_creator as module
from query.retrieve_parent_chunks import ParentDocumentRetriever
from query.retriever_creator import RetrieverCreator


class FakeFlashrankRerank(BaseDocumentCompressor):
    """Keeps the first top_n documents in reverse order, to make reranking visible"""
    client: Any = None
    top_n: int = 3

    def compress_documents(self, documents: Sequence[Document], query: str,
                           callbacks: Optional[Any] = None) -> Sequence[Document]:
        return list(reversed(list(documents)))[:self.top_n]


@pytest.fixture(autouse=True)
def default_settings(monkeypatch):
    defaults = {
        "RETRIEVER_TYPE": "vectorstore", "RETRIEVER_WEIGHTS": [0.7, 0.3], "CHUNK_K": 3, "CHUNK_K_CHILD": 5,
        "SEARCH_TYPE": "similarity", "SCORE_THRESHOLD": 0.5, "RERANK": False,
        "RERANK_PROVIDER": "flashrank_rerank", "RERANK_MODEL": "rerank-model", "CHUNK_K_FOR_RERANK": 4,
        "MULTIQUERY": False,
    }
    for name, value in defaults.items():
        monkeypatch.setattr(settings, name, value)
    return defaults


@pytest.fixture
def ranker(monkeypatch):
    ranker_class = MagicMock(name="Ranker")
    monkeypatch.setattr(module, "Ranker", ranker_class)
    monkeypatch.setattr(module, "FlashrankRerank", FakeFlashrankRerank)
    return ranker_class


@pytest.fixture
def multiquery_llm(monkeypatch):
    created = []

    def _fake_chat_openai(temperature):
        created.append(temperature)
        return FakeListChatModel(responses=["Which city is the capital?\nWhat is the main city?"])
    monkeypatch.setattr(module, "ChatOpenAI", _fake_chat_openai)
    return created


# ---------- __init__ ----------
def test_defaults_are_taken_from_settings(stub_vectorstore):
    creator = RetrieverCreator(stub_vectorstore)

    assert creator.vectorstore is stub_vectorstore
    assert creator.retriever_type == "vectorstore"
    assert creator.retriever_weights == [0.7, 0.3]
    assert creator.chunk_k == 3
    assert creator.chunk_k_child == 5
    assert creator.search_type == "similarity"
    assert creator.score_threshold == 0.5
    assert creator.rerank is False
    assert creator.rerank_provider == "flashrank_rerank"
    assert creator.rerank_model == "rerank-model"
    assert creator.chunk_k_for_rerank == 4
    assert creator.multiquery is False


def test_explicit_parameters_override_settings(stub_vectorstore):
    creator = RetrieverCreator(stub_vectorstore, retriever_type="hybrid", retriever_weights=[0.5, 0.5],
                               chunk_k=1, chunk_k_child=2, search_type="mmr", score_threshold=0.9, rerank=True,
                               rerank_provider="other", rerank_model="m", chunk_k_for_rerank=6, multiquery=True)

    assert (creator.retriever_type, creator.retriever_weights, creator.chunk_k, creator.chunk_k_child,
            creator.search_type, creator.score_threshold, creator.rerank, creator.rerank_provider,
            creator.rerank_model, creator.chunk_k_for_rerank, creator.multiquery) == (
        "hybrid", [0.5, 0.5], 1, 2, "mmr", 0.9, True, "other", "m", 6, True)


# ---------- get_vectorstore_retriever ----------
@pytest.mark.parametrize("rerank, expected_k", [(False, 3), (True, 4)])
def test_vectorstore_retriever_number_of_chunks(stub_vectorstore, rerank, expected_k):
    retriever = RetrieverCreator(stub_vectorstore, rerank=rerank).get_vectorstore_retriever()

    assert isinstance(retriever, VectorStoreRetriever)
    assert retriever.vectorstore is stub_vectorstore
    assert retriever.search_type == "similarity"
    assert retriever.search_kwargs == {"k": expected_k}


def test_vectorstore_retriever_with_filter_and_score_threshold(stub_vectorstore):
    creator = RetrieverCreator(stub_vectorstore, search_type="similarity_score_threshold", score_threshold=0.8)

    retriever = creator.get_vectorstore_retriever(search_filter={"filename": "a.pdf"})

    assert retriever.search_type == "similarity_score_threshold"
    assert retriever.search_kwargs == {"k": 3, "filter": {"filename": "a.pdf"}, "score_threshold": 0.8}


def test_vectorstore_retriever_retrieves_documents(stub_vectorstore, stub_docs):
    docs = RetrieverCreator(stub_vectorstore, chunk_k=2).get_vectorstore_retriever().invoke("capital")

    assert docs == stub_docs[:2]
    assert stub_vectorstore.calls == [("similarity_search", "capital", {"k": 2})]


# ---------- get_ensemble_retriever ----------
def test_ensemble_retriever_combines_bm25_and_vectorstore(stub_vectorstore, stub_docs):
    retriever = RetrieverCreator(stub_vectorstore, retriever_weights=[0.6, 0.4]).get_ensemble_retriever()

    assert isinstance(retriever, EnsembleRetriever)
    assert retriever.weights == [0.6, 0.4]
    bm25_retriever, vectorstore_retriever = retriever.retrievers
    assert isinstance(bm25_retriever, BM25Retriever)
    assert bm25_retriever.k == 3
    assert [doc.page_content for doc in bm25_retriever.docs] == [doc.page_content for doc in stub_docs]
    assert isinstance(vectorstore_retriever, VectorStoreRetriever)
    assert vectorstore_retriever.search_kwargs == {"k": 3}
    assert stub_vectorstore.get_calls == [{"where": None, "include": ["documents", "metadatas"]}]


def test_ensemble_retriever_with_filter_restricts_bm25_documents(stub_vectorstore):
    creator = RetrieverCreator(stub_vectorstore, rerank=True, search_type="similarity_score_threshold",
                               score_threshold=0.2)

    retriever = creator.get_ensemble_retriever(search_filter={"filename": "b.pdf"})

    bm25_retriever, vectorstore_retriever = retriever.retrievers
    assert stub_vectorstore.get_calls[0]["where"] == {"filename": "b.pdf"}
    assert {doc.metadata["filename"] for doc in bm25_retriever.docs} == {"b.pdf"}
    assert bm25_retriever.k == 4
    assert vectorstore_retriever.search_kwargs == {"k": 4, "filter": {"filename": "b.pdf"}, "score_threshold": 0.2}


def test_ensemble_retriever_retrieves_documents(stub_vectorstore):
    docs = RetrieverCreator(stub_vectorstore, chunk_k=2).get_ensemble_retriever().invoke("Berlin Germany")

    contents = [doc.page_content for doc in docs]
    assert "Berlin is the capital of Germany." in contents
    assert len(contents) == len(set(contents))


# ---------- get_parent_document_retriever ----------
@pytest.mark.parametrize("rerank, expected_k", [(False, 5), (True, 4)])
def test_parent_document_retriever(stub_vectorstore, rerank, expected_k):
    retriever = RetrieverCreator(stub_vectorstore, rerank=rerank, search_type="mmr").get_parent_document_retriever()

    assert isinstance(retriever, ParentDocumentRetriever)
    assert retriever.vectorstore is stub_vectorstore
    assert retriever.search_type == "mmr"
    assert retriever.search_kwargs == {"k": expected_k}
    assert retriever.chunk_k == 3


def test_parent_document_retriever_with_filter_and_score_threshold(stub_vectorstore):
    creator = RetrieverCreator(stub_vectorstore, search_type="similarity_score_threshold", score_threshold=0.3)

    retriever = creator.get_parent_document_retriever(search_filter={"filename": "a.pdf"})

    assert retriever.search_kwargs == {"k": 5, "filter": {"filename": "a.pdf"}, "score_threshold": 0.3}


# ---------- get_compression_retriever ----------
@pytest.mark.parametrize("retriever_type, expected_base", [
    ("vectorstore", VectorStoreRetriever),
    ("hybrid", EnsembleRetriever),
    ("parent", ParentDocumentRetriever),
])
def test_compression_retriever_reranks_base_retriever(stub_vectorstore, ranker, retriever_type, expected_base):
    creator = RetrieverCreator(stub_vectorstore, retriever_type=retriever_type, rerank=True, chunk_k=2,
                               rerank_model="my-reranker")

    retriever = creator.get_compression_retriever()

    assert isinstance(retriever, ContextualCompressionRetriever)
    assert isinstance(retriever.base_retriever, expected_base)
    ranker.assert_called_once_with(model_name="my-reranker", cache_dir="flashrank_models")
    assert isinstance(retriever.base_compressor, FakeFlashrankRerank)
    assert retriever.base_compressor.client is ranker.return_value
    assert retriever.base_compressor.top_n == 2


def test_compression_retriever_passes_filter_to_base_retriever(stub_vectorstore, ranker):
    retriever = RetrieverCreator(stub_vectorstore, rerank=True).get_compression_retriever({"filename": "a.pdf"})

    assert retriever.base_retriever.search_kwargs == {"k": 4, "filter": {"filename": "a.pdf"}}


def test_compression_retriever_with_unknown_rerank_provider_raises(stub_vectorstore, ranker):
    creator = RetrieverCreator(stub_vectorstore, rerank=True, rerank_provider="unknown")

    with pytest.raises(pydantic.ValidationError):
        creator.get_compression_retriever()
    ranker.assert_not_called()


def test_compression_retriever_retrieves_reranked_documents(stub_vectorstore, stub_docs, ranker):
    retriever = RetrieverCreator(stub_vectorstore, rerank=True, chunk_k=2).get_compression_retriever()

    docs = retriever.invoke("capital")

    # base retriever fetches chunk_k_for_rerank (4) chunks, reranker keeps chunk_k (2) of them
    assert stub_vectorstore.calls == [("similarity_search", "capital", {"k": 4})]
    assert docs == [stub_docs[3], stub_docs[2]]


# ---------- get_retriever ----------
@pytest.mark.parametrize("retriever_type, expected_type", [
    ("vectorstore", VectorStoreRetriever),
    ("hybrid", EnsembleRetriever),
    ("parent", ParentDocumentRetriever),
])
def test_get_retriever_without_rerank(stub_vectorstore, retriever_type, expected_type):
    retriever = RetrieverCreator(stub_vectorstore, retriever_type=retriever_type).get_retriever()

    assert type(retriever) is expected_type


def test_get_retriever_passes_filter(stub_vectorstore):
    retriever = RetrieverCreator(stub_vectorstore).get_retriever(search_filter={"filename": "a.pdf"})

    assert retriever.search_kwargs["filter"] == {"filename": "a.pdf"}


def test_get_retriever_with_unknown_retriever_type_raises(stub_vectorstore):
    with pytest.raises(UnboundLocalError):
        RetrieverCreator(stub_vectorstore, retriever_type="unknown").get_retriever()


def test_get_retriever_with_rerank_returns_compression_retriever(stub_vectorstore, ranker):
    retriever = RetrieverCreator(stub_vectorstore, retriever_type="parent", rerank=True).get_retriever(
        search_filter={"filename": "a.pdf"})

    assert isinstance(retriever, ContextualCompressionRetriever)
    assert isinstance(retriever.base_retriever, ParentDocumentRetriever)
    assert retriever.base_retriever.search_kwargs["filter"] == {"filename": "a.pdf"}


def test_get_retriever_with_multiquery_wraps_retriever(stub_vectorstore, multiquery_llm):
    retriever = RetrieverCreator(stub_vectorstore, multiquery=True).get_retriever()

    assert isinstance(retriever, MultiQueryRetriever)
    assert isinstance(retriever.retriever, VectorStoreRetriever)
    assert retriever.include_original is True
    assert multiquery_llm == [0]


def test_multiquery_retriever_searches_generated_and_original_queries(stub_vectorstore, multiquery_llm):
    retriever = RetrieverCreator(stub_vectorstore, multiquery=True, chunk_k=1).get_retriever()

    docs = retriever.invoke("What is the capital?")

    assert sorted(query for _, query, _ in stub_vectorstore.calls) == sorted(
        ["Which city is the capital?", "What is the main city?", "What is the capital?"])
    assert [doc.page_content for doc in docs] == ["Paris is the capital of France."]
