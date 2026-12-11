"""
Tests for query/retrieve_parent_chunks.py
"""
import pydantic
import pytest
from langchain_core.retrievers import BaseRetriever

import settings
from query.retrieve_parent_chunks import ParentDocumentRetriever, SearchType


def test_search_type_values():
    assert SearchType.SIMILARITY == "similarity"
    assert SearchType.SIMILARITY_SCORE_THRESHOLD == "similarity_score_threshold"
    assert SearchType.MMR == "mmr"
    assert SearchType("mmr") is SearchType.MMR


def test_defaults(stub_vectorstore):
    retriever = ParentDocumentRetriever(vectorstore=stub_vectorstore)

    assert isinstance(retriever, BaseRetriever)
    assert retriever.search_kwargs == {}
    assert retriever.search_type is SearchType.SIMILARITY
    assert retriever.chunk_k == settings.CHUNK_K


def test_search_type_is_validated(stub_vectorstore):
    assert ParentDocumentRetriever(vectorstore=stub_vectorstore, search_type="mmr").search_type is SearchType.MMR
    with pytest.raises(pydantic.ValidationError):
        ParentDocumentRetriever(vectorstore=stub_vectorstore, search_type="keyword")


@pytest.mark.parametrize("search_type, expected_method", [
    ("similarity", "similarity_search"),
    ("mmr", "max_marginal_relevance_search"),
    ("similarity_score_threshold", "similarity_search_with_relevance_scores"),
])
def test_uses_search_method_matching_search_type(stub_vectorstore, search_type, expected_method):
    search_kwargs = {"k": 4, "filter": {"filename": "a.pdf"}}
    retriever = ParentDocumentRetriever(vectorstore=stub_vectorstore, search_type=search_type,
                                        search_kwargs=search_kwargs, chunk_k=10)

    retriever.invoke("capital")

    assert stub_vectorstore.calls == [(expected_method, "capital", search_kwargs)]


@pytest.mark.parametrize("search_type", ["similarity", "mmr", "similarity_score_threshold"])
def test_returns_unique_parent_chunks_in_order_of_retrieval(stub_vectorstore, stub_docs, search_type):
    retriever = ParentDocumentRetriever(vectorstore=stub_vectorstore, search_type=search_type,
                                        search_kwargs={"k": 4}, chunk_k=10)

    docs = retriever.invoke("capital")

    assert [doc.page_content for doc in docs] == ["Parent A0", "Parent B0", "Parent B1"]
    # metadata is taken from the first retrieved child chunk of each parent
    assert [doc.metadata for doc in docs] == [stub_docs[0].metadata, stub_docs[2].metadata, stub_docs[3].metadata]


def test_returns_at_most_chunk_k_parent_chunks(stub_vectorstore):
    retriever = ParentDocumentRetriever(vectorstore=stub_vectorstore, search_kwargs={"k": 4}, chunk_k=2)

    docs = retriever.invoke("capital")

    assert [doc.page_content for doc in docs] == ["Parent A0", "Parent B0"]


def test_returns_nothing_when_no_child_chunks_found(stub_vectorstore):
    stub_vectorstore.docs = []

    assert ParentDocumentRetriever(vectorstore=stub_vectorstore).invoke("capital") == []


def test_invalid_search_type_raises(stub_vectorstore):
    retriever = ParentDocumentRetriever(vectorstore=stub_vectorstore)
    retriever.search_type = "keyword"

    with pytest.raises(ValueError, match="search_type of keyword not allowed"):
        retriever.invoke("capital")
