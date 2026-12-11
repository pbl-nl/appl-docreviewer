"""
Fixtures for the query test suite
"""
from typing import Any, Dict, List, Optional

import pytest
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore


class StubVectorStore(VectorStore):
    """
    In-memory vector store returning its documents in a fixed order and recording all search calls.
    Also implements Chroma's get() so it can be used with utils.get_vectorstore_contents
    """
    def __init__(self, docs: Optional[List[Document]] = None) -> None:
        self.docs = docs or []
        self.calls: List[tuple] = []
        self.get_calls: List[Dict[str, Any]] = []

    def add_texts(self, texts, metadatas=None, **kwargs):
        raise NotImplementedError

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, **kwargs):
        raise NotImplementedError

    def similarity_search(self, query, k=4, **kwargs):
        self.calls.append(("similarity_search", query, {"k": k, **kwargs}))
        return self.docs[:k]

    def max_marginal_relevance_search(self, query, k=4, fetch_k=20, lambda_mult=0.5, **kwargs):
        self.calls.append(("max_marginal_relevance_search", query, {"k": k, **kwargs}))
        return self.docs[:k]

    def similarity_search_with_relevance_scores(self, query, k=4, **kwargs):
        self.calls.append(("similarity_search_with_relevance_scores", query, {"k": k, **kwargs}))
        return [(doc, 0.9) for doc in self.docs[:k]]

    def get(self, where=None, include=None, limit=None, offset=0):
        self.get_calls.append({"where": where, "include": include})
        selected = [(f"id{idx}", doc) for idx, doc in enumerate(self.docs)
                    if not where or all(doc.metadata.get(key) == value for key, value in where.items())]
        selected = selected[offset:offset + limit] if limit else selected[offset:]
        return {"ids": [idx for idx, _ in selected],
                "documents": [doc.page_content for _, doc in selected],
                "metadatas": [doc.metadata for _, doc in selected]}


@pytest.fixture
def stub_docs() -> List[Document]:
    return [
        Document(page_content="Paris is the capital of France.",
                 metadata={"filename": "a.pdf", "parent_chunk": "Parent A0", "parent_chunk_id": "a.pdf_p0_c0"}),
        Document(page_content="France is a country in Europe.",
                 metadata={"filename": "a.pdf", "parent_chunk": "Parent A0", "parent_chunk_id": "a.pdf_p0_c0"}),
        Document(page_content="Berlin is the capital of Germany.",
                 metadata={"filename": "b.pdf", "parent_chunk": "Parent B0", "parent_chunk_id": "b.pdf_p0_c0"}),
        Document(page_content="Germany is a country in Europe.",
                 metadata={"filename": "b.pdf", "parent_chunk": "Parent B1", "parent_chunk_id": "b.pdf_p0_c1"}),
    ]


@pytest.fixture
def stub_vectorstore(stub_docs) -> StubVectorStore:
    return StubVectorStore(stub_docs)
