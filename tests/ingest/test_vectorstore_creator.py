"""
Tests for ingest/vectorstore_creator.py
Uses a real (temporary) Chroma database with offline fake embeddings
"""
from langchain_chroma import Chroma
from langchain_core.documents import Document

from ingest.vectorstore_creator import VectorStoreCreator


def test_get_vectorstore_creates_persistent_chroma_collection(tmp_path, fake_embeddings):
    vecdb_folder = tmp_path / "vecdb"

    vector_store = VectorStoreCreator().get_vectorstore(fake_embeddings, "my documents", str(vecdb_folder))

    assert isinstance(vector_store, Chroma)
    assert vector_store._collection.name == "my_documents"
    assert vector_store._collection.metadata == {"hnsw:space": "cosine"}
    assert vector_store.embeddings is fake_embeddings
    assert vecdb_folder.is_dir()


def test_get_vectorstore_reopens_existing_collection(tmp_path, fake_embeddings):
    vecdb_folder = str(tmp_path / "vecdb")
    first = VectorStoreCreator().get_vectorstore(fake_embeddings, "docs", vecdb_folder)
    first.add_documents([Document(page_content="hello world", metadata={"filename": "a.txt"})])

    second = VectorStoreCreator().get_vectorstore(fake_embeddings, "docs", vecdb_folder)

    contents = second.get(include=["documents", "metadatas"])
    assert contents["documents"] == ["hello world"]
    assert contents["metadatas"] == [{"filename": "a.txt"}]


def test_get_vectorstore_keeps_collections_separate(tmp_path, fake_embeddings):
    vecdb_folder = str(tmp_path / "vecdb")
    VectorStoreCreator().get_vectorstore(fake_embeddings, "first", vecdb_folder).add_texts(["only in first"])

    other = VectorStoreCreator().get_vectorstore(fake_embeddings, "second", vecdb_folder)

    assert other.get()["ids"] == []
