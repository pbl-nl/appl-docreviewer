"""
Tests for ingest/ingester.py
The ingest() tests run against a real (temporary) Chroma database with offline fake embeddings,
a fake tokenizer and a fake Word-to-pdf converter.
"""
import os
from types import SimpleNamespace

import pytest
from langchain_chroma import Chroma

import settings
import utils as ut
from ingest import file_parser as file_parser_module
from ingest import ingester as ingester_module
from ingest.ingester import Ingester
from ingest.splitter_creator import SplitterCreator
from ingest.vectorstore_creator import VectorStoreCreator

COLLECTION = "docs"


class FakeTokenizer:
    def encode(self, text):
        return text.split()


@pytest.fixture(autouse=True)
def offline(monkeypatch, fake_embeddings):
    """Avoid reading .env files, downloading tokenizers or loading embedding models"""
    monkeypatch.setattr(ingester_module, "load_dotenv", lambda **kwargs: None)
    tokenizer_models = []
    monkeypatch.setattr(ingester_module.tiktoken, "encoding_for_model",
                        lambda model: tokenizer_models.append(model) or FakeTokenizer())
    embeddings_calls = []

    class FakeEmbeddingsCreator:
        def __init__(self, embeddings_provider, embeddings_model):
            embeddings_calls.append((embeddings_provider, embeddings_model))

        def get_embeddings(self):
            return fake_embeddings

    monkeypatch.setattr(ingester_module, "EmbeddingsCreator", FakeEmbeddingsCreator)
    return {"embeddings_calls": embeddings_calls, "tokenizer_models": tokenizer_models}


@pytest.fixture
def content_folder(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    return folder


@pytest.fixture
def vecdb_folder(tmp_path):
    return tmp_path / "vecdb"


@pytest.fixture
def make_ingester(content_folder, vecdb_folder):
    def _make_ingester(**kwargs) -> Ingester:
        params = {
            "collection_name": COLLECTION,
            "content_folder": str(content_folder),
            "vecdb_folder": str(vecdb_folder),
            "embeddings_provider": "fake",
            "embeddings_model": "fake-model",
            "retriever_type": "vectorstore",
            "text_splitter_method": "RecursiveCharacterTextSplitter",
            "chunk_size": 200,
            "chunk_overlap": 0,
            "text_splitter_method_child": "RecursiveCharacterTextSplitter",
            "chunk_size_child": 50,
            "chunk_overlap_child": 0,
        }
        params.update(kwargs)
        return Ingester(**params)
    return _make_ingester


@pytest.fixture
def store_chunks(fake_embeddings, vecdb_folder):
    """Returns a function giving {filename: [chunk texts]} of the current vector store contents"""
    def _store_chunks():
        vector_store = VectorStoreCreator().get_vectorstore(fake_embeddings, COLLECTION, str(vecdb_folder))
        contents = ut.get_vectorstore_contents(vector_store, include=["documents", "metadatas"])
        chunks = {}
        for text, metadata in zip(contents["documents"], contents["metadatas"]):
            chunks.setdefault(metadata["filename"], []).append(text)
        return chunks
    return _store_chunks


def set_mtime(path, seconds=1_700_000_000):
    """
    Give a file an exactly representable modification time.
    Chroma does not always round-trip float metadata exactly (see
    test_ingest_does_not_reingest_unchanged_file_with_imprecise_mtime), which would otherwise make
    unchanged files randomly look updated.
    """
    os.utime(path, (seconds, seconds))


def write_file(folder, name, text):
    path = folder / name
    path.write_text(text, encoding="utf-8")
    set_mtime(path)
    return path


def touch_later(path, seconds=100):
    """Give a file a newer modification time so the ingester sees it as updated"""
    mtime = os.stat(path).st_mtime + seconds
    os.utime(path, (mtime, mtime))


# ---------- __init__ ----------
def test_init_takes_defaults_from_settings(monkeypatch):
    defaults = {
        "EMBEDDINGS_PROVIDER": "openai", "EMBEDDINGS_MODEL": "emb-model", "RETRIEVER_TYPE": "parent",
        "TEXT_SPLITTER_METHOD": "NLTKTextSplitter", "CHUNK_SIZE": 1000, "CHUNK_OVERLAP": 100,
        "TEXT_SPLITTER_METHOD_CHILD": "RecursiveCharacterTextSplitter", "CHUNK_SIZE_CHILD": 100,
        "CHUNK_OVERLAP_CHILD": 10,
    }
    for name, value in defaults.items():
        monkeypatch.setattr(settings, name, value)

    ingester = Ingester("collection", "content", "vecdb")

    assert ingester.collection_name == "collection"
    assert ingester.content_folder == "content"
    assert ingester.vecdb_folder == "vecdb"
    assert ingester.document_selection is None
    assert ingester.embeddings_provider == "openai"
    assert ingester.embeddings_model == "emb-model"
    assert ingester.retriever_type == "parent"
    assert ingester.text_splitter_method == "NLTKTextSplitter"
    assert ingester.chunk_size == 1000
    assert ingester.chunk_overlap == 100
    assert ingester.text_splitter_method_child == "RecursiveCharacterTextSplitter"
    assert ingester.chunk_size_child == 100
    assert ingester.chunk_overlap_child == 10


def test_init_explicit_parameters_override_settings(make_ingester):
    ingester = make_ingester(document_selection=["a.txt"])

    assert ingester.document_selection == ["a.txt"]
    assert ingester.embeddings_provider == "fake"
    assert ingester.embeddings_model == "fake-model"
    assert ingester.retriever_type == "vectorstore"
    assert ingester.text_splitter_method == "RecursiveCharacterTextSplitter"
    assert (ingester.chunk_size, ingester.chunk_overlap) == (200, 0)
    assert (ingester.chunk_size_child, ingester.chunk_overlap_child) == (50, 0)


def test_init_loads_env_file_from_settings_location(monkeypatch):
    calls = []
    monkeypatch.setattr(ingester_module, "load_dotenv", lambda **kwargs: calls.append(kwargs))

    Ingester("collection", "content", "vecdb")

    assert calls == [{"dotenv_path": os.path.join(settings.ENVLOC, ".env")}]


# ---------- text cleaning ----------
@pytest.mark.parametrize("text, expected", [
    ("docu-\nment", "document"),
    ("well-known", "well-known"),
    ("end -\nstart", "end -\nstart"),
])
def test_merge_hyphenated_words(make_ingester, text, expected):
    assert make_ingester().merge_hyphenated_words(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("line one\nline two", "line one line two"),
    ("paragraph one\n\nparagraph two", "paragraph one\n\nparagraph two"),
])
def test_fix_newlines(make_ingester, text, expected):
    assert make_ingester().fix_newlines(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("a\n\nb", "a\nb"),
    ("a\n\n\n\nb", "a\nb"),
    ("a\nb", "a\nb"),
])
def test_remove_multiple_newlines(make_ingester, text, expected):
    assert make_ingester().remove_multiple_newlines(text) == expected


def test_clean_texts_applies_functions_in_order_per_page(make_ingester):
    texts = [(0, "abc"), (3, "def")]

    cleaned = make_ingester().clean_texts(texts, [str.upper, lambda text: text + "!"])

    assert cleaned == [(0, "ABC!"), (3, "DEF!")]


def test_clean_texts_without_functions_returns_texts_unchanged(make_ingester):
    assert make_ingester().clean_texts([(1, "a\n\nb")], []) == [(1, "a\n\nb")]


# ---------- texts_to_docs ----------
METADATA = {"filename": "doc.pdf", "Language": "en", "title": "Title"}
CHUNK_A, CHUNK_B, TEXT_C, TEXT_D = "a" * 150, "b" * 150, "c" * 20, "d" * 20


def test_texts_to_docs_vectorstore_numbers_chunks_per_page(make_ingester):
    texts = [(0, CHUNK_A + "\n" + CHUNK_B), (0, TEXT_C), (1, TEXT_D)]

    docs = make_ingester().texts_to_docs(texts, METADATA)

    assert [doc.page_content for doc in docs] == [CHUNK_A, CHUNK_B, TEXT_C, TEXT_D]
    assert [doc.metadata for doc in docs] == [
        {"page_number": 0, "chunk": 0, "source": "p0-0", **METADATA},
        {"page_number": 0, "chunk": 1, "source": "p0-1", **METADATA},
        {"page_number": 0, "chunk": 2, "source": "p0-2", **METADATA},
        {"page_number": 1, "chunk": 0, "source": "p1-0", **METADATA},
    ]


def test_texts_to_docs_removes_duplicate_chunks(make_ingester):
    docs = make_ingester().texts_to_docs([(0, CHUNK_A + "\n" + CHUNK_A)], METADATA)

    assert [doc.page_content for doc in docs] == [CHUNK_A]


def test_texts_to_docs_of_empty_text_returns_no_docs(make_ingester):
    assert make_ingester().texts_to_docs([(0, "")], METADATA) == []


def test_texts_to_docs_parent_adds_parent_chunk_to_child_chunks(make_ingester):
    texts = [(0, CHUNK_A + "\n" + CHUNK_B), (1, TEXT_D)]

    docs = make_ingester(retriever_type="parent").texts_to_docs(texts, METADATA)

    assert [doc.page_content for doc in docs] == ["a" * 50] * 3 + ["b" * 50] * 3 + [TEXT_D]
    expected = []
    for child_num in range(6):
        parent_num = child_num // 3
        expected.append({
            "page_number": 0,
            "chunk": child_num,
            "parent_chunk_num": parent_num,
            "parent_chunk": [CHUNK_A, CHUNK_B][parent_num],
            "parent_chunk_id": f"doc.pdf_p0_c{parent_num}",
            "source": f"p0-{parent_num}",
            **METADATA,
        })
    expected.append({"page_number": 1, "chunk": 0, "parent_chunk_num": 0, "parent_chunk": TEXT_D,
                     "parent_chunk_id": "doc.pdf_p1_c0", "source": "p1-0", **METADATA})
    assert [doc.metadata for doc in docs] == expected


@pytest.mark.parametrize("language, expected_splitter_language", [
    ("nl", "dutch"), ("de", "german"), ("en", "english"), ("unknown", "english"),
])
def test_texts_to_docs_uses_document_language_for_splitters(monkeypatch, make_ingester, language,
                                                            expected_splitter_language):
    languages = []
    original_get_splitter = SplitterCreator.get_splitter

    def _spy(self, my_language="english"):
        languages.append(my_language)
        return original_get_splitter(self, my_language)
    monkeypatch.setattr(SplitterCreator, "get_splitter", _spy)

    make_ingester().texts_to_docs([(0, "text")], {**METADATA, "Language": language})

    assert languages == [expected_splitter_language, expected_splitter_language]


# ---------- clean_texts_to_docs ----------
def test_clean_texts_to_docs_cleans_before_splitting(make_ingester):
    raw_texts = [(0, "inter-\nnational co-\noperation\nis key\n\n\nNew paragraph")]

    docs = make_ingester().clean_texts_to_docs(raw_texts, METADATA)

    assert [doc.page_content for doc in docs] == ["international cooperation is key\nNew paragraph"]
    assert docs[0].metadata["source"] == "p0-0"


# ---------- count_ada_tokens ----------
def test_count_ada_tokens_sums_tokens_of_all_pages(make_ingester, offline):
    assert make_ingester().count_ada_tokens([(0, "a b c"), (1, "d e"), (2, "")]) == 5
    assert set(offline["tokenizer_models"]) == {"text-embedding-ada-002"}


def test_count_ada_tokens_of_no_pages_is_zero(make_ingester):
    assert make_ingester().count_ada_tokens([]) == 0


# ---------- ingest: creating a new vector store ----------
def test_ingest_creates_vector_store_with_relevant_files(make_ingester, content_folder, vecdb_folder,
                                                         store_chunks, offline, english_text):
    write_file(content_folder, "a.txt", "Alpha. " + english_text)
    write_file(content_folder, "b.md", "Beta. " + english_text)
    write_file(content_folder, "ignored.xyz", english_text)
    write_file(content_folder, "~$temp.txt", english_text)

    result = make_ingester().ingest()

    assert sorted(result["ingested_files"]) == ["a.txt", "b.md"]
    assert sorted(result["requested_files"]) == ["a.txt", "b.md"]
    assert result["skipped_files"] == []
    assert result["skipped_messages"] == []
    assert (result["ingested_count"], result["skipped_count"], result["requested_count"]) == (2, 0, 2)
    assert vecdb_folder.is_dir()
    chunks = store_chunks()
    assert sorted(chunks) == ["a.txt", "b.md"]
    assert chunks["a.txt"][0].startswith("Alpha.")
    assert offline["embeddings_calls"] == [("fake", "fake-model")]


def test_ingest_stores_chunk_metadata(make_ingester, content_folder, fake_embeddings, vecdb_folder,
                                      english_text):
    path = write_file(content_folder, "a.txt", english_text)

    make_ingester().ingest()

    vector_store = VectorStoreCreator().get_vectorstore(fake_embeddings, COLLECTION, str(vecdb_folder))
    metadata = ut.get_vectorstore_contents(vector_store)["metadatas"][0]
    assert metadata["filename"] == "a.txt"
    assert metadata["page_number"] == 1
    assert metadata["chunk"] == 0
    assert metadata["source"] == "p1-0"
    assert metadata["Language"] == "en"
    assert metadata["last_change_time"] == os.stat(path).st_mtime


def test_ingest_parent_retriever_stores_child_chunks(make_ingester, content_folder, fake_embeddings,
                                                     vecdb_folder, english_text):
    write_file(content_folder, "a.txt", english_text)

    make_ingester(retriever_type="parent").ingest()

    vector_store = VectorStoreCreator().get_vectorstore(fake_embeddings, COLLECTION, str(vecdb_folder))
    contents = ut.get_vectorstore_contents(vector_store, include=["documents", "metadatas"])
    assert len(contents["ids"]) > 1
    for text, metadata in zip(contents["documents"], contents["metadatas"]):
        assert len(text) <= 50
        assert text in metadata["parent_chunk"]
        assert metadata["parent_chunk_id"].startswith("a.txt_p1_c")


def test_ingest_respects_document_selection(make_ingester, content_folder, store_chunks, english_text):
    write_file(content_folder, "a.txt", english_text)
    write_file(content_folder, "b.txt", english_text)

    result = make_ingester(document_selection=["b.txt"]).ingest()

    assert result["ingested_files"] == ["b.txt"]
    assert sorted(store_chunks()) == ["b.txt"]


@pytest.mark.parametrize("document_selection", [None, ["All"]])
def test_ingest_all_documents_when_no_selection(make_ingester, content_folder, document_selection, english_text):
    write_file(content_folder, "a.txt", english_text)
    write_file(content_folder, "b.txt", english_text)

    result = make_ingester(document_selection=document_selection).ingest()

    assert sorted(result["ingested_files"]) == ["a.txt", "b.txt"]


def test_ingest_pdf_file(make_ingester, content_folder, store_chunks, make_pdf):
    make_pdf(content_folder / "doc.pdf", pages=[["This pdf file contains English text for ingestion."]])

    result = make_ingester().ingest()

    assert result["ingested_files"] == ["doc.pdf"]
    assert store_chunks() == {"doc.pdf": ["This pdf file contains English text for ingestion."]}


def test_ingest_word_file_uses_converted_pdf(monkeypatch, make_ingester, content_folder, store_chunks, make_pdf):
    monkeypatch.setattr(file_parser_module, "convert",
                        lambda input_path, output_path, keep_active: make_pdf(
                            output_path, pages=[["This Word document contains English text."]]))
    (content_folder / "report.docx").write_bytes(b"dummy docx")

    result = make_ingester().ingest()

    assert result["ingested_files"] == ["report.docx"]
    assert store_chunks() == {"report.docx": ["This Word document contains English text."]}
    assert (content_folder / "conversions" / "report.docx.pdf").is_file()


def test_ingest_of_empty_folder_creates_empty_store(make_ingester, store_chunks):
    result = make_ingester().ingest()

    assert result["requested_count"] == 0
    assert result["ingested_files"] == []
    assert store_chunks() == {}


# ---------- ingest: synchronizing an existing vector store ----------
def test_ingest_again_without_changes_does_nothing(make_ingester, content_folder, store_chunks, english_text):
    write_file(content_folder, "a.txt", english_text)
    make_ingester().ingest()
    chunks_before = store_chunks()

    result = make_ingester().ingest()

    assert result["requested_files"] == []
    assert result["ingested_files"] == []
    assert store_chunks() == chunks_before


def test_ingest_adds_new_files_only(make_ingester, content_folder, store_chunks, english_text):
    write_file(content_folder, "a.txt", "Alpha. " + english_text)
    make_ingester().ingest()
    write_file(content_folder, "b.txt", "Beta. " + english_text)

    result = make_ingester().ingest()

    assert result["requested_files"] == ["b.txt"]
    assert result["ingested_files"] == ["b.txt"]
    assert sorted(store_chunks()) == ["a.txt", "b.txt"]


def test_ingest_adds_newly_selected_files(make_ingester, content_folder, store_chunks, english_text):
    write_file(content_folder, "a.txt", english_text)
    write_file(content_folder, "b.txt", english_text)
    make_ingester(document_selection=["a.txt"]).ingest()

    result = make_ingester(document_selection=["a.txt", "b.txt"]).ingest()

    assert result["ingested_files"] == ["b.txt"]
    assert sorted(store_chunks()) == ["a.txt", "b.txt"]


def test_ingest_removes_chunks_of_deleted_files(make_ingester, content_folder, store_chunks, english_text):
    write_file(content_folder, "a.txt", english_text)
    path_b = write_file(content_folder, "b.txt", english_text)
    make_ingester().ingest()
    os.remove(path_b)

    result = make_ingester().ingest()

    assert result["requested_files"] == []
    assert sorted(store_chunks()) == ["a.txt"]


def test_ingest_keeps_chunks_of_unselected_files_still_in_folder(make_ingester, content_folder, store_chunks,
                                                                 english_text):
    write_file(content_folder, "a.txt", english_text)
    write_file(content_folder, "b.txt", english_text)
    make_ingester().ingest()

    make_ingester(document_selection=["a.txt"]).ingest()

    assert sorted(store_chunks()) == ["a.txt", "b.txt"]


def test_ingest_removes_converted_pdf_of_deleted_word_file(monkeypatch, make_ingester, content_folder,
                                                          store_chunks, make_pdf):
    monkeypatch.setattr(file_parser_module, "convert",
                        lambda input_path, output_path, keep_active: make_pdf(
                            output_path, pages=[["This Word document contains English text."]]))
    docx_file = content_folder / "report.docx"
    docx_file.write_bytes(b"dummy docx")
    make_ingester().ingest()
    converted_pdf = content_folder / "conversions" / "report.docx.pdf"
    assert converted_pdf.is_file()
    os.remove(docx_file)

    make_ingester().ingest()

    assert not converted_pdf.exists()
    assert store_chunks() == {}


def test_ingest_replaces_chunks_of_updated_files(make_ingester, content_folder, store_chunks):
    path = write_file(content_folder, "a.txt", "Old content of the file.")
    write_file(content_folder, "b.txt", "Unchanged content of the file.")
    make_ingester().ingest()
    write_file(content_folder, "a.txt", "New content of the file.")
    touch_later(path)

    result = make_ingester().ingest()

    assert result["requested_files"] == ["a.txt"]
    assert result["ingested_files"] == ["a.txt"]
    assert store_chunks() == {"a.txt": ["New content of the file."], "b.txt": ["Unchanged content of the file."]}


@pytest.mark.xfail(strict=True, reason="Known issue: Chroma does not store last_change_time with full float "
                                       "precision, so some unchanged files are detected as updated and re-ingested")
def test_ingest_does_not_reingest_unchanged_file_with_imprecise_mtime(make_ingester, content_folder, english_text):
    path = write_file(content_folder, "a.txt", english_text)
    mtime_ns = 1_797_005_992_573_601_700  # stored by Chroma as 1797005992.5736015 instead of ...6017
    os.utime(path, ns=(mtime_ns, mtime_ns))
    make_ingester().ingest()

    result = make_ingester().ingest()

    assert result["requested_files"] == []


# ---------- ingest: skipped files ----------
def test_ingest_skips_image_only_pdf(make_ingester, content_folder, store_chunks, make_pdf):
    make_pdf(content_folder / "scan.pdf", pages=[[]])

    result = make_ingester().ingest()

    assert result["skipped_files"] == ["scan.pdf"]
    assert result["skipped_messages"] == ["Skipped scanned/image-only PDF 'scan.pdf': no extractable text found."]
    assert (result["ingested_count"], result["skipped_count"], result["requested_count"]) == (0, 1, 1)
    assert store_chunks() == {}


def test_ingest_keeps_old_chunks_when_updated_pdf_is_image_only(make_ingester, content_folder, store_chunks,
                                                                make_pdf):
    pdf_path = make_pdf(content_folder / "doc.pdf", pages=[["Readable English text in the original pdf."]])
    make_ingester().ingest()
    make_pdf(pdf_path, pages=[[]])
    touch_later(pdf_path)

    result = make_ingester().ingest()

    assert result["skipped_messages"] == [
        "Skipped scanned/image-only PDF 'doc.pdf': no extractable text found; keeping previous indexed chunks."]
    assert store_chunks() == {"doc.pdf": ["Readable English text in the original pdf."]}


def test_ingest_skips_files_without_text_chunks(make_ingester, content_folder, store_chunks):
    write_file(content_folder, "empty.txt", "")

    result = make_ingester().ingest()

    assert result["skipped_files"] == ["empty.txt"]
    assert result["skipped_messages"] == [
        "Skipped file 'empty.txt': no extractable text chunks were produced."]
    assert store_chunks() == {}


def test_ingest_keeps_old_chunks_when_updated_file_has_no_text(make_ingester, content_folder, store_chunks):
    path = write_file(content_folder, "a.txt", "Original content.")
    make_ingester().ingest()
    write_file(content_folder, "a.txt", "")
    touch_later(path)

    result = make_ingester().ingest()

    assert result["skipped_messages"] == [
        "Skipped file 'a.txt': no extractable text chunks were produced; keeping previous indexed chunks."]
    assert store_chunks() == {"a.txt": ["Original content."]}


def test_ingest_pauses_for_large_documents(monkeypatch, make_ingester, content_folder, english_text):
    write_file(content_folder, "a.txt", english_text)
    monkeypatch.setattr(Ingester, "count_ada_tokens", lambda self, raw_texts: 40_001)
    sleeps = []
    monkeypatch.setattr(ingester_module, "time", SimpleNamespace(sleep=sleeps.append))

    make_ingester().ingest()

    assert sleeps == [10]


def test_ingest_does_not_pause_for_small_documents(monkeypatch, make_ingester, content_folder, english_text):
    write_file(content_folder, "a.txt", english_text)
    monkeypatch.setattr(Ingester, "count_ada_tokens", lambda self, raw_texts: 40_000)
    sleeps = []
    monkeypatch.setattr(ingester_module, "time", SimpleNamespace(sleep=sleeps.append))

    make_ingester().ingest()

    assert sleeps == []


# ---------- ingest: failure while replacing chunks of updated files ----------
@pytest.fixture
def updated_file(make_ingester, content_folder):
    """An ingested file a.txt whose content has changed since ingestion"""
    path = write_file(content_folder, "a.txt", "Old content of the file.")
    make_ingester().ingest()
    write_file(content_folder, "a.txt", "New content of the file.")
    touch_later(path)
    return path


def make_failing_delete(monkeypatch, fail_times):
    real_delete = ut.delete_from_vectorstore
    calls = []

    def _delete(vector_store, ids):
        calls.append(list(ids))
        if len(calls) <= fail_times:
            raise RuntimeError("delete failed")
        real_delete(vector_store, ids)
    monkeypatch.setattr(ingester_module.ut, "delete_from_vectorstore", _delete)
    return calls


def test_ingest_rolls_back_new_chunks_when_old_chunks_cannot_be_removed(monkeypatch, make_ingester,
                                                                        updated_file, store_chunks):
    delete_calls = make_failing_delete(monkeypatch, fail_times=1)

    with pytest.raises(RuntimeError, match="Newly added chunks were rolled back") as exc_info:
        make_ingester().ingest()

    assert "Failed to finalize synchronized update for 'a.txt'" in str(exc_info.value)
    assert str(exc_info.value.__cause__) == "delete failed"
    assert len(delete_calls) == 2
    assert store_chunks() == {"a.txt": ["Old content of the file."]}


def test_ingest_reports_failed_rollback(monkeypatch, make_ingester, updated_file, store_chunks):
    make_failing_delete(monkeypatch, fail_times=2)

    with pytest.raises(RuntimeError, match="Rollback of newly added chunks also failed"):
        make_ingester().ingest()

    assert sorted(store_chunks()["a.txt"]) == ["New content of the file.", "Old content of the file."]


def test_ingest_rollback_finds_new_chunks_when_ids_are_not_returned(monkeypatch, make_ingester, updated_file,
                                                                    store_chunks):
    original_add_documents = Chroma.add_documents

    def _add_documents_without_ids(self, documents, **kwargs):
        original_add_documents(self, documents, **kwargs)
        return []
    monkeypatch.setattr(Chroma, "add_documents", _add_documents_without_ids)
    delete_calls = make_failing_delete(monkeypatch, fail_times=1)

    with pytest.raises(RuntimeError, match="Newly added chunks were rolled back"):
        make_ingester().ingest()

    assert len(delete_calls) == 2
    assert store_chunks() == {"a.txt": ["Old content of the file."]}


def test_ingest_rollback_without_identifiable_new_chunks(monkeypatch, make_ingester, updated_file, store_chunks):
    original_add_documents = Chroma.add_documents

    def _add_documents_without_ids(self, documents, **kwargs):
        original_add_documents(self, documents, **kwargs)
        return []
    monkeypatch.setattr(Chroma, "add_documents", _add_documents_without_ids)
    delete_calls = make_failing_delete(monkeypatch, fail_times=1)
    real_get_contents = ut.get_vectorstore_contents
    get_contents_calls = []

    def _get_contents_failing_on_refresh(*args, **kwargs):
        get_contents_calls.append(args)
        if len(get_contents_calls) > 1:
            raise RuntimeError("store unavailable")
        return real_get_contents(*args, **kwargs)
    monkeypatch.setattr(ingester_module.ut, "get_vectorstore_contents", _get_contents_failing_on_refresh)

    with pytest.raises(RuntimeError, match="Failed to finalize synchronized update for 'a.txt'"):
        make_ingester().ingest()

    # only the failed removal of the old chunks was attempted, nothing could be rolled back
    assert len(delete_calls) == 1
    monkeypatch.undo()
    assert sorted(store_chunks()["a.txt"]) == ["New content of the file.", "Old content of the file."]
