"""
Tests for ingest/project_paths.py

NB: project_paths imports VALID_EXTENSIONS, StoragePaths and settings from the settings module,
which settings.py / settings_template.py do not define. These tests therefore inject minimal
stand-ins into the settings module before importing project_paths.
"""
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

import settings


@dataclass(frozen=True)
class FakeStoragePaths:
    documents_db: str
    chunks_db: str
    graph_db: str
    chroma_chunks: str
    chroma_entities: str
    chroma_relations: str


FAKE_PROJECT_SETTINGS = SimpleNamespace(project=SimpleNamespace(
    artifacts_dirname=".docreviewer",
    storage_dirname="storage",
    raw_documents_dirname="raw",
    logs_dirname="logs",
    audit_logs_dirname="audit",
    diagnostics_dirname="diagnostics",
    extraction_diagnostics_dirname="extraction",
))


@pytest.fixture
def project_paths(monkeypatch):
    monkeypatch.setattr(settings, "VALID_EXTENSIONS", [".pdf", ".txt"], raising=False)
    monkeypatch.setattr(settings, "StoragePaths", FakeStoragePaths, raising=False)
    monkeypatch.setattr(settings, "settings", FAKE_PROJECT_SETTINGS, raising=False)
    monkeypatch.delitem(sys.modules, "ingest.project_paths", raising=False)
    module = importlib.import_module("ingest.project_paths")
    yield module
    sys.modules.pop("ingest.project_paths", None)


# ---------- resolve_project_paths ----------
def test_resolve_project_paths(project_paths, tmp_path):
    root = tmp_path.resolve()
    project_root = root / ".docreviewer"
    storage_root = project_root / "storage"

    paths = project_paths.resolve_project_paths(str(tmp_path))

    assert paths.documents_root == root
    assert paths.project_root == project_root
    assert paths.storage_root == storage_root
    assert paths.raw_documents_dir == storage_root / "raw"
    assert paths.knowledge_graph_dir == project_root / "knowledge_graph"
    assert paths.graph_pickle_file == project_root / "knowledge_graph" / "kg.pkl"
    assert paths.retrieval_graph_pickle_file == project_root / "knowledge_graph" / "kg_retrieval.pkl"
    assert paths.logs_dir == project_root / "logs"
    assert paths.audit_logs_dir == project_root / "logs" / "audit"
    assert paths.diagnostics_dir == project_root / "diagnostics"
    assert paths.extraction_diagnostics_dir == project_root / "diagnostics" / "extraction"
    assert paths.ingestion_log_file == project_root / "logs" / "ingestion.log"
    assert paths.pathrag_log_file == project_root / "logs" / "pathrag.log"
    assert paths.lightrag_log_file == project_root / "logs" / "lightrag.log"
    assert paths.storage == FakeStoragePaths(
        documents_db=str(storage_root / "documents.sqlite"),
        chunks_db=str(storage_root / "chunks.sqlite"),
        graph_db=str(storage_root / "graph.sqlite"),
        chroma_chunks=str(storage_root / "chroma_chunks"),
        chroma_entities=str(storage_root / "chroma_entities"),
        chroma_relations=str(storage_root / "chroma_relations"),
    )


def test_resolve_project_paths_resolves_relative_paths(project_paths, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    paths = project_paths.resolve_project_paths(Path("docs"))

    assert paths.documents_root == (tmp_path / "docs").resolve()


def test_project_paths_is_immutable(project_paths, tmp_path):
    paths = project_paths.resolve_project_paths(tmp_path)

    with pytest.raises(AttributeError):
        paths.project_root = tmp_path


# ---------- ensure_project_dirs ----------
def test_ensure_project_dirs_creates_all_directories(project_paths, tmp_path):
    paths = project_paths.resolve_project_paths(tmp_path)

    project_paths.ensure_project_dirs(paths)
    project_paths.ensure_project_dirs(paths)  # idempotent

    for directory in (paths.project_root, paths.storage_root, paths.raw_documents_dir,
                      paths.knowledge_graph_dir, paths.logs_dir, paths.audit_logs_dir,
                      paths.diagnostics_dir, paths.extraction_diagnostics_dir):
        assert directory.is_dir()


# ---------- list_document_paths ----------
def test_list_document_paths_for_missing_folder_or_file(project_paths, tmp_path):
    a_file = tmp_path / "a.pdf"
    a_file.write_text("x")

    assert project_paths.list_document_paths(tmp_path / "missing") == []
    assert project_paths.list_document_paths(a_file) == []


def test_list_document_paths_filters_recurses_and_sorts(project_paths, tmp_path):
    for relative in ("b.PDF", "A.txt", "sub/c.pdf", "skip.docx", ".docreviewer/storage/internal.pdf"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    (tmp_path / "folder.pdf").mkdir()

    result = project_paths.list_document_paths(tmp_path)

    root = tmp_path.resolve()
    assert result == [root / "A.txt", root / "b.PDF", root / "sub" / "c.pdf"]


def test_list_document_paths_with_custom_extensions(project_paths, tmp_path):
    (tmp_path / "a.pdf").write_text("x")
    (tmp_path / "b.docx").write_text("x")

    result = project_paths.list_document_paths(tmp_path, valid_extensions=[".DOCX"])

    assert result == [tmp_path.resolve() / "b.docx"]
