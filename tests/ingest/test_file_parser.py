"""
Tests for ingest/file_parser.py
"""
import os

import fitz
import pytest

from ingest import file_parser as file_parser_module
from ingest.file_parser import FileParser

PARSE_METHODS = ("parse_pymupdf", "parse_txt", "parse_html", "parse_word")


@pytest.fixture
def parser() -> FileParser:
    return FileParser()


# ---------- parse_file ----------
@pytest.mark.parametrize("filename, expected_method", [
    ("doc.pdf", "parse_pymupdf"),
    ("DOC.PDF", "parse_pymupdf"),
    ("doc.txt", "parse_txt"),
    ("doc.md", "parse_txt"),
    ("doc.html", "parse_html"),
    ("doc.docx", "parse_word"),
])
def test_parse_file_dispatches_on_extension(monkeypatch, parser, filename, expected_method):
    calls = []
    for method_name in PARSE_METHODS:
        def _fake(file_path, _name=method_name):
            calls.append((_name, file_path))
            return [(1, "text")], {"filename": file_path}
        monkeypatch.setattr(parser, method_name, _fake)

    pages, metadata = parser.parse_file(filename)

    assert calls == [(expected_method, filename)]
    assert pages == [(1, "text")]
    assert metadata == {"filename": filename}


def test_parse_file_raises_for_unsupported_extension(parser):
    with pytest.raises(ValueError, match="Unsupported file extension"):
        parser.parse_file("archive.zip")


# ---------- get_metadata ----------
def test_get_metadata_maps_and_strips_document_metadata(parser):
    doc_metadata = {"title": "  My title ", "author": " Me ", "keywords": " https://indicator ",
                    "trapped": " closed "}

    metadata = parser.get_metadata("C:\\docs\\sub\\file.pdf", doc_metadata)

    assert metadata == {
        "title": "My title",
        "author": "Me",
        "indicator_url": "https://indicator",
        "indicator_closed": "closed",
        "filename": "file.pdf",
    }


def test_get_metadata_uses_empty_strings_for_missing_keys(parser):
    metadata = parser.get_metadata("file.txt", {})

    assert metadata == {"title": "", "author": "", "indicator_url": "", "indicator_closed": "",
                        "filename": "file.txt"}


@pytest.mark.parametrize("file_path", [
    "/docs/sub/file.pdf",
    "C:\\docs\\sub\\file.pdf",
    "C:\\docs/sub\\file.pdf",
    "file.pdf",
])
def test_get_metadata_extracts_filename_with_either_path_separator(parser, file_path):
    assert parser.get_metadata(file_path, {})["filename"] == "file.pdf"


# ---------- convert_docx_to_pdf ----------
def test_convert_docx_to_pdf_creates_conversions_folder_and_converts(monkeypatch, parser, tmp_path):
    calls = []
    monkeypatch.setattr(file_parser_module, "convert", lambda **kwargs: calls.append(kwargs))
    docx_path = str(tmp_path / "report.docx")

    pdf_path = parser.convert_docx_to_pdf(docx_path)

    expected = os.path.join(str(tmp_path), "conversions", "report.docx.pdf")
    assert pdf_path == expected
    assert (tmp_path / "conversions").is_dir()
    assert calls == [{"input_path": docx_path, "output_path": expected, "keep_active": False}]


def test_convert_docx_to_pdf_skips_conversion_when_pdf_exists(monkeypatch, parser, tmp_path):
    calls = []
    monkeypatch.setattr(file_parser_module, "convert", lambda **kwargs: calls.append(kwargs))
    (tmp_path / "conversions").mkdir()
    (tmp_path / "conversions" / "report.docx.pdf").write_bytes(b"%PDF")

    pdf_path = parser.convert_docx_to_pdf(str(tmp_path / "report.docx"))

    assert pdf_path.endswith("report.docx.pdf")
    assert calls == []


# ---------- parse_html ----------
def test_parse_html_extracts_single_page_text_and_metadata(parser, tmp_path):
    html_file = tmp_path / "page.html"
    html_file.write_text(
        "<html><head><title>My Page</title></head><body>"
        "<p>This is a paragraph of English text that describes the document reviewer application.</p>\n"
        "<p>Second line.</p></body></html>",
        encoding="utf-8",
    )

    pages, metadata = parser.parse_html(str(html_file))

    assert pages == [(1, "My PageThis is a paragraph of English text that describes the document "
                         "reviewer application.Second line.")]
    assert metadata["title"] == "My Page"
    assert metadata["filename"] == "page.html"
    assert metadata["Language"] == "en"
    assert metadata["last_change_time"] == os.stat(html_file).st_mtime


# ---------- parse_txt ----------
def test_parse_txt_extracts_single_page_text_and_metadata(parser, tmp_path, english_text):
    txt_file = tmp_path / "notes.md"
    txt_file.write_text(english_text, encoding="utf-8")

    pages, metadata = parser.parse_txt(str(txt_file))

    assert pages == [(1, english_text)]
    assert metadata == {
        "title": "",
        "author": "",
        "indicator_url": "",
        "indicator_closed": "",
        "filename": "notes.md",
        "Language": "en",
        "last_change_time": os.stat(txt_file).st_mtime,
    }


def test_parse_txt_autodetects_non_utf8_encoding(parser, tmp_path):
    txt_file = tmp_path / "legacy.txt"
    txt_file.write_bytes("Caf\u00e9 cr\u00e8me, this sentence is written in English for testing.".encode("cp1252"))

    pages, _ = parser.parse_txt(str(txt_file))

    assert pages[0][0] == 1
    assert pages[0][1].endswith("this sentence is written in English for testing.")


def test_parse_txt_of_empty_file_returns_empty_page_and_unknown_language(parser, tmp_path):
    txt_file = tmp_path / "empty.txt"
    txt_file.write_text("")

    pages, metadata = parser.parse_txt(str(txt_file))

    assert pages == [(1, "")]
    assert metadata["Language"] == "unknown"


# ---------- parse_pymupdf ----------
def test_parse_pymupdf_merges_blocks_and_skips_headers_footers(parser, tmp_path, make_pdf):
    pdf_path = make_pdf(
        tmp_path / "doc.pdf",
        pages=[
            ["Header text | 3",                       # page header with pipe: dropped
             "1.2 Introduction",                      # paragraph title: merged with next block
             "This is the body of the introduction. It explains things in English.",
             "Second content block follows here.",    # content: merged with previous content
             "7"],                                    # page number: dropped
            [],                                       # empty page
            ["12 | Chapter title",
             "Plain content on the third page is written in English for language detection purposes.",
             "13."],
        ],
        metadata={"title": " Title ", "author": " Author ", "keywords": " http://x "},
    )

    pages, metadata = parser.parse_pymupdf(pdf_path)

    assert pages == [
        (0, "1.2 Introduction\n\nThis is the body of the introduction. It explains things in English.\n"
            " Second content block follows here.\n"),
        (1, ""),
        (2, "Plain content on the third page is written in English for language detection purposes.\n"),
    ]
    assert metadata["title"] == "Title"
    assert metadata["author"] == "Author"
    assert metadata["indicator_url"] == "http://x"
    assert metadata["filename"] == "doc.pdf"
    assert metadata["Language"] == "en"
    assert metadata["last_change_time"] == os.stat(pdf_path).st_mtime


def test_parse_pymupdf_detects_language_on_page_with_most_text(monkeypatch, parser, tmp_path, make_pdf):
    detected = []
    monkeypatch.setattr(file_parser_module.ut, "detect_language", lambda text: detected.append(text) or "nl")
    long_text = "Dit is de langste tekst van het document en wordt gebruikt voor taaldetectie."
    pdf_path = make_pdf(tmp_path / "doc.pdf", pages=[["Short text."], [long_text]])

    _, metadata = parser.parse_pymupdf(pdf_path)

    # a page starting with a content block gets a leading space (joined to the empty previous block text)
    assert detected == [" " + long_text + "\n"]
    assert metadata["Language"] == "nl"


def test_parse_pymupdf_of_image_only_pdf_returns_empty_pages(parser, tmp_path, make_pdf):
    pdf_path = make_pdf(tmp_path / "scan.pdf", pages=[[], []])

    pages, metadata = parser.parse_pymupdf(pdf_path)

    assert pages == [(0, ""), (1, "")]
    assert metadata["Language"] == "unknown"


def test_parse_pymupdf_page_without_content_blocks_gets_empty_text(parser, tmp_path, make_pdf):
    pdf_path = make_pdf(tmp_path / "doc.pdf", pages=[["Header | 1", "2"], ["Content on the second page."]])

    pages, _ = parser.parse_pymupdf(pdf_path)

    assert pages == [(0, ""), (1, " Content on the second page.\n")]


def test_parse_pymupdf_ignores_image_blocks(parser, tmp_path):
    pdf_path = str(tmp_path / "with_image.pdf")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_image(fitz.Rect(72, 72, 172, 172),
                      pixmap=fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 10, 10), False))
    page.insert_text((72, 250), "Text below the image.")
    doc.save(pdf_path)
    doc.close()

    pages, _ = parser.parse_pymupdf(pdf_path)

    assert pages == [(0, " Text below the image.\n")]


@pytest.mark.parametrize("filename", ["report.docx", "report.pdf.docx"])
def test_parse_pymupdf_of_conversion_refers_to_original_docx(parser, tmp_path, make_pdf, filename):
    docx_file = tmp_path / filename
    docx_file.write_bytes(b"dummy docx")
    (tmp_path / "conversions").mkdir()
    pdf_path = make_pdf(tmp_path / "conversions" / (filename + ".pdf"), pages=[["Some converted English text."]])

    _, metadata = parser.parse_pymupdf(pdf_path)

    assert metadata["filename"] == filename
    assert metadata["last_change_time"] == os.stat(docx_file).st_mtime


def test_parse_pymupdf_of_regular_pdf_under_conversions_path(parser, tmp_path, make_pdf):
    folder = tmp_path / "conversions" / "documents"
    folder.mkdir(parents=True)
    pdf_path = make_pdf(folder / "report.pdf", pages=[["Some English text."]])

    _, metadata = parser.parse_pymupdf(pdf_path)

    assert metadata["filename"] == "report.pdf"
    assert metadata["last_change_time"] == os.stat(pdf_path).st_mtime


# ---------- parse_word ----------
def test_parse_word_converts_and_parses_resulting_pdf(monkeypatch, parser, tmp_path, make_pdf):
    docx_file = tmp_path / "report.docx"
    docx_file.write_bytes(b"dummy docx")

    def _fake_convert(input_path, output_path, keep_active):
        make_pdf(output_path, pages=[["The converted Word document contains English text."]])
    monkeypatch.setattr(file_parser_module, "convert", _fake_convert)

    pages, metadata = parser.parse_word(str(docx_file))

    assert pages == [(0, " The converted Word document contains English text.\n")]
    assert metadata["filename"] == "report.docx"
    assert (tmp_path / "conversions" / "report.docx.pdf").is_file()
