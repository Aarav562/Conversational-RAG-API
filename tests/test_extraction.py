from io import BytesIO

import pytest
from pypdf import PdfWriter
from pypdf.generic import ContentStream, DictionaryObject, NameObject

from app.ingestion.extraction import DocumentExtractionError, extract_text


def pdf_bytes(*pages: str, encrypted: bool = False) -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for text in pages:
        page = writer.add_blank_page(width=200, height=200)
        if text:
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            stream = ContentStream(None, writer)
            stream.set_data(f"BT /F1 12 Tf 10 100 Td ({text}) Tj ET".encode("ascii"))
            page.replace_contents(stream)
    if encrypted:
        writer.encrypt("fixture")
    buffer = BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_extracts_pdf_text_in_page_order():
    content = pdf_bytes("First page", "", "Last page")
    assert extract_text("guide.PDF", content) == "First page\n\nLast page"


def test_extracts_utf8_with_bom_and_preserves_paragraphs():
    content = "Résumé\r\n\r\n第二段\r".encode("utf-8-sig")
    assert extract_text("notes.TXT", content) == "Résumé\n\n第二段"


@pytest.mark.parametrize(
    ("filename", "content", "reason"),
    [
        ("notes.md", b"notes", r"\.pdf or \.txt"),
        ("empty.txt", b"", "empty"),
        ("empty.pdf", b"", "empty"),
        ("blank.txt", b" \r\n ", "no text"),
        ("encoding.txt", b"\xff", "UTF-8"),
        ("binary.txt", b"a\x00b", "null characters"),
        ("invalid.pdf", b"This is plain text", "Could not read"),
    ],
)
def test_unusable_uploads(filename: str, content: bytes, reason: str):
    with pytest.raises(DocumentExtractionError, match=reason):
        extract_text(filename, content)


def test_pdf_without_extractable_text():
    with pytest.raises(DocumentExtractionError, match="no extractable text"):
        extract_text("blank.pdf", pdf_bytes(""))


def test_encrypted_pdf():
    with pytest.raises(DocumentExtractionError, match="unencrypted"):
        extract_text("locked.pdf", pdf_bytes("", encrypted=True))
