from io import BytesIO
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import DependencyError, FileNotDecryptedError, PyPdfError


class DocumentExtractionError(ValueError):
    """The upload cannot be used as a text document."""


def extract_text(filename: str, content: bytes) -> str:
    suffix = PurePath(filename).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise DocumentExtractionError("Upload a .pdf or .txt file.")
    if not content:
        raise DocumentExtractionError("The uploaded file is empty.")

    if suffix == ".txt":
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentExtractionError(
                "Save the TXT file as UTF-8 and upload it again."
            ) from exc
        if "\x00" in text:
            raise DocumentExtractionError(
                "The TXT file contains null characters. Upload UTF-8 plain text."
            )
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            raise DocumentExtractionError("The TXT file contains no text.")
        return text

    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise FileNotDecryptedError("Encrypted PDF")
        pages = (page.extract_text().strip() for page in reader.pages)
        text = "\n\n".join(page for page in pages if page)
    except FileNotDecryptedError as exc:
        raise DocumentExtractionError("Upload an unencrypted PDF.") from exc
    except (
        PyPdfError,
        DependencyError,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        NotImplementedError,
    ) as exc:
        raise DocumentExtractionError(
            "Could not read the PDF. Upload a readable text-based PDF."
        ) from exc
    if not text:
        raise DocumentExtractionError(
            "The PDF contains no extractable text. Upload a text-based PDF."
        )
    return text
