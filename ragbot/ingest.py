"""Read PDF, text and Markdown files into pages."""

import io
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED = {".pdf", ".txt", ".md"}


class UnreadableDocument(ValueError):
    """The file could not be turned into searchable text."""


@dataclass(frozen=True)
class Page:
    source: str
    number: int
    text: str


def read_document(name: str, data: bytes) -> list[Page]:
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise UnreadableDocument(f"{name}: only PDF, TXT and MD files are supported")

    if suffix == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise UnreadableDocument(f"{name}: the PDF is password protected")
            texts = [page.extract_text() or "" for page in reader.pages]
        except UnreadableDocument:
            raise
        except (PdfReadError, ValueError, KeyError, OSError) as error:
            raise UnreadableDocument(f"{name}: the PDF could not be read") from error
    else:
        texts = [data.decode("utf-8", errors="replace")]

    pages = [Page(name, i, text) for i, text in enumerate(texts, start=1) if text.strip()]
    if not pages:
        raise UnreadableDocument(f"{name}: no text found. Scanned PDFs need OCR first")
    return pages
