"""PDF validation: type, size, corruption, encryption, page limits, duplicate hashing."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import pymupdf


class PDFValidationError(ValueError):
    """Raised for files that must not enter the pipeline. ``code`` is machine-readable."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class ValidationResult:
    sha256: str
    doc_id: str
    n_pages: int
    size_bytes: int
    warnings: list[str] = field(default_factory=list)


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_pdf(data: bytes, filename: str, max_mb: float = 50, max_pages: int = 600) -> ValidationResult:
    """Validate raw upload bytes. Never trusts the filename extension alone."""
    if not filename.lower().endswith(".pdf"):
        raise PDFValidationError("unsupported_type", f"{filename}: only .pdf files are supported")
    size = len(data)
    if size == 0:
        raise PDFValidationError("empty_file", f"{filename}: file is empty")
    if size > max_mb * 1024 * 1024:
        raise PDFValidationError("too_large", f"{filename}: {size/1e6:.1f} MB exceeds the {max_mb} MB limit")
    # PDF magic number may be preceded by a little junk; the spec allows it within the first 1024 bytes
    if b"%PDF-" not in data[:1024]:
        raise PDFValidationError("not_a_pdf", f"{filename}: content is not a PDF (missing %PDF header)")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:  # noqa: BLE001
        raise PDFValidationError("corrupted", f"{filename}: cannot be opened ({e})") from e
    warnings: list[str] = []
    try:
        if doc.needs_pass:
            raise PDFValidationError("encrypted", f"{filename}: password-protected PDFs are not supported")
        if doc.is_encrypted:
            warnings.append("PDF has owner-password restrictions; text extraction may be limited")
        n = doc.page_count
        if n == 0:
            raise PDFValidationError("corrupted", f"{filename}: PDF has no readable pages (damaged or empty page tree)")
        if n > max_pages:
            raise PDFValidationError("too_many_pages", f"{filename}: {n} pages exceeds the {max_pages}-page limit")
        # touch the first page to detect broken page trees early
        try:
            doc.load_page(0).get_text("text")
        except Exception as e:  # noqa: BLE001
            raise PDFValidationError("corrupted", f"{filename}: first page unreadable ({e})") from e
    finally:
        doc.close()
    sha = file_hash(data)
    return ValidationResult(sha256=sha, doc_id=sha[:16], n_pages=n, size_bytes=size, warnings=warnings)
