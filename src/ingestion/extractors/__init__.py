"""Document extractors for various file formats."""

from src.ingestion.extractors.pdf_extractor import extract_pdf, ExtractionResult
from src.ingestion.extractors.epub_extractor import extract_epub
from src.ingestion.extractors.djvu_extractor import extract_djvu
from src.ingestion.extractors.ocr_extractor import extract_with_ocr

__all__ = [
    "extract_pdf",
    "extract_epub",
    "extract_djvu",
    "extract_with_ocr",
    "ExtractionResult",
]
