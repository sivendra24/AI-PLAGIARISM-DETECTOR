"""Upload validation and text extraction from supported file formats."""

from __future__ import annotations

import os
import re
import uuid
from typing import Callable, Dict

from docx import Document
from PyPDF2 import PdfReader
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from utilities.errors import ProcessingError, ValidationError

ALLOWED_EXTENSIONS = {".txt", ".pdf", ".docx"}


def is_allowed_filename(filename: str) -> bool:
    extension = os.path.splitext((filename or "").lower())[1]
    return extension in ALLOWED_EXTENSIONS


def save_upload_file(file_obj: FileStorage, upload_dir: str) -> str:
    """Save upload and return the filesystem path."""
    if file_obj is None or not file_obj.filename:
        raise ValidationError("No file uploaded.")
    if not is_allowed_filename(file_obj.filename):
        raise ValidationError("Unsupported file type. Use TXT, PDF, or DOCX.")

    os.makedirs(upload_dir, exist_ok=True)
    safe_name = secure_filename(file_obj.filename)
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    saved_path = os.path.join(upload_dir, unique_name)
    file_obj.save(saved_path)
    return saved_path


def _extract_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as infile:
        return infile.read()


def _extract_pdf(file_path: str) -> str:
    content = []
    with open(file_path, "rb") as infile:
        reader = PdfReader(infile)
        for page in reader.pages:
            content.append(page.extract_text() or "")
    return "\n".join(content)


def _extract_docx(file_path: str) -> str:
    document = Document(file_path)
    return "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text)


def _normalize_extracted_text(text: str) -> str:
    """
    Clean common extraction artifacts without altering main content semantics.
    """
    raw = (text or "").replace("\x00", " ").replace("\r", "\n")
    lines = [line.strip() for line in raw.split("\n")]
    lines = [line for line in lines if line]
    if not lines:
        return ""

    canonical_counts: Dict[str, int] = {}
    for line in lines:
        canonical = re.sub(r"\s+", " ", line).strip().lower()
        canonical_counts[canonical] = canonical_counts.get(canonical, 0) + 1

    filtered: list[str] = []
    for line in lines:
        canonical = re.sub(r"\s+", " ", line).strip().lower()
        word_count = len(re.findall(r"[A-Za-z0-9]+", line))

        # Drop repeated short headers/footers (typical PDF noise).
        if canonical_counts.get(canonical, 0) >= 3 and word_count <= 10:
            continue
        # Page markers.
        if re.fullmatch(r"\d{1,4}", canonical):
            continue
        if re.fullmatch(r"page\s+\d{1,4}(\s+of\s+\d{1,4})?", canonical):
            continue
        # Figure/table caption lines that often pollute AI signals.
        if re.match(r"^(figure|fig\.?|table)\s*\d+[a-z]?\b", canonical):
            continue

        filtered.append(line)

    if not filtered:
        return ""

    # Rebuild lines and de-hyphenate split words across line breaks.
    merged: list[str] = []
    index = 0
    while index < len(filtered):
        line = filtered[index]
        if line.endswith("-") and index + 1 < len(filtered):
            nxt = filtered[index + 1]
            if nxt and nxt[0].islower():
                merged.append((line[:-1] + nxt).strip())
                index += 2
                continue
        merged.append(line)
        index += 1

    output = "\n".join(merged)
    output = re.sub(r"\n{3,}", "\n\n", output)
    output = re.sub(r"[ \t]+", " ", output)
    return output.strip()


EXTRACTOR_BY_EXTENSION: Dict[str, Callable[[str], str]] = {
    ".txt": _extract_txt,
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
}


def extract_text_from_path(file_path: str) -> str:
    """Extract full text from a file path."""
    extension = os.path.splitext(file_path.lower())[1]
    extractor = EXTRACTOR_BY_EXTENSION.get(extension)
    if extractor is None:
        raise ValidationError(f"Unsupported extension: {extension}")

    try:
        text = extractor(file_path)
    except Exception as error:
        raise ProcessingError(f"Could not extract text from file: {error}") from error

    text = _normalize_extracted_text(text)
    if not text or not text.strip():
        raise ProcessingError("Extracted text is empty.")
    return text
