"""NLP preprocessing pipeline for sentence-level semantic analysis."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize


def check_nltk_resources() -> None:
    """
    Ensure required NLTK data is available without downloading at runtime.
    """
    packages = (
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    )
    missing = []
    for resource_path, package in packages:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            missing.append(package)
    if missing:
        raise RuntimeError(
            "Missing NLTK resources: "
            + ", ".join(missing)
            + ". Install with: python -m nltk.downloader "
            + " ".join(missing)
        )


check_nltk_resources()
STOP_WORDS = set(stopwords.words("english"))
PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)
UNNECESSARY_SYMBOLS_PATTERN = re.compile(r"[^A-Za-z0-9\s\.\,\!\?\:\;\'\"\-\(\)]")


@dataclass
class ProcessedDocument:
    """Container for extracted and normalized document data."""

    raw_text: str
    cleaned_text: str
    sentences: List[str]
    normalized_sentences: List[str]


def clean_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", (text or "").replace("\x00", " ")).strip()
    normalized = UNNECESSARY_SYMBOLS_PATTERN.sub(" ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def sentence_word_count(text: str) -> int:
    tokens = re.findall(r"[A-Za-z0-9']+", text or "")
    return len(tokens)


def normalize_sentence(sentence: str) -> str:
    lowered = sentence.lower().translate(PUNCTUATION_TABLE)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    tokens = [token for token in word_tokenize(lowered) if token and token not in STOP_WORDS]
    return " ".join(tokens)


def prepare_document(raw_text: str) -> ProcessedDocument:
    """
    Build the NLP-ready representation of a document.

    Steps:
    1. Clean whitespace and artifacts.
    2. Segment into sentences.
    3. Normalize each sentence (lowercase, remove punctuation + stopwords).
    """
    cleaned = clean_text(raw_text)
    sentences = [clean_text(sentence) for sentence in sent_tokenize(cleaned) if clean_text(sentence)]

    normalized_sentences: List[str] = []
    filtered_sentences: List[str] = []

    for sentence in sentences:
        if sentence_word_count(sentence) < 5:
            continue
        normalized = normalize_sentence(sentence)
        if not normalized:
            continue
        filtered_sentences.append(sentence)
        normalized_sentences.append(normalized)

    return ProcessedDocument(
        raw_text=raw_text,
        cleaned_text=cleaned,
        sentences=filtered_sentences,
        normalized_sentences=normalized_sentences,
    )
