"""Semantic plagiarism detection components."""

from .embeddings import EmbeddingService
from .internet import check_internet_plagiarism
from .semantic import analyze_document_pair, analyze_against_corpus
from .store import DocumentStore

__all__ = [
    "EmbeddingService",
    "DocumentStore",
    "analyze_document_pair",
    "analyze_against_corpus",
    "check_internet_plagiarism",
]

