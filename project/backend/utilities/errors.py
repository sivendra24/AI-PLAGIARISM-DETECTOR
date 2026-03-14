"""Domain-specific exceptions."""

from __future__ import annotations


class ProcessingError(Exception):
    """Raised when file extraction or NLP preprocessing fails."""


class ValidationError(Exception):
    """Raised when user input is invalid."""

