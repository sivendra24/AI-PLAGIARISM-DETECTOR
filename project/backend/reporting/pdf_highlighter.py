"""Highlight detected sentences directly in the original PDF using PyMuPDF."""

from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List

import fitz  # PyMuPDF

COLOR_MAP = {
    "plagiarized": (1, 0, 0),
    "paraphrased": (1, 0.8, 0),
    "ai_generated": (0, 0.5, 1),
}


def _normalize_sentence(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _search_flags() -> int:
    flags = 0
    for name in ("TEXT_DEHYPHENATE", "TEXT_PRESERVE_WHITESPACE", "TEXT_PRESERVE_LIGATURES"):
        flags |= getattr(fitz, name, 0)
    return flags


def highlight_pdf(input_pdf: str, output_pdf: str, sentence_results: Iterable[Dict]) -> str:
    """
    Open the original PDF, highlight sentences by label, and save to output.
    Returns the output path.
    """
    if not os.path.isfile(input_pdf):
        raise FileNotFoundError(f"Input PDF not found: {input_pdf}")

    output_dir = os.path.dirname(output_pdf)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    normalized_results: List[Dict] = []
    for item in sentence_results:
        sentence = _normalize_sentence(item.get("sentence", ""))
        label = (item.get("label") or "").strip().lower()
        if not sentence or label not in COLOR_MAP:
            continue
        normalized_results.append({"sentence": sentence, "label": label})

    flags = _search_flags()
    pdf_doc = fitz.open(input_pdf)
    try:
        for entry in normalized_results:
            sentence = entry["sentence"]
            color = COLOR_MAP[entry["label"]]
            for page in pdf_doc:
                try:
                    areas = page.search_for(sentence, flags=flags)
                except Exception:
                    areas = page.search_for(sentence)
                for area in areas:
                    highlight = page.add_highlight_annot(area)
                    highlight.set_colors(stroke=color)
                    highlight.update()
        pdf_doc.save(output_pdf, garbage=4, deflate=True)
    finally:
        pdf_doc.close()

    return output_pdf
