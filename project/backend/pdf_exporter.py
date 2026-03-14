"""PDF export module with highlighted plagiarized/paraphrased sentences."""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Dict, List, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def _split_sentences_preserving_order(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    # Keep sentence structure with a lightweight regex splitter.
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part and part.strip()]


def _normalize_sentence(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _build_match_lookup(matched_sentences: List[Dict]) -> Dict[str, Dict]:
    lookup: Dict[str, Dict] = {}
    for item in matched_sentences:
        sentence = item.get("sentence", "")
        key = _normalize_sentence(sentence)
        if not key:
            continue
        similarity = float(item.get("similarity", 0))
        current = lookup.get(key)
        if current is None or similarity > float(current.get("similarity", 0)):
            lookup[key] = item
    return lookup


def _extract_highlight_input(report_payload: Dict) -> Tuple[str, List[Dict], str]:
    mode = report_payload.get("mode", "analyze")
    if mode == "compare":
        document_text = (
            report_payload.get("document_text")
            or report_payload.get("document_texts", {}).get("assignment1", "")
        )
        matches = []
        for item in report_payload.get("exact_matches", []):
            matches.append(
                {
                    "sentence": item.get("sentence", ""),
                    "similarity": item.get("similarity", 0),
                    "source": item.get("matched_sentence", ""),
                }
            )
        for item in report_payload.get("paraphrased_matches", []):
            matches.append(
                {
                    "sentence": item.get("sentence", ""),
                    "similarity": item.get("similarity", 0),
                    "source": item.get("matched_sentence", ""),
                }
            )
        return document_text, matches, report_payload.get("filenames", {}).get("assignment1", "document")

    document_text = report_payload.get("document_text", "")
    matches = []
    for item in report_payload.get("highlighted_sentences", []):
        if item.get("label") not in {"exact", "paraphrased"}:
            continue
        matches.append(
            {
                "sentence": item.get("sentence", ""),
                "similarity": item.get("similarity", 0),
                "source": item.get("source_url") or item.get("source") or "",
            }
        )
    return document_text, matches, report_payload.get("filename", "document")


def generate_highlighted_pdf(report_payload: Dict, output_dir: str) -> Tuple[str, str]:
    """
    Generate plagiarism PDF with highlighted matched sentences.

    Returns:
    - absolute pdf path
    - output filename
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_name = f"plagiarism_report_{timestamp}.pdf"
    output_path = os.path.join(output_dir, output_name)

    styles = getSampleStyleSheet()
    normal_style = ParagraphStyle(
        "NormalSentence",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        spaceAfter=4,
    )
    highlighted_style = ParagraphStyle(
        "HighlightedSentence",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        backColor=colors.Color(1, 1, 0.7),  # yellow highlight
        borderPadding=4,
        spaceAfter=3,
    )
    meta_style = ParagraphStyle(
        "MetaStyle",
        parent=styles["BodyText"],
        fontName="Helvetica-Oblique",
        fontSize=8.5,
        textColor=colors.HexColor("#4f5d75"),
        leftIndent=12,
        spaceAfter=6,
    )

    plagiarism = report_payload.get("summary", {}).get("plagiarism_percentage", 0)
    ai_probability = 0
    ai_section = report_payload.get("ai_detection", {})
    if "ai_probability" in ai_section:
        ai_probability = ai_section.get("ai_probability", 0)
    elif "average_ai_probability" in ai_section:
        ai_probability = ai_section.get("average_ai_probability", 0)

    document_text, matched_sentences, document_name = _extract_highlight_input(report_payload)
    sentence_lookup = _build_match_lookup(matched_sentences)
    sentences = _split_sentences_preserving_order(document_text)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=1.7 * cm,
        rightMargin=1.7 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    story = []
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    story.append(Paragraph("<b>Assignment Plagiarism Report</b>", styles["Title"]))
    story.append(Spacer(1, 0.2 * cm))
    story.append(Paragraph(f"<b>Document:</b> {document_name}", styles["BodyText"]))
    story.append(Paragraph(f"<b>Plagiarism Score:</b> {float(plagiarism):.2f}%", styles["BodyText"]))
    story.append(Paragraph(f"<b>AI Generated Probability:</b> {float(ai_probability):.2f}%", styles["BodyText"]))
    story.append(Paragraph(f"<b>Date of Analysis:</b> {generated_at}", styles["BodyText"]))
    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("<b>Document Content</b>", styles["Heading2"]))
    story.append(Spacer(1, 0.1 * cm))

    if not sentences:
        story.append(Paragraph("No document content available for export.", normal_style))
    else:
        for sentence in sentences:
            key = _normalize_sentence(sentence)
            match = sentence_lookup.get(key)
            if match is None:
                story.append(Paragraph(sentence, normal_style))
                continue

            similarity_percent = float(match.get("similarity", 0)) * 100
            source = str(match.get("source", "")).strip()
            story.append(Paragraph(sentence, highlighted_style))
            story.append(Paragraph(f"Similarity: {similarity_percent:.2f}%", meta_style))
            if source:
                story.append(Paragraph(f"Source: {source}", meta_style))

    doc.build(story)
    return output_path, output_name

