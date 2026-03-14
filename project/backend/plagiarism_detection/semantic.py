"""Semantic similarity and plagiarism scoring logic."""

from __future__ import annotations

import re
from typing import Dict, List

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def _matrix_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.empty((len(a), len(b)), dtype=np.float32)
    return cosine_similarity(a, b)


def _score_to_label(score: float, exact_threshold: float, paraphrase_threshold: float) -> str:
    if score >= exact_threshold:
        return "exact"
    if score >= paraphrase_threshold:
        return "paraphrased"
    return "different"


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z0-9]{3,}", (text or "").lower()))


def _document_signature(sentences: List[str], token_cap: int = 400) -> set[str]:
    signature: set[str] = set()
    for sentence in sentences[:200]:
        signature.update(_token_set(sentence))
        if len(signature) >= token_cap:
            break
    return signature


def _signature_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return float(len(a & b) / max(1, len(a)))


def analyze_document_pair(
    sentences_a: List[str],
    normalized_a: List[str],
    embeddings_a: np.ndarray,
    sentences_b: List[str],
    normalized_b: List[str],
    embeddings_b: np.ndarray,
    exact_threshold: float = 0.9,
    paraphrase_threshold: float = 0.72,
) -> Dict:
    """
    Compare two documents sentence-by-sentence using semantic embeddings.

    Returns summary stats plus lists used by API and frontend highlighting.
    """
    if not sentences_a or not sentences_b:
        return {
            "plagiarism_percentage": 0.0,
            "exact_matches": [],
            "paraphrased_matches": [],
            "different_sentences": [{"sentence": sentence} for sentence in sentences_a],
            "highlighted_sentences": [
                {"sentence": sentence, "label": "different", "similarity": 0.0, "source_text": ""}
                for sentence in sentences_a
            ],
            "assignment_similarity": 0.0,
        }

    matrix = _matrix_cosine(embeddings_a, embeddings_b)
    row_max = np.max(matrix, axis=1) if matrix.size else np.zeros(len(sentences_a))
    col_max = np.max(matrix, axis=0) if matrix.size else np.zeros(len(sentences_b))
    assignment_similarity = round(((float(np.mean(row_max)) + float(np.mean(col_max))) / 2) * 100, 2)

    exact_matches = []
    paraphrased_matches = []
    different_sentences = []
    highlighted = []

    for idx, sentence in enumerate(sentences_a):
        row = matrix[idx] if matrix.size else np.array([])
        best_index = int(np.argmax(row)) if row.size else -1
        best_score = float(row[best_index]) if row.size else 0.0
        matched_sentence = sentences_b[best_index] if best_index >= 0 else ""
        matched_norm = normalized_b[best_index] if best_index >= 0 else ""

        is_exact_text = best_index >= 0 and normalized_a[idx] == matched_norm and normalized_a[idx] != ""
        label = "exact" if is_exact_text else _score_to_label(best_score, exact_threshold, paraphrase_threshold)
        record = {
            "sentence": sentence,
            "matched_sentence": matched_sentence,
            "similarity": round(best_score, 4),
        }

        if label == "exact":
            exact_matches.append(record)
        elif label == "paraphrased":
            paraphrased_matches.append(record)
        else:
            different_sentences.append({"sentence": sentence, "best_similarity": round(best_score, 4)})

        highlighted.append(
            {
                "sentence": sentence,
                "label": label,
                "similarity": round(best_score, 4),
                "source_text": matched_sentence,
            }
        )

    matched_scores = [float(score) for score in row_max if score >= paraphrase_threshold]
    if matched_scores:
        coverage = len(matched_scores) / max(1, len(sentences_a))
        severity = float(np.mean(matched_scores))
        plagiarism_percentage = round(((coverage * 0.55) + (severity * 0.45)) * 100, 2)
    else:
        plagiarism_percentage = 0.0

    return {
        "plagiarism_percentage": plagiarism_percentage,
        "assignment_similarity": assignment_similarity,
        "exact_matches": exact_matches,
        "paraphrased_matches": paraphrased_matches,
        "different_sentences": different_sentences,
        "highlighted_sentences": highlighted,
    }


def analyze_against_corpus(
    new_sentences: List[str],
    new_normalized_sentences: List[str],
    new_embeddings: np.ndarray,
    corpus_documents: List[Dict],
    exact_threshold: float = 0.9,
    paraphrase_threshold: float = 0.72,
) -> Dict:
    """
    Compare a new document against previously stored documents.

    corpus_documents items must include:
    - document_id
    - filename
    - sentences
    - normalized_sentences
    - embeddings
    """
    if not corpus_documents or not new_sentences:
        return {
            "plagiarism_percentage": 0.0,
            "document_matches": [],
            "sentence_matches": [],
            "highlighted_sentences": [
                {"sentence": sentence, "label": "different", "similarity": 0.0, "source": ""}
                for sentence in new_sentences
            ],
        }

    highlighted = [
        {"sentence": sentence, "label": "different", "similarity": 0.0, "source": ""}
        for sentence in new_sentences
    ]
    new_signature = _document_signature(new_sentences)
    best_sentence_scores = np.zeros(len(new_sentences), dtype=np.float32)
    document_matches = []
    sentence_matches = []

    for corpus_doc in corpus_documents:
        corpus_embeddings = corpus_doc.get("embeddings")
        corpus_sentences = corpus_doc.get("sentences", [])
        corpus_normalized = corpus_doc.get("normalized_sentences", [])
        if corpus_embeddings is None or len(corpus_sentences) == 0:
            continue
        corpus_signature = _document_signature(corpus_sentences)
        if _signature_overlap(new_signature, corpus_signature) < 0.06:
            continue

        matrix = _matrix_cosine(new_embeddings, corpus_embeddings)
        if matrix.size == 0:
            continue

        best_scores = np.max(matrix, axis=1)
        average_similarity = float(np.mean(best_scores))
        doc_score = round(average_similarity * 100, 2)

        match_count = int(np.sum(best_scores >= paraphrase_threshold))
        if match_count == 0:
            continue

        document_matches.append(
            {
                "document_id": corpus_doc["document_id"],
                "filename": corpus_doc["filename"],
                "similarity_score": doc_score,
                "match_count": match_count,
            }
        )

        for idx, sentence in enumerate(new_sentences):
            best_index = int(np.argmax(matrix[idx]))
            best_score = float(matrix[idx][best_index])
            if best_score < paraphrase_threshold:
                continue

            matched_sentence = corpus_sentences[best_index]
            exact_text = (
                new_normalized_sentences[idx] != ""
                and best_index < len(corpus_normalized)
                and new_normalized_sentences[idx] == corpus_normalized[best_index]
            )
            label = "exact" if exact_text or best_score >= exact_threshold else "paraphrased"

            sentence_matches.append(
                {
                    "sentence": sentence,
                    "matched_sentence": matched_sentence,
                    "similarity": round(best_score, 4),
                    "source_document_id": corpus_doc["document_id"],
                    "source_filename": corpus_doc["filename"],
                    "match_type": label,
                }
            )

            if best_score > highlighted[idx]["similarity"]:
                highlighted[idx] = {
                    "sentence": sentence,
                    "label": label,
                    "similarity": round(best_score, 4),
                    "source": corpus_doc["filename"],
                }
            best_sentence_scores[idx] = max(best_sentence_scores[idx], best_score)

    document_matches.sort(key=lambda item: item["similarity_score"], reverse=True)
    sentence_matches.sort(key=lambda item: item["similarity"], reverse=True)
    matched_scores = [float(score) for score in best_sentence_scores if score >= paraphrase_threshold]
    if matched_scores:
        coverage = len(matched_scores) / max(1, len(new_sentences))
        severity = float(np.mean(matched_scores))
        plagiarism_percentage = round(((coverage * 0.55) + (severity * 0.45)) * 100, 2)
    else:
        plagiarism_percentage = 0.0

    return {
        "plagiarism_percentage": plagiarism_percentage,
        "document_matches": document_matches[:5],
        "sentence_matches": sentence_matches[:200],
        "highlighted_sentences": highlighted,
    }
