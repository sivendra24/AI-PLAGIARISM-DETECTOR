"""Flask app for the upgraded AI-powered plagiarism detection platform."""

from __future__ import annotations

import os
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

from ai_detection import AIDetector
from config import load_settings
from plagiarism_detection import (
    DocumentStore,
    EmbeddingService,
    analyze_against_corpus,
    analyze_document_pair,
    check_internet_plagiarism,
)
from preprocessing import prepare_document, save_upload_file
from preprocessing.extractor import extract_text_from_path
from pdf_exporter import generate_highlighted_pdf
from reporting.pdf_highlighter import highlight_pdf
from utilities.errors import ProcessingError, ValidationError
from utilities.response import error_response, success_response


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(BASE_DIR, ".env"))
SETTINGS = load_settings()
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = SETTINGS.max_upload_mb * 1024 * 1024
CORS(app)

EMBEDDER = EmbeddingService(SETTINGS.semantic_model_name)
AI_DETECTOR = AIDetector(SETTINGS.ai_model_name)
STORE = DocumentStore(SETTINGS.mongodb_uri, SETTINGS.mongodb_db_name)


def _should_preload_models() -> bool:
    value = os.getenv("PRELOAD_MODELS", "true").strip().lower()
    return value in {"1", "true", "yes", "on"}


if _should_preload_models():
    try:
        EMBEDDER.preload()
        AI_DETECTOR.preload(include_perplexity=True)
    except Exception as preload_error:  # pragma: no cover
        logging.getLogger(__name__).warning("Model preload skipped due to error: %s", preload_error)


def _safe_remove(path: str) -> None:
    if SETTINGS.keep_uploads:
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _process_upload(file_obj) -> Dict:
    """
    Save uploaded file, extract text, preprocess sentences, and compute embeddings.
    """
    saved_path = save_upload_file(file_obj, SETTINGS.upload_dir)
    try:
        raw_text = extract_text_from_path(saved_path)
        processed = prepare_document(raw_text)
        if not processed.sentences:
            raise ProcessingError("No analyzable sentences found in the uploaded file.")
        embeddings = EMBEDDER.encode(processed.normalized_sentences)
        return {
            "filename": file_obj.filename,
            "saved_path": saved_path,
            "processed": processed,
            "embeddings": embeddings,
        }
    except Exception:
        _safe_remove(saved_path)
        raise


def _persist_uploaded_pdf(source_path: str, document_id: str) -> str | None:
    if not source_path or not document_id:
        return None
    if not source_path.lower().endswith(".pdf"):
        return None
    os.makedirs(SETTINGS.upload_dir, exist_ok=True)
    target_path = os.path.join(SETTINGS.upload_dir, f"{document_id}.pdf")
    try:
        shutil.copyfile(source_path, target_path)
        return target_path
    except OSError:
        return None


def _collect_sentence_results(report_payload: Dict) -> List[Dict]:
    results: List[Dict] = []
    seen = set()

    raw_results = report_payload.get("sentence_results") or []
    if raw_results:
        for item in raw_results:
            sentence = (item.get("sentence") or "").strip()
            label = (item.get("label") or "").strip().lower()
            if not sentence or not label:
                continue
            key = (sentence.lower(), label)
            if key in seen:
                continue
            seen.add(key)
            results.append({"sentence": sentence, "label": label})
        return results

    for item in report_payload.get("highlighted_sentences", []):
        sentence = (item.get("sentence") or "").strip()
        label = (item.get("label") or "").strip().lower()
        if not sentence or not label:
            continue
        if label == "exact":
            label = "plagiarized"
        if label not in {"plagiarized", "paraphrased"}:
            continue
        key = (sentence.lower(), label)
        if key in seen:
            continue
        seen.add(key)
        results.append({"sentence": sentence, "label": label})

    ai_sentences = report_payload.get("ai_sentence_results") or report_payload.get("ai_generated_sentences") or []
    for item in ai_sentences:
        sentence = (item.get("sentence") or "").strip()
        if not sentence:
            continue
        key = (sentence.lower(), "ai_generated")
        if key in seen:
            continue
        seen.add(key)
        results.append({"sentence": sentence, "label": "ai_generated"})

    return results


def _resolve_pdf_source(report_payload: Dict) -> tuple[str | None, str | None]:
    document_id = report_payload.get("document_id")
    if not document_id:
        document_id = report_payload.get("document_ids", {}).get("assignment1")
    if not document_id:
        return None, None
    pdf_path = os.path.join(SETTINGS.upload_dir, f"{document_id}.pdf")
    if not os.path.isfile(pdf_path):
        return None, document_id
    return pdf_path, document_id


def _generate_pdf_report(report_payload: Dict) -> tuple[str, str]:
    source_pdf, document_id = _resolve_pdf_source(report_payload)
    sentence_results = _collect_sentence_results(report_payload)
    if source_pdf:
        os.makedirs(SETTINGS.reports_dir, exist_ok=True)
        output_name = f"{document_id}_highlighted.pdf"
        output_path = os.path.join(SETTINGS.reports_dir, output_name)
        highlight_pdf(source_pdf, output_path, sentence_results)
        return output_path, output_name
    return generate_highlighted_pdf(report_payload, SETTINGS.reports_dir)


def _merge_highlights(corpus_highlights: List[Dict], internet_matches: List[Dict]) -> List[Dict]:
    merged = [
        {
            "sentence": item.get("sentence", ""),
            "label": item.get("label", "different"),
            "similarity": float(item.get("similarity", 0)),
            "source": item.get("source", ""),
            "source_url": "",
        }
        for item in corpus_highlights
    ]
    sentence_to_index = {item["sentence"]: index for index, item in enumerate(merged)}

    for match in internet_matches:
        sentence = match.get("sentence", "")
        similarity = float(match.get("similarity", 0))
        label = "exact" if similarity >= SETTINGS.exact_similarity_threshold else "paraphrased"
        source = match.get("title", "Internet source")
        source_url = match.get("source_url", "")
        if sentence in sentence_to_index:
            idx = sentence_to_index[sentence]
            if similarity > merged[idx]["similarity"]:
                merged[idx] = {
                    "sentence": sentence,
                    "label": label,
                    "similarity": round(similarity, 4),
                    "source": source,
                    "source_url": source_url,
                }
        else:
            merged.append(
                {
                    "sentence": sentence,
                    "label": label,
                    "similarity": round(similarity, 4),
                    "source": source,
                    "source_url": source_url,
                }
            )
    return merged


def _compute_internet_score(internet_report: Dict) -> float:
    internet_score = float(internet_report.get("plagiarism_percentage", 0.0))
    matches = internet_report.get("matches", [])
    if matches:
        internet_score = max(
            internet_score,
            round(max(float(match.get("similarity", 0.0)) for match in matches) * 100, 2),
        )
    return internet_score


def _internet_sources(matches: List[Dict]) -> List[Dict]:
    sources: List[Dict] = []
    seen = set()
    for match in matches:
        url = match.get("source_url") or match.get("source", "")
        if not url:
            continue
        key = (url, float(match.get("similarity", 0)))
        if key in seen:
            continue
        seen.add(key)
        sources.append({"url": url, "similarity": round(float(match.get("similarity", 0)), 4)})
    return sources


def _run_single_plagiarism_branch(processed, embeddings) -> Dict:
    corpus_documents = STORE.fetch_documents(limit=120)
    corpus_report = analyze_against_corpus(
        new_sentences=processed.sentences,
        new_normalized_sentences=processed.normalized_sentences,
        new_embeddings=embeddings,
        corpus_documents=corpus_documents,
        exact_threshold=SETTINGS.exact_similarity_threshold,
        paraphrase_threshold=SETTINGS.sentence_similarity_threshold,
    )

    internet_report = check_internet_plagiarism(
        sentences=processed.sentences,
        normalized_sentences=processed.normalized_sentences,
        embedder=EMBEDDER,
        serpapi_key=SETTINGS.serpapi_key,
        sentence_limit=SETTINGS.internet_sentence_limit,
        per_sentence_limit=SETTINGS.internet_result_limit,
        similarity_threshold=SETTINGS.internet_similarity_threshold,
    )

    internet_score = _compute_internet_score(internet_report)
    plagiarism_percentage = round(max(corpus_report["plagiarism_percentage"], internet_score), 2)
    merged_highlights = _merge_highlights(corpus_report["highlighted_sentences"], internet_report["matches"])
    exact_count = sum(1 for item in merged_highlights if item["label"] == "exact")
    paraphrased_count = sum(1 for item in merged_highlights if item["label"] == "paraphrased")
    sources = _internet_sources(internet_report["matches"])

    matched_sentences = [
        {
            "sentence": item.get("sentence", ""),
            "similarity": item.get("similarity", 0),
            "source": item.get("source_url") or item.get("source", ""),
        }
        for item in merged_highlights
        if item.get("label") in {"exact", "paraphrased"}
    ]

    return {
        "plagiarism_percentage": plagiarism_percentage,
        "corpus_report": corpus_report,
        "internet_report": internet_report,
        "merged_highlights": merged_highlights,
        "exact_count": exact_count,
        "paraphrased_count": paraphrased_count,
        "matched_sentences": matched_sentences,
        "sources": sources,
    }


def _run_compare_plagiarism_branch(processed_a, embeddings_a, processed_b, embeddings_b) -> Dict:
    pair_report = analyze_document_pair(
        sentences_a=processed_a.sentences,
        normalized_a=processed_a.normalized_sentences,
        embeddings_a=embeddings_a,
        sentences_b=processed_b.sentences,
        normalized_b=processed_b.normalized_sentences,
        embeddings_b=embeddings_b,
        exact_threshold=SETTINGS.exact_similarity_threshold,
        paraphrase_threshold=SETTINGS.sentence_similarity_threshold,
    )

    corpus_documents = STORE.fetch_documents(limit=120)
    corpus_report_a = analyze_against_corpus(
        new_sentences=processed_a.sentences,
        new_normalized_sentences=processed_a.normalized_sentences,
        new_embeddings=embeddings_a,
        corpus_documents=corpus_documents,
        exact_threshold=SETTINGS.exact_similarity_threshold,
        paraphrase_threshold=SETTINGS.sentence_similarity_threshold,
    )
    corpus_report_b = analyze_against_corpus(
        new_sentences=processed_b.sentences,
        new_normalized_sentences=processed_b.normalized_sentences,
        new_embeddings=embeddings_b,
        corpus_documents=corpus_documents,
        exact_threshold=SETTINGS.exact_similarity_threshold,
        paraphrase_threshold=SETTINGS.sentence_similarity_threshold,
    )

    internet_a = check_internet_plagiarism(
        processed_a.sentences,
        processed_a.normalized_sentences,
        EMBEDDER,
        SETTINGS.serpapi_key,
        SETTINGS.internet_sentence_limit,
        SETTINGS.internet_result_limit,
        SETTINGS.internet_similarity_threshold,
    )
    internet_b = check_internet_plagiarism(
        processed_b.sentences,
        processed_b.normalized_sentences,
        EMBEDDER,
        SETTINGS.serpapi_key,
        SETTINGS.internet_sentence_limit,
        SETTINGS.internet_result_limit,
        SETTINGS.internet_similarity_threshold,
    )

    internet_matches = []
    for item in internet_a["matches"]:
        row = dict(item)
        row["assignment"] = "assignment1"
        internet_matches.append(row)
    for item in internet_b["matches"]:
        row = dict(item)
        row["assignment"] = "assignment2"
        internet_matches.append(row)

    corpus_combined_score = max(
        float(corpus_report_a.get("plagiarism_percentage", 0.0)),
        float(corpus_report_b.get("plagiarism_percentage", 0.0)),
    )
    internet_combined_score = max(_compute_internet_score(internet_a), _compute_internet_score(internet_b))
    overall_compare_plagiarism = round(
        max(pair_report["plagiarism_percentage"], corpus_combined_score, internet_combined_score),
        2,
    )
    sources = _internet_sources(internet_matches)

    return {
        "pair_report": pair_report,
        "corpus_report_a": corpus_report_a,
        "corpus_report_b": corpus_report_b,
        "internet_a": internet_a,
        "internet_b": internet_b,
        "internet_matches": internet_matches,
        "overall_compare_plagiarism": overall_compare_plagiarism,
        "sources": sources,
    }


@app.errorhandler(ValidationError)
def handle_validation_error(error: ValidationError):
    return jsonify(error_response(str(error), code="validation_error")), 400


@app.errorhandler(ProcessingError)
def handle_processing_error(error: ProcessingError):
    return jsonify(error_response(str(error), code="processing_error")), 400


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    message = f"Upload too large. Max allowed file size is {SETTINGS.max_upload_mb} MB."
    return jsonify(error_response(message, code="file_too_large")), 413


@app.errorhandler(Exception)
def handle_unexpected_error(error: Exception):
    logging.getLogger(__name__).exception("Unhandled server error")
    return jsonify(error_response("Unexpected server error.", code="internal_error")), 500


@app.route("/", methods=["GET"])
def root():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:path>", methods=["GET"])
def static_proxy(path: str):
    target = os.path.join(FRONTEND_DIR, path)
    if os.path.exists(target):
        return send_from_directory(FRONTEND_DIR, path)
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
def health_route():
    payload = {
        "name": "AI Plagiarism Detection Platform",
        "status": "running",
        "configuration": {
            "max_upload_mb": SETTINGS.max_upload_mb,
            "keep_uploads": SETTINGS.keep_uploads,
            "semantic_model": SETTINGS.semantic_model_name,
            "ai_model": SETTINGS.ai_model_name,
            "mongodb_db_name": SETTINGS.mongodb_db_name,
            "serpapi_enabled": bool(SETTINGS.serpapi_key),
            "cross_encoder_rerank_enabled": os.getenv("ENABLE_CROSS_ENCODER_RERANK", "false").lower()
            in {"1", "true", "yes", "on"},
            "internet_cache_ttl_seconds": int(os.getenv("INTERNET_CACHE_TTL", "1800")),
        },
        "endpoints": ["/api/analyze", "/api/compare", "/api/report/<analysis_id>.pdf", "/export-pdf"],
    }
    return jsonify(success_response(payload))


@app.route("/api/analyze", methods=["POST"])
@app.route("/analyze", methods=["POST"])  # backward-compatible alias
def analyze_route():
    file_obj = request.files.get("document") or request.files.get("assignment1") or request.files.get("assignment")
    if not file_obj:
        raise ValidationError("A document file is required.")

    uploaded = _process_upload(file_obj)
    processed = uploaded["processed"]
    embeddings = uploaded["embeddings"]

    # Two-branch flow after preprocessing: plagiarism branch + AI branch.
    with ThreadPoolExecutor(max_workers=2) as executor:
        plagiarism_future = executor.submit(_run_single_plagiarism_branch, processed, embeddings)
        ai_future = executor.submit(AI_DETECTOR.analyze_text, processed.cleaned_text)
        plagiarism_branch = plagiarism_future.result()
        ai_report = ai_future.result()

    document_id = STORE.save_document(uploaded["filename"], processed, embeddings)
    _persist_uploaded_pdf(uploaded["saved_path"], document_id)
    _safe_remove(uploaded["saved_path"])

    response_data = {
        "mode": "analyze",
        "filename": uploaded["filename"],
        "document_id": document_id,
        "summary": {
            "plagiarism_percentage": plagiarism_branch["plagiarism_percentage"],
            "exact_match_count": plagiarism_branch["exact_count"],
            "paraphrased_match_count": plagiarism_branch["paraphrased_count"],
            "sentence_count": len(processed.sentences),
        },
        "plagiarism_percentage": plagiarism_branch["plagiarism_percentage"],
        "ai_probability": ai_report.get("ai_probability", 0.0),
        "sources": plagiarism_branch["sources"],
        "ai_detection": ai_report,
        "document_matches": plagiarism_branch["corpus_report"]["document_matches"],
        "sentence_matches": plagiarism_branch["corpus_report"]["sentence_matches"],
        "internet_check": {
            "status": plagiarism_branch["internet_report"]["status"],
            "message": plagiarism_branch["internet_report"]["message"],
        },
        "internet_matches": plagiarism_branch["internet_report"]["matches"],
        "highlighted_sentences": plagiarism_branch["merged_highlights"],
        "matched_sentences": plagiarism_branch["matched_sentences"],
        "document_text": processed.raw_text,
    }

    analysis_id = STORE.save_report("analyze", response_data)
    response_data["analysis_id"] = analysis_id
    response_data["report_download_url"] = f"/api/report/{analysis_id}.pdf"

    return jsonify(success_response(response_data, "analysis completed"))


@app.route("/api/compare", methods=["POST"])
@app.route("/compare", methods=["POST"])  # backward-compatible alias
def compare_route():
    assignment1 = request.files.get("assignment1")
    assignment2 = request.files.get("assignment2")
    if not assignment1 or not assignment2:
        raise ValidationError("Both assignment1 and assignment2 files are required.")

    upload_a = _process_upload(assignment1)
    upload_b = _process_upload(assignment2)

    processed_a = upload_a["processed"]
    processed_b = upload_b["processed"]
    embeddings_a = upload_a["embeddings"]
    embeddings_b = upload_b["embeddings"]

    # Two-branch flow after preprocessing: plagiarism branch + AI branch.
    with ThreadPoolExecutor(max_workers=2) as executor:
        plagiarism_future = executor.submit(
            _run_compare_plagiarism_branch,
            processed_a,
            embeddings_a,
            processed_b,
            embeddings_b,
        )
        ai_future = executor.submit(
            lambda: (
                AI_DETECTOR.analyze_text(processed_a.cleaned_text),
                AI_DETECTOR.analyze_text(processed_b.cleaned_text),
            )
        )
        plagiarism_branch = plagiarism_future.result()
        ai_a, ai_b = ai_future.result()

    doc_id_a = STORE.save_document(upload_a["filename"], processed_a, embeddings_a)
    doc_id_b = STORE.save_document(upload_b["filename"], processed_b, embeddings_b)
    _persist_uploaded_pdf(upload_a["saved_path"], doc_id_a)
    _persist_uploaded_pdf(upload_b["saved_path"], doc_id_b)
    _safe_remove(upload_a["saved_path"])
    _safe_remove(upload_b["saved_path"])

    pair_report = plagiarism_branch["pair_report"]
    internet_a = plagiarism_branch["internet_a"]
    internet_b = plagiarism_branch["internet_b"]
    internet_matches = plagiarism_branch["internet_matches"]
    overall_compare_plagiarism = plagiarism_branch["overall_compare_plagiarism"]

    response_data = {
        "mode": "compare",
        "filenames": {"assignment1": upload_a["filename"], "assignment2": upload_b["filename"]},
        "summary": {
            "plagiarism_percentage": overall_compare_plagiarism,
            "assignment_similarity": pair_report["assignment_similarity"],
            "exact_match_count": len(pair_report["exact_matches"]),
            "paraphrased_match_count": len(pair_report["paraphrased_matches"]),
            "different_count": len(pair_report["different_sentences"]),
        },
        "document_ids": {"assignment1": doc_id_a, "assignment2": doc_id_b},
        "plagiarism_percentage": overall_compare_plagiarism,
        "ai_probability": round((ai_a["ai_probability"] + ai_b["ai_probability"]) / 2, 2),
        "sources": plagiarism_branch["sources"],
        "ai_detection": {
            "assignment1": ai_a,
            "assignment2": ai_b,
            "average_ai_probability": round((ai_a["ai_probability"] + ai_b["ai_probability"]) / 2, 2),
        },
        "exact_matches": pair_report["exact_matches"],
        "paraphrased_matches": pair_report["paraphrased_matches"],
        "different_sentences": pair_report["different_sentences"],
        "highlighted_sentences": pair_report["highlighted_sentences"],
        "internet_check": {
            "assignment1": {"status": internet_a["status"], "message": internet_a["message"]},
            "assignment2": {"status": internet_b["status"], "message": internet_b["message"]},
        },
        "internet_matches": internet_matches,
        "matched_sentences": [
            {
                "sentence": item.get("sentence", ""),
                "similarity": item.get("similarity", 0),
                "source": item.get("matched_sentence", ""),
            }
            for item in (pair_report["exact_matches"] + pair_report["paraphrased_matches"])
        ]
        + [
            {
                "sentence": item.get("sentence", ""),
                "similarity": item.get("similarity", 0),
                "source": item.get("source_url") or item.get("source", ""),
            }
            for item in internet_matches
        ],
        "document_text": processed_a.raw_text,
        "document_texts": {
            "assignment1": processed_a.raw_text,
            "assignment2": processed_b.raw_text,
        },
    }

    analysis_id = STORE.save_report("compare", response_data)
    response_data["analysis_id"] = analysis_id
    response_data["report_download_url"] = f"/api/report/{analysis_id}.pdf"

    return jsonify(success_response(response_data, "comparison completed"))


@app.route("/api/report/<analysis_id>.pdf", methods=["GET"])
def download_report_route(analysis_id: str):
    record = STORE.get_report(analysis_id)
    if record is None:
        return jsonify(error_response("Analysis report not found.", code="not_found")), 404

    pdf_path, output_name = _generate_pdf_report(record["payload"])
    STORE.save_pdf_export_metadata(analysis_id=analysis_id, filename=output_name, report_type=record.get("mode", "analyze"))
    return send_file(pdf_path, as_attachment=True, download_name=output_name)


@app.route("/export-pdf", methods=["POST"])
def export_pdf_route():
    body = request.get_json(silent=True) or {}
    analysis_id = body.get("analysis_id") or request.form.get("analysis_id")
    if not analysis_id:
        return jsonify(error_response("analysis_id is required.", code="validation_error")), 400

    record = STORE.get_report(str(analysis_id))
    if record is None:
        return jsonify(error_response("Analysis report not found.", code="not_found")), 404

    pdf_path, output_name = _generate_pdf_report(record["payload"])
    STORE.save_pdf_export_metadata(
        analysis_id=str(analysis_id),
        filename=output_name,
        report_type=record.get("mode", "analyze"),
    )
    return send_file(pdf_path, as_attachment=True, download_name=output_name)


if __name__ == "__main__":
    debug_mode = os.getenv("FLASK_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"}
    app.run(host="0.0.0.0", port=5000, debug=debug_mode)
