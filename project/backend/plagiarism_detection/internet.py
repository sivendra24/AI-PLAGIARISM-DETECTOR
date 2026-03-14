"""Reliable internet plagiarism checks using hybrid semantic + lexical matching."""

from __future__ import annotations

import math
import os
import logging
import re
import threading
import time
from typing import Dict, List, Tuple
from urllib.parse import urlparse

import numpy as np
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from plagiarism_detection.embeddings import EmbeddingService

try:
    from sentence_transformers import CrossEncoder
except Exception:  # pragma: no cover
    CrossEncoder = None

LOGGER = logging.getLogger(__name__)
SERPAPI_URL = "https://serpapi.com/search.json"
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}
MIN_SELECTED_SENTENCE_WORDS = 10
MIN_SEARCH_SENTENCES = 5
MAX_SEARCH_SENTENCES = 8
MAX_PAGE_WORDS = 700
MAX_DOWNLOAD_BYTES = max(128 * 1024, int(os.getenv("INTERNET_MAX_DOWNLOAD_BYTES", "512000")))
WINDOW_MIN_WORDS = 6
WINDOW_MAX_WORDS = 10
MAX_WINDOW_COUNT = 720
MAX_EXPANDED_COUNT = 420
MAX_CANDIDATES_PER_PAGE = 1100
EARLY_EXIT_SIMILARITY = 0.90
STRONG_PLAGIARISM_THRESHOLD = 0.85
PARAPHRASE_THRESHOLD_FLOOR = 0.75
CACHE_TTL_SECONDS = max(60, int(os.getenv("INTERNET_CACHE_TTL", "1800")))
MIN_LEXICAL_OVERLAP = max(0.0, min(1.0, float(os.getenv("INTERNET_MIN_LEXICAL_OVERLAP", "0.16"))))
RERANK_TOP_K = max(5, min(60, int(os.getenv("INTERNET_RERANK_TOP_K", "24"))))
BLOCKED_DOMAINS = {
    "facebook.com",
    "quora.com",
    "reddit.com",
    "chegg.com",
    "youtube.com",
}

_SERP_CACHE: Dict[str, Tuple[float, List[str]]] = {}
_PAGE_CACHE: Dict[str, Tuple[float, List[str]]] = {}
_CACHE_LOCK = threading.Lock()
_RERANKER = None


def _build_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.4,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=24, pool_maxsize=24)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


HTTP_SESSION = _build_http_session()


def _sentence_word_count(sentence: str) -> int:
    return len((sentence or "").strip().split())


def _cache_get(cache: Dict[str, Tuple[float, List[str]]], key: str) -> List[str] | None:
    now = time.time()
    with _CACHE_LOCK:
        record = cache.get(key)
        if record is None:
            return None
        created_at, payload = record
        if (now - created_at) > CACHE_TTL_SECONDS:
            cache.pop(key, None)
            return None
        return payload


def _cache_set(cache: Dict[str, Tuple[float, List[str]]], key: str, payload: List[str]) -> None:
    with _CACHE_LOCK:
        cache[key] = (time.time(), payload)


def _domain_from_url(url: str) -> str:
    return (urlparse(url).netloc or "").lower().lstrip("www.")


def _is_allowed_url(url: str) -> bool:
    host = _domain_from_url(url)
    if not host:
        return False
    for blocked in BLOCKED_DOMAINS:
        if host.endswith(blocked):
            return False
    return True


def _select_meaningful_sentences(sentences: List[str], sentence_limit: int) -> List[str]:
    """
    Selection policy:
    - remove duplicates
    - ignore sentences under 10 words
    - choose top 5-8 longest sentences
    """
    seen = set()
    unique: List[str] = []
    for sentence in sentences:
        cleaned = re.sub(r"\s+", " ", (sentence or "").strip())
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        if _sentence_word_count(cleaned) < MIN_SELECTED_SENTENCE_WORDS:
            continue
        unique.append(cleaned)

    if not unique:
        return []

    max_pick = max(MIN_SEARCH_SENTENCES, min(MAX_SEARCH_SENTENCES, sentence_limit))
    ranked = sorted(unique, key=_sentence_word_count, reverse=True)
    selected = ranked[: min(max_pick, len(ranked))]
    LOGGER.info("Selected %s sentences for internet plagiarism search.", len(selected))
    return selected


def _search_serpapi_urls(query: str, serpapi_key: str, per_sentence_limit: int) -> List[str]:
    result_limit = max(1, min(3, int(per_sentence_limit or 3)))
    cache_key = f"{query.lower()}::{result_limit}"
    cached = _cache_get(_SERP_CACHE, cache_key)
    if cached is not None:
        return cached

    params = {
        "q": f"\"{query}\"",
        "engine": "google",
        "api_key": serpapi_key,
    }
    response = HTTP_SESSION.get(SERPAPI_URL, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()

    urls: List[str] = []
    seen = set()
    for item in payload.get("organic_results", []):
        link = (item or {}).get("link", "")
        if not link or not _is_allowed_url(link):
            continue
        if link in seen:
            continue
        seen.add(link)
        urls.append(link)
        if len(urls) >= result_limit:
            break

    _cache_set(_SERP_CACHE, cache_key, urls)
    return urls


def _split_to_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if not text:
        return []
    chunks = re.split(r"(?<=[.!?])\s+", text)
    return [chunk.strip() for chunk in chunks if _sentence_word_count(chunk) >= 6]


def _limit_words(text: str, max_words: int) -> str:
    words = (text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words])


def _extract_readable_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg"]):
        tag.decompose()

    main_blocks = soup.select("article, main")
    if main_blocks:
        text = " ".join(block.get_text(separator=" ", strip=True) for block in main_blocks)
        if _sentence_word_count(text) >= 120:
            return text
    return soup.get_text(separator=" ")


def _fetch_webpage_sentences(url: str, max_words: int = MAX_PAGE_WORDS) -> List[str]:
    cached = _cache_get(_PAGE_CACHE, url)
    if cached is not None:
        return cached

    encoding = "utf-8"
    with HTTP_SESSION.get(url, headers=REQUEST_HEADERS, timeout=20, stream=True) as response:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "").lower()
        if "text/html" not in content_type:
            _cache_set(_PAGE_CACHE, url, [])
            return []

        content_length = response.headers.get("Content-Length")
        if content_length:
            try:
                if int(content_length) > MAX_DOWNLOAD_BYTES:
                    LOGGER.info("Skipping %s due to Content-Length %s", url, content_length)
                    _cache_set(_PAGE_CACHE, url, [])
                    return []
            except ValueError:
                pass

        data = bytearray()
        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue
            data.extend(chunk)
            if len(data) > MAX_DOWNLOAD_BYTES:
                LOGGER.info("Skipping %s due to streamed size > %s bytes", url, MAX_DOWNLOAD_BYTES)
                _cache_set(_PAGE_CACHE, url, [])
                return []
        encoding = response.encoding or "utf-8"

    html_text = data.decode(encoding, errors="ignore")
    soup = BeautifulSoup(html_text, "html.parser")
    text = _extract_readable_text(soup)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        _cache_set(_PAGE_CACHE, url, [])
        return []

    bounded_text = _limit_words(text, max_words=max_words)
    sentences = _split_to_sentences(bounded_text)
    _cache_set(_PAGE_CACHE, url, sentences)
    return sentences


def _generate_sentence_expansions(web_sentences: List[str], max_count: int = MAX_EXPANDED_COUNT) -> List[str]:
    expansions: List[str] = []
    count = 0
    for index in range(len(web_sentences)):
        first = web_sentences[index].strip()
        if first:
            expansions.append(first)
            count += 1
        if index + 1 < len(web_sentences):
            pair = f"{web_sentences[index]} {web_sentences[index + 1]}".strip()
            if pair:
                expansions.append(pair)
                count += 1
        if index + 2 < len(web_sentences):
            triple = f"{web_sentences[index]} {web_sentences[index + 1]} {web_sentences[index + 2]}".strip()
            if triple:
                expansions.append(triple)
                count += 1
        if count >= max_count:
            break
    return expansions


def _generate_word_windows(web_sentences: List[str], max_windows: int = MAX_WINDOW_COUNT) -> List[str]:
    joined_text = " ".join(web_sentences)
    words = joined_text.split()
    if len(words) < WINDOW_MIN_WORDS:
        return []

    windows: List[str] = []
    for size in range(WINDOW_MIN_WORDS, WINDOW_MAX_WORDS + 1):
        if len(words) < size:
            continue
        step = max(1, size // 2)
        for start in range(0, len(words) - size + 1, step):
            windows.append(" ".join(words[start : start + size]))
            if len(windows) >= max_windows:
                return windows
    return windows


def _build_page_candidates(web_sentences: List[str]) -> List[str]:
    if not web_sentences:
        return []

    candidates = _generate_sentence_expansions(web_sentences) + _generate_word_windows(web_sentences)
    deduped: List[str] = []
    seen = set()
    for candidate in candidates:
        cleaned = re.sub(r"\s+", " ", candidate).strip()
        if _sentence_word_count(cleaned) < WINDOW_MIN_WORDS:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(cleaned)
        if len(deduped) >= MAX_CANDIDATES_PER_PAGE:
            break
    return deduped


def _normalize_rerank_score(score: float) -> float:
    value = float(score)
    if 0.0 <= value <= 1.0:
        return value
    return 1.0 / (1.0 + math.exp(-value))


def _cross_encoder_enabled() -> bool:
    return os.getenv("ENABLE_CROSS_ENCODER_RERANK", "false").strip().lower() in {"1", "true", "yes", "on"}


def _get_reranker():
    global _RERANKER
    if not _cross_encoder_enabled() or CrossEncoder is None:
        return None
    if _RERANKER is None:
        model_name = os.getenv("CROSS_ENCODER_MODEL_NAME", "cross-encoder/stsb-roberta-base")
        _RERANKER = CrossEncoder(model_name)
    return _RERANKER


def _lexical_overlap_ratio(student_sentence: str, candidate_sentence: str) -> float:
    token_pattern = r"[A-Za-z0-9]{3,}"
    a_tokens = set(re.findall(token_pattern, (student_sentence or "").lower()))
    b_tokens = set(re.findall(token_pattern, (candidate_sentence or "").lower()))
    if not a_tokens or not b_tokens:
        return 0.0
    return float(len(a_tokens & b_tokens) / max(1, len(a_tokens)))


def _best_match_against_candidates(
    sentence: str,
    sentence_vector: np.ndarray,
    candidate_texts: List[str],
    candidate_vectors: np.ndarray,
) -> Tuple[float, str, float, float]:
    """
    Returns:
    - final_similarity
    - matched_candidate_text
    - semantic_similarity
    - lexical_overlap
    """
    if not candidate_texts or candidate_vectors.size == 0:
        return 0.0, "", 0.0, 0.0

    semantic_scores = np.dot(candidate_vectors, sentence_vector.reshape(-1, 1)).ravel()
    if semantic_scores.size == 0:
        return 0.0, "", 0.0, 0.0

    top_k = min(RERANK_TOP_K, len(candidate_texts))
    top_indices = np.argpartition(-semantic_scores, top_k - 1)[:top_k]
    top_indices = top_indices[np.argsort(-semantic_scores[top_indices])]

    reranker = _get_reranker()
    best_index = int(top_indices[0])
    best_semantic = float(semantic_scores[best_index])
    best_combined = best_semantic

    if reranker is not None and len(top_indices) > 1:
        pairs = [(sentence, candidate_texts[int(index)]) for index in top_indices]
        rerank_scores = reranker.predict(pairs)
        for local_index, rerank_score in enumerate(rerank_scores):
            idx = int(top_indices[local_index])
            semantic = float(semantic_scores[idx])
            rerank_norm = _normalize_rerank_score(float(rerank_score))
            combined = (semantic * 0.65) + (rerank_norm * 0.35)
            if combined > best_combined:
                best_combined = combined
                best_index = idx
                best_semantic = semantic

    matched_text = candidate_texts[best_index]
    lexical_overlap = _lexical_overlap_ratio(sentence, matched_text)
    final_similarity = (best_combined * 0.88) + (lexical_overlap * 0.12)
    if best_semantic >= 0.93:
        final_similarity = max(final_similarity, best_semantic)
    return float(final_similarity), matched_text, best_semantic, lexical_overlap


def check_internet_plagiarism(
    sentences: List[str],
    normalized_sentences: List[str],  # kept for compatibility with existing call sites
    embedder: EmbeddingService,
    serpapi_key: str,
    sentence_limit: int = 8,
    per_sentence_limit: int = 3,
    similarity_threshold: float = 0.78,
) -> Dict:
    """
    Detect internet plagiarism by searching full-page content and semantic matching.

    Returns:
    {
      "status": "ok|skipped|error",
      "message": str,
      "plagiarism_percentage": float,
      "matches": [...],
      "sources": [...]
    }
    """
    if not serpapi_key:
        return {
            "status": "skipped",
            "message": "SERPAPI_KEY is not configured.",
            "plagiarism_percentage": 0.0,
            "matches": [],
            "sources": [],
        }
    if not sentences:
        return {
            "status": "ok",
            "message": "",
            "plagiarism_percentage": 0.0,
            "matches": [],
            "sources": [],
        }

    selected_sentences = _select_meaningful_sentences(sentences, sentence_limit)
    if not selected_sentences:
        return {
            "status": "ok",
            "message": "No meaningful sentences available for internet search.",
            "plagiarism_percentage": 0.0,
            "matches": [],
            "sources": [],
        }

    paraphrase_threshold = min(0.82, max(PARAPHRASE_THRESHOLD_FLOOR, float(similarity_threshold)))
    strong_threshold = STRONG_PLAGIARISM_THRESHOLD

    findings: List[Dict] = []
    sentence_scores: List[float] = []
    seen_pairs = set()
    cached_pages: Dict[str, Tuple[List[str], np.ndarray]] = {}
    sentence_vectors = embedder.encode(selected_sentences, batch_size=32)

    try:
        for sentence_index, sentence in enumerate(selected_sentences):
            LOGGER.info("Searching sentence: %s", sentence[:160])
            urls = _search_serpapi_urls(sentence, serpapi_key, per_sentence_limit)
            LOGGER.info("SerpApi returned %s URLs", len(urls))
            if urls:
                LOGGER.debug("URLs: %s", urls)

            best_for_sentence = 0.0
            sentence_vector = sentence_vectors[sentence_index]
            for url in urls:
                try:
                    if url not in cached_pages:
                        webpage_sentences = _fetch_webpage_sentences(url, max_words=MAX_PAGE_WORDS)
                        candidates = _build_page_candidates(webpage_sentences)
                        candidate_vectors = (
                            embedder.encode(candidates, batch_size=64)
                            if candidates
                            else np.empty((0, 384), dtype=np.float32)
                        )
                        cached_pages[url] = (candidates, candidate_vectors)
                except requests.RequestException as error:
                    LOGGER.warning("Failed fetching URL %s: %s", url, error)
                    continue

                candidates, candidate_vectors = cached_pages.get(url, ([], np.empty((0, 384), dtype=np.float32)))
                if not candidates or candidate_vectors.size == 0:
                    continue

                similarity, matched_web_sentence, semantic_similarity, lexical_overlap = _best_match_against_candidates(
                    sentence=sentence,
                    sentence_vector=sentence_vector,
                    candidate_texts=candidates,
                    candidate_vectors=candidate_vectors,
                )
                LOGGER.info(
                    "Similarity score %.4f (semantic=%.4f lexical=%.4f) for URL %s",
                    similarity,
                    semantic_similarity,
                    lexical_overlap,
                    url,
                )
                best_for_sentence = max(best_for_sentence, similarity)
                if similarity < paraphrase_threshold:
                    continue
                if lexical_overlap < MIN_LEXICAL_OVERLAP and semantic_similarity < 0.92:
                    continue

                pair_key = (sentence.lower(), url)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)

                match_type = "strong_plagiarism" if similarity >= strong_threshold else "paraphrased_plagiarism"

                findings.append(
                    {
                        "sentence": sentence,
                        "similarity": round(similarity, 4),
                        "semantic_similarity": round(semantic_similarity, 4),
                        "lexical_overlap": round(lexical_overlap, 4),
                        "source": url,
                        "source_url": url,
                        "title": _domain_from_url(url) or "web source",
                        "matched_web_sentence": matched_web_sentence,
                        "match_type": match_type,
                    }
                )

                if similarity >= EARLY_EXIT_SIMILARITY:
                    LOGGER.info("Early exit for sentence due to strong similarity %.4f", similarity)
                    break

            sentence_scores.append(best_for_sentence)

    except requests.RequestException as error:
        return {
            "status": "error",
            "message": f"SerpApi request failed: {error}",
            "plagiarism_percentage": 0.0,
            "matches": [],
            "sources": [],
        }
    except Exception as error:  # pragma: no cover
        return {
            "status": "error",
            "message": f"Internet check failed: {error}",
            "plagiarism_percentage": 0.0,
            "matches": [],
            "sources": [],
        }

    findings.sort(key=lambda item: item["similarity"], reverse=True)
    plagiarism_percentage = 0.0
    if sentence_scores:
        matched_scores = [score for score in sentence_scores if score >= paraphrase_threshold]
        coverage = float(len(matched_scores) / max(1, len(selected_sentences)))
        severity = float(np.mean(matched_scores)) if matched_scores else 0.0
        plagiarism_percentage = round(((coverage * 0.45) + (severity * 0.55)) * 100, 2)

    source_view = [
        {
            "sentence": match["sentence"],
            "similarity": match["similarity"],
            "source": match["source_url"],
            "match_type": match.get("match_type", "paraphrased_plagiarism"),
        }
        for match in findings
    ]

    return {
        "status": "ok",
        "message": "",
        "plagiarism_percentage": plagiarism_percentage,
        "matches": findings[:120],
        "sources": source_view[:120],
    }
