"""Transformer-based AI text detection."""

from __future__ import annotations

import math
import os
import re
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import pipeline


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class AIDetector:
    """Phase-1 strict AI detection using ensemble signals + chunk-level risk rules."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.secondary_model_name = os.getenv("AI_SECONDARY_MODEL_NAME", "").strip()
        self.phase1_enabled = os.getenv("AI_PHASE1_STRICT_MODE", "true").strip().lower() in {"1", "true", "yes", "on"}
        self.chunk_words = max(120, min(220, int(os.getenv("AI_CHUNK_WORDS", "160"))))
        self.chunk_stride = max(60, min(180, int(os.getenv("AI_CHUNK_STRIDE", "80"))))
        self.high_chunk_threshold = _clamp01(float(os.getenv("AI_HIGH_CHUNK_THRESHOLD", "0.80")))
        self.suspicious_chunk_threshold = _clamp01(float(os.getenv("AI_SUSPICIOUS_CHUNK_THRESHOLD", "0.65")))

        self._classifier = None
        self._secondary_classifier = None
        self._secondary_available = None
        self._ppl_tokenizer = None
        self._ppl_model = None

    def _get_classifier(self):
        if self._classifier is None:
            self._classifier = pipeline(
                "text-classification",
                model=self.model_name,
                tokenizer=self.model_name,
                top_k=None,
            )
        return self._classifier

    def _get_secondary_classifier(self):
        if self._secondary_available is False:
            return None
        if not self.secondary_model_name:
            self._secondary_available = False
            return None
        if self._secondary_classifier is None:
            try:
                self._secondary_classifier = pipeline(
                    "text-classification",
                    model=self.secondary_model_name,
                    tokenizer=self.secondary_model_name,
                    top_k=None,
                )
                self._secondary_available = True
            except Exception:
                self._secondary_available = False
                self._secondary_classifier = None
        return self._secondary_classifier

    def _get_perplexity_model(self):
        if self._ppl_tokenizer is None or self._ppl_model is None:
            tokenizer = AutoTokenizer.from_pretrained("gpt2")
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model = AutoModelForCausalLM.from_pretrained("gpt2")
            model.eval()
            self._ppl_tokenizer = tokenizer
            self._ppl_model = model
        return self._ppl_tokenizer, self._ppl_model

    def preload(self, include_perplexity: bool = True) -> None:
        """Eagerly load AI models once at startup."""
        _ = self._get_classifier()
        _ = self._get_secondary_classifier()
        if include_perplexity:
            _ = self._get_perplexity_model()

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        chunks = re.split(r"(?<=[.!?])\s+", (text or "").strip())
        return [chunk.strip() for chunk in chunks if chunk.strip()]

    def _chunk_text(self, text: str) -> List[str]:
        words = text.split()
        if not words:
            return []
        if len(words) <= self.chunk_words:
            return [" ".join(words)]

        chunks: List[str] = []
        seen = set()
        index = 0
        while index < len(words):
            chunk = " ".join(words[index : index + self.chunk_words]).strip()
            if not chunk:
                break
            key = chunk.lower()
            if key not in seen:
                seen.add(key)
                chunks.append(chunk)
            if (index + self.chunk_words) >= len(words):
                break
            index += self.chunk_stride
        return chunks

    @staticmethod
    def _extract_ai_probability(class_scores: List[Dict]) -> float:
        if not class_scores:
            return 0.0

        normalized = {str(item["label"]).lower(): float(item["score"]) for item in class_scores}
        ai_keywords = ("fake", "generated", "ai", "synthetic")
        human_keywords = ("real", "human")

        ai_scores = [score for label, score in normalized.items() if any(key in label for key in ai_keywords)]
        if ai_scores:
            return _clamp01(max(ai_scores))

        human_scores = [score for label, score in normalized.items() if any(key in label for key in human_keywords)]
        if human_scores:
            return _clamp01(1.0 - max(human_scores))

        if "label_1" in normalized:
            return _clamp01(normalized["label_1"])

        return _clamp01(max(float(item["score"]) for item in class_scores))

    def _normalize_pipeline_output(self, raw_result) -> List[Dict]:
        if raw_result and isinstance(raw_result[0], list):
            return raw_result[0]
        if raw_result and isinstance(raw_result[0], dict):
            return raw_result
        return []

    def _perplexity_signal(self, text: str) -> Tuple[float, float]:
        """
        Returns:
        - perplexity
        - ai-oriented signal in [0, 1] (lower perplexity -> higher AI-likelihood)
        """
        cleaned = (text or "").strip()
        if not cleaned:
            return 0.0, 0.5

        tokenizer, model = self._get_perplexity_model()
        encoded = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=512)
        if encoded["input_ids"].numel() == 0:
            return 0.0, 0.5

        with torch.no_grad():
            output = model(**encoded, labels=encoded["input_ids"])
            loss = float(output.loss.item())

        perplexity = float(math.exp(min(loss, 20.0)))
        clamped = min(95.0, max(7.0, perplexity))
        signal = 1.0 - ((clamped - 7.0) / (95.0 - 7.0))
        return perplexity, _clamp01(signal)

    def _burstiness_signal(self, text: str) -> Tuple[float, float]:
        """
        Returns:
        - stddev of sentence lengths
        - ai-oriented signal in [0, 1] (lower burstiness -> higher AI-likelihood)
        """
        sentences = self._split_sentences(text)
        if not sentences:
            return 0.0, 0.5
        lengths = [len(sentence.split()) for sentence in sentences if sentence.strip()]
        if len(lengths) < 2:
            return 0.0, 0.5
        burstiness = float(np.std(lengths))
        clamped = min(20.0, max(0.0, burstiness))
        signal = 1.0 - (clamped / 20.0)
        return burstiness, _clamp01(signal)

    @staticmethod
    def _stylometry_signal(text: str) -> Tuple[Dict[str, float], float]:
        tokens = re.findall(r"[A-Za-z0-9']+", (text or "").lower())
        if len(tokens) < 12:
            return {"type_token_ratio": 0.0, "repetition_ratio": 0.0, "sentence_cv": 0.0}, 0.5

        unique_ratio = len(set(tokens)) / max(1, len(tokens))
        bigrams = list(zip(tokens, tokens[1:]))
        repeated_bigram_ratio = 0.0
        if bigrams:
            repeated_bigram_ratio = max(0.0, (len(bigrams) - len(set(bigrams))) / max(1, len(bigrams)))

        sentence_chunks = [chunk.strip() for chunk in re.split(r"(?<=[.!?])\s+", text) if chunk.strip()]
        sent_lengths = [len(re.findall(r"[A-Za-z0-9']+", sentence)) for sentence in sentence_chunks]
        if len(sent_lengths) >= 2:
            mean_len = float(np.mean(sent_lengths))
            std_len = float(np.std(sent_lengths))
            sentence_cv = std_len / max(1.0, mean_len)
        else:
            sentence_cv = 0.0

        diversity_signal = _clamp01((0.55 - unique_ratio) / 0.35)  # lower diversity => more AI-like
        repetition_signal = _clamp01(repeated_bigram_ratio * 8.0)
        uniformity_signal = _clamp01((0.35 - sentence_cv) / 0.35)  # very uniform structure => more AI-like

        stylometry = _clamp01((diversity_signal * 0.45) + (repetition_signal * 0.35) + (uniformity_signal * 0.20))
        return {
            "type_token_ratio": round(unique_ratio, 4),
            "repetition_ratio": round(repeated_bigram_ratio, 4),
            "sentence_cv": round(sentence_cv, 4),
        }, stylometry

    @staticmethod
    def _risk_band(ai_probability_percent: float) -> str:
        if ai_probability_percent >= 70.0:
            return "high"
        if ai_probability_percent >= 40.0:
            return "suspicious"
        return "low"

    def analyze_text(self, text: str) -> Dict:
        cleaned = (text or "").strip()
        if not cleaned:
            return {
                "ai_probability": 0.0,
                "human_probability": 100.0,
                "chunk_scores": [],
                "signals": {
                    "classifier_score": 0.0,
                    "secondary_classifier_score": 0.0,
                    "perplexity_signal": 0.0,
                    "burstiness_signal": 0.0,
                    "stylometry_signal": 0.0,
                },
                "risk_band": "low",
                "decision_flags": [],
                "phase": "phase1_strict" if self.phase1_enabled else "legacy_weighted",
            }

        chunks = self._chunk_text(cleaned)
        if not chunks:
            return {
                "ai_probability": 0.0,
                "human_probability": 100.0,
                "chunk_scores": [],
                "signals": {
                    "classifier_score": 0.0,
                    "secondary_classifier_score": 0.0,
                    "perplexity_signal": 0.0,
                    "burstiness_signal": 0.0,
                    "stylometry_signal": 0.0,
                },
                "risk_band": "low",
                "decision_flags": [],
                "phase": "phase1_strict" if self.phase1_enabled else "legacy_weighted",
            }

        primary_detector = self._get_classifier()
        secondary_detector = self._get_secondary_classifier()

        primary_results = primary_detector(chunks, truncation=True, max_length=512)
        if primary_results and isinstance(primary_results[0], dict):
            primary_results = [[item] for item in primary_results]

        secondary_results = []
        if secondary_detector is not None:
            secondary_results = secondary_detector(chunks, truncation=True, max_length=512)
            if secondary_results and isinstance(secondary_results[0], dict):
                secondary_results = [[item] for item in secondary_results]

        chunk_probabilities = []
        primary_scores = []
        secondary_scores = []
        perplexity_signals = []
        burstiness_signals = []
        stylometry_signals = []
        chunk_scores = []
        flags: List[str] = []

        for idx, chunk in enumerate(chunks):
            primary_class_scores = self._normalize_pipeline_output(primary_results[idx] if idx < len(primary_results) else [])
            primary_score = self._extract_ai_probability(primary_class_scores)

            secondary_score = 0.0
            if secondary_detector is not None and idx < len(secondary_results):
                secondary_class_scores = self._normalize_pipeline_output(secondary_results[idx])
                secondary_score = self._extract_ai_probability(secondary_class_scores)

            perplexity, perplexity_signal = self._perplexity_signal(chunk)
            burstiness, burstiness_signal = self._burstiness_signal(chunk)
            stylometry_features, stylometry_signal = self._stylometry_signal(chunk)

            if self.phase1_enabled:
                chunk_prob = (
                    (primary_score * 0.42)
                    + (secondary_score * 0.13)
                    + (perplexity_signal * 0.20)
                    + (burstiness_signal * 0.10)
                    + (stylometry_signal * 0.15)
                )
            else:
                chunk_prob = (
                    (primary_score * 0.50)
                    + (perplexity_signal * 0.30)
                    + (burstiness_signal * 0.20)
                )
            chunk_prob = _clamp01(chunk_prob)

            is_high_risk_chunk = chunk_prob >= self.high_chunk_threshold
            is_suspicious_chunk = chunk_prob >= self.suspicious_chunk_threshold

            chunk_probabilities.append(chunk_prob)
            primary_scores.append(primary_score)
            secondary_scores.append(secondary_score)
            perplexity_signals.append(perplexity_signal)
            burstiness_signals.append(burstiness_signal)
            stylometry_signals.append(stylometry_signal)

            chunk_scores.append(
                {
                    "chunk_index": idx,
                    "word_count": len(chunk.split()),
                    "ai_probability": round(chunk_prob * 100, 2),
                    "classifier_score": round(primary_score * 100, 2),
                    "secondary_classifier_score": round(secondary_score * 100, 2),
                    "perplexity": round(perplexity, 2),
                    "perplexity_signal": round(perplexity_signal * 100, 2),
                    "burstiness": round(burstiness, 4),
                    "burstiness_signal": round(burstiness_signal * 100, 2),
                    "stylometry_signal": round(stylometry_signal * 100, 2),
                    "stylometry_features": stylometry_features,
                    "high_risk_chunk": is_high_risk_chunk,
                    "suspicious_chunk": is_suspicious_chunk,
                }
            )

        avg_chunk_score = float(np.mean(chunk_probabilities)) if chunk_probabilities else 0.0
        max_chunk_score = float(np.max(chunk_probabilities)) if chunk_probabilities else 0.0
        suspicious_count = sum(1 for score in chunk_probabilities if score >= self.suspicious_chunk_threshold)
        high_count = sum(1 for score in chunk_probabilities if score >= self.high_chunk_threshold)
        suspicious_ratio = suspicious_count / max(1, len(chunk_probabilities))

        if self.phase1_enabled:
            doc_score = (avg_chunk_score * 0.55) + (max_chunk_score * 0.45)
            if high_count >= 1:
                doc_score = max(doc_score, 0.70)
                flags.append("high_risk_chunk_detected")
            if suspicious_ratio >= 0.35:
                doc_score = max(doc_score, min(0.85, avg_chunk_score + 0.06))
                flags.append("multiple_suspicious_chunks")
            if max_chunk_score >= 0.90:
                doc_score = max(doc_score, 0.82)
                flags.append("extreme_chunk_probability")
        else:
            doc_score = avg_chunk_score

        ai_probability = round(_clamp01(doc_score) * 100, 2)
        risk_band = self._risk_band(ai_probability)

        if risk_band == "high":
            flags.append("high_document_risk")
        elif risk_band == "suspicious":
            flags.append("manual_review_recommended")

        return {
            "ai_probability": ai_probability,
            "human_probability": round(max(0.0, 100.0 - ai_probability), 2),
            "chunk_scores": chunk_scores,
            "signals": {
                "classifier_score": round((sum(primary_scores) / len(primary_scores)) * 100, 2) if primary_scores else 0.0,
                "secondary_classifier_score": round((sum(secondary_scores) / len(secondary_scores)) * 100, 2)
                if secondary_scores
                else 0.0,
                "perplexity_signal": round((sum(perplexity_signals) / len(perplexity_signals)) * 100, 2)
                if perplexity_signals
                else 0.0,
                "burstiness_signal": round((sum(burstiness_signals) / len(burstiness_signals)) * 100, 2)
                if burstiness_signals
                else 0.0,
                "stylometry_signal": round((sum(stylometry_signals) / len(stylometry_signals)) * 100, 2)
                if stylometry_signals
                else 0.0,
            },
            "risk_band": risk_band,
            "decision_flags": sorted(set(flags)),
            "phase": "phase1_strict" if self.phase1_enabled else "legacy_weighted",
            "chunking": {
                "chunk_words": self.chunk_words,
                "chunk_stride": self.chunk_stride,
                "chunk_count": len(chunk_scores),
            },
        }
