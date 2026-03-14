"""MongoDB-backed storage for documents, reports, users, and PDF export metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
from bson import ObjectId
from pymongo import MongoClient
from pymongo.collection import Collection

from preprocessing.pipeline import ProcessedDocument


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DocumentStore:
    """
    Persistence layer using MongoDB documents only.

    Collections:
    - `analysis_reports` (kept compatible with existing project)
    - `documents` (document history + embeddings)
    - `pdf_exports` (PDF metadata)
    - `users` (user accounts metadata, optional)
    """

    def __init__(self, mongodb_uri: str, db_name: str) -> None:
        self.client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=4000)
        self.db = self.client[db_name]
        self.analysis_reports: Collection = self.db["analysis_reports"]
        self.documents: Collection = self.db["documents"]
        self.embeddings: Collection = self.db["embeddings"]
        self.pdf_exports: Collection = self.db["pdf_exports"]
        self.users: Collection = self.db["users"]
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        self.documents.create_index([("uploaded_at", -1)])
        self.embeddings.create_index([("doc_id", 1)])
        self.embeddings.create_index([("doc_id", 1), ("sentence_index", 1)])
        self.analysis_reports.create_index([("timestamp", -1)])
        self.analysis_reports.create_index([("mode", 1)])
        self.pdf_exports.create_index([("created_at", -1)])
        self.pdf_exports.create_index([("analysis_id", 1)])
        self.users.create_index([("email", 1)], unique=True, sparse=True)

    def save_document(
        self,
        filename: str,
        processed: ProcessedDocument,
        embeddings: np.ndarray,
        user_id: Optional[str] = None,
    ) -> str:
        sentence_records = []
        for index, sentence in enumerate(processed.sentences):
            sentence_records.append(
                {
                    "index": index,
                    "sentence": sentence,
                    "normalized_sentence": processed.normalized_sentences[index],
                }
            )

        doc = {
            "filename": filename,
            "uploaded_at": _utc_now(),
            "user_id": user_id,
            "raw_text": processed.raw_text,
            "cleaned_text": processed.cleaned_text,
            "sentence_count": len(processed.sentences),
            "sentences": sentence_records,
        }
        inserted = self.documents.insert_one(doc)
        doc_id = str(inserted.inserted_id)

        embedding_docs = []
        for index in range(len(processed.sentences)):
            vector = embeddings[index].tolist() if index < len(embeddings) else []
            embedding_docs.append(
                {
                    "doc_id": doc_id,
                    "sentence_index": index,
                    "embedding": vector,
                }
            )

        if embedding_docs:
            batch_size = 500
            for start in range(0, len(embedding_docs), batch_size):
                self.embeddings.insert_many(embedding_docs[start : start + batch_size])

        return doc_id

    def fetch_documents(self, limit: int = 100, exclude_document_id: Optional[str] = None) -> List[Dict]:
        query: Dict = {}
        if exclude_document_id:
            try:
                query["_id"] = {"$ne": ObjectId(exclude_document_id)}
            except Exception:
                pass

        docs = list(
            self.documents.find(query, {"filename": 1, "uploaded_at": 1, "sentences": 1})
            .sort("uploaded_at", -1)
            .limit(limit)
        )

        doc_ids = [str(item["_id"]) for item in docs]
        embeddings_map: Dict[str, Dict[int, List[float]]] = {}
        if doc_ids:
            for row in self.embeddings.find({"doc_id": {"$in": doc_ids}}, {"doc_id": 1, "sentence_index": 1, "embedding": 1}):
                doc_id = row.get("doc_id")
                idx = int(row.get("sentence_index", -1))
                if not doc_id or idx < 0:
                    continue
                embeddings_map.setdefault(doc_id, {})[idx] = row.get("embedding", [])

        output: List[Dict] = []
        for item in docs:
            sentences = item.get("sentences", [])
            plain_sentences = [row.get("sentence", "") for row in sentences]
            normalized = [row.get("normalized_sentence", "") for row in sentences]
            doc_id = str(item["_id"])
            if doc_id in embeddings_map:
                vectors = [embeddings_map[doc_id].get(i, []) for i in range(len(sentences))]
            else:
                vectors = [row.get("embedding", []) for row in sentences]
            embeddings = np.array(vectors, dtype=np.float32) if vectors else np.empty((0, 384), dtype=np.float32)

            output.append(
                {
                    "document_id": doc_id,
                    "filename": item.get("filename", "unknown"),
                    "uploaded_at": item.get("uploaded_at"),
                    "sentences": plain_sentences,
                    "normalized_sentences": normalized,
                    "embeddings": embeddings,
                }
            )
        return output

    def save_report(self, mode: str, payload: Dict, user_id: Optional[str] = None) -> str:
        summary = payload.get("summary", {})
        ai_detection = payload.get("ai_detection", {})
        sources = [
            entry.get("source_url", "")
            for entry in payload.get("internet_matches", [])
            if entry.get("source_url")
        ]

        ai_probability = 0.0
        if isinstance(ai_detection, dict):
            if "ai_probability" in ai_detection:
                ai_probability = ai_detection.get("ai_probability", 0.0)
            elif "average_ai_probability" in ai_detection:
                ai_probability = ai_detection.get("average_ai_probability", 0.0)
        elif isinstance(ai_detection, (int, float)):
            ai_probability = float(ai_detection)

        # Keep compatibility with existing collection shape.
        report_doc = {
            "mode": mode,
            "timestamp": _utc_now(),
            "similarity_score": float(summary.get("plagiarism_percentage", summary.get("assignment_similarity", 0))),
            "ai_probability": float(ai_probability),
            "ai_detection_details": ai_detection if isinstance(ai_detection, dict) else {"value": ai_detection},
            "sources": sources,
            "report": payload,
            "user_id": user_id,
        }
        inserted = self.analysis_reports.insert_one(report_doc)
        return str(inserted.inserted_id)

    def get_report(self, report_id: str) -> Optional[Dict]:
        try:
            oid = ObjectId(report_id)
        except Exception:
            return None

        row = self.analysis_reports.find_one({"_id": oid})
        if row is None:
            return None
        return {
            "id": str(row["_id"]),
            "created_at": row.get("timestamp"),
            "mode": row.get("mode", ""),
            "payload": row.get("report", {}),
        }

    def save_pdf_export_metadata(
        self,
        analysis_id: str,
        filename: str,
        report_type: str,
        user_id: Optional[str] = None,
    ) -> str:
        doc = {
            "analysis_id": analysis_id,
            "filename": filename,
            "report_type": report_type,
            "created_at": _utc_now(),
            "user_id": user_id,
        }
        inserted = self.pdf_exports.insert_one(doc)
        return str(inserted.inserted_id)

    def create_user(self, username: str, email: str, password_hash: str) -> str:
        doc = {
            "username": username,
            "email": email,
            "password_hash": password_hash,
            "created_at": _utc_now(),
            "last_login_at": None,
        }
        inserted = self.users.insert_one(doc)
        return str(inserted.inserted_id)
