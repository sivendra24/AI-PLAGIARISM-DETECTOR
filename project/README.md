# AI Plagiarism Detection Platform (Upgraded)

This project is an upgraded full-stack plagiarism detection platform with:

- Semantic plagiarism detection using sentence embeddings (`all-MiniLM-L6-v2`)
- AI-generated text probability using transformers
- Document-to-document comparison against previously stored uploads in MongoDB
- Internet source detection using SerpApi + full webpage semantic matching
- Meaningful sentence selection for search (dedupe, minimum 10 words, longest 5-10)
- PDF report generation using `reportlab` with sentence highlighting
- Modern dashboard UI with drag-drop uploads, progress bar, highlights, and charts

## Tech Stack

- Backend: Python, Flask, PyMongo, MongoDB
- NLP/ML: nltk, sentence-transformers, transformers, scikit-learn
- Reporting: reportlab
- Frontend: HTML, CSS, Vanilla JavaScript, Chart.js

## Backend Module Structure

```text
backend/
  app.py
  config.py
  pdf_exporter.py
  preprocessing/
    extractor.py
    pipeline.py
  ai_detection/
    detector.py
  plagiarism_detection/
    embeddings.py
    semantic.py
    internet.py
    store.py
  utilities/
    errors.py
    response.py
```

## Installation

1. Open terminal in `project/`
2. Create and activate virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Configure environment variables:

- Copy `.env.example` values into `.env`
- Set `MONGODB_URI` and `MONGODB_DB_NAME`
- Set `SERPAPI_KEY` for internet plagiarism checks

5. Run:

```bash
cd backend
python app.py
```

Then open: `http://127.0.0.1:5000`

## API Endpoints

### 1) Health
`GET /api/health`

### 2) Analyze Single Document
`POST /api/analyze`

Form field:
- `document` (PDF/DOCX/TXT)

### 3) Compare Two Documents
`POST /api/compare`

Form fields:
- `assignment1`
- `assignment2`

### 4) Download PDF Report
`GET /api/report/<analysis_id>.pdf`

### 5) Export PDF (Button Action)
`POST /export-pdf`

Body:
```json
{
  "analysis_id": "<analysis_id>"
}
```

## Example Response: `/api/analyze`

```json
{
  "success": true,
  "message": "analysis completed",
  "data": {
    "mode": "analyze",
    "filename": "essay.docx",
    "document_id": "6db3f0...",
    "summary": {
      "plagiarism_percentage": 41.82,
      "exact_match_count": 3,
      "paraphrased_match_count": 7,
      "sentence_count": 28
    },
    "ai_detection": {
      "ai_probability": 63.45,
      "human_probability": 36.55,
      "chunk_scores": [
        {"chunk_index": 0, "ai_probability": 60.12}
      ]
    },
    "document_matches": [
      {
        "document_id": "d5e1...",
        "filename": "previous_submission.pdf",
        "similarity_score": 38.26,
        "match_count": 9
      }
    ],
    "internet_check": {
      "status": "ok",
      "message": ""
    },
    "internet_matches": [
      {
        "sentence": "....",
        "title": "Some source",
        "source_url": "https://...",
        "snippet": "...",
        "similarity": 0.8123
      }
    ],
    "highlighted_sentences": [],
    "analysis_id": "ad17...",
    "report_download_url": "/api/report/ad17....pdf"
  }
}
```

## Smoke Test

Run smoke test after server starts:

```bash
python smoke_test.py --base-url http://127.0.0.1:5000 --file1 C:\path\doc1.txt --file2 C:\path\doc2.txt
```

## MongoDB Collections

- `analysis_reports`: stores plagiarism/AI results (compatible with old schema fields)
- `documents`: stores document history with sentence embeddings
- `pdf_exports`: stores generated PDF metadata
- `users`: reserved for user account records

## Notes

- First run may take longer because transformer and embedding models are downloaded.
- Internet plagiarism check is skipped if `SERPAPI_KEY` is not configured.
- Uploaded documents are stored in MongoDB and reused for future document-to-document plagiarism checks.
- Internet plagiarism now uses hybrid semantic+lexical scoring, optional cross-encoder reranking, and response caching.
- You can tune runtime/accuracy with: `INTERNET_CACHE_TTL`, `INTERNET_MIN_LEXICAL_OVERLAP`, `INTERNET_RERANK_TOP_K`, `ENABLE_CROSS_ENCODER_RERANK`.
- AI detector now includes Phase-1 strict mode (overlapping chunks + strict risk rules) with tunables:
  `AI_PHASE1_STRICT_MODE`, `AI_CHUNK_WORDS`, `AI_CHUNK_STRIDE`, `AI_HIGH_CHUNK_THRESHOLD`, `AI_SUSPICIOUS_CHUNK_THRESHOLD`.
