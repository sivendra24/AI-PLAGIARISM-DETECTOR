"""Small smoke test for health, analyze, and compare endpoints."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import List

import requests


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str


def _normalize_base_url(base_url: str) -> str:
    return base_url.rstrip("/")


def run_health_check(base_url: str) -> CheckResult:
    try:
        response = requests.get(f"{base_url}/api/health", timeout=15)
        response.raise_for_status()
        payload = response.json()
    except Exception as error:  # broad for smoke test visibility
        return CheckResult("GET /api/health", "FAIL", str(error))

    data = payload.get("data", {})
    if not payload.get("success") or data.get("status") != "running":
        return CheckResult("GET /api/health", "FAIL", f"Unexpected payload: {payload}")
    return CheckResult("GET /api/health", "PASS", "Service reported running.")


def run_analyze_check(base_url: str, file1: str) -> CheckResult:
    if not file1:
        return CheckResult("POST /analyze", "SKIP", "Missing --file1.")
    if not os.path.isfile(file1):
        return CheckResult("POST /analyze", "FAIL", f"File not found: {file1}")

    try:
        with open(file1, "rb") as handle:
            files = {"assignment1": (os.path.basename(file1), handle)}
            response = requests.post(f"{base_url}/api/analyze", files=files, timeout=180)
        response.raise_for_status()
        payload = response.json()
    except Exception as error:  # broad for smoke test visibility
        return CheckResult("POST /analyze", "FAIL", str(error))

    data = payload.get("data", {})
    required_keys = {"summary", "ai_detection", "internet_matches", "highlighted_sentences"}
    if not payload.get("success") or not required_keys.issubset(data.keys()):
        return CheckResult("POST /analyze", "FAIL", f"Missing keys in payload: {payload}")
    return CheckResult("POST /analyze", "PASS", "Analyze endpoint returned expected keys.")


def run_compare_check(base_url: str, file1: str, file2: str) -> CheckResult:
    if not file1 or not file2:
        return CheckResult("POST /compare", "SKIP", "Need both --file1 and --file2.")
    if not os.path.isfile(file1):
        return CheckResult("POST /compare", "FAIL", f"File not found: {file1}")
    if not os.path.isfile(file2):
        return CheckResult("POST /compare", "FAIL", f"File not found: {file2}")

    try:
        with open(file1, "rb") as first, open(file2, "rb") as second:
            files = {
                "assignment1": (os.path.basename(file1), first),
                "assignment2": (os.path.basename(file2), second),
            }
            response = requests.post(f"{base_url}/api/compare", files=files, timeout=240)
        response.raise_for_status()
        payload = response.json()
    except Exception as error:  # broad for smoke test visibility
        return CheckResult("POST /compare", "FAIL", str(error))

    data = payload.get("data", {})
    required_keys = {"summary", "ai_detection", "exact_matches", "paraphrased_matches", "different_sentences"}
    if not payload.get("success") or not required_keys.issubset(data.keys()):
        return CheckResult("POST /compare", "FAIL", f"Missing keys in payload: {payload}")
    return CheckResult("POST /compare", "PASS", "Compare endpoint returned expected keys.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test for AI Plagiarism backend.")
    parser.add_argument("--base-url", default="http://127.0.0.1:5000", help="Backend base URL.")
    parser.add_argument("--file1", default="", help="Sample file for /analyze and /compare.")
    parser.add_argument("--file2", default="", help="Second sample file for /compare.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = _normalize_base_url(args.base_url)

    results: List[CheckResult] = [
        run_health_check(base_url),
        run_analyze_check(base_url, args.file1),
        run_compare_check(base_url, args.file1, args.file2),
    ]

    fail_count = 0
    for result in results:
        print(f"[{result.status}] {result.name}: {result.detail}")
        if result.status == "FAIL":
            fail_count += 1

    if fail_count:
        print(f"\nSmoke test finished with {fail_count} failure(s).")
        return 1

    print("\nSmoke test finished without failures.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
