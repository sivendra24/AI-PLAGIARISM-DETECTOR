"""JSON response builders for API consistency."""

from __future__ import annotations

from typing import Any, Dict


def success_response(data: Dict[str, Any], message: str = "ok") -> Dict[str, Any]:
    return {"success": True, "message": message, "data": data}


def error_response(message: str, code: str = "bad_request", details: Dict[str, Any] | None = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"success": False, "error": {"code": code, "message": message}}
    if details:
        payload["error"]["details"] = details
    return payload

