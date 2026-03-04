import csv
import json
import os


def _summarize_text(path, max_preview=400):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    lines = text.splitlines()
    preview = text[:max_preview]
    return {
        "kind": "text",
        "chars": len(text),
        "lines": len(lines),
        "preview": preview,
    }


def _summarize_csv(path):
    rows = 0
    cols = 0
    header = []
    with open(path, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        first = next(reader, None)
        if first is not None:
            header = first
            cols = len(first)
        for _ in reader:
            rows += 1
    return {
        "kind": "csv",
        "rows": rows,
        "cols": cols,
        "header": header[:30],
    }


def _summarize_json(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    summary = {"kind": "json", "top_type": type(data).__name__}
    if isinstance(data, dict):
        summary["top_keys"] = list(data.keys())[:30]
        summary["num_keys"] = len(data)
    elif isinstance(data, list):
        summary["length"] = len(data)
        summary["first_item_type"] = type(data[0]).__name__ if data else None
    return summary


def process_file(path, mime_type=None, params=None):
    """
    Stub SLM worker:
    returns deterministic metadata so transport + orchestration can be tested now.
    """
    ext = os.path.splitext(path)[1].lower()
    mime = (mime_type or "").lower()
    result = {
        "file_path": path,
        "file_size_bytes": os.path.getsize(path),
        "mime_type": mime_type or "application/octet-stream",
    }

    try:
        if ext == ".csv" or "csv" in mime:
            result["summary"] = _summarize_csv(path)
        elif ext == ".json" or "json" in mime:
            result["summary"] = _summarize_json(path)
        elif ext in {".txt", ".log", ".md"} or "text" in mime:
            result["summary"] = _summarize_text(path)
        else:
            result["summary"] = {
                "kind": "binary",
                "note": "No parser configured for this type in stub worker.",
            }
    except Exception as e:
        result["summary"] = {"kind": "error", "message": str(e)}
    return result
