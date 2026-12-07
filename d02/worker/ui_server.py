"""Lightweight local HTTP server for zero-click auto-loading of templates and images in annotator.html."""

from __future__ import annotations

import csv
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

from .config import DEFAULT_DATA_DIR, IMAGE_EXTENSIONS, TEMPLATE_COLUMNS, read_json, read_jsonl


def _allowed_image_roots(workspace_dir: Path) -> list[Path]:
    """Collect permitted local image roots from workspace and registered sources."""
    roots: list[Path] = [workspace_dir.resolve()]
    for registry_name in ("source_registry.json", "manifest.json"):
        reg_path = workspace_dir / registry_name
        if not reg_path.is_file():
            continue
        try:
            payload = read_json(reg_path)
        except Exception:  # noqa: BLE001
            continue
        sources = payload.get("sources") if isinstance(payload, dict) else payload
        if not isinstance(sources, list):
            continue
        for item in sources:
            if not isinstance(item, dict):
                continue
            for key in ("image_root", "source_path"):
                raw = item.get(key)
                if raw:
                    p = Path(str(raw))
                    roots.append((p if p.is_dir() else p.parent).resolve())
    # Deduplicate preserving order
    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root)
        if key not in seen and root.exists():
            seen.add(key)
            unique.append(root)
    return unique


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _resolve_safe_image(ref: str, workspace_dir: Path, roots: list[Path]) -> Path | None:
    """Resolve an image reference strictly inside allowed workspace/source roots."""
    if not ref:
        return None
    cleaned = ref.strip()
    if cleaned.startswith(("http://", "https://")):
        return None

    candidate = Path(cleaned)
    if candidate.is_absolute() and candidate.exists():
        resolved = candidate.resolve()
        if resolved.is_file() and resolved.suffix.lower() in IMAGE_EXTENSIONS:
            if any(_is_within(resolved, root) for root in roots):
                return resolved
        return None

    # Try relative to each allowed root and by filename inside allowed roots
    for root in roots:
        joined = (root / candidate).resolve()
        if joined.suffix.lower() in IMAGE_EXTENSIONS and joined.is_file() and _is_within(joined, root):
            return joined

    # Try matching basename inside workspace images or allowed roots (one level or recursive)
    target_name = candidate.name.lower()
    target_stem = candidate.stem.lower()
    for root in roots:
        for file_path in root.rglob("*"):
            if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if file_path.name.lower() == target_name or file_path.stem.lower() == target_stem:
                resolved = file_path.resolve()
                if resolved.suffix.lower() in IMAGE_EXTENSIONS and _is_within(resolved, root):
                    return resolved
    return None


def load_ui_bundle(workspace_dir: Path) -> dict[str, Any]:
    """Load annotation template + optional inventory enrichment + saved draft CSV."""
    work = Path(workspace_dir).resolve()
    inv_path = work / "sample_inventory.jsonl"
    tpl_csv = work / "annotation_template.csv"
    draft_csv = work / "annotations_import.csv"

    inv_by_uid: dict[str, dict[str, Any]] = {}
    if inv_path.is_file():
        for rec in read_jsonl(inv_path):
            inv_by_uid[rec["record_uid"]] = rec

    rows: list[dict[str, Any]] = []
    cols: list[str] = list(TEMPLATE_COLUMNS)
    source_file = ""

    if tpl_csv.is_file():
        source_file = str(tpl_csv)
        with tpl_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                cols = list(reader.fieldnames)
            for row in reader:
                rows.append(dict(row))
    elif inv_path.is_file():
        source_file = str(inv_path)
        for rec in inv_by_uid.values():
            if not rec.get("eligible_for_annotation"):
                continue
            rows.append(
                {
                    "annotation_id": rec.get("annotation_id") or "",
                    "sample_id": rec.get("sample_id") or "",
                    "run_id": rec.get("run_id") or "",
                    "dataset_id": rec.get("dataset_id") or "",
                    "model_id": rec.get("model_id") or "",
                    "image_ref": rec.get("resolved_image_path") or rec.get("image_ref") or "",
                    "question": rec.get("question") or "",
                    "response": rec.get("response") or "",
                    "label": rec.get("label") or "",
                    "reason": rec.get("reason") or "",
                    "evidence": rec.get("evidence") or "",
                    "annotator_id": rec.get("annotator_id") or "",
                    "annotation_status": rec.get("annotation_status") or "UNLABELED",
                    "review_status": rec.get("review_status") or "PENDING",
                }
            )

    # Overlay unsaved/saved draft CSV annotations if present and inventory hasn't approved them yet
    draft_by_uid: dict[str, dict[str, Any]] = {}
    if draft_csv.is_file():
        with draft_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for drow in csv.DictReader(handle):
                uid = f"{drow.get('run_id', '').strip()}::{drow.get('sample_id', '').strip()}"
                if drow.get("label"):
                    draft_by_uid[uid] = drow

    for row in rows:
        uid = f"{row.get('run_id', '').strip()}::{row.get('sample_id', '').strip()}"
        inv = inv_by_uid.get(uid, {})
        meta = inv.get("metadata") or {}
        if inv.get("reference") and "reference" not in row:
            row["reference"] = inv["reference"]
        if inv.get("image_verification_status"):
            row["image_verification_status"] = inv["image_verification_status"]
        if inv.get("benchmark_evaluation"):
            row["benchmark_evaluation"] = inv["benchmark_evaluation"]
        if meta.get("question_type") and "question_type" not in row:
            row["question_type"] = meta["question_type"]
        if meta.get("image_content") and "image_content" not in row:
            ic = meta["image_content"]
            row["image_content"] = ", ".join(ic) if isinstance(ic, list) else str(ic)
        if not row.get("label") and uid in draft_by_uid:
            d = draft_by_uid[uid]
            row["label"] = d.get("label", "")
            row["reason"] = d.get("reason", "")
            row["evidence"] = d.get("evidence", "")
            row["annotator_id"] = d.get("annotator_id", "")
            row["annotation_status"] = d.get("annotation_status", "ANNOTATED")

    for extra_col in ("reference", "question_type", "image_content"):
        if any(extra_col in r for r in rows) and extra_col not in cols:
            cols.append(extra_col)

    return {
        "workspace": str(work),
        "source_file": source_file,
        "cols": cols,
        "rows": rows,
    }


class _AnnotatorHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: Any, workspace_dir: Path, html_path: Path, **kwargs: Any) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.html_path = Path(html_path).resolve()
        self.allowed_roots = _allowed_image_roots(self.workspace_dir)
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return  # Keep terminal output clean

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/annotator.html"):
            if not self.html_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "annotator.html not found")
                return
            data = self.html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/bundle":
            bundle = load_ui_bundle(self.workspace_dir)
            self._send_json(HTTPStatus.OK, bundle)
            return

        if parsed.path == "/api/image":
            params = parse_qs(parsed.query)
            ref = (params.get("ref") or [""])[0]
            img_path = _resolve_safe_image(ref, self.workspace_dir, self.allowed_roots)
            if img_path is None or not img_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                return
            ctype, _ = mimetypes.guess_type(str(img_path))
            raw = img_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/save":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        try:
            payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
            return

        filename = str(payload.get("filename") or "annotations_import.csv").strip()
        if filename not in {"annotations_import.csv", "needs_review.csv"}:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unsupported target filename"})
            return

        csv_text = payload.get("csv_text")
        if not isinstance(csv_text, str):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing csv_text"})
            return

        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        target = self.workspace_dir / filename
        target.write_text(csv_text.lstrip("\ufeff"), encoding="utf-8-sig", newline="")
        self._send_json(HTTPStatus.OK, {"saved_path": str(target)})


def create_server(
    workspace_dir: Path = DEFAULT_DATA_DIR,
    host: str = "127.0.0.1",
    port: int = 8765,
    html_path: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a local annotator HTTP server bound to loopback."""
    resolved_html = html_path or (Path(__file__).resolve().parent.parent / "annotator.html")
    handler = partial(_AnnotatorHandler, workspace_dir=Path(workspace_dir), html_path=resolved_html)
    return ThreadingHTTPServer((host, port), handler)


def serve_ui(
    workspace_dir: Path = DEFAULT_DATA_DIR,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    """Start the local annotator server until Ctrl+C."""
    server = create_server(workspace_dir=workspace_dir, host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"D02 Annotator UI running at {url} (workspace: {Path(workspace_dir).resolve()})")
    print("Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
