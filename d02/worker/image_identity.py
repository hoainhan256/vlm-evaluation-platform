"""Image resolution, integrity verification, SHA-256 checksum, and optional perceptual dHash."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import IMAGE_EXTENSIONS
from .registry import SourceEntry

_HAS_PIL = importlib.util.find_spec("PIL") is not None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_magic_bytes(path: Path) -> bool:
    """Fallback header check when Pillow is unavailable."""
    with path.open("rb") as handle:
        head = handle.read(16)
    if len(head) < 4:
        return False
    if head.startswith(b"\xff\xd8\xff"):  # JPEG
        return True
    if head.startswith(b"\x89PNG\r\n\x1a\n"):  # PNG
        return True
    if head.startswith((b"GIF87a", b"GIF89a")):  # GIF
        return True
    if head.startswith(b"BM"):  # BMP
        return True
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":  # WEBP
        return True
    return False


def _verify_and_dhash_image(path: Path) -> tuple[bool, str | None, str | None]:
    """Return (is_valid, dhash_hex, error_reason)."""
    if not _HAS_PIL:
        ok = _check_magic_bytes(path)
        return ok, None, None if ok else "unrecognized_image_header"

    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            gray = img.convert("L").resize((9, 8))
            pixels = list(gray.tobytes())
            # Flat/constant-color images have zero gradient and collide on 0000000000000000
            if max(pixels) == min(pixels):
                return True, None, None
            bits = 0
            bit_idx = 0
            for row in range(8):
                offset = row * 9
                for col in range(8):
                    if pixels[offset + col] > pixels[offset + col + 1]:
                        bits |= 1 << bit_idx
                    bit_idx += 1
            return True, f"{bits:016x}", None
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        return False, None, f"corrupted_image: {exc}"


def _candidate_paths(record: dict[str, Any], source: SourceEntry | None, project_root: Path | None) -> list[Path]:
    """Build ordered candidate local file paths without guessing arbitrary matches."""
    candidates: list[Path] = []
    meta = record.get("metadata") or {}
    raw_refs = [
        record.get("image_ref"),
        meta.get("image_filename"),
        meta.get("image_path"),
    ]
    image_src = meta.get("image_src") or meta.get("image_source")
    if isinstance(image_src, str) and image_src.startswith(("http://", "https://")):
        url_name = Path(urlparse(image_src).path).name
        if url_name:
            raw_refs.append(url_name)
            raw_refs.append(f"images/{url_name}")

    roots: list[Path] = []
    if source and source.image_root:
        roots.append(Path(source.image_root))
    if source and source.source_path:
        src_parent = Path(source.source_path).parent
        roots.append(src_parent)
        roots.append(src_parent.parent)
    if project_root is not None:
        roots.append(project_root)
        roots.append(project_root / "apps" / "web" / "public")

    seen: set[str] = set()
    for ref in raw_refs:
        if not ref or not isinstance(ref, str):
            continue
        cleaned = ref.strip()
        if not cleaned or cleaned.startswith(("http://", "https://")):
            continue
        rel = Path(cleaned.lstrip("/")) if cleaned.startswith("/demo/") else Path(cleaned)
        if rel.is_absolute():
            key = str(rel)
            if key not in seen:
                seen.add(key)
                candidates.append(rel)
            continue
        for root in roots:
            joined = root / rel
            key = str(joined)
            if key not in seen:
                seen.add(key)
                candidates.append(joined)
            # Also try image_root / basename, flattened path (e.g. ./VS/chart/11_1.png -> VS_chart_11_1.png),
            # and extensionless image_id stems (e.g. COCO_val2014_000000211674 -> .jpg/.png)
            if source and source.image_root and root == Path(source.image_root):
                extra_names = [rel.name]
                flattened = cleaned.lstrip("./").lstrip("/").replace("/", "_").replace("\\", "_")
                if flattened and flattened not in extra_names:
                    extra_names.append(flattened)
                for candidate_name in extra_names:
                    by_name = root / candidate_name
                    name_key = str(by_name)
                    if name_key not in seen:
                        seen.add(name_key)
                        candidates.append(by_name)
                    if Path(candidate_name).suffix == "":
                        for ext in sorted(IMAGE_EXTENSIONS):
                            with_ext = root / f"{candidate_name}{ext}"
                            ext_key = str(with_ext)
                            if ext_key not in seen:
                                seen.add(ext_key)
                                candidates.append(with_ext)
    return candidates


def resolve_image_identity(
    record: dict[str, Any],
    source: SourceEntry | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Resolve local image file, verify readability, compute hashes, and set image_identity_key."""
    if record.get("image_verification_status") == "not_applicable":
        return record

    image_ref = record.get("image_ref")
    image_id = record.get("image_id")
    dataset_id = record.get("dataset_id") or "unknown"

    if not image_ref:
        record["image_verification_status"] = "missing_file"
        # Never infer identity from missing ref; only keep dataset-scoped image_id if provided.
        record["image_identity_key"] = f"image_id::{dataset_id}::{image_id}" if image_id else None
        return record

    resolved: Path | None = None
    for cand in _candidate_paths(record, source, project_root):
        if cand.is_file():
            resolved = cand.resolve()
            break

    if resolved is None:
        record["resolved_image_path"] = None
        # Distinguish a remote-only / unverified ref from a missing local file
        is_remote = isinstance(image_ref, str) and image_ref.startswith(("http://", "https://"))
        record["image_verification_status"] = "unverified" if is_remote else "missing_file"
        # Never treat two images as identical purely by filename!
        if image_id:
            record["image_identity_key"] = f"image_id::{dataset_id}::{image_id}"
        else:
            record["image_identity_key"] = None
        return record

    is_valid, dhash_hex, error_reason = _verify_and_dhash_image(resolved)
    record["resolved_image_path"] = str(resolved)
    if not is_valid:
        record["image_verification_status"] = "invalid_image"
        if error_reason and error_reason not in record["validation_errors"]:
            record["validation_errors"].append(error_reason)
        record["image_identity_key"] = f"image_id::{dataset_id}::{image_id}" if image_id else None
        return record

    sha256_hex = _sha256_file(resolved)
    record["image_verification_status"] = "verified"
    record["image_sha256"] = sha256_hex
    record["image_dhash"] = dhash_hex
    # SHA-256 guarantees identical file bytes across runs, datasets, and filenames
    record["image_identity_key"] = f"sha256::{sha256_hex}"
    return record


def dhash_distance(hex_a: str, hex_b: str) -> int:
    """Compute Hamming distance between two 64-bit dHash hex strings."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()
