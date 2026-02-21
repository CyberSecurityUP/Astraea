from __future__ import annotations

import hashlib

SUPPORTED_MIMES: dict[str, list[tuple[int, bytes]]] = {
    "image/jpeg": [(0, b"\xff\xd8\xff")],
    "image/png": [(0, b"\x89PNG\r\n\x1a\n")],
    "image/webp": [(0, b"RIFF"), (8, b"WEBP")],
    "video/mp4": [(4, b"ftyp")],
    "video/quicktime": [(4, b"ftyp")],
    "video/webm": [(0, b"\x1a\x45\xdf\xa3")],
    "audio/mpeg": [(0, b"\xff\xfb"), (0, b"\xff\xf3"), (0, b"ID3")],
    "audio/wav": [(0, b"RIFF"), (8, b"WAVE")],
    "audio/flac": [(0, b"fLaC")],
    "audio/ogg": [(0, b"OggS")],
}


def _check_magic(content: bytes, offset: int, expected: bytes) -> bool:
    end = offset + len(expected)
    return len(content) >= end and content[offset:end] == expected


def validate_file(content: bytes, mime_type: str) -> bool:
    if not content:
        return False
    sigs = SUPPORTED_MIMES.get(mime_type)
    if sigs is None:
        return False
    offsets: dict[int, list[bytes]] = {}
    for offset, expected in sigs:
        offsets.setdefault(offset, []).append(expected)
    return all(
        any(_check_magic(content, off, c) for c in candidates)
        for off, candidates in offsets.items()
    )


def compute_file_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
