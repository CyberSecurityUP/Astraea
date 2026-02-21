from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TriageResult:
    should_continue: bool = True
    reason: str = ""
    risk_flags: list[str] = field(default_factory=list)


# Placeholder known-hash set (in production: Redis or DB table)
_KNOWN_MALICIOUS_HASHES: set[str] = set()

MAX_FILE_SIZE_BYTES = 500 * 1024 * 1024  # 500 MB
VALID_MEDIA_TYPES = {"image", "video", "audio"}


def fast_triage(file_hash: str, file_size: int, mime_type: str) -> TriageResult:
    flags = []

    if file_hash in _KNOWN_MALICIOUS_HASHES:
        return TriageResult(
            should_continue=False,
            reason="File hash matches known malicious content",
            risk_flags=["known_malicious_hash"],
        )

    if file_size > MAX_FILE_SIZE_BYTES:
        flags.append("oversized_file")

    if file_size == 0:
        return TriageResult(
            should_continue=False,
            reason="Empty file",
            risk_flags=["empty_file"],
        )

    media_prefix = mime_type.split("/")[0] if "/" in mime_type else ""
    if media_prefix not in VALID_MEDIA_TYPES:
        return TriageResult(
            should_continue=False,
            reason=f"Unsupported media type: {mime_type}",
            risk_flags=["unsupported_mime"],
        )

    return TriageResult(
        should_continue=True,
        reason="Triage passed",
        risk_flags=flags,
    )
