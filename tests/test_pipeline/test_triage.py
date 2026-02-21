"""Tests for fast triage module."""

from astraea.pipeline.triage import fast_triage, TriageResult, MAX_FILE_SIZE_BYTES


class TestFastTriage:
    def test_returns_triage_result(self):
        result = fast_triage("abc123hash", 1024, "image/jpeg")
        assert isinstance(result, TriageResult)

    def test_valid_image_passes(self):
        result = fast_triage("abc123hash", 1024, "image/jpeg")
        assert result.should_continue is True
        assert result.reason == "Triage passed"

    def test_valid_video_passes(self):
        result = fast_triage("xyz789hash", 50000, "video/mp4")
        assert result.should_continue is True

    def test_valid_audio_passes(self):
        result = fast_triage("audio_hash", 30000, "audio/wav")
        assert result.should_continue is True

    def test_unsupported_mime_fails(self):
        result = fast_triage("hash123", 1024, "application/pdf")
        assert result.should_continue is False
        assert "unsupported_mime" in result.risk_flags

    def test_empty_file_fails(self):
        result = fast_triage("hash000", 0, "image/jpeg")
        assert result.should_continue is False
        assert "empty_file" in result.risk_flags

    def test_oversized_file_flags_but_continues(self):
        # Oversized files get flagged but still continue
        result = fast_triage("big_hash", MAX_FILE_SIZE_BYTES + 1, "image/png")
        assert result.should_continue is True
        assert "oversized_file" in result.risk_flags

    def test_mime_without_slash_fails(self):
        result = fast_triage("hash", 1024, "notamimetype")
        assert result.should_continue is False
