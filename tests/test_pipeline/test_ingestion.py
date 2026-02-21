"""Tests for file ingestion: validation and hashing."""

import hashlib

import pytest

from astraea.pipeline.ingestion import compute_file_hash, validate_file


class TestValidateFile:
    def test_jpeg_valid(self, dummy_jpeg_bytes):
        assert validate_file(dummy_jpeg_bytes, "image/jpeg") is True

    def test_png_valid(self, dummy_png_bytes):
        assert validate_file(dummy_png_bytes, "image/png") is True

    def test_jpeg_wrong_mime(self, dummy_jpeg_bytes):
        assert validate_file(dummy_jpeg_bytes, "image/png") is False

    def test_png_wrong_mime(self, dummy_png_bytes):
        assert validate_file(dummy_png_bytes, "image/jpeg") is False

    def test_empty_content(self):
        assert validate_file(b"", "image/jpeg") is False

    def test_unsupported_mime(self, dummy_jpeg_bytes):
        assert validate_file(dummy_jpeg_bytes, "application/pdf") is False

    def test_random_bytes_fail(self):
        assert validate_file(b"\x00\x01\x02\x03", "image/jpeg") is False


class TestComputeFileHash:
    def test_hash_deterministic(self, dummy_jpeg_bytes):
        h1 = compute_file_hash(dummy_jpeg_bytes)
        h2 = compute_file_hash(dummy_jpeg_bytes)
        assert h1 == h2

    def test_hash_matches_sha256(self, dummy_jpeg_bytes):
        expected = hashlib.sha256(dummy_jpeg_bytes).hexdigest()
        assert compute_file_hash(dummy_jpeg_bytes) == expected

    def test_different_content_different_hash(self, dummy_jpeg_bytes, dummy_png_bytes):
        assert compute_file_hash(dummy_jpeg_bytes) != compute_file_hash(dummy_png_bytes)

    def test_hash_length(self, dummy_jpeg_bytes):
        assert len(compute_file_hash(dummy_jpeg_bytes)) == 64
